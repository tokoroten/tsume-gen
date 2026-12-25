# Copyright (c) 2026 tokoroten
# SPDX-License-Identifier: MIT
"""One PPO update of the generator on one judged batch.

Every slot of a board carries the board's advantage.  The loss of a slot is ``-min(ratio A, clip(ratio) A)`` (ratio
to the round's starting weights, clipped to 1 +- 0.1; for A < 0 never below 3 A) plus 0.05 x the exact KL to the
fixed reference (the pre-trained weights).  The boards are cut into 8 optimiser steps, one pass; the rounds of a
micro-batch are independent, so each is a backward pass of its own.

After every step the boards of a fixed probe are replayed: when the KL to the round's start passes 0.015 per slot,
or more than 15 % of the ratios leave the clip range, the step is taken back and the update ends.  When that happens
at the very first step, the update is done again at half the learning rate (at most twice).
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch

import rl_decode as D

DEFAULTS = {"lr": 1e-4, "warmup": 2, "steps": 8, "halvings": 2, "clip": 0.1, "dual_clip": 3.0, "beta": 0.05,
            "kl_stop": 0.015, "clip_stop": 0.15, "grad_clip": 1.0, "micro": 64, "probe": 256, "bf16": False}


class Batch:
    """The boards of one round: ``tokens``, ``placed``, ``king``, ``cond``, ``logp``, each ``[N, ...]``."""

    def __init__(self, arrays: dict, device):
        self.device = device
        self.data = {k: torch.as_tensor(np.asarray(arrays[k], dtype=np.float32 if k == "logp" else np.int64))
                     for k in ("tokens", "placed", "king", "cond", "logp")}

    def __len__(self):
        return len(self.data["tokens"])

    def take(self, idx) -> dict:
        ix = torch.as_tensor(np.asarray(idx, dtype=np.int64))
        return {k: v[ix].to(self.device) for k, v in self.data.items()}


def micro_batches(idx, size: int) -> list:
    return [idx[k:k + size] for k in range(0, len(idx), size)]


def fixed_probe(kept, size: int, seed: int) -> np.ndarray:
    """The early-stop probe: boards drawn from all kept ones, before the thinning."""
    kept = np.asarray(kept, dtype=np.int64)
    return np.sort(np.random.default_rng(20_000 + seed).choice(kept, min(size, len(kept)), replace=False))


def frozen(model):
    return copy.deepcopy(model).eval().requires_grad_(False)


def round_loss(lp, old, sel, adv, weight, kl, cfg) -> tuple:
    """``(objective sum, KL sum)`` over the slots of one round, weighted."""
    ratio = torch.exp((lp - old).clamp(-20.0, 20.0))
    objective = torch.minimum(ratio * adv, ratio.clamp(1.0 - cfg["clip"], 1.0 + cfg["clip"]) * adv)
    objective = torch.where(adv < 0, torch.maximum(objective, cfg["dual_clip"] * adv), objective)
    w = sel.float() * weight
    return (objective * w).sum(), (kl * w).sum()


def distances(model, others: dict, batch: Batch, idx, cfg, immobile, adv=None) -> dict:
    """Per slot over the boards ``idx``: the exact KL of ``model`` to each of ``others`` and, with ``adv``, the
    share of the slots of boards with an advantage whose ratio to ``others["start"]`` leaves the clip range."""
    total, slots, clipped, scored, ok = dict.fromkeys(others, 0.0), 0, 0, 0, True
    with torch.no_grad():
        for mb in micro_batches(idx, cfg["micro"]):
            t = batch.take(mb)
            for r in range(D.ROUNDS):
                own, sel, lp = D.replay_round(model, t, r, immobile, cfg["bf16"])
                slots += int(sel.sum())
                for name, other in others.items():
                    other_own, _, lq = D.replay_round(other, t, r, immobile, cfg["bf16"])
                    kl, mismatch = D.kl_terms(lp, lq)
                    ok = ok and bool(torch.isfinite(kl[sel]).all()) and not bool((mismatch & sel).any())
                    total[name] += float(kl[sel].sum())
                    if adv is not None and name == "start":
                        a = torch.as_tensor(adv[mb], device=batch.device).unsqueeze(1)
                        ratio = torch.exp((own - other_own).clamp(-20, 20))
                        z = sel & (a != 0)
                        scored += int(z.sum())
                        clipped += int((((ratio - 1).abs() > cfg["clip"]) & z).sum())
    return {**{name: v / max(1, slots) for name, v in total.items()}, "clip_rate": clipped / max(1, scored),
            "finite": ok}


def update(model, ref, batch: Batch, arm: dict, cfg: dict, seed: int, log=print) -> dict:
    """PPO on ``model`` in place.  ``arm`` (``rl_reward.build_arm``): ``adv``, ``lw`` (loss weights), ``sel``, ``kept``
    and ``norm``, the weight of all kept boards before the thinning.  Returns the record of the update."""
    cfg = dict(DEFAULTS, **cfg)
    adv = np.asarray(arm["adv"], dtype=np.float32)
    idx = np.nonzero(arm["sel"])[0]
    idx = idx[np.random.default_rng(seed + 1).permutation(len(idx))]
    record = {"boards": len(idx), "scored": int((adv[idx] != 0).sum()), "steps": [], "accepted": 0, "stop": None}
    if not record["scored"]:
        record["stop"] = "no board with an advantage"
        return record
    weights = np.asarray(arm["lw"], dtype=np.float32)
    slots = int((batch.data["placed"][0] >= 0).sum())
    probe = fixed_probe(np.nonzero(arm["kept"])[0], cfg["probe"], seed)
    parts = np.array_split(idx, min(cfg["steps"], len(idx)))
    start, dev = frozen(model), batch.device
    immobile = D.immobile_ban(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.0)
    scale = float(arm["norm"]) * slots / len(parts)
    # the start's log-probabilities are taken in the update's own micro-batches, so the first ratio is 1
    old = {i: D.replay(start, batch.take(mb), immobile, cfg["bf16"])
           for i, mb in enumerate(mb for part in parts for mb in micro_batches(part, cfg["micro"]))}
    seen = 0
    for step, part in enumerate(parts):
        optimizer.zero_grad(set_to_none=True)
        objective = kl_ref = 0.0
        for mb in micro_batches(part, cfg["micro"]):
            t, before = batch.take(mb), old.pop(seen)
            seen += 1
            a = torch.as_tensor(adv[mb], device=dev).unsqueeze(1).expand_as(before)
            w = torch.as_tensor(weights[mb], device=dev).unsqueeze(1).expand_as(before)
            for r in range(D.ROUNDS):
                own, sel, lp = D.replay_round(model, t, r, immobile, cfg["bf16"])
                with torch.no_grad():
                    lq = D.replay_round(ref, t, r, immobile, cfg["bf16"])[2]
                kl, _ = D.kl_terms(lp, lq)
                obj_sum, kl_sum = round_loss(own, before, sel, a, w, kl, cfg)
                ((cfg["beta"] * kl_sum - obj_sum) / scale).backward()
                objective += float(obj_sum.detach()) / scale
                kl_ref += float(kl_sum.detach()) / scale
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"]))
        if not math.isfinite(norm + objective + kl_ref):
            raise RuntimeError("step %d: the loss or its gradient is not finite" % step)
        saved = copy.deepcopy(model.state_dict())
        lr = cfg["lr"] * 0.5 ** max(0, cfg["warmup"] - step)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.step()
        now = distances(model, {"start": start}, batch, probe, cfg, immobile, adv)
        entry = {"step": step, "lr": lr, "objective": objective, "kl_ref": kl_ref, "grad_norm": norm,
                 "probe_kl": now["start"], "clip_rate": now["clip_rate"]}
        record["steps"].append(entry)
        log("update: %s" % entry)
        if not now["finite"]:
            raise RuntimeError("step %d: the probe is not finite" % step)
        if now["start"] > cfg["kl_stop"] or now["clip_rate"] > cfg["clip_stop"]:
            model.load_state_dict(saved)
            record["stop"] = "step %d taken back: KL %.4g, clip rate %.3f" % (step, now["start"], now["clip_rate"])
            break
        record["accepted"] += 1
    sample = np.sort(np.random.default_rng(10_000 + seed).choice(len(batch), min(cfg["probe"], len(batch)),
                                                                 replace=False))
    end = distances(model, {"start": start, "ref": ref}, batch, sample, cfg, immobile)
    record["kl"] = {"start": end["start"], "ref": end["ref"]}
    return record


def update_with_halving(model, ref, batch: Batch, arm: dict, cfg: dict, seed: int, log=print) -> dict:
    """:func:`update`, done again from the same weights at half the learning rate while its first step is taken
    back."""
    cfg = dict(DEFAULTS, **cfg)
    tries = []
    for k in range(cfg["halvings"] + 1):
        lr = cfg["lr"] * 0.5 ** k
        record = update(model, ref, batch, arm, dict(cfg, lr=lr), seed, log)
        tries.append({"lr": lr, "accepted": record["accepted"], "stop": record["stop"]})
        if record["accepted"] or not record["scored"]:
            break                       # a first step that is taken back leaves the starting weights in place
    return dict(record, tries=tries)
