# Copyright (c) 2026 tokoroten
# SPDX-License-Identifier: MIT
"""Reinforcement learning of an M17 generator: ``branch-rl-large`` and the runs it is compared with.

    python training/rl_m17.py --rows OUT/sft-m17.jsonl --labels OUT/sft-m17-cond.npy --out runs/branch-rl

This is the previous generation's method, not the one of the paper (that is ``rl.py``).  The boards come in groups of
eight that ask for the same thing, and a board is scored against the other seven of its group.  Most groups also share
the first 16, 18, 20 or 22 of the 24 rounds of the decode and differ only in what the last rounds fill in.  From
``sft-large`` (``--base`` names other weights) one cycle, of 1,000, does:

1. **generate** 4,096 boards for 5, 7, 9 and 11 plies and a number of defender pieces (:func:`requests`);
2. **judge** them with the Rust solver: is the shortest forced mate exactly as long as asked?  1 if it is, else 0.
   Nothing else counts: a board with an alternative solution earns the 1 too;
3. **update** the weights twice (:func:`update`): 0.5 x the PPO loss, 0.05 x the KL to ``--base``, and the
   pre-training loss on 12,288 fresh rows of the pre-training data.

The batch of a cycle is generated one cycle ahead, so it is trained on by weights two updates newer than its own.

``--groups`` sets the depths the groups branch at: ``mixed`` (``branch-rl-large``), ``independent``
(``rl-indep-large-*``: nothing shared) or ``branched`` (``rl-branchonly-large-*``: always something shared).
``--seed 20261102`` is ``branch-rl-large`` and the ``-s0`` runs, ``20261114`` the ``-s1`` runs.

``OUT``: ``log.jsonl``, ``state.pt`` (a run that was stopped goes on from it) and, every 50 cycles and at the end,
``c<cycle>`` and ``c<cycle>-ema`` with weights that ``generator/generate_min.py --weights-dir`` reads.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / x) for x in ("generator", "training", "examples")]

import pretrain  # noqa: E402
import rl_decode as D  # noqa: E402
from generate_min import (BOARD_SLOTS, DIAGRAM_SLOTS, KING_ID, MASK_ID, ModelConfig, diagram_sfen,  # noqa: E402
                          make_condition)
from sft_data import Conditions, RowSampler, load_rows  # noqa: E402

SIBLINGS, ROUNDS, LENGTHS = 8, D.ROUNDS, (5, 7, 9, 11)
#: Defender pieces asked for, and their share of the groups in per cent; "4 or more" goes round 4, 5 and 6+.
DEFENDERS = ((("0",), 10.0), (("1",), 22.5), (("2",), 22.5), (("3",), 22.5), (("4", "5", "6+"), 22.5))
#: ``{rounds shared: per cent of the groups}``.
GROUPS = {"mixed": {0: 20, 16: 15, 18: 25, 20: 30, 22: 10}, "independent": {0: 100},
          "branched": {16: 18.75, 18: 31.25, 20: 37.5, 22: 12.5}}
SEED = 20261102
MAX_PLY, BUDGETS = 15, (10_000_000, 50_000_000)
UPDATES, ALPHA, BETA, CLIP, DUAL_CLIP = 2, 0.5, 0.05, 0.2, 3.0
SFT_ROWS_PER_BOARD, SFT_BATCH = 3, 1024
EMA_DECAY = 0.99


def split(total: int, shares) -> list:
    """``total`` cut by ``shares``, whole numbers (largest remainder; ties: the earlier share)."""
    raw = [total * s / sum(shares) for s in shares]
    out = [math.floor(x) for x in raw]
    for i in sorted(range(len(raw)), key=lambda i: (-(raw[i] - out[i]), i))[:total - sum(out)]:
        out[i] += 1
    return out


def requests(groups: int) -> list:
    """The requests of a cycle: ``groups`` groups for every length, split over the numbers of defenders."""
    return [{"name": "L%d-T13=%s" % (ply, ".".join(values)), "ply": ply, "defenders": values, "groups": n}
            for ply in LENGTHS for (values, _), n in zip(DEFENDERS, split(groups, [s for _, s in DEFENDERS])) if n]


def seed_of(run_seed: int, cycle: int, *what) -> int:
    parts = ["online-loop", "c%d" % cycle] + (["s%d" % run_seed] if run_seed != SEED else []) + [str(w) for w in what]
    return 4_000_000_000 + int(hashlib.sha256(":".join(parts).encode()).hexdigest()[:12], 16) % 900_000_000


# ---- 1. generate ----------------------------------------------------------------------------------

def log_probs(model, tokens, king, cond, one_king: bool):
    """``[n, T, V]`` log-probabilities of a round.  Unlike ``rl_decode`` nothing is ruled out, but for a second
    king in the update (``one_king``).  The boards were drawn without that rule; a trained model hardly ever
    places one."""
    logits = model(tokens, king, cond).float()
    if not one_king:
        return torch.log_softmax(logits, dim=-1)
    ban = torch.zeros(logits.shape, dtype=torch.bool, device=tokens.device)
    ban[:, :BOARD_SLOTS, KING_ID] = True
    ban[torch.arange(len(king), device=king.device), king, KING_ID] = False
    return torch.log_softmax(logits.masked_fill(ban, float("-inf")), dim=-1)


def draw(lp, generator):
    """One id per row of ``lp [n, V]``."""
    p = lp.exp()
    return torch.multinomial(torch.where(p > 0, p.clamp_min(1e-20), p), 1, generator=generator).squeeze(-1)


@torch.no_grad()
def trunk(model, king, cond, generator) -> tuple:
    """``(tokens, placed)``: whole boards and the round that filled each slot (-1: the king).  Each round fills
    ``open // rounds left`` slots, picked at random."""
    n, total, dev = len(king), model.config.total_slots, king.device
    rows = torch.arange(n, device=dev)
    tokens = torch.full((n, total), MASK_ID, dtype=torch.long, device=dev)
    tokens[rows, king] = KING_ID
    placed = torch.full_like(tokens, -1)
    for r, k in enumerate(D.round_sizes(total - 1)):
        lp = log_probs(model, tokens, king, cond, False)
        score = torch.rand((n, total), generator=generator, device=dev)
        order = torch.where(tokens == MASK_ID, score, torch.full_like(score, -1.0)).topk(k, dim=1).indices
        ids = draw(lp.flatten(0, 1), generator).reshape(n, total)
        tokens = tokens.scatter(1, order, ids.gather(1, order))
        placed.scatter_(1, order, r)
    return tokens, placed


@torch.no_grad()
def branch(model, tokens, placed, start: int, king, cond, generator) -> tuple:
    """``(tokens, logp)``: the rounds from ``start`` on drawn anew, in the slots ``placed`` says."""
    tokens = torch.where(placed < start, tokens, torch.full_like(tokens, MASK_ID))
    logp = torch.zeros(tokens.shape, device=tokens.device)
    for r in range(start, ROUNDS):
        row, slot = (placed == r).nonzero(as_tuple=True)
        lp = log_probs(model, tokens, king, cond, False)[row, slot]
        ids = draw(lp, generator)
        tokens[row, slot] = ids
        logp[row, slot] = lp.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    return tokens, logp


def generate(model, wanted: list, shares: dict, run_seed: int, cycle: int, chunk: int) -> dict:
    """The boards of a cycle, the eight of a group side by side: ``tokens``, ``placed``, ``logp`` ``[N, T]``,
    ``king``, ``cond``, ``start`` (rounds shared) and ``ply``."""
    dev = next(model.parameters()).device
    out: dict = {k: [] for k in ("tokens", "placed", "logp", "king", "cond", "start", "ply")}
    for q in wanted:
        n, name = q["groups"], q["name"]

        def seeded(what, *more, device="cpu"):
            return torch.Generator(device=device).manual_seed(seed_of(run_seed, cycle, what, name, *more))
        king = D.draw_kings(n, seeded("king")).to(dev)
        values = {v: make_condition(model, q["ply"], "sound", defenders=v) for v in q["defenders"]}
        cond = torch.tensor([values[q["defenders"][i % len(values)]] for i in range(n)], device=dev)
        rng = seeded("trunk", device=dev)
        parts = [trunk(model, king[i:i + chunk], cond[i:i + chunk], rng) for i in range(0, n, chunk)]
        tokens, placed = (torch.cat(x) for x in zip(*parts))
        start = [t for t, k in zip(shares, split(n, list(shares.values()))) for _ in range(k)]
        random.Random(seed_of(run_seed, cycle, "depth-plan", name)).shuffle(start)
        start = torch.tensor(start, device=dev)
        made = torch.zeros((n, SIBLINGS, tokens.shape[1]), dtype=torch.long, device=dev)
        logp = torch.zeros(made.shape, device=dev)
        for t in shares:
            group = (start == t).nonzero().squeeze(1)
            rows = group.repeat_interleave(SIBLINGS)
            rng = seeded("branch", t, device=dev)
            done = [branch(model, tokens[b], placed[b], t, king[b], cond[b], rng)
                    for b in rows.split(2 * chunk)]
            if len(group):
                made[group], logp[group] = (torch.cat(x).reshape(len(group), SIBLINGS, -1) for x in zip(*done))
        eight = {"placed": placed, "king": king, "cond": cond, "start": start, "ply": torch.full((n,), q["ply"])}
        eight = {k: v.repeat_interleave(SIBLINGS, dim=0) for k, v in eight.items()}
        for k, v in {**eight, "tokens": made.flatten(0, 1), "logp": logp.flatten(0, 1)}.items():
            out[k].append(v.cpu())
    return {k: torch.cat(v) for k, v in out.items()}


# ---- 2. judge -------------------------------------------------------------------------------------

def probe(solver: Path, sfens: list, budget: int, more: list) -> list:
    """The solver's shortest mate of every SFEN, within ``MAX_PLY``: its length, 0 (none) or None (undecided)."""
    if not sfens:
        return []
    args = [str(solver), "probe", "--engine", "cdfpn", "--max-ply", str(MAX_PLY), "--node-budget", str(budget)]
    run = subprocess.run(args + more, input="\n".join(sfens) + "\n", capture_output=True, text=True, encoding="utf-8")
    if run.returncode:
        raise SystemExit("tsume-solver probe failed:\n%s" % run.stderr)
    rows = [json.loads(line) for line in run.stdout.splitlines() if line.strip()]
    return [{"PROVEN": r["matePly"], "DISPROVEN": 0, "UNKNOWN": None}[r["verdict"]] for r in rows]


def judge(boards: dict, solver: Path, threads: int) -> list:
    """``(key, reward)`` per board.  Equal keys: the same diagram or its mirror image.  Reward 1: a mate of
    exactly the length asked for; None: not decided in 50 million nodes."""
    from generate_and_judge import imported_record, run_stage
    sfens = [diagram_sfen(t[:DIAGRAM_SLOTS]) for t in boards["tokens"].tolist()]
    distinct, many = sorted(set(sfens)), ["--threads", str(threads)]
    checked = run_stage(solver, ["validate"] + many, [imported_record(s, i, "rl") for i, s in enumerate(distinct)])
    legal = {s: r for s, r in zip(distinct, checked) if not r.get("rejection")}
    search = sorted({r["normalizedSfen"] for r in legal.values()})
    length = dict(zip(search, probe(solver, search, BUDGETS[0], many)))
    left = [s for s in search if length[s] is None]
    length.update(zip(left, probe(solver, left, BUDGETS[1], many + ["--prober-threads", "4"])))
    out = []
    for s, ply in zip(sfens, boards["ply"].tolist()):
        if s not in legal:
            out.append((s, 0))
            continue
        found = length[legal[s]["normalizedSfen"]]
        out.append((legal[s]["canonicalHash"], None if found is None else int(found == ply)))
    return out


def advantages(judged: list) -> tuple:
    """``(adv, weight)`` per board.  The advantage is the reward minus the mean reward of the other *distinct*
    boards of the group; copies share the weight 1.  Weight 0: undecided, or alone in its group."""
    adv, weight = np.zeros(len(judged), np.float32), np.zeros(len(judged), np.float32)
    for lo in range(0, len(judged), SIBLINGS):
        kept = [(i, *judged[i]) for i in range(lo, lo + SIBLINGS) if judged[i][1] is not None]
        if len(kept) < 2:
            continue
        reward, copies = {k: r for _, k, r in kept}, Counter(k for _, k, _ in kept)
        for i, key, r in kept:
            weight[i] = 1.0 / copies[key]
            if len(reward) > 1:
                adv[i] = r - (sum(reward.values()) - r) / (len(reward) - 1)
    return adv, weight


# ---- 3. update ------------------------------------------------------------------------------------

class PretrainingRows:
    """Batches of the pre-training data, drawn and masked as in the last steps of the pre-training."""

    def __init__(self, a, cfg):
        self.data = load_rows(a.rows, a.labels, cfg.cond_plies, cfg.line_prefix, False, type_cap=0.05)["train"]
        self.sampler, self.conditions = RowSampler(self.data.weights), Conditions(cfg.cond_plies, False)
        self.generator = torch.Generator().manual_seed(a.seed)
        self.extra_generator = torch.Generator().manual_seed(a.seed + pretrain.EXTRA_SEED_OFFSET)

    def draw(self, boards: int) -> list:
        return [pretrain.draw_batch(self.data, self.sampler, self.conditions, self.generator, self.extra_generator,
                                    SFT_BATCH, 1.0, "loguniform")
                for _ in range(-(-boards * SFT_ROWS_PER_BOARD // SFT_BATCH))]


def ppo_terms(model, ref, boards: dict, adv, weight, pick, device) -> tuple:
    """Sums over the slots filled in the (board, round) pairs ``pick``: the PPO objective, weighted, and the KL to
    ``ref``.  A pair's input is the board as it was before that round."""
    b, r = pick[:, 0], pick[:, 1:]
    t = {k: boards[k][b].to(device) for k in ("tokens", "king", "cond")}
    placed, tokens = boards["placed"][b], t["tokens"]
    state = torch.where((placed < r).to(device), tokens, torch.full_like(tokens, MASK_ID))
    lp = log_probs(model, state, t["king"], t["cond"], True)
    with torch.no_grad():
        lq = log_probs(ref, state, t["king"], t["cond"], True)
    row, slot = ((placed == r).to(device)).nonzero(as_tuple=True)
    own = lp[row, slot].gather(-1, tokens[row, slot].unsqueeze(-1)).squeeze(-1)
    ratio = torch.exp((own - boards["logp"][b].to(device)[row, slot]).clamp(-20.0, 20.0))
    a, w = (torch.as_tensor(x)[b].to(device)[row] for x in (adv, weight))
    objective = torch.minimum(ratio * a, ratio.clamp(1.0 - CLIP, 1.0 + CLIP) * a)
    objective = torch.where(a < 0, torch.maximum(objective, DUAL_CLIP * a), objective)
    return (objective * w).sum(), D.kl_terms(lp[row, slot], lq[row, slot])[0].sum()


def update(model, ref, optimizer, boards: dict, adv, weight, sft: list, a) -> dict:
    """One optimiser step on the whole batch."""
    device = next(model.parameters()).device
    kept = torch.as_tensor(weight > 0)
    scored = (boards["placed"] >= boards["start"].unsqueeze(1)) & kept.unsqueeze(1)
    slots = int(scored.sum())
    weighted = float((scored.sum(dim=1) * torch.as_tensor(weight)).sum())
    pairs = torch.tensor([(i, r) for i in kept.nonzero().squeeze(1).tolist()
                          for r in range(int(boards["start"][i]), ROUNDS)])
    record = {"rl": 0.0, "kl": 0.0, "sft": Counter()}
    optimizer.zero_grad(set_to_none=True)
    for pick in pairs.split(a.replay_batch) if len(pairs) else ():
        objective, kl = ppo_terms(model, ref, boards, adv, weight, pick, device)
        (BETA * kl / slots - ALPHA * objective / weighted).backward()
        record["rl"] -= float(objective.detach()) / weighted
        record["kl"] += float(kl.detach()) / slots
    for batch in sft:
        parts = pretrain.backward(model, *(x.to(device) for x in batch), a, 1.0 / len(sft))
        record["sft"].update({k: v / len(sft) for k, v in parts.items()})
    record["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
    optimizer.step()
    return record


# ---- the run --------------------------------------------------------------------------------------

def load(folder: Path, device) -> tuple:
    """``(model with its king head, config.json)``."""
    from safetensors.torch import load_file
    meta = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    model = pretrain.PretrainModel(ModelConfig.from_json(meta["modelConfig"]))
    model.load_state_dict(load_file(str(folder / "model.safetensors")), strict=True)
    if model.config.line_prefix != 3 or len(model.config.cond_plies) != 6:
        raise SystemExit("--base: %s is not an M17 model" % folder)
    return model.to(device), meta


def write_weights(folder: Path, model, meta: dict, note: dict) -> None:
    from safetensors.torch import save_file
    folder.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
              str(folder / "model.safetensors"))
    (folder / "config.json").write_text(json.dumps({**meta, "name": folder.name, "rl": note}, indent=1) + "\n",
                                        encoding="utf-8")


def run(a) -> int:
    from generate_and_judge import default_solver
    from generate_min import fetch_weights
    device = torch.device(a.device)
    a.bf16, a.moves, a.registers = device.type == "cuda", 3, False         # what pretrain's loss reads
    solver = Path(a.solver or default_solver())
    if not solver.is_file():
        raise SystemExit("tsume-solver not found at %s: build solver/ or give --solver" % solver)
    base = Path(a.base) if Path(a.base).is_dir() else fetch_weights(a.base)
    model, meta = load(base, device)
    ref, ema = (copy.deepcopy(model).eval().requires_grad_(False) for _ in range(2))
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.1)
    rows, wanted, shares = PretrainingRows(a, model.config), requests(a.groups_per_length), GROUPS[a.groups]
    recipe = {"groups": a.groups, "seed": a.seed, "groups_per_length": a.groups_per_length, "lr": a.lr,
              "base": base.name}
    a.out.mkdir(parents=True, exist_ok=True)
    first, waiting, state = 0, None, a.out / "state.pt"
    if state.exists():
        s = torch.load(state, map_location="cpu", weights_only=True)
        if s["recipe"] != recipe:
            raise SystemExit("%s holds a run with other settings" % a.out)
        for part, name in ((model, "model"), (ema, "ema"), (optimizer, "optimizer")):
            part.load_state_dict(s[name])
        rows.generator.set_state(s["generator"])
        rows.extra_generator.set_state(s["extra_generator"])
        first, waiting = s["cycle"], (s["boards"], s["judged"])

    def batch(cycle):
        boards = generate(model.eval(), wanted, shares, a.seed, cycle, a.chunk)
        return boards, [list(x) for x in judge(boards, solver, a.threads)]
    for cycle in range(first, a.cycles):
        began = time.perf_counter()
        waiting, ahead = waiting or batch(cycle), batch(cycle + 1)
        boards, judged = waiting
        adv, weight = advantages(judged)
        drawn = [rows.draw(len(judged)) for _ in range(UPDATES)]
        model.train()
        records = []
        for sft in drawn:
            records.append(update(model, ref, optimizer, boards, adv, weight, sft, a))
            with torch.no_grad():
                for old, new in zip(ema.parameters(), model.parameters()):
                    old.mul_(EMA_DECAY).add_(new, alpha=1.0 - EMA_DECAY)
        waiting, done = ahead, cycle + 1
        entry = {"cycle": done, "exact": {ply: sum(r == 1 for (_, r), p in zip(judged, boards["ply"].tolist())
                                                   if p == ply) for ply in LENGTHS},
                 "boards": len(judged), "undecided": sum(r is None for _, r in judged), "updates": records,
                 "seconds": round(time.perf_counter() - began, 1)}
        print(json.dumps(entry), flush=True)
        with open(a.out / "log.jsonl", "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(entry) + "\n")
        pretrain.save(state, {
            "recipe": recipe, "cycle": done, "model": model.state_dict(), "ema": ema.state_dict(),
            "optimizer": optimizer.state_dict(), "generator": rows.generator.get_state(),
            "extra_generator": rows.extra_generator.get_state(), "boards": waiting[0], "judged": waiting[1]})
        if done % 50 == 0 or done == a.cycles:
            note = {**recipe, "cycles": done, "updates": done * UPDATES}
            write_weights(a.out / ("c%04d" % done), model, meta, note)
            write_weights(a.out / ("c%04d-ema" % done), ema, {**meta, "ema": True}, note)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows", required=True, help="sft-m17.jsonl, rebuilt by restore_m17.py")
    p.add_argument("--labels", required=True, help="sft-m17-cond.npy")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--base", default="sft-large", help="a folder of M17 weights, or a name on Hugging Face")
    p.add_argument("--groups", choices=sorted(GROUPS), default="mixed")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--cycles", type=int, default=1000)
    p.add_argument("--groups-per-length", type=int, default=128, help="groups of eight boards for each mate length")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=0, help="solver threads (0: every core)")
    p.add_argument("--chunk", type=int, default=256, help="groups decoded at a time")
    p.add_argument("--replay-batch", type=int, default=64, help="rows at a time in the PPO part; the result is the "
                   "same up to rounding")
    p.add_argument("--micro-batch", type=int, default=256, help="the same for the pre-training part")
    p.add_argument("--solver", help="the tsume-solver binary (default: $TSUME_SOLVER_BIN or solver/target/release)")
    return run(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
