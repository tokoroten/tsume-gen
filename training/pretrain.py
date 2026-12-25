# Copyright (c) 2026 tokoroten
# SPDX-License-Identifier: MIT
"""Supervised pre-training of the published generators (M17 and M18).

    python training/pretrain.py --run m18-sft-small-k3-d2a \\
        --rows OUT/sft-m18.jsonl --labels OUT/sft-m18-cond.npy --out runs/small-k3

``--run`` names a published model and sets its recipe (:func:`recipe`); any value can be
changed with its own option.  ``--rows`` / ``--labels`` are the files that ``restore_m17.py`` /
``restore_m18.py`` rebuild from the Hugging Face datasets.  The run writes

* ``<out>/last.pt`` every ``--save-every`` steps and ``<out>/s<step>.pt`` every
  ``--snapshot-every`` steps: everything ``--resume`` needs to go on as if never stopped;
* ``<out>/final`` and ``<out>/final-ema``: ``config.json`` + ``model.safetensors`` in the layout
  of the published weights, which ``generator/generate_min.py`` loads (``--weights-dir``).

The recipe in short: batches of 2,048 rows; AdamW, learning rate constant after a warmup of
2,000 steps, then a half-cosine decay to 1/100 of it over the last 20,000 (or 30,000) steps,
during which the mask ratio is drawn log-uniformly instead of from the cosine law.  The loss is
the cross-entropy of the hidden diagram slots, 0.1 x that of the hidden move slots, that of the
king square, and small penalties for expected diagrams that break the rules of shogi.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import re
import sys
import time
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "generator"), str(ROOT / "training")]

from generate_min import (BANDS, BOARD_SLOTS, DIAGRAM_SLOTS, EXTRA_CONDITIONS,  # noqa: E402
                          EXTRA_CONDITIONS_M18, KING_ID, MASK_ID, N_DIAGRAM_IDS, ModelConfig,
                          TsumeGen)
from masking import (IGNORE, corrupt_batch, mask_at, mask_batch, ratio_cap,  # noqa: E402
                     rule_penalties)
from sft_data import CellSampler, Conditions, RowSampler, load_rows  # noqa: E402

LINE_LOSS, RULE_A, RULE_B = 0.1, 0.01, 0.05
CORRUPT_SHARE = 0.2                 # of the batches; the others are masked
WARMUP_LR, CLIP_NORM, WEIGHT_DECAY, EMA_DECAY = 1e-5, 1.0, 0.1, 0.9995
FIXED_RATIOS, FIXED_SEED = (0.15, 0.5, 0.85, 1.0), 20260924
EXTRA_SEED_OFFSET = 16016           # the condition hiding has a random stream of its own

# ---------------------------------------------------------------- recipes

SIZES = {
    "small": dict(d_model=384, layers=4, heads=6, d_ff=1024, lr=0.00057735),
    "medium": dict(d_model=512, layers=8, heads=8, d_ff=1376, lr=0.0005),
    "large": dict(d_model=768, layers=12, heads=12, d_ff=2048, lr=0.0004),
}


def recipe(run: str) -> dict:
    """The settings of a published pre-training run.  ``sft-<size>`` is M17; an M18 name is
    ``m18-sft-<size>-<slots>-<branch>``: ``k<k>`` = k move slots, ``r<n>`` = n register slots
    (never shown, never scored), ``d2a`` = decay from step 80,000, ``d2b`` = from 120,000."""
    m = re.fullmatch(r"sft-(small|medium|large)|m18-sft-(small|medium|large)-([kr])(\d+)-(d2[ab])", run)
    if not m:
        raise SystemExit("--run %s: use sft-<size> or m18-sft-<size>-k<k>|r<n>-d2a|d2b" % run)
    m18 = m[2] is not None
    size = m[1] or m[2]
    registers = m[3] == "r"
    moves = (int(m[4]) // 3 if registers else int(m[4])) if m18 else 3
    late = m[5] == "d2b"
    micro = {"small": 1024 if moves >= 5 else 0, "medium": 512, "large": 256}[size]
    return dict(SIZES[size], m18=m18, moves=moves, registers=registers, micro_batch=micro,
                decay_start=120000 if late else 80000, decay_steps=30000 if late else 20000)


# ---------------------------------------------------------------- model


class PretrainModel(TsumeGen):
    """The generator plus the head that predicts the king square."""

    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        self.king_head = nn.Linear(cfg.d_model, BOARD_SLOTS, bias=False)

    def king_channels(self, king):
        return 0.0 if king is None else super().king_channels(king)

    def king_logits(self, tokens, cond):
        """``[B, 81]``: where the king is, from a diagram without it."""
        return self.king_head(self.hidden(tokens, None, cond)[:, :DIAGRAM_SLOTS].mean(dim=1))


def model_config(a) -> ModelConfig:
    schema = EXTRA_CONDITIONS_M18 if a.m18 else EXTRA_CONDITIONS
    return ModelConfig.from_json(dict(
        vocab_size=N_DIAGRAM_IDS, seq_len=DIAGRAM_SLOTS, d_model=a.d_model, n_layers=a.layers,
        n_heads=a.heads, d_ff=a.d_ff, cond_plies=list(range(1, 17 if a.m18 else 13, 2)),
        line_prefix=a.moves, extra_conds=[(name, len(values)) for name, values in schema]))


def initial_state(cfg: ModelConfig, seed: int) -> dict:
    """The starting weights of a seed: every weight normal with std 0.02, biases zero, the
    extra-condition embeddings and attention-bias tables zero.  The layers are built and drawn in
    the order the published runs used, so the same seed gives the same start."""
    torch.manual_seed(seed)
    d, vocab, moves = cfg.d_model, cfg.out_vocab, cfg.line_prefix

    def block():
        mlp = nn.ModuleDict({"gate_up": nn.Linear(d, 2 * cfg.d_ff), "down": nn.Linear(cfg.d_ff, d)})
        return nn.ModuleDict({"norm1": nn.LayerNorm(d),
                              "attn": nn.MultiheadAttention(d, cfg.n_heads, batch_first=True),
                              "norm2": nn.LayerNorm(d), "mlp": mlp})
    net = nn.ModuleDict()
    net["token_embedding"] = nn.Embedding(vocab if moves else vocab + 1, d)
    net["position_embedding"] = nn.Embedding(cfg.total_slots, d)
    net["blocks"] = nn.ModuleList([block() for _ in range(cfg.n_layers)])
    net["norm"] = nn.LayerNorm(d)
    net["head"] = nn.Linear(d, vocab, bias=False)
    net["king_head"] = nn.Linear(d, BOARD_SLOTS, bias=False)
    net["rel_embedding"] = nn.Embedding(17 * 17 + (2 if moves else 1), d)
    net["edge_embedding"] = nn.Embedding(9, d)
    net["ply_embedding"] = nn.Embedding(len(cfg.cond_plies) + 1, d)
    net["band_embedding"] = nn.Embedding(len(BANDS), d)

    def init(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)
    net.apply(init)
    for b in net["blocks"]:
        nn.init.normal_(b["attn"].in_proj_weight, std=0.02)
    return net.state_dict()


def build_model(cfg: ModelConfig, seed: int) -> PretrainModel:
    model = PretrainModel(cfg)
    state = initial_state(cfg, seed)
    zero = {k: torch.zeros_like(v) for k, v in model.state_dict().items()
            if k.startswith("extra_embeddings.") or k.endswith(".rel_attn")}
    model.load_state_dict({**state, **zero}, strict=True)
    return model


def make_optimizer(model, lr: float):
    """AdamW without weight decay on biases and LayerNorm weights."""
    norms = {id(p) for m in model.modules() if isinstance(m, nn.LayerNorm) for p in m.parameters()}
    decay, rest = [], []
    for name, p in model.named_parameters():
        (rest if id(p) in norms or name.endswith("bias") else decay).append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": WEIGHT_DECAY},
                              {"params": rest, "weight_decay": 0.0}], lr=lr)


class Ema:
    """An exponential moving average of the weights, with a short warm start."""

    def __init__(self, model):
        self.model, self.updates = copy.deepcopy(model).eval().requires_grad_(False), 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        decay = min(EMA_DECAY, (1.0 + self.updates) / (10 + self.updates))
        torch._foreach_lerp_(list(self.model.parameters()),
                             [p.detach() for p in model.parameters()], 1.0 - decay)


def learning_rate(step: int, a) -> float:
    if step < a.warmup:
        return WARMUP_LR + (a.lr - WARMUP_LR) * step / a.warmup
    if step < a.decay_start:
        return a.lr
    low = a.lr / 100
    return low + (a.lr - low) * 0.5 * (1 + math.cos(math.pi * (step - a.decay_start) / a.decay_steps))


# ---------------------------------------------------------------- loss


def cross_entropy(logits, labels):
    """Mean over the labelled slots (0 when there are none)."""
    keep = labels != IGNORE
    if not bool(keep.any()):
        return logits.new_zeros(())
    return nn.functional.cross_entropy(logits[keep], labels[keep])


def amp(device, on: bool):
    return torch.autocast(device.type, dtype=torch.bfloat16) if on else contextlib.nullcontext()


def losses(model, inputs, labels, king, cond, bf16: bool, score_line: bool) -> dict:
    """The parts of the loss of some rows, each a mean over them."""
    with amp(inputs.device, bf16):
        logits = model(inputs, king, cond).float()
        without_king = inputs.scatter(1, king.unsqueeze(1), MASK_ID)
        king_logits = model.king_logits(without_king, cond).float()
    d = DIAGRAM_SLOTS
    rule = {k: v.mean() for k, v in rule_penalties(logits).items()}
    parts = {"diagram": cross_entropy(logits[:, :d], labels[:, :d]),
             "king": nn.functional.cross_entropy(king_logits, king),
             "rule": RULE_A * (rule["king"] + rule["material"])
             + RULE_B * (rule["two_pawns"] + rule["stuck"])}
    if score_line:
        parts["line"] = cross_entropy(logits[:, d:], labels[:, d:])
    return parts


def draw_batch(data, sampler, conditions, generator, extra_generator, rows: int, cap: float, law: str,
               device="cpu", registers: bool = False) -> tuple:
    """``(inputs, labels, king, cond)`` of ``rows`` drawn training rows, masked or corrupted."""
    index = sampler.draw(rows, generator)
    targets = data.tokens[index].long().to(device)
    cond = conditions.draw(data.cond[index], data.extra[index], data.perfect[index],
                           generator, extra_generator).to(device)
    if torch.rand(1, generator=generator).item() >= CORRUPT_SHARE:
        inputs, labels = mask_batch(targets, generator, cap, law)
    else:
        inputs, labels = corrupt_batch(targets, generator)
    if registers:
        inputs[:, DIAGRAM_SLOTS:], labels[:, DIAGRAM_SLOTS:] = MASK_ID, IGNORE
    is_king = targets == KING_ID
    return (torch.where(is_king, targets, inputs), labels.masked_fill(is_king, IGNORE),
            is_king.long().argmax(dim=1), cond)


def backward(model, inputs, labels, king, cond, a, scale: float = 1.0) -> dict:
    """Adds ``scale`` x the gradient of the batch's loss; returns the parts of the loss.  With ``--micro-batch``
    it is summed over chunks, each part weighted by the chunk's share of what it averages over."""
    batch, micro = inputs.shape[0], a.micro_batch or inputs.shape[0]
    d, score_line = DIAGRAM_SLOTS, a.moves > 0 and not a.registers
    scored = labels != IGNORE
    slots = {"diagram": scored[:, :d], "line": scored[:, d:]}
    out = {}
    for lo in range(0, batch, micro):
        sl = slice(lo, lo + micro)
        parts = losses(model, inputs[sl], labels[sl], king[sl], cond[sl], a.bf16, score_line)
        loss = 0.0
        for name, value in parts.items():
            if name in slots:
                share = int(slots[name][sl].sum()) / max(1, int(slots[name].sum()))
            else:
                share = inputs[sl].shape[0] / batch
            value = value * share
            loss = loss + value * (LINE_LOSS if name == "line" else 1.0)
            out[name] = out.get(name, 0.0) + float(value.detach())
        (loss * scale).backward()
    return out


def train_step(model, optimizer, inputs, labels, king, cond, a) -> dict:
    """One update."""
    optimizer.zero_grad(set_to_none=True)
    out = backward(model, inputs, labels, king, cond, a)
    out["grad_norm"] = float(nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM))
    optimizer.step()
    return out


# ---------------------------------------------------------------- validation


@torch.no_grad()
def evaluate(model, tokens, cond, a) -> dict:
    """Cross-entropy on a fixed sample of held-out rows with fixed masks: the diagram at four
    mask ratios with every move hidden, and the moves with the whole diagram given.  Only the
    mate length and the band are given as conditions."""
    device = next(model.parameters()).device
    generator = torch.Generator().manual_seed(FIXED_SEED)
    board, line = tokens[:, :DIAGRAM_SLOTS], tokens[:, DIAGRAM_SLOTS:]
    king = (board == KING_ID).long().argmax(dim=1)
    hidden_line = torch.full_like(line, MASK_ID)

    def score(inputs, labels, columns):
        total = n = 0
        for lo in range(0, len(inputs), 512):
            sl = slice(lo, lo + 512)
            with amp(device, a.bf16):
                logits = model(inputs[sl].to(device), king[sl].to(device), cond[sl].to(device))
            want = labels[sl].to(device)
            keep = want != IGNORE
            ce = nn.functional.cross_entropy(logits[:, columns].float()[keep], want[keep],
                                             reduction="sum")
            total, n = total + float(ce), n + int(keep.sum())
        return round(total / max(1, n), 6)

    out = {}
    for ratio in FIXED_RATIOS:
        inputs, labels = mask_at(board, torch.full((len(board),), ratio), generator)
        out["diagram@%s" % ratio] = score(torch.cat([inputs, hidden_line], dim=1), labels,
                                          slice(0, DIAGRAM_SLOTS))
    if a.moves and not a.registers:
        out["moves"] = score(torch.cat([board, hidden_line], dim=1), line,
                             slice(DIAGRAM_SLOTS, None))
    return out


# ---------------------------------------------------------------- files


def write_weights(folder: Path, model, a, steps: int, rows: int, ema: bool):
    from safetensors.torch import save_file
    folder.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
              str(folder / "model.safetensors"))
    meta = {"name": folder.name, "modelConfig": dict(vars(model.config)), "steps": steps,
            "trainRows": rows, "lineRegisters": a.registers, "ema": ema, "recipe": a.run}
    (folder / "config.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")


def save(path: Path, blob: dict):
    tmp = path.with_suffix(".tmp")
    torch.save(blob, tmp)
    tmp.replace(path)


# ---------------------------------------------------------------- the run


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", default="m18-sft-small-k3-d2a", help="the published model whose recipe to use")
    p.add_argument("--rows", required=True, help="sft-m17.jsonl or sft-m18.jsonl")
    p.add_argument("--labels", required=True, help="its condition labels (.npy)")
    p.add_argument("--out", required=True)
    p.add_argument("--resume", help="a last.pt or s<step>.pt to go on from")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--precision", choices=("auto", "bf16", "fp32"), default="auto",
                   help="auto: bf16 autocast on CUDA, fp32 elsewhere")
    p.add_argument("--seed", type=int, default=20260917)
    p.add_argument("--init-seed", type=int, default=20261103)
    for name, value in dict(batch=2048, warmup=2000, mask_warmup=5000, eval_every=2000,
                            save_every=2000, snapshot_every=20000, valid_rows=2000).items():
        p.add_argument("--" + name.replace("_", "-"), type=int, default=value)
    own = p.add_argument_group("in place of the recipe's value")
    for name in ("d_model", "layers", "heads", "d_ff", "micro_batch", "decay_start", "decay_steps"):
        own.add_argument("--" + name.replace("_", "-"), type=int)
    own.add_argument("--lr", type=float)
    return p


def parse_args(argv=None):
    a = build_parser().parse_args(argv)
    for name, value in recipe(a.run).items():
        if getattr(a, name, None) is None:
            setattr(a, name, value)
    a.bf16 = a.precision == "bf16" or (a.precision == "auto" and a.device.startswith("cuda"))
    a.steps = a.decay_start + a.decay_steps
    return a


def main(argv=None) -> int:
    a = parse_args(argv)
    device, out = torch.device(a.device), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = model_config(a)
    sets = load_rows(a.rows, a.labels, cfg.cond_plies, a.moves, a.m18, type_cap=0.0 if a.m18 else 0.05)
    data, held = sets["train"], sets["valid"]
    sampler = CellSampler(data.weights, data.cells) if a.m18 else RowSampler(data.weights)
    conditions = Conditions(cfg.cond_plies, a.m18)
    pick = torch.randperm(len(held), generator=torch.Generator().manual_seed(FIXED_SEED))[:a.valid_rows]
    valid, valid_cond = held.tokens[pick].long(), conditions.unspecified(held.cond[pick])

    model = build_model(cfg, a.init_seed).to(device).train()
    optimizer = make_optimizer(model, a.lr)
    ema = Ema(model)
    generator = torch.Generator().manual_seed(a.seed)
    extra_generator = torch.Generator().manual_seed(a.seed + EXTRA_SEED_OFFSET)
    first = 0
    if a.resume:
        blob = torch.load(a.resume, map_location="cpu", weights_only=True)
        if blob["config"] != json.loads(json.dumps(vars(cfg))) or blob["registers"] != a.registers:
            raise SystemExit("--resume: %s is a different model" % a.resume)
        model.load_state_dict(blob["model"])
        optimizer.load_state_dict(blob["optimizer"])
        ema.model.load_state_dict(blob["ema"])
        ema.updates, first = blob["ema_updates"], blob["step"]
        generator.set_state(blob["generator"])
        extra_generator.set_state(blob["extra_generator"])

    def state(step):
        return {"config": json.loads(json.dumps(vars(cfg))), "registers": a.registers, "step": step,
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "ema": ema.model.state_dict(), "ema_updates": ema.updates,
                "generator": generator.get_state(), "extra_generator": extra_generator.get_state()}

    print(json.dumps({"run": a.run, "train": len(data), "valid": len(held), "steps": a.steps,
                      "first": first, "parameters": sum(p.numel() for p in model.parameters()),
                      "device": str(device), "bf16": a.bf16}), flush=True)
    began = time.perf_counter()
    for step in range(first, a.steps):
        if step > first and step % a.save_every == 0:
            save(out / "last.pt", state(step))
        if step > first and step % a.snapshot_every == 0:
            save(out / ("s%d.pt" % step), state(step))
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, a)

        batch = draw_batch(data, sampler, conditions, generator, extra_generator, a.batch,
                           ratio_cap(step, a.mask_warmup), "cosine" if step < a.decay_start else "loguniform",
                           device, a.registers)
        parts = train_step(model, optimizer, *batch, a)
        ema.update(model)

        if (step + 1) % a.eval_every == 0 or step + 1 == a.steps:
            # The published runs also scored one corrupted batch here; drawing it keeps the
            # random stream in step with theirs.
            corrupt_batch(valid, generator)
            record = {"step": step + 1, "lr": learning_rate(step, a),
                      "train": {k: round(v, 6) for k, v in parts.items()},
                      "valid": evaluate(model.eval(), valid, valid_cond, a),
                      "valid_ema": evaluate(ema.model, valid, valid_cond, a),
                      "seconds": round(time.perf_counter() - began, 1)}
            model.train()
            print(json.dumps(record), flush=True)
            with open(out / "log.jsonl", "a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(record) + "\n")
    save(out / "last.pt", state(a.steps))
    write_weights(out / "final", model, a, a.steps, len(data), ema=False)
    write_weights(out / "final-ema", ema.model, a, a.steps, len(data), ema=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
