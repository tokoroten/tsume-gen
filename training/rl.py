# Copyright (c) 2026 tokoroten
# SPDX-License-Identifier: MIT
"""Reinforcement learning of an M18 generator: the paper's settings A and B (``m18-rl-a1`` ... ``m18-rl-b3``).

    python training/rl.py hashes --dataset-dir M18_DATASET --out known.npy
    python training/rl.py run --arm B --seed 1 --known known.npy --kh KH_EXECUTABLE --out runs/b1

``run`` starts from the published ``m18-sft-large-k5-d2b-ema`` (``--base`` names other weights) and repeats, 12 times:

1. **generate** boards for 54 requests: 3, 5, 7, 9, 11 and 13 plies, each with one of nine words (``WORDS``);
2. **judge** them: the Rust solver drops illegal diagrams, ``known.npy`` the ones that are in the pre-training data,
   and KomoringHeights (``judge/``) judges the rest by every rule, minimality included;
3. **reward** 1 for a sound and minimal board of exactly the length and the word asked for (``rl_reward.py``);
4. **update** the weights by PPO (``rl_update.py``).

The arms differ in the number of boards per request (``BOARDS``) and in the loss: arm A gives every length the same
weight.  ``--arm B --seed 2`` is the run of ``m18-rl-b2``.

``OUT/i01``, ``i02``, ...: ``boards.npz`` (step 1), ``judged.jsonl`` (step 2), ``rows.jsonl`` (step 3), ``update.json``
and ``weights/`` (step 4; ``generator/generate_min.py --weights-dir`` reads it).  A run that was stopped goes on where
it was.  It stops by itself when the rewarded boards become alike or when the weights drift too far from the base.

One round is about 71,000 boards.  Judging them took the published runs about 80 CPU-core hours; generation and
update need a GPU.  ``--boards 8`` with ``--base`` naming a small model tries the whole loop on a CPU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / x) for x in ("generator", "training", "judge", "examples")]

LENGTHS = (3, 5, 7, 9, 11, 13)
WORDS = (("none", {}), ("FIN3", {"FIN": "3"}), ("FIN4", {"FIN": "4"}), ("T7y", {"T7": "yes"}), ("T3y", {"T3": "yes"}),
         ("T2y", {"T2": "yes"}), ("T2n", {"T2": "no"}), ("T1f", {"T1": "free_sac"}), ("T13-3", {"T13": "3"}))
#: Boards per request and round.
BOARDS = {"A": {3: 224, 5: 448, 7: 896, 9: 1344, 11: 2240, 13: 2240}, "B": dict.fromkeys(LENGTHS, 1320)}
#: Arm A balances the loss weight of the lengths, none scaled by more than this.
BALANCE_CAP = {"A": 4.0, "B": None}
BASE = "m18-sft-large-k5-d2b-ema"
MAX_REF_KL, MAX_ERRORS = 0.05, 0.005


def requests(arm: str, boards: int | None = None) -> list:
    return [{"name": "F%d-%s" % (ply, word), "ply": ply, "words": dict(words), "count": boards or BOARDS[arm][ply]}
            for ply in LENGTHS for word, words in WORDS]


def round_seed(seed: int, k: int) -> int:
    """The seed of round ``k`` of the run ``--seed``."""
    return 20261301 + 1000 * seed + k


def request_seed(base: int, name: str) -> int:
    return base + int(hashlib.sha256(("rl18:" + name).encode()).hexdigest()[:8], 16) % 100_000_000


def write_json(path: Path, value) -> None:
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")
    part.replace(path)


def read_lines(path: Path) -> list:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.endswith("\n")]


# ---- 1. generate ----------------------------------------------------------------------------------

def generate(model, wanted: list, seed: int, chunk: int, bf16: bool) -> dict:
    """The boards of every request, in request order: ``tokens``, ``placed``, ``logp``, ``king``, ``cond``."""
    import torch
    import rl_decode as D
    from generate_min import make_condition
    dev = next(model.parameters()).device
    out: dict = {k: [] for k in ("tokens", "placed", "logp", "king", "cond")}
    for request in wanted:
        s = request_seed(seed, request["name"])
        kings, draws = torch.Generator().manual_seed(s), torch.Generator(device=dev).manual_seed(s)
        cond = make_condition(model, request["ply"], "sound", extra=request["words"])
        for lo in range(0, request["count"], chunk):
            king = D.draw_kings(min(chunk, request["count"] - lo), kings).to(dev)
            made = dict(zip(("tokens", "placed", "logp"), D.decode(model, cond, king, draws, bf16)))
            made.update(king=king, cond=torch.tensor(cond).expand(len(king), -1))
            for k, v in made.items():
                out[k].append(v.cpu().numpy().astype({"logp": np.float32, "placed": np.int8}.get(k, np.int16)))
    return {k: np.concatenate(v) for k, v in out.items()}


# ---- 2. judge -------------------------------------------------------------------------------------

def known_hash(canonical_hash: str) -> int:
    """The key of a diagram in the list of known ones: the first 64 bits of its canonical hash, which is the same
    for the mirror image."""
    return int(canonical_hash[:16], 16)


def write_known(dataset_dir: Path, out: Path) -> int:
    """The sorted keys of the training rows of the M18 pre-training data (``uint64``, 8 bytes each)."""
    import pyarrow.parquet as pq
    parts = []
    for batch in pq.ParquetFile(dataset_dir / "data" / "train.parquet").iter_batches(
            1 << 18, columns=["canonicalHash"]):
        parts.append(np.array([known_hash(h) for h in batch.column(0).to_pylist()], np.uint64))
    keys = np.unique(np.concatenate(parts))
    np.save(out, keys)
    return len(keys)


def screen(boards: dict, wanted: list, known: np.ndarray, solver: Path) -> list:
    """One row per board: ``set``, ``ply``, ``hash`` and, when the judge need not see it, ``kind`` ``illegal`` or
    ``known``; ``same``: the row of the first copy of the board in its request."""
    from generate_and_judge import imported_record, run_stage
    from generate_min import DIAGRAM_SLOTS, diagram_sfen
    sfens = [diagram_sfen(t[:DIAGRAM_SLOTS]) for t in boards["tokens"].tolist()]
    distinct = sorted(set(sfens))
    checked = dict(zip(distinct, run_stage(solver, ["validate"], [
        imported_record(s, i, "rl") for i, s in enumerate(distinct)])))
    rows, i = [], 0
    for request in wanted:
        first: dict = {}
        for _ in range(request["count"]):
            rec = checked[sfens[i]]
            row = {"i": i, "set": request["name"], "ply": request["ply"], "hash": None, "sfen": sfens[i]}
            if rec.get("rejection"):
                row["kind"] = "illegal"
            else:
                row.update(hash=rec["canonicalHash"], sfen=rec["normalizedSfen"])
                key = np.uint64(known_hash(row["hash"]))
                at = int(np.searchsorted(known, key))
                if at < len(known) and known[at] == key:
                    row["kind"] = "known"
                elif row["hash"] in first:
                    row["same"] = first[row["hash"]]
                else:
                    first[row["hash"]] = i
            rows.append(row)
            i += 1
    return rows


def judge_boards(rows: list, path: Path, cfg, workers: int, log=print) -> dict:
    """``{row number: record}``; records are written as they come, and a run that was stopped goes on after them."""
    from run_judge import judge_rows
    done = {r["id"]: r for r in read_lines(path)}
    todo = [{"id": r["i"], "sfen": r["sfen"], "matePly": r["ply"], "accept": list(LENGTHS), "canonicalHash": r["hash"]}
            for r in sorted(rows, key=lambda r: (-r["ply"], r["i"]))
            if "kind" not in r and "same" not in r and r["i"] not in done]
    log("judge: %d boards" % len(todo))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in done.values():
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
        for rec in judge_rows(cfg, todo, workers):
            done[rec["id"]] = rec
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")
            f.flush()
    failed = sum(r["status"] == "error" for r in done.values())
    if failed > MAX_ERRORS * max(200, len(done)):
        raise SystemExit("judge: %d of %d boards raised an error (see %s)" % (failed, len(done), path))
    return done


# ---- 3. reward ------------------------------------------------------------------------------------

def reward_rows(rows: list, records: dict, wanted: list, decay, node: str | None) -> list:
    """``rows`` completed: ``kind``, ``length``, ``raw`` (the reward) and ``r`` (after the decay); a minimal board
    also gets ``words``, ``tail`` and ``family``."""
    import rl_reward as R
    import rl_words as W
    asked = {q["name"]: q["words"] for q in wanted}
    for row in rows:
        rec = records.get(row.get("same", row["i"]))
        kind, row["length"] = (row["kind"], None) if "kind" in row else R.outcome(rec)
        row["kind"] = kind
    minimal = [r for r in rows if r["kind"] == "minimal"]
    lines = {r["i"]: records[r.get("same", r["i"])]["mainLine"] for r in minimal}
    counts = W.run_tesuji([(r["i"], r["sfen"], lines[r["i"]]) for r in minimal], node)
    for row in minimal:
        rec, line = records[row.get("same", row["i"])], lines[row["i"]]
        row.update(line=line, words=W.board_words(row["sfen"], line, row["length"], counts[row["i"]]),
                   tail=W.tail_key(line), family=W.family_key((rec["solution"] or {}).get("graph")))
    for row in rows:
        ok = row["kind"] == "minimal" and W.satisfied(asked[row["set"]], row["words"])
        row["raw"] = R.reward(row["kind"], row["length"], row["ply"], ok)
        row["r"] = row["raw"] * decay.factor(row) if row["raw"] else row["raw"]
    return rows


# ---- the run --------------------------------------------------------------------------------------

def load(folder, device):
    """``(model, config.json)``."""
    from generate_min import load_model
    model, meta = load_model(folder, device)
    if model.register_slots:
        raise SystemExit("--base: a model without move slots cannot be trained here")
    return model, meta


def save(folder: Path, model, meta: dict, note: dict) -> None:
    from safetensors.torch import save_file
    folder.mkdir(exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(folder / "model.safetensors"))
    write_json(folder / "config.json", {**meta, "ema": False, "rl": note})


def one_round(k: int, a, wanted: list, cfg, known, ref, before: Path, state: dict | None) -> str | None:
    """Round ``k`` from the weights ``before`` and the decay ``state``; returns why the run must stop, or None."""
    import rl_reward as R
    import rl_update as U
    d, seed = a.out / ("i%02d" % k), round_seed(a.seed, k)
    d.mkdir(parents=True, exist_ok=True)

    def log(text):
        print("%s i%02d %s" % (time.strftime("%H:%M:%S"), k, text), flush=True)
    model, meta = load(before, a.device)
    if not (d / "boards.npz").exists():
        log("generate")
        boards = generate(model, wanted, seed, a.chunk, a.bf16)
        np.savez(d / "part.npz", **boards)
        (d / "part.npz").replace(d / "boards.npz")
    with np.load(d / "boards.npz") as z:
        boards = dict(z)
    rows = screen(boards, wanted, known, a.solver)
    records = judge_boards(rows, d / "judged.jsonl", cfg, a.workers, log)
    decay = R.Decay(state)
    rows = reward_rows(rows, records, wanted, decay, a.node)
    with open(d / "rows.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
    positives = [r for r in rows if r["raw"] and "same" not in r]
    seen, stop = R.watch(positives, decay.distinct_tails)
    log("rewarded %s of %d boards; %s" % (
        {p: sum(r["ply"] == p for r in positives) for p in LENGTHS}, len(rows), seen["top_share"]))
    if stop:
        return "; ".join(stop)
    arm = R.build_arm(rows, seed, BALANCE_CAP[a.arm])
    record = U.update_with_halving(model, ref, U.Batch(boards, a.device), arm,
                                   {"lr": a.lr, "micro": a.micro_batch, "bf16": a.bf16}, seed, log)
    if record["accepted"]:
        decay.add(positives)
    write_json(d / "decay.json", decay.state())
    save(d / "weights", model, meta, {"arm": a.arm, "seed": a.seed, "round": k})
    write_json(d / "update.json", {**record, "watch": seen, "judge": cfg.version()})
    log("KL %s" % record.get("kl"))
    return None


def run(a) -> int:
    import engine
    import judge
    import torch
    from generate_and_judge import default_solver
    from generate_min import fetch_weights
    a.device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    a.bf16 = a.device.type == "cuda"
    a.solver = Path(a.solver or default_solver())
    if not a.solver.is_file():
        raise SystemExit("tsume-solver not found at %s: build solver/ or give --solver" % a.solver)
    exe = engine.find_binary(a.kh)
    cfg = judge.Config(exe=exe, kh_sha256=engine.check_binary(exe, a.allow_other_kh))
    known = np.load(a.known)
    base = Path(a.base) if a.base and Path(a.base).is_dir() else fetch_weights(a.base or BASE)
    recipe = {"arm": a.arm, "seed": a.seed, "lr": a.lr, "boards": a.boards, "chunk": a.chunk,
              "micro": a.micro_batch, "base": Path(base).name, "judge": cfg.version()}
    a.out.mkdir(parents=True, exist_ok=True)
    if not (a.out / "run.json").exists():
        write_json(a.out / "run.json", recipe)
    elif json.loads((a.out / "run.json").read_text(encoding="utf-8")) != recipe:
        raise SystemExit("%s holds a run with other settings" % a.out)
    ref = load(base, a.device)[0].requires_grad_(False)
    wanted, before, state = requests(a.arm, a.boards), base, None
    for k in range(1, a.rounds + 1):
        d = a.out / ("i%02d" % k)
        if not (d / "update.json").exists():
            stop = one_round(k, a, wanted, cfg, known, ref, before, state)
            if stop:
                print("stopped at round %d: %s" % (k, stop), flush=True)
                return 3
        drift = json.loads((d / "update.json").read_text(encoding="utf-8")).get("kl", {}).get("ref", 0.0)
        if drift > MAX_REF_KL:
            print("stopped after round %d: the weights are %.3g from the base (KL per slot)" % (k, drift), flush=True)
            return 3
        before, state = d / "weights", json.loads((d / "decay.json").read_text(encoding="utf-8"))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    h = sub.add_parser("hashes", help="list the diagrams of the pre-training data")
    h.add_argument("--dataset-dir", required=True, type=Path, help="the downloaded tsume-gen-m18-pretraining dataset")
    h.add_argument("--out", required=True, type=Path)
    r = sub.add_parser("run", help="train")
    r.add_argument("--arm", choices=sorted(BOARDS), default="B")
    r.add_argument("--seed", type=int, default=1, help="1, 2 and 3 are the published runs")
    r.add_argument("--known", required=True, help="the list written by 'hashes'")
    r.add_argument("--out", required=True, type=Path)
    r.add_argument("--base", help="a folder of weights, or a name on Hugging Face (default %s)" % BASE)
    r.add_argument("--rounds", type=int, default=12)
    r.add_argument("--boards", type=int, help="boards per request, in place of the arm's")
    r.add_argument("--lr", type=float, default=1e-4)
    r.add_argument("--chunk", type=int, default=1024, help="boards generated at a time")
    r.add_argument("--micro-batch", type=int, default=64)
    r.add_argument("--device", help="default: cuda when there is one")
    r.add_argument("--workers", type=int, default=1, help="KomoringHeights processes, about 0.65 GB each")
    r.add_argument("--kh", help="the KomoringHeights executable (default: $TSUME_KH)")
    r.add_argument("--allow-other-kh", action="store_true", help="accept another build than the released one")
    r.add_argument("--solver", help="the tsume-solver binary (default: $TSUME_SOLVER_BIN or solver/target/release)")
    r.add_argument("--node", help="Node.js, for the words T1-T12 (default: $NODE_BIN or node)")
    a = ap.parse_args(argv)
    if a.command == "hashes":
        print("%d diagrams" % write_known(a.dataset_dir, a.out))
        return 0
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
