# Copyright (c) 2026 tokoroten
# SPDX-License-Identifier: MIT
"""Judge tsume-shogi diagrams with KomoringHeights: a JSON line in, a JSON line out, in input order.

    python judge/run_judge.py --kh kh-tsume-f12d84ba-linux-x64-avx2 --in rows.jsonl --out records.jsonl --workers 4

An input line: ``{"sfen": ..., "matePly": 5, "id"?: ..., "accept"?: [3, 5, 7]}``; ``accept`` names the mate lengths to
judge in full (default: ``matePly`` alone).  A record is described in ``judge.build_record`` and README.md.
KomoringHeights is a separate program (GPL v3), not part of this repository: ``--kh`` or the environment variable
``TSUME_KH`` names it.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import engine  # noqa: E402
import judge  # noqa: E402
import reducer  # noqa: E402

#: rows submitted ahead of the oldest one not written yet, per worker
IN_FLIGHT = 256


def judge_one(worker: judge.Worker, obj: dict, minimality: bool = True) -> dict:
    """The whole record of one diagram, rule D included when it is sound."""
    t0 = time.perf_counter()
    rec = judge.judge_row(worker, obj)
    if minimality and rec["status"] == "sound":
        rec["minimality"] = reducer.minimality(worker, rec["sfen"], rec["len"], obj.get("canonicalHash"))
    rec["seconds"] = round(time.perf_counter() - t0, 3)
    return rec


def judge_rows(cfg: judge.Config, rows, workers: int, minimality: bool = True):
    """Yield the record of every row in input order.  A row that raised gives ``{"id", "status": "error",
    "error"}``: no verdict."""
    local, made, lock = threading.local(), [], threading.Lock()

    def one(obj):
        w = getattr(local, "w", None)
        if w is None:
            w = local.w = judge.Worker(cfg)
            with lock:
                made.append(w)
        try:
            return judge_one(w, obj, minimality)
        except Exception as e:  # noqa: BLE001 - one bad row does not stop the run
            return {"id": obj.get("id"), "sfen": obj.get("sfen"), "status": "error",
                    "error": "%s: %s" % (type(e).__name__, e)}

    window: deque = deque()
    try:
        with ThreadPoolExecutor(workers) as ex:
            for obj in rows:
                window.append(ex.submit(one, obj))
                if len(window) >= workers * IN_FLIGHT:
                    yield window.popleft().result()
            while window:
                yield window.popleft().result()
    finally:
        for w in made:
            w.close()


def read_rows(path):
    with (sys.stdin if str(path) == "-" else open(path, encoding="utf-8")) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kh", help="the KomoringHeights executable (default: $%s)" % engine.KH_ENV)
    ap.add_argument("--allow-other-kh", action="store_true", help="accept another build than the released one")
    ap.add_argument("--in", dest="inp", default="-")
    ap.add_argument("--out", default="-")
    ap.add_argument("--workers", type=int, default=1, help="KomoringHeights processes, about 0.65 GB each")
    ap.add_argument("--no-minimality", action="store_true", help="skip rule D")
    a = ap.parse_args(argv)
    exe = engine.find_binary(a.kh)
    cfg = judge.Config(exe=exe, kh_sha256=engine.check_binary(exe, a.allow_other_kh))
    engine.lower_own_priority()
    counts, t0 = Counter(), time.time()
    out = sys.stdout if a.out == "-" else open(a.out, "w", encoding="utf-8", newline="\n")
    try:
        for rec in judge_rows(cfg, read_rows(a.inp), a.workers, not a.no_minimality):
            counts[rec["status"]] += 1
            if rec["status"] == "sound" and rec["minimality"]:
                counts["minimality:" + rec["minimality"]["minimality"]] += 1
            out.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            out.flush()
    finally:
        if out is not sys.stdout:
            out.close()
    print(json.dumps({"judge": cfg.version(), "seconds": round(time.time() - t0, 1), **counts}), file=sys.stderr)
    return 1 if counts["error"] else 0


if __name__ == "__main__":
    sys.exit(main())
