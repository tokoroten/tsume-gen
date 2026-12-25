# Copyright (c) 2026 tokoroten
# SPDX-License-Identifier: MIT
"""Rebuild the M18 trainer's input files from the published parquet.

The M18 generators were pre-trained on ``sft-m18.jsonl`` (one JSON object per diagram,
with its draw weight), ``sft-m18-cond.npy`` (the 20 condition labels per row of
``sft-m18.jsonl``, int8, schema ``m18-cond-2``) and its description
``sft-m18-cond.meta.json``.  ``sft-m18-fg-holdout.jsonl`` (floodgate diagrams scored during
training, never trained on) and ``sft-m18-eval-loss.jsonl`` (the test rows whose loss is
reported per cell) go with them.  The Hugging Face dataset stores the rows as one parquet
file per split; this script turns them back into the five files, byte for byte.

    python training/restore_m18.py --dataset-dir DIR --out OUT [--check]

``DIR`` is the downloaded dataset: ``DIR/data`` holds ``train.parquet``,
``validation.parquet``, ``test.parquet``, ``floodgate_holdout.parquet`` and
``eval_loss.parquet``; ``DIR/meta`` holds ``sft-m18-cond.meta.json``.  With ``--check``
the SHA-256 of each file is compared with the published one and the script exits 1 on a
mismatch.

Derived keys that the parquet leaves out are filled back in: ``pairHash`` equals
``canonicalHash``, ``source`` is ``"catalog"``, and a turned row (``mirrored``) gets
``lineage = [{"from": canonicalHash, "op": "orient-right"}]``.  A null column means the
key is absent from the line.  The column ``extra`` (a JSON object, normally null) holds
any key that does not fit the typed columns; its list ``__absent__`` names derived keys
the line does not have.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

MAIN_FILE = "sft-m18.jsonl"
HOLDOUT_FILE = "sft-m18-fg-holdout.jsonl"
EVAL_FILE = "sft-m18-eval-loss.jsonl"
LABELS_FILE = "sft-m18-cond.npy"
META_FILE = "sft-m18-cond.meta.json"
MAIN_SPLITS = ("train", "validation", "test")
N_LABELS = 20
#: The typed columns that are keys of a line (a null value: the key is absent).
KEYS = ("band", "canonicalHash", "drawWeight", "evalCell", "floodgate", "king", "m18Cell",
        "m18Class", "m18Perfect", "matePly", "mirrored", "originClass", "origins",
        "producedBy", "rootSourceId", "route", "sfen", "solution", "split")
PUBLISHED_SHA256 = {
    MAIN_FILE: "3f0ae379ce0e152ddf7f0605479d48fe774132889b75cd9cdc2b3aac02ad97cf",
    HOLDOUT_FILE: "5520d49a7385662b28324a79e1332fcb68570877155353543cf97d87cb004097",
    EVAL_FILE: "ecb66221ead908cc70c8301112146ab9eba7ead87a7d5dce97a736af5988935a",
    LABELS_FILE: "c1cece57449cc8d290fef4e7cfd4915a07d0d56123358718b2421f1f6d4f73bf",
    META_FILE: "0467e3e79f2289fdbc5e98aa8a8ac92595f602080579bd97b3da2bcd7bee3790",
}


def _rows(pdir: Path, name: str):
    pf = pq.ParquetFile(str(pdir / ("%s.parquet" % name)))
    for batch in pf.iter_batches(batch_size=100_000):
        yield from batch.to_pylist()


def to_line(rec: dict) -> str:
    """One trainer line from one parquet row."""
    row = {k: rec[k] for k in KEYS if rec.get(k) is not None}
    ch = rec["canonicalHash"]
    row["pairHash"], row["source"] = ch, "catalog"
    if rec["mirrored"]:
        row["lineage"] = [{"from": ch, "op": "orient-right"}]
    if rec.get("extra"):
        extra = json.loads(rec["extra"])
        absent = extra.pop("__absent__", [])
        row.update(extra)
        for k in absent:
            row.pop(k, None)
    return json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 23), b""):
            h.update(block)
    return h.hexdigest()


def _write_plain(pdir: Path, name: str, path: Path) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for i, rec in enumerate(_rows(pdir, name)):
            if rec["row"] != i:
                raise ValueError("%s: row %d is missing or repeated (found %d)" % (name, i, rec["row"]))
            fh.write(to_line(rec))


def restore(dataset: Path, out: Path) -> dict:
    """Write the five files into ``out`` and return their SHA-256.

    The main file's rows come back in ``row`` order by a k-way merge of the three main
    splits, each of which is stored in that order."""
    pdir, mdir = dataset / "data", dataset / "meta"
    out.mkdir(parents=True, exist_ok=True)
    n_main = sum(pq.ParquetFile(str(pdir / ("%s.parquet" % n))).metadata.num_rows
                 for n in MAIN_SPLITS)
    streams = [((r["row"], k, r) for r in _rows(pdir, n)) for k, n in enumerate(MAIN_SPLITS)]
    labels = np.lib.format.open_memmap(str(out / LABELS_FILE), mode="w+", dtype=np.int8,
                                       shape=(n_main, N_LABELS))
    with open(out / MAIN_FILE, "w", encoding="utf-8", newline="\n") as fh:
        i = -1
        for i, (pos, _k, rec) in enumerate(heapq.merge(*streams)):
            if pos != i:
                raise ValueError("row %d is missing or repeated (found %d)" % (i, pos))
            fh.write(to_line(rec))
            labels[i] = rec["labels"]
        if i + 1 != n_main:
            raise ValueError("expected %d rows, wrote %d" % (n_main, i + 1))
    labels.flush()
    del labels
    _write_plain(pdir, "floodgate_holdout", out / HOLDOUT_FILE)
    _write_plain(pdir, "eval_loss", out / EVAL_FILE)
    shutil.copyfile(mdir / META_FILE, out / META_FILE)
    return {name: sha256(out / name) for name in PUBLISHED_SHA256}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset-dir", required=True, type=Path,
                    help="the downloaded dataset (its data/ and meta/ folders)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--check", action="store_true",
                    help="compare the SHA-256 of each file with the published one")
    a = ap.parse_args(argv)
    sha = restore(a.dataset_dir, a.out)
    print(json.dumps(sha, indent=1))
    if a.check:
        bad = [n for n, h in sha.items() if h != PUBLISHED_SHA256[n]]
        if bad:
            print("SHA-256 mismatch: %s" % ", ".join(bad), file=sys.stderr)
            return 1
        print("all five files match the published SHA-256", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
