# Copyright (c) 2026 tokoroten
# SPDX-License-Identifier: MIT
"""What a judged board shows: the condition words a request can name, and the keys that tell whether two puzzles are
alike.  The words are measured as the training data's labels were, so "satisfied" means "the label this board would
carry equals the one that was asked for".

T1-T12 come from ``tesuji.cjs``, one run of Node.js per batch over the boards and their main lines.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

#: The words that can be asked for.
T1 = ("none", "sac", "free_sac")
WORDS = {"T1": T1, **{"T%d" % i: ("no", "yes") for i in range(2, 13)},
         "T13": ("0", "1", "2", "3", "4", "5", "6+"), "FIN": ("3", "4", "5+")}


def tesuji_words(f: dict | None, ply: int) -> dict:
    """T1-T12 of the counts of ``tesuji.cjs`` (None: not measured; T10 only from 5 plies)."""
    if not f or ply <= 1:
        return dict.fromkeys(["T%d" % i for i in range(1, 13)])
    seen = {"T2": f["focal"], "T3": f["nonPromo"] - f["nonPromoFinal"], "T4": f["nonPromoBR"], "T5": f["longDrop"],
            "T6": f["chuai"], "T7": f["discovered"], "T8": f["nonPromoDef"], "T9": f["defCapturedInterpose"],
            "T10": f["narabe"], "T11": f["hanging"], "T12": f["capturedDrop"]}
    out = {"T1": T1[2 if f["freeSac"] > 0 else 1 if f["sac"] > 0 else 0]}
    out.update({name: "yes" if n > 0 else "no" for name, n in seen.items()})
    if ply < 5:
        out["T10"] = None
    return out


def run_tesuji(rows, node: str | None = None) -> dict:
    """``{id: counts or None}`` of ``rows = [(id, sfen, main line)]``."""
    rows = list(rows)
    node = node or os.environ.get("NODE_BIN") or shutil.which("node")
    if not rows:
        return {}
    if not node:
        raise SystemExit("Node.js is needed to measure T1-T12 (--node or $NODE_BIN)")
    text = "".join(json.dumps({"id": i, "sfen": s, "line": list(line)}) + "\n" for i, s, line in rows)
    done = subprocess.run([node, str(Path(__file__).with_name("tesuji.cjs"))], input=text.encode(),
                          stdout=subprocess.PIPE, check=True)
    out = {r["id"]: r.get("f") for r in map(json.loads, done.stdout.decode().splitlines())}
    if len(out) != len(rows):
        raise SystemExit("tesuji.cjs answered %d of %d boards" % (len(out), len(rows)))
    return out


def board_words(sfen: str, line, ply: int, counts: dict | None) -> dict:
    """Every word of a board: T1-T13, FIN (the pieces on the board after the main line, king included)."""
    out = tesuji_words(counts, ply)
    defenders, occupied = 0, set()
    for rank, row in enumerate(sfen.split()[0].split("/")):
        file = 9
        for ch in row:
            if ch.isdigit():
                file -= int(ch)
            elif ch != "+":
                defenders += ch.islower() and ch != "k"
                occupied.add("%d%s" % (file, "abcdefghi"[rank]))
                file -= 1
    out["T13"] = WORDS["T13"][min(defenders, 6)]
    for move in line:
        if move[1] != "*":
            occupied.remove(move[:2])
        occupied.add(move[2:4])
    out["FIN"] = WORDS["FIN"][min(max(len(occupied), 3), 5) - 3]
    return out


def satisfied(wanted: dict, words: dict) -> bool:
    return all(words.get(name) == value for name, value in wanted.items())


# ---- likeness ------------------------------------------------------------------------------------

def mirror_move(move: str) -> str:
    def sq(s):
        return str(10 - int(s[0])) + s[1]
    return (move[:2] if move[1] == "*" else sq(move[:2])) + sq(move[2:4]) + move[4:]


def tail_key(line) -> str:
    """The last nine moves of the main line (a shorter line: all of it), the same for a mirror image."""
    tail = line[-9:]
    key = min(" ".join(tail), " ".join(mirror_move(m) for m in tail))
    return key if len(line) > 9 else "short:" + key


def family_key(graph: dict | None):
    """The shape of the solution tree: a hash of who moves, the distances and the branching, without the moves."""
    if not graph:
        return None
    nodes, memo = graph["nodes"], {}

    def distance(x):
        return -1 if x.get("distance") is None else x["distance"]

    def visit(name):
        if name in memo:
            return memo[name]
        node = nodes.get(name)
        if node is None:
            return "missing"
        memo[name] = "cycle"
        below = sorted("%s:%s:%s" % (m.get("outcome"), distance(m), visit(m["next"]) if m.get("next") else "end")
                       for m in node["moves"])
        text = "%s|%s|%s|%s" % (node["side"], node.get("outcome"), distance(node), ",".join(below))
        memo[name] = hashlib.sha256(text.encode()).hexdigest()[:16]
        return memo[name]
    return "tree:" + visit(graph["root"])
