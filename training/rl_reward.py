# Copyright (c) 2026 tokoroten
# SPDX-License-Identifier: MIT
"""From judged boards to the advantages of one update.

**Reward.**  1 when the board is sound, has nothing to remove (minimal), mates in exactly the number of plies asked
for and shows every word asked for; else 0.  A board the judge left open has no reward and leaves the batch.

**Decay across rounds** (:class:`Decay`).  A board rewarded in an earlier round earns 0.  Otherwise the reward is
divided by ``sqrt(1 + n)``, ``n`` the largest of the numbers of boards rewarded in earlier rounds with the same tail
key, with the same family key, and near the same leader (``board_distance.Leaders``).  The paper states the 1 / 0
only; its runs used the decay too.

**Advantage** (:func:`leave_one_out`).  The reward minus the mean reward of the *other* distinct boards of the same
request; copies of a board share its weight.

**Thinning.**  Boards that earned nothing are dropped at random by category (:data:`KEEP`), the kept ones weighing
more in return.  Arm A then balances the weight of the requested lengths (:func:`balance`).
"""
from __future__ import annotations

from collections import Counter

import numpy as np

#: The share of the boards kept for the update, by category; a kept board weighs 1 / share.
KEEP = {"success": 1.0, "nearMiss": 1.0, "wrongLength": 0.5, "illegal": 1.0, "noMate": 0.2, "known": 1.0}
MIN_POSITIVES, TOP_SHARE, FALL = 50, 0.10, 0.7


def outcome(record: dict | None) -> tuple:
    """``(kind, mate length)`` of a judge's record: ``minimal`` / ``flawed`` / ``noMate`` / ``illegal``, or ``open``."""
    if record is None or record["status"] == "error":
        return "open", None
    if any(r.endswith("_budget_exhausted") for r in record["reasons"]):
        return "open", None                                    # even beside a decided flaw
    if record["status"] == "invalid":
        return "illegal", None
    if record["len"] is None:
        return "noMate", None
    if record["ruleB"] is None:
        return "unjudged", record["len"]                       # a length that was not to be judged
    if record["status"] == "sound":
        kind = {"minimal": "minimal", "reducible": "flawed"}.get((record["minimality"] or {}).get("minimality"), "open")
        return kind, record["len"]
    return "flawed", record["len"]


def reward(kind: str, length, ply: int, words_ok: bool):
    """1.0, 0.0, or None when the judge left it open."""
    if kind in ("illegal", "known", "noMate"):
        return 0.0
    if length is not None and length != ply:
        return 0.0
    if kind in ("open", "unjudged"):
        return None
    return 1.0 if kind == "minimal" and words_ok else 0.0


def category(kind: str, length, ply: int, r) -> str | None:
    if r is None:
        return None
    if r > 0:
        return "success"
    if kind in ("illegal", "known", "noMate"):
        return kind
    return "nearMiss" if length == ply else "wrongLength"


class Decay:
    """The boards rewarded in earlier rounds.  ``state`` / the constructor: a JSON object."""

    def __init__(self, state: dict | None = None):
        from board_distance import Leaders
        state = state or {}
        self.boards = set(state.get("boards", ()))
        self.tails, self.families = Counter(state.get("tails")), Counter(state.get("families"))
        self.leaders = Leaders(state.get("leaders", ()))
        self.distinct_tails = state.get("distinct_tails")          # of the last round

    def state(self) -> dict:
        return {"boards": sorted(self.boards), "tails": self.tails, "families": self.families,
                "leaders": self.leaders.leaders, "distinct_tails": self.distinct_tails}

    def factor(self, row: dict) -> float:
        if row["hash"] in self.boards:
            return 0.0
        n = max(self.tails[row["tail"]], self.families[row["family"]] if row["family"] else 0,
                self.leaders.count(row["sfen"]))
        return (1.0 + n) ** -0.5

    def add(self, positives) -> None:
        """The rewarded boards of a round (one row per request and board)."""
        rows = {}
        for row in positives:
            rows.setdefault(row["hash"], row)
        for key in sorted(rows):
            self.leaders.add(rows[key]["sfen"])
        for key, row in rows.items():
            self.boards.add(key)
            self.tails[row["tail"]] += 1
            if row["family"]:
                self.families[row["family"]] += 1
        self.distinct_tails = len({row["tail"] for row in positives})


def leave_one_out(boards: list, rewards: list) -> tuple:
    """``(advantage, weight)`` lists of the boards of one request; ``boards``: a key per board, equal for copies."""
    copies, value = Counter(boards), dict(zip(boards, rewards))
    n, total = len(value), sum(value.values())
    adv = [r - (total - r) / (n - 1) if n > 1 else 0.0 for r in rewards]
    return adv, [1.0 / copies[b] for b in boards]


def balance(adv, lw, plies, cap: float) -> np.ndarray:
    """Loss weights that give every requested length the same summed ``|advantage| x weight``, no length scaled by
    more than ``cap``; what a capped length leaves is shared by the others, so the total stays."""
    mass = np.abs(np.asarray(adv, np.float64)) * np.asarray(lw, np.float64)
    of = {p: float(mass[plies == p].sum()) for p in np.unique(plies)}
    of = {p: m for p, m in of.items() if m > 0}
    total, capped = sum(of.values()), set()
    scale = {}
    while of:
        free = [p for p in of if p not in capped]
        rest = total - sum(cap * of[p] for p in capped)
        scale = {p: cap if p in capped else rest / (len(free) * of[p]) for p in of}
        over = [p for p in free if scale[p] > cap]
        if not over:
            break
        capped.update(over)
    out = np.asarray(lw, np.float64).copy()
    for p, s in scale.items():
        out[plies == p] *= s
    return out.astype(np.float32)


def build_arm(rows: list, seed: int, balance_cap: float | None) -> dict:
    """The arrays of the update.  ``rows``: ``{"set", "ply", "hash" (None: undecodable), "kind", "length", "r"}``, ``r``
    the decayed reward."""
    n = len(rows)
    adv, w = np.zeros(n, np.float32), np.zeros(n, np.float32)
    kept = np.array([row["r"] is not None for row in rows])
    groups: dict = {}
    for i in np.nonzero(kept)[0].tolist():
        groups.setdefault(rows[i]["set"], []).append(i)
    for index in groups.values():
        adv[index], w[index] = leave_one_out([rows[i]["hash"] or i for i in index], [rows[i]["r"] for i in index])
    cats = [category(row["kind"], row["length"], row["ply"], row["r"]) for row in rows]
    keep = np.array([KEEP[c] if c else 0.0 for c in cats])
    sel = np.random.default_rng(seed).random(n) < keep
    lw = np.where(sel, w / np.where(keep > 0, keep, 1.0), 0.0).astype(np.float32)
    if balance_cap:
        lw = balance(adv, lw, np.array([row["ply"] for row in rows]), balance_cap)
    return {"adv": adv, "lw": lw, "sel": sel, "kept": kept, "norm": np.float64(w[kept].sum())}


def watch(positives: list, last_distinct) -> tuple:
    """``(numbers, reasons to stop)`` of a round's rewarded boards (before the decay): the policy collapses when a
    tail key, a family or a cluster of near boards holds more than a tenth of them, or when the number of distinct
    tail keys falls by 30 % from the last round."""
    from board_distance import largest_cluster
    n = len(positives)
    tails = Counter(row["tail"] for row in positives)
    families = Counter(row["family"] or row["hash"] for row in positives)
    sfens = {row["hash"]: row["sfen"] for row in positives}
    top = {"tail": max(tails.values(), default=0) / max(1, n),
           "family": max(families.values(), default=0) / max(1, n),
           "cluster": largest_cluster(sfens[h] for h in sorted(sfens)) / max(1, len(sfens))}
    stop = []
    if n >= MIN_POSITIVES:
        stop += ["one %s holds %.1f %% of %d rewarded boards" % (k, 100 * v, n) for k, v in top.items()
                 if v > TOP_SHARE]
        if last_distinct is not None and len(tails) < FALL * last_distinct:
            stop.append("distinct tail keys fell from %d to %d" % (last_distinct, len(tails)))
    return {"positives": n, "distinct_tails": len(tails), "top_share": {k: round(v, 4) for k, v in top.items()}}, stop
