# Copyright (c) 2026 tokoroten
# SPDX-License-Identifier: MIT
"""A distance between tsume diagrams, and the archive of rewarded boards that uses it.

The distance is seen from the defender king, one piece added, removed or replaced = 1:
``min(H + E, H' + E') + hand``, where ``H`` is the number of king-relative cells whose pieces differ, ``E`` half the L1
difference of the king's distances to the four board edges (each capped at 2), the primes the same against the
left-right mirror image, and ``hand`` the L1 difference of the attacker's hands.  All values are multiples of 0.5; the
code works with twice the distance, in integers.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

CELLS = 17 * 17                    # offsets -8..8 from the king
HAND = "RBGSNLP"
PIECES = {p: i + 1 for i, p in enumerate(
    q for side in (str.upper, str.lower)
    for q in [plus + side(x) for x in "PLNSGBRK" for plus in ("", "+") if not (plus and x in "GK")])}
RADIUS = 2.0


class Board:
    """``cells`` / ``mirror``: the piece on each king-relative cell; ``edge`` / ``edge_mirror``; ``hand``."""

    def __init__(self, sfen: str):
        rows, _side, hand = sfen.split()[:3]
        squares = []
        for row in rows.split("/"):
            plus = ""
            for ch in row:
                if ch.isdigit():
                    squares += [""] * int(ch)
                elif ch == "+":
                    plus = "+"
                else:
                    squares.append(plus + ch)
                    plus = ""
        kr, kc = divmod(squares.index("k"), 9)
        self.cells, self.mirror = np.zeros(CELLS, np.int8), np.zeros(CELLS, np.int8)
        for sq, piece in enumerate(squares):
            if piece and piece != "k":
                r, c = divmod(sq, 9)
                self.cells[(r - kr + 8) * 17 + (c - kc) + 8] = PIECES[piece]
                self.mirror[(r - kr + 8) * 17 - (c - kc) + 8] = PIECES[piece]
        left, right, up, down = (min(x, 2) for x in (kc, 8 - kc, kr, 8 - kr))
        self.edge = np.array([left, right, up, down], np.int16)
        self.edge_mirror = np.array([right, left, up, down], np.int16)
        self.hand, number = np.zeros(7, np.int16), ""
        for ch in hand:
            if ch.isdigit():
                number += ch
            else:
                if ch.isupper():
                    self.hand[HAND.index(ch)] += int(number or 1)
                number = ""


class Leaders:
    """Boards in the order given, each a *leader* farther than ``RADIUS`` from every earlier leader or counted for the
    earliest leader within it."""

    def __init__(self, state=()):
        self.leaders = [dict(x) for x in state]          # {"sfen", "count"}
        boards = [Board(x["sfen"]) for x in self.leaders]
        self.n = len(boards)
        room = max(1024, 2 * self.n)
        self.cells = np.zeros((CELLS, room), np.int8)
        self.size = np.zeros(room, np.int16)
        self.edge = np.zeros((room, 4), np.int16)
        self.hand = np.zeros((room, 7), np.int16)
        for i, b in enumerate(boards):
            self._store(i, b)

    def _store(self, i: int, board: Board) -> None:
        self.cells[:, i], self.edge[i], self.hand[i] = board.cells, board.edge, board.hand
        self.size[i] = np.count_nonzero(board.cells)

    def nearest_first(self, board: Board):
        """The number of the earliest leader within the radius, or None."""
        first, n = None, self.n
        alike = (np.abs(self.size[:n] - np.count_nonzero(board.cells)) <= RADIUS) \
            & (np.abs(self.hand[:n] - board.hand).sum(1) <= RADIUS)
        for cells, edge in ((board.cells, board.edge), (board.mirror, board.edge_mirror)):
            own = np.nonzero(cells)[0]
            # H <= 2 leaves all but two of the board's pieces on the leader too: only such leaders are compared
            same = sum(((self.cells[c, :n] == cells[c]).astype(np.int8) for c in own), np.zeros(n, np.int8))
            near = np.nonzero(alike & (same >= len(own) - int(RADIUS)))[0]
            twice = 2 * (self.cells[:, near] != cells[:, None]).sum(0) + np.abs(self.edge[near] - edge).sum(1) \
                + 2 * np.abs(self.hand[near] - board.hand).sum(1)
            hit = near[twice <= 2 * RADIUS]
            if len(hit) and (first is None or hit[0] < first):
                first = int(hit[0])
        return first

    def count(self, sfen: str) -> int:
        """How many boards the leader near ``sfen`` stands for (0: no leader is near)."""
        i = self.nearest_first(Board(sfen))
        return 0 if i is None else self.leaders[i]["count"]

    def add(self, sfen: str) -> int:
        """Count a board; returns its leader's number."""
        board = Board(sfen)
        i = self.nearest_first(board)
        if i is not None:
            self.leaders[i]["count"] += 1
            return i
        if self.n == len(self.edge):
            self.cells = np.concatenate([self.cells, np.zeros_like(self.cells)], axis=1)
            for name in ("size", "edge", "hand"):
                setattr(self, name, np.concatenate([getattr(self, name), np.zeros_like(getattr(self, name))]))
        self._store(self.n, board)
        self.leaders.append({"sfen": sfen, "count": 1})
        self.n += 1
        return self.n - 1


def largest_cluster(sfens) -> int:
    """The size of the largest cluster when ``sfens`` are added one by one."""
    leaders = Leaders()
    return max(Counter(leaders.add(s) for s in sfens).values(), default=0)
