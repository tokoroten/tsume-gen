# Copyright (c) 2026 tokoroten
# SPDX-License-Identifier: MIT
"""A minimal SFEN position for the judge: play USI moves (legality is KomoringHeights'
job), read the hands, key a position.  The judge never generates moves; KomoringHeights lists
them.  Squares are (file 1..9, rank 1..9) as in USI ("7g" = file 7, rank g = 7)."""
from __future__ import annotations

HAND_ORDER = "RBGSNLPrbgsnlp"
PROMOTE_BACK = {"+P": "P", "+L": "L", "+N": "N", "+S": "S", "+B": "B", "+R": "R"}


def _rank(c: str) -> int:
    return ord(c) - ord("a") + 1


class Pos:
    """Board {(file, rank): piece} (piece "P", "+R", lowercase for white), side "b" / "w",
    hands {letter: count} (uppercase black, lowercase white), move number."""

    __slots__ = ("board", "side", "hands", "num")

    def __init__(self, board, side, hands, num):
        self.board, self.side, self.hands, self.num = board, side, hands, num

    @classmethod
    def parse(cls, sfen: str) -> "Pos":
        parts = sfen.split()
        if parts and parts[0] == "sfen":
            parts = parts[1:]
        rows = parts[0].split("/")
        if len(rows) != 9:
            raise ValueError("bad sfen board: " + sfen)
        board = {}
        for r, row in enumerate(rows, start=1):
            f = 9
            promoted = False
            for ch in row:
                if ch.isdigit():
                    f -= int(ch)
                elif ch == "+":
                    promoted = True
                else:
                    board[(f, r)] = ("+" + ch) if promoted else ch
                    promoted = False
                    f -= 1
        hands = {}
        if parts[2] != "-":
            n = ""
            for ch in parts[2]:
                if ch.isdigit():
                    n += ch
                else:
                    hands[ch] = hands.get(ch, 0) + (int(n) if n else 1)
                    n = ""
        return cls(board, parts[1], hands, int(parts[3]) if len(parts) > 3 else 1)

    def copy(self) -> "Pos":
        return Pos(dict(self.board), self.side, dict(self.hands), self.num)

    def play(self, usi: str) -> "Pos":
        """A new position after ``usi`` (not checked for legality)."""
        p = self.copy()
        black = p.side == "b"
        if usi[1] == "*":
            key = usi[0] if black else usi[0].lower()
            if p.hands.get(key, 0) <= 0:
                raise ValueError("drop without the piece in hand: " + usi)
            p.hands[key] -= 1
            if not p.hands[key]:
                del p.hands[key]
            p.board[(int(usi[2]), _rank(usi[3]))] = key
        else:
            frm = (int(usi[0]), _rank(usi[1]))
            to = (int(usi[2]), _rank(usi[3]))
            if frm not in p.board:
                raise ValueError("no piece on the from square: " + usi)
            taken = p.board.get(to)
            if taken is not None:
                base = PROMOTE_BACK.get(taken.upper(), taken.upper())
                key = base if black else base.lower()
                p.hands[key] = p.hands.get(key, 0) + 1
            piece = p.board.pop(frm)
            p.board[to] = ("+" + piece) if usi.endswith("+") else piece
        p.side = "w" if black else "b"
        p.num += 1
        return p

    def hand_of(self, side: str) -> dict:
        """{letter uppercase: count} of ``side``'s hand."""
        out = {}
        for k, v in self.hands.items():
            if (k.isupper()) == (side == "b") and v:
                out[k.upper()] = v
        return out

    def hand_text(self, side: str) -> str:
        """SFEN hand letters of one side (uppercase for black, as KomoringHeights' ``hand``), "-" if empty."""
        h = self.hand_of(side)
        s = ""
        for c in "RBGSNLP":
            n = h.get(c, 0)
            if n:
                s += (str(n) if n > 1 else "") + (c if side == "b" else c.lower())
        return s or "-"

    def key(self) -> tuple:
        """The whole position (board, both hands, side to move), without the move number."""
        return (tuple(sorted(self.board.items())), tuple(sorted(self.hands.items())), self.side)

    def king(self, side: str):
        want = "K" if side == "b" else "k"
        for sq, pc in self.board.items():
            if pc == want:
                return sq
        return None

    def sfen(self) -> str:
        rows = []
        for r in range(1, 10):
            s, empty = "", 0
            for f in range(9, 0, -1):
                pc = self.board.get((f, r))
                if pc is None:
                    empty += 1
                    continue
                if empty:
                    s += str(empty)
                    empty = 0
                s += pc
            if empty:
                s += str(empty)
            rows.append(s)
        hand = ""
        for c in HAND_ORDER:
            n = self.hands.get(c, 0)
            if n:
                hand += (str(n) if n > 1 else "") + c
        return "%s %s %s %d" % ("/".join(rows), self.side, hand or "-", self.num)


def play_line(sfen: str, moves) -> Pos:
    p = Pos.parse(sfen)
    for m in moves:
        p = p.play(m)
    return p


def is_twin(a: str, b: str) -> bool:
    """``a`` and ``b`` are one board move and its promotion (same from and to squares)."""
    return a != b and "*" not in a and a.rstrip("+") == b.rstrip("+")


def main_line_key(usi: str) -> tuple:
    """The order of tied main-line moves: the USI without its '+', a promotion before the same move unpromoted."""
    return (usi.rstrip("+"), 0 if usi.endswith("+") else 1)
