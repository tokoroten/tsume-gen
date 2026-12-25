# Copyright (c) 2026 tokoroten
# SPDX-License-Identifier: MIT
"""The pre-training rows: reading the rebuilt files, the draw weights and the condition inputs.

``restore_m17.py`` / ``restore_m18.py`` write one JSON line per diagram and an int8 array with
one row of condition labels per line (``-1``: unspecified).  Of a line this file reads
``sfen``, ``solution`` (the main line in USI), ``matePly``, ``band``, ``split`` and, in the M18
file, ``drawWeight``, ``m18Cell`` and ``m18Perfect``.
"""

from __future__ import annotations

import json
from array import array
from collections import Counter

import numpy as np
import torch

from generate_min import (BANDS, BOARD_SYMBOLS, DIAGRAM_SLOTS, EXTRA_CONDITIONS,
                          EXTRA_CONDITIONS_M18, FROM_BASE, FROM_DROP_BASE, HAND_ID0, HAND_PIECES,
                          NONE_ID, PROMO_NO, PROMO_YES, TO_BASE)

BOARD_ID = {symbol: i for i, symbol in enumerate(BOARD_SYMBOLS)}

# ---------------------------------------------------------------- tokens


def encode_sfen(sfen: str) -> list:
    """SFEN -> 88 ids: the board rank by rank (file 9 first), then the attacker's hand."""
    board, _, hands = sfen.split()[:3]
    ids = []
    promoted = ""
    for ch in board:
        if ch == "/":
            continue
        if ch == "+":
            promoted = "+"
        elif ch.isdigit():
            ids.extend([0] * int(ch))
        else:
            ids.append(BOARD_ID[promoted + ch])      # an attacker king is not in the vocabulary
            promoted = ""
    if len(ids) != DIAGRAM_SLOTS - len(HAND_PIECES):
        raise ValueError("not a 9 x 9 board: %s" % sfen)
    counts, number = dict.fromkeys(HAND_PIECES, 0), ""
    for ch in hands.replace("-", ""):
        if ch.isdigit():
            number += ch
            continue
        if ch.isupper():
            counts[ch] += int(number or 1)
        number = ""
    return ids + [HAND_ID0 + counts[p] for p in HAND_PIECES]


def square_slot(text: str) -> int:
    """USI square (``5b``) -> board slot."""
    return (ord(text[1]) - ord("a")) * 9 + 9 - int(text[0])


def encode_line(solution, moves: int) -> list:
    """The first ``moves`` USI moves as FROM / TO / PROMOTE ids; three "no move" ids each for
    the moves a shorter line does not have."""
    ids = []
    for usi in solution[:moves]:
        origin = FROM_DROP_BASE + HAND_PIECES.index(usi[0]) if usi[1] == "*" \
            else FROM_BASE + square_slot(usi[:2])
        ids += [origin, TO_BASE + square_slot(usi[2:4]), PROMO_YES if usi.endswith("+") else PROMO_NO]
    return ids + [NONE_ID] * (3 * moves - len(ids))


def first_move_type(tokens, usi: str) -> tuple:
    """The first move seen from the defender king: piece, offset, drop, capture, promotion."""
    king, to = tokens.index(BOARD_ID["k"]), square_slot(usi[2:4])
    drop = usi[1] == "*"
    piece = usi[0] if drop else tokens[square_slot(usi[:2])]
    return (piece, drop, to // 9 - king // 9, to % 9 - king % 9, tokens[to] != 0, usi.endswith("+"))


# ---------------------------------------------------------------- rows


class Rows:
    """The rows of one split as tensors: ``tokens [N, 88 + 3k]`` (uint8), ``cond [N, 2]`` (mate
    length id, band id), ``extra [N, K]`` (int8 labels) and, for training, ``weights`` /
    ``cells`` / ``perfect``."""

    def __init__(self):
        self.tokens, self.cond, self.index = bytearray(), array("b"), array("q")
        self.weights, self.cells, self.perfect = array("d"), array("h"), bytearray()
        self.plies, self.types = array("b"), []

    def __len__(self):
        return len(self.index)

    def close(self, width: int, labels):
        n = len(self)
        self.tokens = torch.from_numpy(np.frombuffer(self.tokens, np.uint8).reshape(n, width).copy())
        self.cond = torch.from_numpy(np.array(self.cond, np.int64).reshape(n, 2))
        self.extra = torch.from_numpy(np.ascontiguousarray(labels[np.array(self.index, np.int64)]))
        self.weights = torch.from_numpy(np.array(self.weights, np.float64))
        self.cells = torch.from_numpy(np.array(self.cells, np.int16))
        self.perfect = torch.from_numpy(np.array(self.perfect, np.bool_))
        return self


def load_rows(path, labels_path, plies, moves: int, m18: bool, type_cap: float = 0.0) -> dict:
    """``{"train": Rows, "valid": Rows}`` of a rebuilt file; its test rows are never used."""
    labels = np.load(labels_path, mmap_mode="r")
    want = len(EXTRA_CONDITIONS_M18 if m18 else EXTRA_CONDITIONS)
    if labels.ndim != 2 or labels.shape[1] != want:
        raise SystemExit("%s: %s, expected %d condition columns" % (labels_path, labels.shape, want))
    out, cells, index = {"train": Rows(), "valid": Rows()}, {}, -1
    with open(path, encoding="utf-8") as handle:
        for index, text in enumerate(handle):
            row = json.loads(text)
            if row.get("m18Cell") is not None:      # numbered in file order, over all splits
                cells.setdefault(row["m18Cell"], len(cells))
            rows = out.get(row["split"])
            if rows is None:
                continue
            tokens, solution, ply = encode_sfen(row["sfen"]), row["solution"], int(row["matePly"])
            if len(solution) != ply:
                raise ValueError("row %d: %d moves, matePly %d" % (index, len(solution), ply))
            rows.index.append(index)
            rows.tokens.extend(tokens + encode_line(solution, moves))
            rows.cond.extend((plies.index(ply) if ply in plies else len(plies),
                              BANDS[row.get("band") or "none"]))
            if rows is out["train"]:
                rows.weights.append(float(row["drawWeight"]))
                rows.plies.append(ply)
                rows.cells.append(cells[row["m18Cell"]] if m18 else 0)
                rows.perfect.append(bool(row.get("m18Perfect")))
                if type_cap:
                    rows.types.append(first_move_type(tokens, solution[0]))
    if index + 1 != labels.shape[0]:
        raise SystemExit("%s has %d rows, %s %d" % (path, index + 1, labels_path, labels.shape[0]))
    width = DIAGRAM_SLOTS + 3 * moves
    for rows in out.values():
        rows.close(width, labels)
    if type_cap:
        train = out["train"]
        train.weights = train.weights * type_weights(train.types, train.plies, type_cap)
        train.types = []
    return out


def type_weights(types, plies, cap: float):
    """Per mate length, a first-move type with more than ``cap`` of the rows is weighted down to
    ``cap / share``; the other rows keep 1."""
    counts, totals = Counter(zip(plies, types)), Counter(plies)
    weight = {key: min(1.0, cap / (n / totals[key[0]])) for key, n in counts.items()}
    return torch.tensor([weight[key] for key in zip(plies, types)], dtype=torch.float64)


# ---------------------------------------------------------------- drawing rows


class RowSampler:
    """Rows drawn with probability proportional to their weight (M17)."""

    def __init__(self, weights):
        self.weights = weights

    def draw(self, n: int, generator):
        return torch.multinomial(self.weights, n, replacement=True, generator=generator)


class CellSampler:
    """The same distribution in two stages (M18): a cell by its total weight, then a row of the
    cell.  ``torch.multinomial`` takes at most 2^24 categories; the M18 file has 34.9 million
    training rows."""

    def __init__(self, weights, cells):
        weights, cells = weights.numpy(), cells.numpy()
        order = np.argsort(cells, kind="stable")
        bounds = np.searchsorted(cells[order], np.arange(int(cells.max()) + 2))
        self.rows, self.cumulative, totals = [], [], []
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            rows = torch.from_numpy(order[lo:hi].astype(np.int64))
            cumulative = torch.cumsum(torch.from_numpy(weights[order[lo:hi]]), 0)
            totals.append(float(cumulative[-1]))
            self.rows.append(rows)
            self.cumulative.append(cumulative / cumulative[-1])
        self.cell_weights = torch.tensor(totals, dtype=torch.float64)

    def draw(self, n: int, generator):
        cell = torch.multinomial(self.cell_weights, n, replacement=True, generator=generator)
        out = torch.empty(n, dtype=torch.long)
        for k, (rows, cumulative) in enumerate(zip(self.rows, self.cumulative)):
            slots = (cell == k).nonzero().squeeze(1)
            if len(slots):
                u = torch.rand(len(slots), generator=generator, dtype=torch.float64)
                pick = torch.searchsorted(cumulative, u, right=True).clamp_(max=len(rows) - 1)
                out[slots] = rows[pick]
        return out


# ---------------------------------------------------------------- the condition inputs


class Conditions:
    """Labels -> the condition ids a batch is trained with.  A condition is often hidden (its
    "unspecified" id), so that the model also learns to work without it."""

    DROP = 0.15                 # mate length and band, each on its own
    DROP_ALL = 0.3              # all the other conditions of a row together
    KEEP = 0.5                  # then each of them on its own ...
    KEEP_NO = 0.15              # ... but the answer "no" of a technique (T1-T12) less often,
    KEEP_NO_T10 = 0.5           #     except T10's

    def __init__(self, plies, m18: bool):
        schema = EXTRA_CONDITIONS_M18 if m18 else EXTRA_CONDITIONS
        self.none = torch.tensor([len(plies), BANDS["none"]] + [len(v) for _, v in schema])
        self.keep_no = torch.tensor([
            self.KEEP if not name.startswith("T") or name == "T13"
            else self.KEEP_NO_T10 if name == "T10" else self.KEEP_NO for name, _ in schema])
        # A "perfect request" row (M18) shows what one asks for at generation time: its mate
        # length and band, no alternative solution, no other defect, the rest unspecified.
        self.request = self.none[2:].clone()
        for i, (name, values) in enumerate(schema):
            if name in ("YK", "DK"):
                self.request[i] = values.index("none")

    def unspecified(self, cond):
        """``cond [B, 2]`` with every other condition unspecified."""
        return torch.cat([cond, self.none[2:].expand(cond.shape[0], -1)], dim=1)

    def draw(self, cond, extra, perfect, generator, extra_generator):
        """The ids ``[B, 2 + K]`` of a training batch."""
        hide = torch.rand(cond.shape, generator=generator) < self.DROP
        shown = torch.where(hide, self.none[:2].expand_as(cond), cond)
        extra = extra.long()
        hide_all = torch.rand(extra.shape[0], generator=extra_generator) < self.DROP_ALL
        keep = torch.where(extra > 0, torch.tensor(self.KEEP), self.keep_no)
        keep = torch.rand(extra.shape, generator=extra_generator) < keep
        keep = keep & (extra >= 0) & ~hide_all.unsqueeze(1)
        out = torch.cat([shown, torch.where(keep, extra, self.none[2:].expand_as(extra))], dim=1)
        out[perfect] = torch.cat([cond[perfect], self.request.expand(int(perfect.sum()), -1)], dim=1)
        return out
