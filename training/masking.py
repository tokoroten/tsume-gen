# Copyright (c) 2026 tokoroten
# SPDX-License-Identifier: MIT
"""What the pre-training hides from the model, and the differentiable shogi rules.

A training row is ``88 + 3k`` token ids: 81 board squares, 7 hand counts, then FROM / TO /
PROMOTE for each of the first ``k`` moves of the solution (``k`` may be 0).  A batch is either
*masked* (four batches in five: the model sees MASK where it must predict) or *corrupted*
(one in five: pieces are also replaced, moved, swapped or removed, and the model must restore
them).  The defender king is always visible; a separate head learns its square.

Every function draws from the CPU generator it is given, in a fixed order, so a run is
reproducible from its seed (on one device type and torch version).
"""

from __future__ import annotations

import math

import torch

from generate_min import (BOARD_SLOTS, DIAGRAM_SLOTS, HAND_ID0, KING_ID, MASK_ID, N_BOARD_IDS,
                          N_DIAGRAM_IDS, SET_SIZE)

IGNORE = -100

# ---------------------------------------------------------------- masking

#: Smallest ratio of the log-uniform law used while the learning rate decays.
LOGUNIFORM_MIN = 1.0 / 12.0
#: Row modes of a batch with move slots, and their probabilities (the rest is "joint").
MODES = (("moves-visible", 0.1), ("board-visible", 0.1), ("all-masked", 0.05),
         ("move-units", 0.1), ("whole-line", 0.05))


def ratio_cap(step: int, warmup: int) -> float:
    """The largest mask ratio at ``step``: 0.3 at the start, 1.0 after ``warmup`` steps."""
    return 1.0 if step >= warmup else 0.3 + 0.7 * step / warmup


def mask_ratios(batch: int, generator, cap: float = 1.0, law: str = "cosine"):
    """One mask ratio per row: ``cos(pi/2 u)``, or ``(1/12) ** u`` (``loguniform``)."""
    u = torch.rand(batch, generator=generator)
    if law == "cosine":
        return torch.cos(0.5 * math.pi * u).clamp(max=cap)
    if law == "loguniform":
        return torch.pow(torch.tensor(LOGUNIFORM_MIN), u).clamp(max=cap)
    raise ValueError("unknown ratio law %r" % law)


def mask_at(targets, ratios, generator):
    """Mask ``round(ratio x open slots)`` random slots of each row, at least one; every slot
    but the defender king's is open.  Returns ``(inputs, labels)``."""
    is_king = targets == KING_ID
    n_open = (~is_king).sum(dim=1).cpu()
    count = torch.round(ratios.double() * n_open).long()
    count = torch.minimum(count.clamp(min=1), n_open)
    score = torch.rand(targets.shape, generator=generator)
    score = score.masked_fill(is_king.cpu(), 2.0)
    masked = (score.argsort(dim=1).argsort(dim=1) < count.unsqueeze(1)).to(targets.device)
    return targets.masked_fill(masked, MASK_ID), targets.masked_fill(~masked, IGNORE)


def mask_batch(targets, generator, cap: float = 1.0, law: str = "cosine"):
    """``(inputs, labels)`` of a masked batch.

    With move slots each row also draws a mode (:data:`MODES`): the moves given and the
    diagram masked at the row's ratio; the diagram given and every move masked; everything
    but the king masked; the diagram at the ratio with whole moves masked; the diagram at
    the ratio with the whole line masked.  The remaining rows ("joint") mask all slots alike."""
    batch, total = targets.shape
    ratios = mask_ratios(batch, generator, cap, law)
    if total == DIAGRAM_SLOTS:
        return mask_at(targets, ratios, generator)
    device = targets.device
    edges = torch.tensor([p for _, p in MODES]).cumsum(0)
    mode = torch.bucketize(torch.rand(batch, generator=generator), edges, right=True)
    inputs, labels = mask_at(targets, ratios, generator)
    board, line = targets[:, :DIAGRAM_SLOTS], targets[:, DIAGRAM_SLOTS:]
    board_in, board_lab = mask_at(board, ratios, generator)
    pick = torch.rand((batch, line.shape[1] // 3), generator=generator)
    unit = (pick < ratios.unsqueeze(1)) | (pick == pick.min(dim=1, keepdim=True).values)
    unit = unit.repeat_interleave(3, dim=1).to(device)

    king = board == KING_ID
    line_all = torch.full_like(line, MASK_ID)
    line_none, board_none = torch.full_like(line, IGNORE), torch.full_like(board, IGNORE)
    by_mode = (
        (board_in, line, board_lab, line_none),
        (board, line_all, board_none, line),
        (board.masked_fill(~king, MASK_ID), line_all, board.masked_fill(king, IGNORE), line),
        (board_in, line.masked_fill(unit, MASK_ID), board_lab, line.masked_fill(~unit, IGNORE)),
        (board_in, line_all, board_lab, line),
    )
    for m, (b_in, l_in, b_lab, l_lab) in enumerate(by_mode):
        rows = (mode == m).to(device).unsqueeze(1)
        inputs = torch.where(rows, torch.cat([b_in, l_in], dim=1), inputs)
        labels = torch.where(rows, torch.cat([b_lab, l_lab], dim=1), labels)
    return inputs, labels


# ---------------------------------------------------------------- corruption

#: (share of the board squares touched, what happens to them) per level.
LEVELS = (
    (0.15, (("mask", 0.80), ("promote", 0.20))),
    (0.40, (("mask", 0.45), ("random", 0.15), ("remove", 0.10), ("swap", 0.10),
            ("to-hand", 0.10), ("shift", 0.10))),
    (0.70, (("mask", 0.30), ("random", 0.15), ("remove", 0.15), ("swap", 0.10),
            ("to-hand", 0.15), ("shift", 0.15))),
)
PROMOTED = {1: 8, 2: 9, 3: 10, 4: 11, 6: 12, 7: 13, 14: 22, 15: 23, 16: 24, 17: 25, 19: 26, 20: 27}


def _neighbours():
    table = torch.full((BOARD_SLOTS, 8), -1, dtype=torch.long)
    steps = [(r, c) for r in (-1, 0, 1) for c in (-1, 0, 1) if (r, c) != (0, 0)]
    for slot in range(BOARD_SLOTS):
        for i, (dr, dc) in enumerate(steps):
            r, c = slot // 9 + dr, slot % 9 + dc
            if 0 <= r < 9 and 0 <= c < 9:
                table[slot, i] = r * 9 + c
    return table


NEIGHBOURS = _neighbours()


def corrupt_diagram(targets, generator):
    """Corrupt ``[B, 88]`` diagrams at one random level; ``(inputs, labels)`` with a label on
    every slot that changed."""
    device, batch = targets.device, targets.shape[0]
    level, kind_seed, seed = torch.randint(0, 2 ** 31 - 1, (3,), generator=generator).tolist()
    rate, mix = LEVELS[level % 3]
    kind_generator = torch.Generator().manual_seed(kind_seed)
    generator = torch.Generator(device=device).manual_seed(seed)
    names = [name for name, _ in mix]
    board, hand = targets[:, :BOARD_SLOTS], targets[:, BOARD_SLOTS:].clone()

    hit = torch.rand(board.shape, generator=generator, device=device) < rate
    drawn = torch.multinomial(torch.tensor([w for _, w in mix]).expand(batch, -1), BOARD_SLOTS,
                              replacement=True, generator=kind_generator).to(device)

    def on(name):
        if name not in names:
            return torch.zeros_like(hit)
        return hit & (drawn == names.index(name))

    rows = torch.arange(batch, device=device).unsqueeze(1).expand_as(board)
    is_piece = board != 0
    out = board.masked_fill(on("mask"), MASK_ID)
    out = torch.where(on("random"), torch.randint(0, N_BOARD_IDS, board.shape, generator=generator,
                                                  device=device), out)
    out = out.masked_fill(on("remove"), 0)
    promoted = torch.full((N_BOARD_IDS,), -1, dtype=torch.long, device=device)
    for plain, up in PROMOTED.items():
        promoted[plain] = up
    up = promoted[board]
    out = torch.where(on("promote") & (up >= 0), up, out)
    other = torch.randint(0, BOARD_SLOTS, board.shape, generator=generator, device=device)
    out = torch.where(on("swap"), out[rows, other], out)
    # shift: to a random neighbouring square, if that is empty
    which = torch.randint(0, 8, board.shape, generator=generator, device=device)
    dst = NEIGHBOURS.to(device)[torch.arange(BOARD_SLOTS, device=device).expand(batch, -1), which]
    shift = on("shift") & is_piece & (dst >= 0) & (out.gather(1, dst.clamp(0)) == 0)
    landed = out.clone()
    landed[rows, dst.clamp(0)] = torch.where(shift, board, landed[rows, dst.clamp(0)])
    out = landed.masked_fill(shift, 0)
    # to-hand: an attacker's unpromoted piece goes to the hand
    for i in range(DIAGRAM_SLOTS - BOARD_SLOTS):
        move = on("to-hand") & (board == i + 1) & (hand[:, i:i + 1] < N_DIAGRAM_IDS - 1)
        out = out.masked_fill(move, 0)
        hand[:, i] = (hand[:, i] + move.sum(dim=1)).clamp(max=N_DIAGRAM_IDS - 1)
    hand_hit = torch.rand(hand.shape, generator=generator, device=device) < rate * 0.5
    inputs = torch.cat([out, hand.masked_fill(hand_hit, MASK_ID)], dim=1)
    return inputs, targets.masked_fill(inputs == targets, IGNORE)


def corrupt_batch(targets, generator):
    """:func:`corrupt_diagram` on the diagram; the move slots, if any, are masked at a ratio of
    their own."""
    inputs, labels = corrupt_diagram(targets[:, :DIAGRAM_SLOTS], generator)
    if targets.shape[1] == DIAGRAM_SLOTS:
        return inputs, labels
    ratios = mask_ratios(targets.shape[0], generator)
    line_in, line_lab = mask_at(targets[:, DIAGRAM_SLOTS:], ratios, generator)
    return torch.cat([inputs, line_in], dim=1), torch.cat([labels, line_lab], dim=1)


# ---------------------------------------------------------------- the rules as a loss

#: Board ids of each base piece type (P L N S G B R), both sides, promoted included.
TYPE_IDS = ((1, 8, 14, 22), (2, 9, 15, 23), (3, 10, 16, 24), (4, 11, 17, 25), (5, 18),
            (6, 12, 19, 26), (7, 13, 20, 27))


def rule_penalties(logits) -> dict:
    """``{name: [B]}``, each >= 0 and zero when the *expected* diagram keeps the rule: one
    defender king, no more pieces of a type than a set has, no second unpromoted pawn of a
    side on a file, no piece on a square it could never leave."""
    probs = torch.softmax(logits[:, :DIAGRAM_SLOTS, :N_DIAGRAM_IDS].float(), dim=-1)
    board = probs[:, :BOARD_SLOTS, :N_BOARD_IDS]
    counts = torch.arange(N_DIAGRAM_IDS - HAND_ID0, dtype=probs.dtype, device=probs.device)
    hand = (probs[:, BOARD_SLOTS:, HAND_ID0:] * counts).sum(dim=-1)
    king = (board[:, :, KING_ID].sum(dim=1) - 1.0) ** 2
    material = 0.0
    for i, ids in enumerate(TYPE_IDS):
        total = board[:, :, list(ids)].sum(dim=(1, 2)) + hand[:, i]
        material = material + torch.relu(total - SET_SIZE[i]) ** 2
    grid = board.reshape(-1, 9, 9, N_BOARD_IDS)
    pawns = grid[..., [1, 14]].sum(dim=1)
    two_pawns = (torch.relu(pawns - 1.0) ** 2).sum(dim=(1, 2))
    stuck = (grid[:, 0, :, [1, 2]].sum(dim=(1, 2)) + grid[:, :2, :, 3].sum(dim=(1, 2))
             + grid[:, 8, :, [14, 15]].sum(dim=(1, 2)) + grid[:, 7:, :, 16].sum(dim=(1, 2)))
    return {"king": king, "material": material, "two_pawns": two_pawns, "stuck": stuck}
