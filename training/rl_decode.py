# Copyright (c) 2026 tokoroten
# SPDX-License-Identifier: MIT
"""The decode the RL trains on, and its exact replay.

The published decode (top-p and redo-check) does not give the probability of what it drew: a rejected draw is
drawn again and the nucleus moves with the policy.  PPO needs that probability, so the training boards come from a
simpler decode whose probability is a product of softmaxes:

* the defender king is given from outside and never drawn;
* each of 24 rounds fills ``open // rounds left`` slots, chosen uniformly at random among the open ones (diagram
  and move slots alike), so the choice adds nothing to the ratio of two policies;
* each slot draws one id at temperature 1 from the model's distribution with the ids banned that the state
  *before* the round already rules out (:func:`state_ban`).  Slots of one round do not see each other: a round may
  complete an illegal diagram, which then earns no reward.

``log pi(x)`` is thus the sum, over the slots, of the log-probability of the slot's id at the round that filled it;
:func:`replay_round` computes the terms of a round again, under any weights, from the board, the round of each slot,
the king and the condition.
"""
from __future__ import annotations

import contextlib
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "generator"))

from generate_min import (BOARD_SLOTS, DIAGRAM_SLOTS, KING_ID, KING_SLOTS, MASK_ID, N_BOARD_IDS,  # noqa: E402
                          N_DIAGRAM_IDS, banned_ids, immobile_ban)

ROUNDS = 24


def draw_kings(count: int, generator) -> torch.Tensor:
    """King squares, uniform over files 1-5 (the mirror half of the training data)."""
    return torch.tensor(KING_SLOTS)[torch.randint(0, len(KING_SLOTS), (count,), generator=generator)]


def state_ban(tokens, vocab: int, immobile) -> torch.Tensor:
    """``[n, T, V]`` bool: the ids a slot may not draw given the filled slots: pieces beyond the set, a second
    pawn on a file, a piece that could never move, a second king.  Move slots: none."""
    board, hand = banned_ids(tokens, immobile)
    ban = torch.zeros(*tokens.shape, vocab, dtype=torch.bool, device=tokens.device)
    ban[:, :BOARD_SLOTS, :N_BOARD_IDS] = board
    ban[:, BOARD_SLOTS:DIAGRAM_SLOTS, N_BOARD_IDS:N_DIAGRAM_IDS] = hand
    ban[:, :BOARD_SLOTS, KING_ID] = True
    return ban


def log_probs(model, tokens, king, cond, immobile, bf16: bool) -> torch.Tensor:
    """``[n, T, V]`` log-probabilities of the decode at the state ``tokens`` (banned ids ``-inf``)."""
    with torch.autocast(tokens.device.type, dtype=torch.bfloat16) if bf16 else contextlib.nullcontext():
        logits = model(tokens, king, cond)
    logits = logits.float()
    ban = state_ban(tokens, logits.shape[-1], immobile)
    ban[torch.arange(len(king), device=king.device), king] = False        # the king's own slot is never read
    return torch.log_softmax(logits.masked_fill(ban, float("-inf")), dim=-1)


def round_sizes(slots: int, rounds: int = ROUNDS) -> list:
    """Slots filled in each round."""
    out, left = [], slots
    for r in range(rounds):
        k = left if r == rounds - 1 else min(left, max(1, left // (rounds - r)))
        out.append(k)
        left -= k
    return out


@torch.no_grad()
def decode(model, cond, king, generator, bf16: bool = False) -> tuple:
    """``(tokens, placed, logp)``, each ``[n, T]``: the boards, the round that filled each slot (-1: the king) and
    the log-probability of its id.  ``cond``: the ids of one condition; ``generator``: on the model's device."""
    dev, n, total = king.device, len(king), model.config.total_slots
    cond = torch.as_tensor(cond, device=dev).expand(n, -1)
    rows = torch.arange(n, device=dev).unsqueeze(1)
    tokens = torch.full((n, total), MASK_ID, dtype=torch.long, device=dev)
    tokens[rows[:, 0], king] = KING_ID
    placed = torch.full_like(tokens, -1)
    logp = torch.zeros(n, total, device=dev)
    immobile = immobile_ban(dev)
    for r, k in enumerate(round_sizes(total - 1)):
        if k <= 0:
            continue
        lp = log_probs(model, tokens, king, cond, immobile, bf16)
        score = torch.rand((n, total), generator=generator, device=dev)
        order = torch.where(tokens == MASK_ID, score, torch.full_like(score, -1.0)).topk(k, dim=1).indices
        chosen = lp[rows, order]
        ids = torch.multinomial(chosen.exp().reshape(n * k, -1), 1, generator=generator).reshape(n, k)
        tokens[rows, order] = ids
        placed[rows, order] = r
        logp[rows, order] = chosen.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    return tokens, placed, logp


def replay_round(model, t: dict, r: int, immobile, bf16: bool) -> tuple:
    """``(logp [n, T], sel [n, T], lp [n, T, V])`` of round ``r`` of the boards ``t`` (``tokens``, ``placed``,
    ``king``, ``cond``): the log-probability of the id of every slot the round filled (``sel``; 0 elsewhere) and
    the whole distributions.  Differentiable."""
    tokens, placed = t["tokens"], t["placed"]
    state = torch.where(placed < r, tokens, torch.full_like(tokens, MASK_ID))
    lp = log_probs(model, state, t["king"], t["cond"], immobile, bf16)
    sel = placed == r
    own = lp.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    return torch.where(sel, own, torch.zeros_like(own)), sel, lp


def replay(model, t: dict, immobile, bf16: bool) -> torch.Tensor:
    """``[n, T]`` log-probability of every slot of the boards ``t`` under ``model`` (no gradient)."""
    out = torch.zeros(t["tokens"].shape, device=t["tokens"].device)
    with torch.no_grad():
        for r in range(ROUNDS):
            out = out + replay_round(model, t, r, immobile, bf16)[0]
    return out


def kl_terms(lp, lq) -> tuple:
    """``(KL(p || q) [n, T], mismatch [n, T])`` per slot; ``mismatch``: some id has p > 0 and q = 0, which cannot
    happen while both are masked by the same state."""
    p_pos, q_zero = torch.isfinite(lp), ~torch.isfinite(lq)
    p = torch.where(p_pos, lp.exp(), torch.zeros_like(lp))
    diff = torch.where(p_pos & ~q_zero, lp - lq, torch.zeros_like(lp))
    return (p * diff).sum(-1), (p_pos & q_zero).any(dim=-1)
