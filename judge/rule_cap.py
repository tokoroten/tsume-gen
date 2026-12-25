# Copyright (c) 2026 tokoroten
# SPDX-License-Identifier: MIT
"""Rule B's effective cap, shared by the rule-B walk (``judge.py``) and rule G's clause (e) (``rule_g.py``).

The cap counts plies **from the diagram** (the root), the alternative's moves included: ``C = max(45, n)`` with ``n``
the diagram's proven mate length.  At an attack node of distance ``d``, ``k = n - d``; a check played there ends
within the cap when the position after it mates within ``C - (k + 1)`` plies.  In rule B's main-line region R the
distance falls by one a ply, so ``k`` is also the node's path length; in rule G's tree T a short reply makes the
path shorter than ``n - d``, and ``k`` is still ``n - d``.

Under rule B the cap only bounds the question that measures the *length*: a check KH proves mate, at any length, is
an alternative mate.
"""
from __future__ import annotations

RULE_B_DEEP_CAP = 45


def effective_cap(n: int) -> int:
    """``max(RULE_B_DEEP_CAP, n)``: plies from the diagram, ``n`` the diagram's mate length."""
    return max(RULE_B_DEEP_CAP, int(n))


def bound_after_check(n: int, k: int) -> int:
    """The ``maxlen`` of the position after a check played at an attack node with ``k = n - d``."""
    return effective_cap(n) - (int(k) + 1)
