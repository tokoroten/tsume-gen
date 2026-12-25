# Copyright (c) 2026 tokoroten
# SPDX-License-Identifier: MIT
"""Rule B's facts read from a solution graph (KH ``"graph": true``).

KH's graph comes without ``capturedPromoAltNodes`` and ``distantDrops``: those are facts of rule B.  This module
computes them from the graph, as ``solver/src/exact.rs`` does (the ``exact::`` names below); the judge's own rule-B
answers, from separate KH questions, are the cross-check (``judge.graph_rule_b_problems``): a diagram whose two
readings differ keeps no graph.

The graph: ``{"root": id, "nodes": {id: {side, sfen, distance, moves: [{usi, outcome, distance, next?, useless?}]}}}``.
"""
from __future__ import annotations

import sfen as sf

#: walks recurse once per ply; a deeper graph is refused
MAX_DEPTH = 1024
#: ``exact::ROOT_TWIN_MERGES``
ROOT_TWIN_MERGES = True


class GraphError(ValueError):
    pass


def _dist(m) -> int:
    d = m.get("distance")
    return -1 if d is None else d


def correct_moves(node) -> list:
    """``C(n)``: MATE at exactly the node's own distance."""
    return [m for m in node["moves"] if m.get("outcome") == "MATE" and m.get("distance") == node.get("distance")]


def longest_replies(node) -> list:
    live = [m for m in node["moves"] if not m.get("useless")]
    if not live:
        return []
    top = max(_dist(m) for m in live)
    return [m for m in live if _dist(m) == top]


def is_mated_leaf(node) -> bool:
    return node["side"] != "attack" and all(m.get("useless") for m in node["moves"])


def hand_count(sfen_text: str, attacker: str) -> int:
    return sum(sf.Pos.parse(sfen_text).hand_of(attacker).values())


def main_line_key(usi: str) -> tuple:
    """``exact::main_line_key``: the first four bytes, then 0 for a promotion, 1 for a move that does not."""
    return (usi[:4], 0 if len(usi) > 4 else 1)


class Facts:
    """``Amari``, ``Clean`` and ``P(m)`` of the nodes of one graph (``exact::SolutionFacts``)."""

    def __init__(self, graph: dict):
        self.graph = graph
        self.nodes = graph["nodes"]
        self.attacker = self.nodes[graph["root"]]["sfen"].split()[1]
        self._amari: dict = {}
        self._clean: dict = {}

    def node(self, name):
        return self.nodes.get(name) if name is not None else None

    def amari(self, name, depth: int = 0) -> bool:
        if name in self._amari:
            return self._amari[name]
        if depth > MAX_DEPTH:
            raise GraphError("graph deeper than %d plies" % MAX_DEPTH)
        node = self.node(name)
        if node is None:
            v = False
        elif node["side"] == "attack":
            v = any(m.get("next") is not None and self.amari(m["next"], depth + 1) for m in correct_moves(node))
        elif is_mated_leaf(node):
            v = hand_count(node["sfen"], self.attacker) > 0
        else:
            v = all(m.get("next") is not None and self.amari(m["next"], depth + 1) for m in longest_replies(node))
        self._amari[name] = v
        return v

    def clean(self, name, depth: int = 0) -> bool:
        """``Clean`` (rule C): a missing node is no evidence of a defect (``exact::SolutionFacts::clean``)."""
        if name in self._clean:
            return self._clean[name]
        if depth > MAX_DEPTH:
            raise GraphError("graph deeper than %d plies" % MAX_DEPTH)
        node = self.node(name)
        if node is None:
            v = True
        elif node["side"] == "attack":
            v = any(m.get("next") is None or self.clean(m["next"], depth + 1) for m in correct_moves(node))
        elif is_mated_leaf(node):
            v = hand_count(node["sfen"], self.attacker) == 0
        else:
            v = all(m.get("next") is None or self.clean(m["next"], depth + 1) for m in self.candidate_replies(node))
        self._clean[name] = v
        return v

    def candidate_replies(self, node) -> list:
        longest = longest_replies(node)
        keep = [m for m in longest if not (m.get("next") is not None and self.amari(m["next"]))]
        return keep or longest

    def region_moves(self, node) -> list:
        return correct_moves(node) if node["side"] == "attack" else self.candidate_replies(node)

    def displayed(self, name, edges):
        """Rule 5 at a node: among ``edges`` those whose child's ``Clean`` is the node's own, the smallest
        :func:`main_line_key` (None when none)."""
        want = self.clean(name)
        cands = [m for m in edges if m.get("next") is None or self.clean(m["next"]) == want]
        return min(cands, key=lambda m: main_line_key(m["usi"])) if cands else None


def is_promotion_twin(a: str, b: str) -> bool:
    return "*" not in a and "*" not in b and a[:4] == b[:4] and a.endswith("+") != b.endswith("+")


def is_merged_promotion_twin(facts: Facts, node) -> bool:
    """``exact::is_merged_promotion_twin``: exactly two correct moves, a board move and its promotion, whose
    ``P`` sets are the same non-empty set of replies, every one a board move to the moved piece's square."""
    if node["side"] != "attack":
        return False
    correct = correct_moves(node)
    if len(correct) != 2:
        return False
    a, b = correct
    if not is_promotion_twin(a["usi"], b["usi"]):
        return False
    dest = a["usi"][2:4]

    def replies(m):
        child = facts.node(m.get("next"))
        if child is None:
            return None
        out = []
        for r in facts.candidate_replies(child):
            u = r["usi"]
            if u[1] == "*" or u[2:4] != dest:
                return None
            out.append(u)
        return sorted(out)

    pa, pb = replies(a), replies(b)
    return pa is not None and pb is not None and bool(pa) and pa == pb


def _square(usi_sq: str) -> tuple:
    return int(usi_sq[0]), ord(usi_sq[1]) - 96


def drop_line(pos: sf.Pos, attacker: str, piece: str, to: tuple, king: tuple):
    """``exact::drop_line``: the direction (signs, from the king) when a drop of ``piece`` on ``to`` attacks
    ``king`` along its own line with every square between empty, else None.  Squares are (file, rank 1..9)."""
    kf, kr = king
    tf, tr = to
    df, dr = tf - kf, tr - kr
    if piece == "R":
        on = (df == 0) != (dr == 0)
    elif piece == "B":
        on = df != 0 and abs(df) == abs(dr)
    elif piece == "L":
        on = df == 0 and (dr > 0 if attacker == "b" else dr < 0)
    else:
        on = False
    if not on:
        return None
    step = ((df > 0) - (df < 0), (dr > 0) - (dr < 0))
    f, r = kf + step[0], kr + step[1]
    while (f, r) != (tf, tr):
        if (f, r) in pos.board:
            return None
        f += step[0]
        r += step[1]
    return step


def designated_line_keys(facts: Facts, start: sf.Pos, first: dict):
    """``exact::designated_line_keys``: the position keys after each move of the designated line that starts with
    ``first`` from ``start`` (rule 5's walk inside R to the mate, the mated position included); None when the
    walk does not reach a mate."""
    pos = start.play(first["usi"])
    keys = [pos.key()]
    walked = set()
    frm = first
    while True:
        cur = frm.get("next")
        if cur is None:
            return keys if (frm.get("outcome") == "MATE" and frm.get("distance") == 1) else None
        if cur in walked:
            return None
        walked.add(cur)
        node = facts.node(cur)
        if node is None:
            return None
        if is_mated_leaf(node):
            return keys
        chosen = facts.displayed(cur, facts.region_moves(node))
        if chosen is None:
            return None
        pos = pos.play(chosen["usi"])
        keys.append(pos.key())
        frm = chosen


def distant_drop_merge(facts: Facts, name, node, root_distance: int):
    """``exact::distant_drop_merge`` (遠打の非限定): the item ``{ply, drops, displayed, mergesIn}`` of an
    attack node whose two or more correct moves are drops of one rook / bishop / lance on one open line toward
    the king, each non-displayed drop's designated line standing on the displayed one's position at the same
    ply; None otherwise.  (The caller asks only nodes of distance 3 or more.)"""
    if node["side"] != "attack":
        return None
    correct = correct_moves(node)
    if len(correct) < 2:
        return None
    piece = correct[0]["usi"][0]
    if not all(m["usi"][1] == "*" and m["usi"][0] == piece for m in correct):
        return None
    pos = sf.Pos.parse(node["sfen"])
    attacker = facts.attacker
    king = pos.king("w" if attacker == "b" else "b")
    if king is None:
        return None
    direction = None
    for m in correct:
        step = drop_line(pos, attacker, piece, _square(m["usi"][2:4]), king)
        if step is None or (direction is not None and direction != step):
            return None
        direction = step
    shown_move = facts.displayed(name, correct)
    if shown_move is None:
        return None
    shown = designated_line_keys(facts, pos, shown_move)
    if shown is None:
        return None
    drops = sorted(correct, key=lambda m: m["usi"])
    merges = []
    for m in drops:
        if m is shown_move:
            continue
        keys = designated_line_keys(facts, pos, m)
        if keys is None:
            return None
        at = next((i for i, (x, y) in enumerate(zip(keys, shown)) if x == y), None)
        if at is None:
            return None
        merges.append(at)
    return {"ply": root_distance - node["distance"] + 1, "drops": [m["usi"] for m in drops],
            "displayed": shown_move["usi"], "mergesIn": merges}


def region_facts(graph: dict) -> dict:
    """Rule B over the main-line region R of ``graph`` (``exact::designated_main_line`` step 1 and the root
    tests): ``capturedPromoAltNodes`` (attack nodes of R, the root included, whose correct moves are a merged
    promotion twin), ``distantDrops`` (the distant-drop items, by ply, then the drops), ``yozumeNodes`` (attack
    nodes of R below the root, distance 3 or more, with several correct moves and neither exception),
    ``rootCorrect`` (the root's correct moves), ``rootCountsAsOne`` (``exact::root_counts_as_one``)."""
    nodes = graph.get("nodes") or {}
    if graph.get("root") not in nodes:
        raise GraphError("graph without its root")
    facts = Facts(graph)
    root = graph["root"]
    root_node = nodes[root]
    root_distance = root_node.get("distance") or 0
    out = {"capturedPromoAltNodes": 0, "distantDrops": [], "yozumeNodes": 0, "branchingNodes": 0,
           "rootMergedTwin": False, "rootDistantDrop": False}
    seen, stack = set(), [root]
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        node = facts.node(name)
        if node is None:
            continue
        edges = facts.region_moves(node)
        if node["side"] == "attack" and len(edges) > 1:
            out["branchingNodes"] += 1
            deep = node.get("distance") is not None and node["distance"] >= 3
            if is_merged_promotion_twin(facts, node) and (name != root or ROOT_TWIN_MERGES):
                out["capturedPromoAltNodes"] += 1
                if name == root:
                    out["rootMergedTwin"] = True
            else:
                drop = distant_drop_merge(facts, name, node, root_distance) if deep else None
                if drop is not None:
                    if name == root:
                        out["rootDistantDrop"] = True
                    out["distantDrops"].append(drop)
                elif name != root and deep:
                    out["yozumeNodes"] += 1
        for m in edges:
            if m.get("next") is not None:
                stack.append(m["next"])
    out["distantDrops"].sort(key=lambda d: (d["ply"], d["drops"], d["mergesIn"]))
    rc = [m["usi"] for m in correct_moves(root_node)] if root_node["side"] == "attack" else []
    out["rootCorrect"] = rc
    out["rootDistance"] = root_node.get("distance")
    same_piece = root_node.get("distance") == 1 and len(rc) >= 2 and _same_piece(rc)
    out["rootCountsAsOne"] = out["rootMergedTwin"] or out["rootDistantDrop"] or same_piece
    return out


def _same_piece(moves: list) -> bool:
    """``exact::same_piece_moves``: every move a drop of one piece type, or every one a board move from one square."""
    first = moves[0]
    if first[1] == "*":
        return all(m[1] == "*" and m[0] == first[0] for m in moves)
    return all(m[1] != "*" and m[:2] == first[:2] for m in moves)


def with_rule_b_facts(solution: dict, facts: dict) -> dict:
    """``solution`` with ``capturedPromoAltNodes`` and ``distantDrops`` before ``graph``, each
    written only when not 0 / not empty.  Keys the answer already carries are replaced."""
    out = {}
    extra = {}
    if facts["capturedPromoAltNodes"]:
        extra["capturedPromoAltNodes"] = facts["capturedPromoAltNodes"]
    if facts["distantDrops"]:
        extra["distantDrops"] = [dict(d) for d in facts["distantDrops"]]
    placed = False
    for k, v in solution.items():
        if k in ("capturedPromoAltNodes", "distantDrops"):
            continue
        if k == "graph" and not placed:
            out.update(extra)
            placed = True
        out[k] = v
    if not placed:
        out.update(extra)
    return out
