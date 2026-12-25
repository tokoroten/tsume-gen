# Copyright (c) 2026 tokoroten
# SPDX-License-Identifier: MIT
"""Rule D (minimality): can a piece be taken off a sound diagram with the puzzle still sound?

:func:`minimality` tries every removal (each board piece, each piece of the attacker's hand; a removed piece goes to
the defender's hand) in a shuffled order fixed by the diagram, takes the ones that keep the diagram sound at the same
length **and** keep its main lines, and repeats until nothing changes.  ``minimal``: no removal was taken;
``reducible``: some were, with the diagram that is left; ``unknown``: a check ran out of its node budget (the first
one ends the reduction: an unproven removal is never read as impossible).

"Keeps its main lines" is ``Pi(y) <= Pi(z)``: Pi is the set of the root-to-mate move sequences of the main-line region
R (``judge.py``).  A diagram with more than :data:`PI_CAP` of them is its own result.

A removal can leave another piece without a part in the solution (rule G).  Every step is therefore the removal plus
the *inert sweep*: up to 16 rounds, each taking off the pieces rule G reports (all at once, else one by one), judged
with rule G set aside, and the swept diagram judged with it.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import engine
import judge
import rule_g as rg
import sfen as sf

PI_CAP = 512                     # Pi is enumerated up to this many paths
INERT_SWEEP_ITERATIONS = 16
#: reasons that leave a check open whatever the others are
BUDGET_REASONS = judge.SEARCH
HAND_PIECES = "PLNSGBR"
MASK64 = (1 << 64) - 1


class SplitMix64:
    def __init__(self, seed: int):
        self.state = seed & MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return z ^ (z >> 31)

    def shuffle(self, values: list) -> list:
        out = list(values)
        i = len(out)
        while i > 1:
            i -= 1
            j = self.next_u64() % (i + 1)
            out[i], out[j] = out[j], out[i]
        return out


def base_seed(name: str) -> int:
    return int(hashlib.sha256(name.encode("utf-8")).hexdigest()[:16], 16)


def candidates(pos: sf.Pos, attacker: str) -> list:
    """Every board piece but the kings by square index, then one entry per piece in the attacker's hand."""
    out = []
    for i in range(81):
        pc = pos.board.get(rg.sq_of_index(i))
        if pc is not None and rg.base_letter(pc) != "K":
            out.append(("board", i))
    hand = pos.hand_of(attacker)
    for k_idx, letter in enumerate(HAND_PIECES):
        for _ in range(hand.get(letter, 0)):
            out.append(("hand", k_idx))
    return out


def apply_candidate(pos: sf.Pos, cand: tuple, attacker: str):
    """(trial, removed entry), or None when the candidate no longer applies."""
    kind, v = cand
    if kind == "board":
        s = rg.sq_of_index(v)
        pc = pos.board.get(s)
        if pc is None or rg.base_letter(pc) == "K":
            return None
        p = pos.copy()
        del p.board[s]
        return rg.normalize(p, attacker), {"square": v, "piece": rg.label(pc)}
    letter = HAND_PIECES[v]
    key = letter if attacker == "b" else letter.lower()
    if pos.hands.get(key, 0) <= 0:
        return None
    p = pos.copy()
    p.hands[key] -= 1
    if not p.hands[key]:
        del p.hands[key]
    return rg.normalize(p, attacker), {"square": 81 + v, "piece": "hand:" + letter}


def legacy_key(pos: sf.Pos) -> str:
    """One text per diagram: the board, the side, both hands in P L N S G B R order, move number 1."""
    rows = pos.sfen().split()[0]
    hands = ""
    for color in ("b", "w"):
        for t in HAND_PIECES:
            key = t if color == "b" else t.lower()
            n = pos.hands.get(key, 0)
            if n:
                hands += (str(n) if n != 1 else "") + key
    return "%s %s %s 1" % (rows, pos.side, hands or "-")


@dataclass
class Check:
    status: str                  # sound / yozume / defect / nomate / unknown / invalid
    reasons: list
    paths: object = None         # Pi(y): a sorted tuple of tuples, "capped", or None (not measured)
    inert: list = field(default_factory=list)   # rule G's inert squares (``rule_g`` indices), attacker first
    #: Pi was to be measured (the diagram passes with rule G set aside) but an open question kept it from being read
    pi_open: bool = False
    sfen: str | None = None

    @property
    def accepted(self) -> bool:
        return self.status == "sound"

    @property
    def accepted_without_g(self) -> bool:
        """Every reason is a rule-G reason (or there is none)."""
        return self.status != "invalid" and set(self.reasons) <= set(rg.REASONS)

    @property
    def budget_out(self) -> bool:
        return self.status == "unknown" or bool(set(self.reasons) & BUDGET_REASONS)


class Stop(Exception):
    """The first check out of budget ends the reduction."""

    def __init__(self, sfen_text: str, check: Check):
        super().__init__(sfen_text)
        self.sfen = sfen_text
        self.check = check


def _light_run(j: judge.RowJudge) -> dict:
    """The judgement without the pawn-drop mate route, and with rule C before rule B: a diagram that leaves a piece
    in hand is refused without rule B's listings."""
    ml, n, problem = j.main_line()
    out = {"mainLine": ml, "len": n, "problem": problem}
    if ml is not None and problem is None:
        rc = j.rule_c(ml)
        out["ruleC"] = rc
        if rc.get("komaAmari") is False:
            out["ruleB"] = j.rule_b(ml, n)
        # rule G whatever B and C say: a sweep may take the inert pieces of a diagram that fails another rule off
        out["ruleG"] = j.rule_g(ml, n)
    return out


def pi_paths(j: judge.RowJudge, ml: list, n: int):
    """Pi of the judged diagram: the USI sequences of the root-to-terminal paths of
    the main-line region R, every move of C(n) (the displayed move included, as the region walk follows
    it) and every reply of P(m).  Read from the region the rule-B judgement already built (memoized, no
    new question in the normal case).  Returns a sorted tuple, "capped" past PI_CAP, None when the region
    is open."""
    if j.region_info.get("open") or j.region_info.get("capped"):
        return None
    nodes = {(j._pkey(nd["path"]), nd["d"]): nd for nd in j.region_nodes}
    out = []

    class Cap(Exception):
        pass

    class Open(Exception):
        pass

    def attack(path, p, on):
        d = n - p + 1
        nd = nodes.get((j._pkey(path), d))
        if nd is None or nd["C"] is None:
            raise Open()
        follow = list(nd["C"])
        if on and ml[p - 1] not in follow:
            follow.append(ml[p - 1])
        for c in sorted(set(follow)):
            c_on = on and c == ml[p - 1]
            if d == 1:
                emit(path + [c])
                continue
            reps = j.main_replies(path + [c], d - 1)
            if reps is None:
                raise Open()
            reps = list(reps)
            if c_on and p < n and ml[p] not in reps:
                reps.append(ml[p])
            if not reps:
                emit(path + [c])
                continue
            for r in sorted(set(reps)):
                attack(path + [c, r], p + 2, c_on and p < n and r == ml[p])

    def emit(path):
        out.append(tuple(path))
        if len(out) > PI_CAP:
            raise Cap()

    try:
        attack([], 1, True)
    except Cap:
        return "capped"
    except (Open, judge.RegionCap):
        return None
    return tuple(sorted(set(out)))


def judge_diagram(worker: judge.Worker, pos: sf.Pos, target: int) -> Check:
    """The acceptance test of one diagram: structure, then KH's judgement at the ``target`` length."""
    bad = judge.invalid_reasons(pos.sfen())
    if bad:
        return Check("invalid", bad)
    row = judge.row_of({"sfen": pos.sfen(), "matePly": target})
    for attempt in (0, 1):
        j = judge.RowJudge(worker, row)
        try:
            # the bound first: no mate within the target length is a decided refusal, without KH's unbounded
            # shortest-mate question, whose no-mate proof can run out of budget on a sparse diagram
            pre = j.ask("reduceBound", [], "verdict", maxlen=target, rulef=worker.cfg.rulef)
            if engine.refuted(pre):
                return Check("nomate", ["no_forced_mate_within_bound"])
            res = _light_run(j)
            break
        except judge.RowRestart:
            if attempt:
                raise engine.EngineError("engine restarted twice in one check") from None
        except judge.RowBudget:
            res = {"problem": "solver_budget_exhausted"}
            break
    reasons = judge.reasons_of(row, res)
    chk = Check(judge.status_of(reasons), reasons, sfen=pos.sfen(),
                inert=[x["square"] for x in (res.get("ruleG") or {}).get("inert", [])])
    if chk.accepted_without_g and res.get("mainLine") is not None and res.get("ruleB") is not None:
        ml, n = res["mainLine"], res["len"]
        try:
            chk.paths = pi_paths(j, list(ml), n)
        except judge.RowBudget:
            chk.paths = None
        chk.pi_open = chk.paths is None          # "capped" is the rule (no Pi); None is an open question
    return chk


# ---- the reduction ------------------------------------------------------------------------------

@dataclass
class Chain:
    board: sf.Pos
    paths: tuple
    removed: list = field(default_factory=list)


def keeps_main_line(paths: tuple, chk: Check) -> bool:
    """Pi(y) <= Pi(z).  A y whose Pi could not be read (an open region, not the cap) stops the reduction."""
    if chk.pi_open:
        raise Stop(chk.sfen or "?", chk)
    if not isinstance(chk.paths, tuple):
        return False
    s = set(paths)
    return all(p in s for p in chk.paths)


def _round_ok(paths: tuple, chk: Check) -> bool:
    """One round of the inert sweep, rule G set aside."""
    return chk.accepted_without_g and keeps_main_line(paths, chk)


def apply_squares(pos: sf.Pos, squares: list, attacker: str):
    """The board squares removed in order; None when one is already empty."""
    trial, removals = pos, []
    for sq in squares:
        t = apply_candidate(trial, ("board", sq), attacker)
        if t is None:
            return None
        trial, removal = t
        removals.append(removal)
    return (trial, removals) if removals else None


def main_line_unreachable(board: sf.Pos, trial: sf.Pos, paths: tuple) -> bool:
    """A shortcut, no verdict of its own: every path of Pi(z) reaches,
    on the trial, a board move whose origin square is empty or an attacker drop of a piece the attacker
    does not hold.  Such a trial has none of Pi(z)'s paths, so Pi(y) <= Pi(z) fails without a search.
    It has no move generator: it replays both diagrams with sfen.py and stops at the first
    structurally missing piece (a path illegal for another reason is passed over, i.e. searched)."""
    attacker = board.side
    for path in paths:
        b, t = rg.normalize(board, attacker), rg.normalize(trial, attacker)
        missing = False
        for mv in path:
            if mv[1] == "*":
                key = mv[0] if t.side == "b" else mv[0].lower()
                if t.side == attacker and t.hands.get(key, 0) <= 0:
                    missing = True
                    break
            else:
                frm = (int(mv[0]), ord(mv[1]) - 96)
                if frm not in t.board:
                    missing = True
                    break
            try:
                b, t = b.play(mv), t.play(mv)
            except (ValueError, KeyError, IndexError):
                break
        if not missing:
            return False
    return True


class Reducer:
    """One diagram's reduction: the checks (memoized by diagram) and the chain."""

    def __init__(self, worker: judge.Worker, sfen: str, target: int):
        self.w = worker
        self.x = rg.normalize(sf.Pos.parse(sfen), sf.Pos.parse(sfen).side)
        self.x.num = 1
        self.attacker = self.x.side
        self.target = target
        self.cache: dict = {}

    def check(self, pos: sf.Pos) -> Check:
        key = legacy_key(pos)
        chk = self.cache.get(key)
        if chk is None:
            chk = self.cache[key] = judge_diagram(self.w, pos, self.target)
        if chk.budget_out:
            raise Stop(pos.sfen(), chk)
        return chk

    def sweep(self, position: sf.Pos, check: Check, paths: tuple) -> tuple:
        """The inert sweep: at most 16 rounds; a round
        removes all the inert squares the round's diagram reported at once (ascending) and takes them when the
        result passes with rule G set aside (``_round_ok``); otherwise, unless there was only one, each
        square alone, ascending, on the diagram the round's accepted removals left.  A round that takes nothing
        ends the sweep.  Returns (diagram, removals, its check).  A budget-out stops the row (Stop)."""
        current, removed = position, []
        for _ in range(INERT_SWEEP_ITERATIONS):
            if not check.inert:
                break
            squares = sorted(check.inert)
            bulk = apply_squares(current, squares, self.attacker)
            if bulk is not None:
                trial, removals = bulk
                b = self.check(trial)
                if _round_ok(paths, b):
                    current, check = trial, b
                    removed.extend(removals)
                    continue
            if len(squares) == 1:
                break
            progressed = False
            for sq in squares:
                t = apply_candidate(current, ("board", sq), self.attacker)
                if t is None:
                    continue
                trial, removal = t
                c = self.check(trial)
                if not _round_ok(paths, c):
                    continue
                current, check = trial, c
                removed.append(removal)
                progressed = True
            if not progressed:
                break
        return current, removed, check

    def greedy_pass(self, chain: Chain, order: list) -> bool:
        """Each candidate's removal, plus the sweep it makes possible, is taken when the swept diagram is sound and
        keeps the main lines; a refused one is passed over."""
        changed = False
        for cand in order:
            t = apply_candidate(chain.board, cand, self.attacker)
            if t is None:
                continue
            trial, removal = t
            if main_line_unreachable(chain.board, trial, chain.paths):
                continue
            board, swept, chk = self.sweep(trial, self.check(trial), chain.paths)
            if not (chk.accepted and keeps_main_line(chain.paths, chk)):
                continue
            chain.board, chain.paths = board, chk.paths
            chain.removed.append(removal)
            chain.removed.extend(swept)
            changed = True
        return changed

    def run(self, name: str) -> dict:
        try:
            entry = self.check(self.x)
            if not entry.accepted:
                return {"minimality": "rejected", "reasons": entry.reasons}
            if entry.pi_open:
                raise Stop(self.x.sfen(), entry)
            chain = Chain(self.x, entry.paths if isinstance(entry.paths, tuple) else ())
            if chain.paths:                                # none: more than PI_CAP paths
                order = candidates(self.x, self.attacker)
                self.greedy_pass(chain, SplitMix64(base_seed(name)).shuffle(order))
                while self.greedy_pass(chain, order):
                    pass
        except Stop as s:
            return {"minimality": "unknown", "stopped": {"sfen": s.sfen, "reasons": s.check.reasons}}
        return {"minimality": "reducible" if chain.removed else "minimal", "removed": chain.removed,
                "sfen": chain.board.sfen()}


def minimality(worker: judge.Worker, sfen: str, target: int, name: str | None = None) -> dict:
    """``{"minimality": minimal / reducible / unknown / rejected, "removed", "sfen"}`` of a diagram that mates in
    ``target`` plies.  ``name`` seeds the order of the removals (default: the diagram's own hash)."""
    return Reducer(worker, sfen, target).run(name or hashlib.sha256(sfen.encode()).hexdigest())
