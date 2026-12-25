# Copyright (c) 2026 tokoroten
# SPDX-License-Identifier: MIT
"""One diagram judged by the rules of tsume-shogi, with KomoringHeights as the search engine.

This module asks KomoringHeights (KH) questions and applies the rules to the answers; it never searches.

1. **Main line**: KH's shortest mate at the root (``pv=canonical``: the designated line).  A diagram whose
   mate length is not in ``accept`` (default: the requested length) stops here.
2. **Rule B** (no alternative mate, 余詰): at every attack node of the main-line region R with three or more plies
   left, one listing of all checks with pawn-drop mates allowed.  A check that does not mate even so does not mate
   under the real rule; every other check is asked again under the real rule.  A real mate of any length is an
   alternative mate, except a promotion twin that merges, a distant drop that rejoins the line, and the mating
   moves of a mate in one that all use one piece.
3. **Pawn-drop mate route** (打ち歩詰め): the single shortest route that a pawn-drop mate forbids.
4. **Rule C**: the attacker's hand where the main line ends (駒余り).
5. **Rule G**: no board piece without a part in the solution (:mod:`rule_g`).
6. **Solution graph** (sound diagrams only): the record's ``solution``.
7. **Rule D** (minimality, :mod:`reducer`): a sound diagram from which no piece can be removed is ``minimal``.

A question that runs out of its node budget leaves the diagram ``unknown``; it is never read as an answer.
Node counts, not time, bound every search, and one KH process answers on one thread, so the same diagram gives the
same record.

**The region R.**  ``C(n)`` is the set of correct moves of an attack node n: the checks whose child mates at n's
distance.  ``L(m)`` is the set of the longest replies at a defence node m.  A reply is *Amari* when every line
below it ends with a piece left in the attacker's hand.  ``P(m)`` is the longest replies that are not Amari, or all
of them when all are.  R starts at the root and follows every move of C and every reply of P.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import rule_cap
import rule_g as rg
import sfen as sf
import solution_facts as sfacts
from engine import Engine, EngineError, refuted

JUDGE_VERSION = "1"
RULES_VERSION = "0.19.0"
#: node budget of one question (of each check in a listing at the root)
NODES = 20_000_000
#: node budget of each check in a rule-B listing below the root
CHILD_NODES = 5_000_000
#: node budget of one diagram; past it the diagram is unknown
ROW_NODES = 500_000_000
#: each KH process's table in MB (a process takes about 0.65 GB with it)
HASH_MB = 256
#: a hang catcher, far above any question the node budgets allow; never a verdict
WATCHDOG_S = 1800.0
#: KH questions of the region walk per diagram; past it R is open
REGION_MAX_QUESTIONS = 20_000
#: attack nodes of R per diagram; past it R is open
REGION_MAX_NODES = 4096
#: rule F (futile interpositions): 1 = the classical convention, for lengths and lines
RULEF = 1
#: rule F never changes whether there is a mate, so mate / no-mate questions are asked without it
RULEF_VERDICT = 0

REASON_ORDER = ["no_forced_mate_within_bound", "target_mate_ply_changed", "attacker_king_present",
                "defender_already_checked", "defender_king", "first_move_not_unique", "yozume_in_main_line",
                "koma_amari", "inert_attacker_piece", "inert_defender_piece", "rule_b_budget_exhausted",
                "rule_g_budget_exhausted", "solver_budget_exhausted"]
SEARCH = {"solver_budget_exhausted", "rule_b_budget_exhausted", "rule_g_budget_exhausted"}
NO_MATE = {"no_forced_mate_within_bound", "target_mate_ply_changed"}
RULE_B = {"first_move_not_unique", "yozume_in_main_line"}
INVALID = {"attacker_king_present", "defender_already_checked", "defender_king"}


@dataclass
class Config:
    exe: str                         # the KomoringHeights executable
    kh_sha256: str = ""
    hash_mb: int = HASH_MB
    nodes: int = NODES
    child_nodes: int = CHILD_NODES
    row_nodes: int = ROW_NODES
    rulef: int = RULEF
    watchdog_s: float = WATCHDOG_S
    region_max_questions: int = REGION_MAX_QUESTIONS

    def rule_b_nodes(self, root: bool) -> int:
        """Nodes per check of a rule-B listing."""
        return self.nodes if root else self.child_nodes

    def version(self) -> str:
        """Everything a verdict depends on: the judge, KH's build, the budgets, the rules."""
        return "judge%s/kh-%s/n%dc%dr%dh%d/%s" % (JUDGE_VERSION, self.kh_sha256[:8], self.nodes, self.child_nodes,
                                                self.row_nodes, self.hash_mb, RULES_VERSION)


class Worker:
    """One KH process, started on its first question.  A length question carries ``"post": "MinLength"``."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.engine = Engine(cfg.exe, cfg.hash_mb, cfg.nodes, watchdog_s=cfg.watchdog_s)

    def close(self):
        self.engine.close()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


@dataclass
class Row:
    sfen: str
    mate_ply: int                    # the requested length; the proven one once an accepted length is proven
    row_id: object = None
    accept: tuple = ()
    raw: dict = field(default_factory=dict)


def row_of(obj: dict) -> Row:
    """An input line: ``{"sfen", "matePly", "id"?, "accept"?: [lengths]}``."""
    if not obj.get("sfen") or not obj.get("matePly"):
        raise ValueError("row without sfen / matePly")
    n = int(obj["matePly"])
    return Row(obj["sfen"], n, obj.get("id"), tuple(int(x) for x in obj.get("accept") or [n]), obj)


# ---- answers ---------------------------------------------------------------------------------

def listing(a: dict) -> dict:
    """move -> (state, entry) of a listing of all checks; state mate / nomate / notWithin / unknown / unsearched /
    error.  A refusal that met the depth limit is not decided."""
    out = {}
    for key, st in (("mates", "mate"), ("refuted", "nomate"), ("notWithin", "notWithin"), ("unknown", "unknown"),
                    ("errors", "error")):
        for e in a.get(key, []):
            out[e["move"]] = ("unknown", e) if st in ("nomate", "notWithin") and e.get("depthCutoff") else (st, e)
    for m in a.get("unsearched", []):
        out[m] = ("unsearched", None)
    return out


def unknown_reason(a: dict | None) -> str:
    if a is None or a.get("verdict") == "error":
        return "error"
    return "depthCutoff" if a.get("depthCutoff") else "budget"


class RegionCap(Exception):
    """The region walk asked more than :attr:`Config.region_max_questions` questions."""


class RowHang(Exception):
    """A question ran past the watchdog (the process was killed): the row is an error, not a verdict."""

    def __init__(self, info: dict):
        super().__init__(json.dumps(info, ensure_ascii=False, sort_keys=True))
        self.info = info


class RowRestart(Exception):
    """KH was restarted inside a row: its table is lost, so the row is judged again from its first question."""


class RowBudget(Exception):
    """The row asked more than :attr:`Config.row_nodes` nodes: it stops here, unknown."""


# ---- one diagram -------------------------------------------------------------------------------

class RowJudge:
    def __init__(self, worker: Worker, row: Row):
        self.w = worker
        self.cfg = worker.cfg
        self.row = row
        self.memo: dict = {}
        self.positions: dict = {}
        self.unknowns: list = []
        self.findings: list = []
        self.stats = {"questions": 0, "nodes": 0, "pvNodes": 0, "byPurpose": {}}
        self.attacker = sf.Pos.parse(row.sfen).side
        self.region_questions = 0
        self.region_memo: dict = {}
        self.region_nodes: list = []
        # What an open question left undecided.  region_doubt: (position key, e) of a defence node -> its replies
        # kept in L(m) only because a question was open; c_open: (position key, d) of an attack node -> its checks
        # the correct-move listing left open.
        self.region_doubt: dict = {}
        self.c_open: dict = {}
        self.asked = False           # KH already had a question of this row (its table is kept from the second on)
        self.region_info = {"attackNodes": 0, "offLineAttackNodes": 0, "defenseNodes": 0, "tiedDefenses": 0,
                            "open": 0, "capped": False}

    # -- asking --------------------------------------------------------------------------------
    def position(self, moves: list) -> str:
        """The SFEN after ``moves`` from the row's position."""
        key = tuple(moves)
        if key not in self.positions:
            self.positions[key] = sf.play_line(self.row.sfen, moves).sfen()
        return self.positions[key]

    def ask(self, purpose: str, moves: list, engine: str = "verdict", at: str | None = None, play: list | None = None,
            row_budget: bool = True, **fields) -> dict:
        """One KH question at the position after ``moves`` (memoized per row).

        The position is sent as a bare SFEN, without the moves that led to it.  KH clears its table for the row's
        first question and keeps it for the others, so an answer depends on the row's own questions only, never on
        other rows.  ``at``: another position (rule G asks about the diagram without one piece); ``play``: moves KH
        plays itself, each checked to be legal.  ``row_budget`` False: the question never stops the row."""
        if purpose.startswith("region"):
            self.region_questions += 1
            if self.region_questions > self.cfg.region_max_questions:
                raise RegionCap()
        q = {"sfen": at if at is not None else self.position(moves)}
        if play is not None:
            q["moves"] = list(play)
        q.update(fields)
        if "nodes" not in q:
            q["nodes"] = self.cfg.nodes
        key = (engine, json.dumps(q, sort_keys=True))
        if key in self.memo:
            return self.memo[key]
        eng = self.w.engine
        sent = dict(q, post="MinLength") if engine == "length" else dict(q)
        if self.asked:
            sent["keepTable"] = True
        self.asked = True
        restarts = eng.restarts
        a = eng.ask(sent, self.cfg.watchdog_s)
        if eng.restarts != restarts:
            raise RowRestart(purpose)
        if a.get("watchdog"):
            raise RowHang({"row": self.row.row_id, "purpose": purpose, "question": q})
        self.memo[key] = a
        n = int(a.get("nodes") or 0)
        pvn = int(a.get("pvNodes") or 0) + sum(int(e.get("pvNodes") or 0) for e in a.get("mates", []))
        by = self.stats["byPurpose"].setdefault(purpose, {"questions": 0, "nodes": 0, "pvNodes": 0})
        for s in (self.stats, by):
            s["questions"] += 1
            s["nodes"] += n
            s["pvNodes"] += pvn
        if row_budget and self.spent() > self.cfg.row_nodes:
            raise RowBudget(purpose)
        return a

    def questions(self) -> int:
        return self.stats["questions"]

    def spent(self) -> int:
        """The row's KH nodes (search and line building) against its budget."""
        return self.stats["nodes"] + self.stats["pvNodes"]

    def unknown(self, purpose: str, moves: list, move, a: dict | None, **fields):
        """One question left open: the position after ``moves``, the check ``move`` (None: the whole listing), and
        how it was asked."""
        self.unknowns.append({"position": self.position(moves), "move": move, "purpose": purpose,
                              "reason": unknown_reason(a), **fields})

    # -- 1. main line --------------------------------------------------------------------------
    def main_line(self):
        """(moves, length, problem reason or None)."""
        a = self.ask("mainLine", [], "length", pv="canonical", rulef=self.cfg.rulef)
        v = a.get("verdict")
        if v == "nomate" and refuted(a):
            return None, None, "no_forced_mate_within_bound"
        if v != "mate" or not a.get("pvComplete") or "mateLen" not in a:
            self.unknown("mainLine", [], None, a)
            return None, None, "solver_budget_exhausted"
        moves, n = a["pv"], int(a["mateLen"])
        if not a.get("mateLenMinimal"):
            # a mate exists, its shortest length is not proven: unknown
            self.unknown("mainLineLength", [], None, a)
            return moves, n, "solver_budget_exhausted"
        if not a.get("pvCanonical"):
            # KH could not build the designated line: this line is not the one R and rule C are read on
            self.unknown("mainLineCanonical", [], None, a)
            return moves, n, "solver_budget_exhausted"
        return moves, n, None

    # -- 2a. the main-line region R ------------------------------------------------------------
    def _pkey(self, moves: list) -> str:
        """The position after ``moves`` without the move number (transpositions are one node)."""
        return " ".join(self.position(moves).split()[:3])

    def _region_open(self, purpose: str, moves: list, move, a, **fields):
        self.region_info["open"] += 1
        self.unknown(purpose, moves, move, a, **fields)

    def correct_moves(self, moves: list, d: int):
        """C(n): the checks whose child mates within ``d`` plies, the check included (one bounded
        ``multipv=all maxlen=d`` listing under the real rule).  None when the listing failed; mates
        found before an open check are kept (the region is then marked open)."""
        key = ("C", self._pkey(moves), d)
        if key in self.region_memo:
            return self.region_memo[key]
        cfg = self.cfg
        a = self.ask("regionCorrect", moves, "verdict", multipv="all", maxlen=d, rulef=cfg.rulef)
        if a.get("verdict") == "error" or a.get("watchdog"):
            self._region_open("regionCorrect", moves, None, a, multipv="all", maxlen=d, rulef=cfg.rulef)
            self.region_memo[key] = None
            return None
        out, opened = [], set()
        for w, (st, e) in sorted(listing(a).items()):
            if st == "mate":
                out.append(w)
            elif st in ("unknown", "unsearched", "error"):
                self._region_open("regionCorrect", moves, w, e or a, maxlen=d, rulef=cfg.rulef)
                opened.add(w)
        self.c_open[(self._pkey(moves), d)] = opened
        self.region_memo[key] = out
        return out

    def longest_replies(self, moves: list, e: int):
        """L(m) at a defence node of distance ``e``: KomoringHeights' replies (``listMoves``; F2's
        futile drops are not replies), each kept when its child does not mate within ``e - 3``;
        under ``rulef=1`` the drops F1 flags useless are left out.  Returns (L, terminal) or
        (None, False) when the reply list could not be read."""
        key = ("L", self._pkey(moves), e)
        if key in self.region_memo:
            return self.region_memo[key]
        cfg = self.cfg
        q = self.ask("regionReplies", moves, "verdict", listMoves=True, nodes=1, rulef=cfg.rulef)
        replies = q.get("rootMoves")
        if replies is None:
            self._region_open("regionReplies", moves, None, q, listMoves=True, rulef=cfg.rulef)
            self.region_memo[key] = (None, False)
            return self.region_memo[key]
        if not replies:
            self.region_memo[key] = ([], True)
            return self.region_memo[key]
        longest, child_moves = [], {}
        doubt = self.region_doubt.setdefault((self._pkey(moves), e), set())
        for r in sorted(replies):
            if e - 3 < 1:
                # every reply is longest; F1 still needs the drop's capture forms (the child's checks)
                if cfg.rulef == 1 and r[1] == "*":
                    c = self.ask("regionReplies", moves + [r], "verdict", listMoves=True, nodes=1, rulef=cfg.rulef)
                    child_moves[r] = c.get("rootMoves") or []
                longest.append(r)
                continue
            extra = {"listMoves": True} if (cfg.rulef == 1 and r[1] == "*") else {}
            a = self.ask("regionLongest", moves + [r], "verdict", maxlen=e - 3, rulef=cfg.rulef, **extra)
            v = a.get("verdict")
            if extra:
                child_moves[r] = a.get("rootMoves") or []
            if v == "mate":
                continue
            if not refuted(a):
                self._region_open("regionLongest", moves, r, a, maxlen=e - 3, rulef=cfg.rulef)
                doubt.add(r)                     # its membership of R is undecided
            longest.append(r)                    # open: kept (R is then a superset)
        if cfg.rulef == 1:
            longest = self._f1_filter(moves, e, replies, longest, child_moves, doubt)
        self.region_memo[key] = (longest, False)
        return self.region_memo[key]

    def _f1_filter(self, moves, e, replies, longest, child_moves, doubt=None):
        """Rule F1 at a node with interposition drops and other replies: a
        drop r of L(m) is useless when the checker's capture on the drop square (either form that is
        a legal check) leads to E mating within dist_other = 1 + the longest non-drop reply."""
        cfg = self.cfg
        drops = [r for r in longest if r[1] == "*"]
        others = [r for r in replies if r[1] != "*"]
        if not drops or not others:
            return longest
        if any(r in longest for r in others):
            dist_other = e
        else:
            lens = []
            for r in others:
                a = self.ask("regionF1Len", moves + [r], "length", rulef=cfg.rulef)
                if a.get("verdict") != "mate" or not a.get("mateLenMinimal") or "mateLen" not in a:
                    self._region_open("regionF1Len", moves, r, a, rulef=cfg.rulef)
                    if doubt is not None:
                        doubt.update(drops)   # F1 not decided: every drop's membership is undecided
                    return longest
                lens.append(int(a["mateLen"]))
            dist_other = 1 + max(lens)
        pos = sf.play_line(self.row.sfen, moves)
        king = pos.king(pos.side)
        out = []
        for r in longest:
            if r[1] != "*":
                out.append(r)
                continue
            q = (int(r[2]), ord(r[3]) - 96)
            s = _line_checker(pos, king, q)
            useless = False
            if s is not None:
                base = "%d%s%s" % (s[0], chr(s[1] + 96), r[2:4])
                for form in (base, base + "+"):
                    if form not in child_moves.get(r, []):
                        continue
                    a = self.ask("regionF1", moves + [r, form], "verdict", maxlen=dist_other, rulef=cfg.rulef)
                    if a.get("verdict") == "mate":
                        useless = True
                        break
                    if not refuted(a):
                        self._region_open("regionF1", moves + [r], form, a, maxlen=dist_other, rulef=cfg.rulef)
                        if doubt is not None:
                            doubt.add(r)
            if not useless:
                out.append(r)
        return out

    def amari_attack(self, moves: list, d: int):
        """Amari of an attack node: some correct move's child is Amari (d = 1: the mate leaves the
        attacker's hand not empty).  An open question counts as not Amari (:meth:`amari_attack3` is None)."""
        return self.amari_attack3(moves, d) is True

    def amari_defense(self, moves: list, e: int):
        return self.amari_defense3(moves, e) is True

    def amari_attack3(self, moves: list, d: int):
        """Amari of an attack node, three-valued: True as soon as one correct move's
        child is proven Amari; False when every correct move's child is proven not Amari and the correct-move
        listing is complete; None otherwise (an open question decides it)."""
        key = ("Aa3", self._pkey(moves), d)
        if key in self.region_memo:
            return self.region_memo[key]
        self.region_memo[key] = None             # a cycle cannot occur (the distance falls), but be safe
        cs = self.correct_moves(moves, d)
        unknown = cs is None or bool(self.c_open.get((self._pkey(moves), d)))
        val = False
        for c in cs or []:
            if d == 1:
                end = sf.play_line(self.row.sfen, moves + [c])
                if sum(end.hand_of(self.attacker).values()) > 0:
                    val = True
                    break
            else:
                v = self.amari_defense3(moves + [c], d - 1)
                if v is True:
                    val = True
                    break
                if v is None:
                    unknown = True
        if val is False and unknown:
            val = None
        self.region_memo[key] = val
        return val

    def amari_defense3(self, moves: list, e: int):
        """Amari of a defence node, three-valued: every longest reply's child is Amari.  False as soon as one reply
        proven longest (not kept only by an open question) has a child proven not Amari; True when every reply of
        L(m) has a child proven Amari; None otherwise."""
        key = ("Ad3", self._pkey(moves), e)
        if key in self.region_memo:
            return self.region_memo[key]
        self.region_memo[key] = None
        L, terminal = self.longest_replies(moves, e)
        if terminal:
            val = sum(sf.play_line(self.row.sfen, moves).hand_of(self.attacker).values()) > 0
        elif L is None:
            val = None
        elif not L:
            val = False
        else:
            doubt = self.region_doubt.get((self._pkey(moves), e), ())
            vals = {r: self.amari_attack3(moves + [r], e - 1) for r in L}
            if any(v is False and r not in doubt for r, v in vals.items()):
                val = False
            elif all(v is True for v in vals.values()):
                val = True
            else:
                val = None
        self.region_memo[key] = val
        return val

    def main_replies(self, moves: list, e: int):
        """A superset of P(m). Only a proven longest non-Amari reply rules out the all-Amari case."""
        L, terminal = self.longest_replies(moves, e)
        if terminal or not L:
            return [] if terminal else None
        if len(L) == 1:
            return list(L)
        doubt = self.region_doubt.get((self._pkey(moves), e), ())
        vals = {r: self.amari_attack3(moves + [r], e - 1) for r in L}
        if any(v is False and r not in doubt for r, v in vals.items()):
            return [r for r in L if vals[r] is not True]
        return list(L)

    def reply_undecided(self, moves: list, e: int, r: str) -> bool:
        """For a candidate returned by main_replies, is membership in P still open?
        A proven longest reply belongs if non-Amari, or if all other candidates are Amari."""
        k = self._pkey(moves)
        if r in self.region_doubt.get((k, e), ()):
            return True
        L, _t = self.region_memo.get(("L", k, e), (None, False))
        if not L or len(L) == 1:
            return False

        def amari(x):
            return self.region_memo.get(("Aa3", self._pkey(moves + [x]), e - 1))

        return amari(r) is not False and any(amari(x) is not True for x in L if x != r)

    def region(self, ml: list, n: int) -> list:
        """The attack nodes of R, root first, level by level (displayed-line nodes first in each
        level): {path, ply, d, ref, C, onLine}.  ``ref`` is the displayed move on the displayed
        line, else the smallest correct move by the main-line key (it only names the node's own
        line; rule B counts every other mating check)."""
        cfg = self.cfg
        info = self.region_info
        nodes, seen = [], set()
        try:
            self._region_walk(ml, n, nodes, seen)
        except RegionCap:
            info["capped"] = True
            info["open"] += 1
            self.unknown("regionCap", [], None, {}, maxQuestions=cfg.region_max_questions)
        info["attackNodes"] = len(nodes)
        info["questions"] = self.region_questions
        return nodes

    def _region_walk(self, ml, n, nodes, seen):
        info = self.region_info
        level = [((), True, False)]
        p = 1
        while level and p <= n:
            d = n - p + 1
            nxt = []
            # a transposition reached both by a proven and by an undecided path is proven; its node keeps
            # a proven path as its representative (the displayed line's first, else the first proven one)
            rep = {}
            for path, on, und in level:
                k = (self._pkey(list(path)), d)
                cur = rep.get(k)
                if cur is None or (on and not cur[1]) or (not und and cur[2] and not cur[1]):
                    rep[k] = (path, on, und)
            for path, on, und in level:
                k = (self._pkey(list(path)), d)
                if k in seen:
                    continue
                seen.add(k)
                path, on, und = rep[k]
                path = list(path)
                und = und and not on
                if len(nodes) >= REGION_MAX_NODES:
                    info["capped"] = True
                    info["open"] += 1
                    continue
                cs = self.correct_moves(path, d)
                ref = ml[p - 1] if on else (min(cs, key=sf.main_line_key) if cs else None)
                if on and ref in self.c_open.get(k, ()):
                    cs = [*cs, ref]  # the settled displayed line proves this move independently
                elif on and cs is not None and ref not in cs:
                    self.findings.append({"kind": "mainMoveNotCorrect", "ply": p, "move": ml[p - 1]})
                nodes.append({"path": path, "ply": p, "d": d, "ref": ref, "C": cs, "onLine": on, "undecided": und})
                if not on:
                    info["offLineAttackNodes"] += 1
                if d == 1:
                    continue
                follow = list(cs or [])
                if on and ml[p - 1] not in follow:
                    follow.append(ml[p - 1])
                follow.sort(key=lambda m: (not (on and m == ml[p - 1]), sf.main_line_key(m)))
                for c in follow:
                    c_on = on and c == ml[p - 1]
                    dpath = path + [c]
                    reps = self.main_replies(dpath, d - 1)
                    info["defenseNodes"] += 1
                    reps = list(reps or [])
                    if c_on and p < n and ml[p] not in reps:
                        self.findings.append({"kind": "mainReplyNotInP", "ply": p + 1, "move": ml[p]})
                        reps.append(ml[p])
                    if len(reps) > 1:
                        info["tiedDefenses"] += 1
                    reps.sort(key=lambda r: (not (c_on and p < n and r == ml[p]), sf.main_line_key(r)))
                    for r in reps:
                        r_on = c_on and p < n and r == ml[p]
                        # membership of the child: undecided under an undecided node, or when r is in P only because
                        # a question was open
                        r_und = not r_on and (und or self.reply_undecided(dpath, d - 1, r))
                        nxt.append((tuple(dpath + [r]), r_on, r_und))
            level = nxt
            p += 2

    # -- 2. rule B -----------------------------------------------------------------------------
    def rule_b(self, ml: list, n: int) -> dict:
        self.rule_b_n = n                         # the gate's ply bound of rule_cap.effective_cap
        nodes = self.region(ml, n)
        self.region_nodes = nodes
        acc = {"checksAsked": 0, "relaxedNomate": 0, "realNomate": 0, "pawnDropMates": 0,
               "yozume": [], "unresolved": [], "realKnown": {}}
        for node in nodes:
            if node["d"] < 3:
                continue
            self._rule_b_node(node, acc)
        # a yozume under a node whose membership of R is undecided proves nothing: unresolved
        undecided = [y for y in acc["yozume"] if y.get("undecided")]
        if undecided:
            acc["yozume"] = [y for y in acc["yozume"] if not y.get("undecided")]
            acc["regionUndecided"] = len(undecided)
            for y in undecided:
                acc["unresolved"].append([y["ply"], y["move"], "regionUndecided"])
        acc["ply1"] = None
        if n == 1:
            # a mate in one has no node with 3 or more plies left: its other mating moves are judged here
            acc["ply1"] = self._ply1(ml, nodes, acc)
        self._yozume_lengths(acc["yozume"])
        self._recover_correct_moves(acc)
        acc["mergedTwins"] = self._merged_twins(acc) if n > 1 else []
        distant = self._distant_drops(ml, acc) if n > 1 else []
        acc["distantDrop"] = distant
        if self.region_info["open"]:
            acc["unresolved"].append(["region", None])
        acc["region"] = dict(self.region_info)
        return acc

    def _ply1(self, ml, nodes, acc):
        """A mate in one: the other mating moves (C of the root: every mate in one under the run's rule F) are a
        non-limitation, not yozume, iff every mating move uses the same piece -- board moves from one
        square (any destination, either promotion), or drops of one piece type (a drop and a board move are two
        pieces).  Otherwise each other mating move is a same-length yozume at the root: first_move_not_unique.
        Returns {mates, samePiece}."""
        root = nodes[0] if nodes else None
        if root is None or root["C"] is None:
            acc["unresolved"].append([1, None])
            return None
        c = ml[0]
        mates = sorted(set(root["C"]) | {c}, key=sf.main_line_key)
        same = same_piece(mates)
        if not same:
            for w in mates:
                if w == c:
                    continue
                acc["yozume"].append({"ply": 1, "move": w, "mainMove": c, "d": 1, "twin": sf.is_twin(w, c),
                                      "path": [], "onLine": True, "knownSame": True})
        return {"mates": mates, "samePiece": same}

    def _rule_b_node(self, node, acc):
        cfg = self.cfg
        p, d, prefix, c, on = node["ply"], node["d"], node["path"], node["ref"], node["onLine"]
        pk = self._pkey(prefix)
        root = not prefix
        a = self.ask("ruleB", prefix, "verdict", multipv="all", ufz="allow", rulef=RULEF_VERDICT,
                     nodes=cfg.rule_b_nodes(root))
        fnodes = cfg.nodes
        settled = False                          # a yozume of this node is confirmed

        def confirm(y):
            """Whether the node is settled: a yozume that no exception can lift is confirmed.  The node's checks
            still to be asked again are then skipped (its correct moves are all listed first).  Confirmed: below the
            root a mate (any length) by a move that is neither a drop (遠打の非限定)
            nor the main move's promotion twin (merged twin), or any known-longer mate; at the root only a
            known-longer mate (and the root is read whole: first_move_not_unique comes from it alone).  Never a
            yozume of a node whose membership of R is undecided."""
            if y.get("undecided") or (c is None and not y.get("knownLonger")):
                return False
            plain = y["move"][1:2] != "*" and not y["twin"]
            return bool(y.get("knownLonger")) or (not root and plain)

        if a.get("verdict") == "error" or a.get("watchdog"):
            self.unknown("ruleB", prefix, None, a, ufz="allow", multipv="all", rulef=RULEF_VERDICT)
            acc["unresolved"].append([p, None])
            return
        lst = listing(a)
        st_c = lst.get(c, ("absent", None))[0] if c else "absent"
        if c and st_c != "mate":
            self.findings.append({"kind": "mainMoveNotRelaxedMate", "ply": p, "move": c, "state": st_c,
                                  **({} if on else {"path": prefix})})
        cs = node["C"]
        for w in sorted(lst):
            if w == c:
                continue
            st, e = lst[w]
            acc["checksAsked"] += 1
            if st == "nomate":
                acc["relaxedNomate"] += 1
                acc["realKnown"][(pk, w)] = ("nomate", None)
                continue
            if st != "mate":
                self.unknown("ruleB", prefix, w, e or a, ufz="forbid", rulef=RULEF_VERDICT, relaxed=st,
                             nodes=cfg.rule_b_nodes(root))
                acc["unresolved"].append([p, w])
                continue
            if w.startswith("P*") and e.get("mateLen") == 1:
                acc["pawnDropMates"] += 1        # 打ち歩詰め: no move under the real rule
                acc["realKnown"][(pk, w)] = ("illegal", None)
                continue
            y = {"ply": p, "move": w, "mainMove": c, "d": d, "twin": bool(c) and sf.is_twin(w, c),
                 "path": prefix, "onLine": on}
            if node.get("undecided"):
                y["undecided"] = True
            c_open = cs is None or w in self.c_open.get((pk, d), ())
            if cs is not None and w in cs:
                acc["yozume"].append(y)          # a correct move: a real mate at the node's length
                acc["realKnown"][(pk, w)] = ("mate", d)
                y["knownSame"] = True
                settled = settled or confirm(y)
                continue
            if settled and not root:
                acc["unresolved"].append([p, w, "skipped"])
                continue
            r = self.ask("ruleBReal", prefix + [w], "verdict", rulef=RULEF_VERDICT, nodes=fnodes)
            rv = r.get("verdict")
            if rv == "nomate" and refuted(r):
                acc["realNomate"] += 1
                acc["realKnown"][(pk, w)] = ("nomate", None)
            elif rv == "mate":
                # The real-rule mate makes w yozume at any length.  Its length is KH's PV length; the cap is
                # max(45, n) plies from the diagram (rule_cap) and bounds only the question that measures the length
                total = (1 + int(r["mateLen"])) if (r.get("pvComplete") and "mateLen" in r) else None
                line = [w] + list(r.get("pv") or []) if total is not None else None
                minimal = bool(r.get("mateLenMinimal"))
                # w is not in C(n): a PV at or below the node's distance is no bound (the PV's defence
                # need not be the longest, and RULEF_VERDICT may not be the run's rule F)
                short = total is not None and total <= d and cs is not None
                k = self.rule_b_n - d                    # = len(prefix) in R
                cap_left = rule_cap.effective_cap(self.rule_b_n) - k     # plies from this node, w included
                if total is None or total > cap_left or short:
                    # only then a bounded question, for the length: is there a mate within the cap?
                    # the cap counts rule-F plies: asked under the run's rule F (under rulef=0 the
                    # futile drops lengthen the bounded search and it can run out of budget)
                    bound = rule_cap.bound_after_check(self.rule_b_n, k)
                    b = self.ask("yozumeCap", prefix + [w], "verdict", maxlen=bound, rulef=cfg.rulef, nodes=fnodes)
                    bv = b.get("verdict")
                    if bv == "mate" and b.get("pvComplete") and "mateLen" in b:
                        total = 1 + int(b["mateLen"])
                        line = [w] + list(b.get("pv") or [])
                        minimal = bool(b.get("mateLenMinimal"))
                    else:
                        # still yozume (the real-rule mate stands); only its length is unknown: notWithin (longer
                        # than the cap: beyondCap), or a budget-out / a PV KH did not complete (lengthUnmeasured)
                        # a notWithin is decided only through refuted(); a cut-off one never makes the yozume
                        # knownLonger
                        decided = bv == "notWithin" and refuted(b)
                        total, line, minimal = None, None, False
                        if decided and bound >= d - 1:
                            y["knownLonger"] = True      # no mate within the cap, which reaches past d: longer
                if total is None:
                    y["lowerOnly"] = True                # matePlyMax null: longer than the node, length unknown
                    total = d + 2
                if total <= d and not c_open:
                    # still not longer than C(n) allows: only "longer than d" is known
                    self.findings.append({"kind": "pvNotUpperBound", "ply": p, "move": w, "path": prefix,
                                          "pvLen": total, "d": d})
                    total, line, minimal = d + 2, None, False
                    y["lowerOnly"] = True
                y.update(pvLen=total, pvLine=line, pvMinimal=minimal)
                acc["yozume"].append(y)
                acc["realKnown"][(pk, w)] = ("mate", None)
                if cs is not None and not c_open:
                    y["knownLonger"] = True      # C(n)'s listing decided w (not a mate within d) and w is not in it
                settled = settled or confirm(y)
            else:
                self.unknown("ruleB", prefix, w, r, ufz="forbid", rulef=RULEF_VERDICT, relaxed="mate")
                acc["unresolved"].append([p, w])

    def _recover_correct_moves(self, acc):
        """Use bounded same-length proofs to complete each node before testing exceptions.
        A node without a reference needs one correct move for itself, even off the displayed line."""
        nodes = {tuple(nd["path"]): nd for nd in self.region_nodes}
        for y in acc["yozume"]:
            if y["kind"] != "sameLength":
                continue
            nd = nodes[tuple(y["path"])]
            if nd["C"] is None and nd["ref"]:
                nd["C"] = [nd["ref"]]
            if y["move"] not in (nd["C"] or ()):
                nd["C"] = list(nd["C"] or []) + [y["move"]]
        for nd in nodes.values():
            if nd["ref"] is None and nd["C"]:
                nd["ref"] = min(nd["C"], key=sf.main_line_key)

        keep = []
        for y in acc["yozume"]:
            nd = nodes[tuple(y["path"])]
            c, w = nd["ref"], y["move"]
            if w == c:
                continue
            if c and y["mainMove"] is None:
                y.update(mainMove=c, twin=sf.is_twin(w, c))
            if y["kind"] == "longer?" and (not c or y["twin"] or self._distant_branch(nd["path"], [c, w])):
                acc["unresolved"].append([y["ply"], w, "exceptionOpen"])
                acc["exceptionOpen"] = acc.get("exceptionOpen", 0) + 1
                continue
            keep.append(y)
        acc["yozume"] = keep

    def _merged_twins(self, acc) -> list:
        """The merged promotion twin (rule B): a node whose correct moves are exactly a
        board move and its promotion twin counts as one correct move when P(m) == P(m+) as USI sets, the
        set is not empty, and every reply of it captures the moved piece on its destination square.  Read
        from the region's own C(n) and P (memoized; no new question unless the region was capped).  Marks
        the twin ``mergedTwin`` True (exempt) or False (yozume); an undecidable one goes to unresolved."""
        nodes = {(nd["ply"], tuple(nd["path"])): nd for nd in self.region_nodes}
        out = []
        for y in acc["yozume"]:
            if not (y["twin"] and y["kind"] == "sameLength"):
                continue
            nd = nodes.get((y["ply"], tuple(y["path"])))
            m = twin_merges(self, nd, y["move"]) if nd is not None else None
            if m is None:
                y["twinOpen"] = True
                acc["unresolved"].append([y["ply"], y["move"]])
                self.unknown("mergedTwin", y["path"], y["move"], None, rulef=self.cfg.rulef)
                continue
            y["mergedTwin"] = m
            if m:
                item = {"ply": y["ply"], "moves": sorted([nd["ref"], y["move"]], key=sf.main_line_key),
                        "replies": sorted(self.main_replies(nd["path"] + [nd["ref"]], nd["d"] - 1))}
                if not y.get("onLine", True):
                    item["path"] = list(y["path"])
                out.append(item)
        return out

    def _yozume_lengths(self, yozume):
        """Kind (same length / longer) and length of every yozume check.  The length is
        the one KH's PV already gave (an upper bound)."""
        cfg = self.cfg
        for y in yozume:
            w, d = y["move"], y["d"]
            prefix = y["path"] + [w]
            y.update(matePlyMax=None, lenMinimal=False, line=None, kind=None, lenKind=None)
            if y.get("knownSame"):
                y.update(matePlyMax=d, lenMinimal=True)          # in C(n): exactly the node's distance
            elif y.get("pvLen") is not None:
                y.update(matePlyMax=y["pvLen"], lenMinimal=bool(y.get("pvMinimal")) or y["pvLen"] <= d,
                         line=y.get("pvLine"))
                if y["pvLen"] <= d:
                    y["kind"] = "sameLength"                    # a mate within d is a correct move
            for key in ("pvLen", "pvLine", "pvMinimal"):
                y.pop(key, None)
            if y["kind"] is None and y.pop("knownSame", False):
                y["kind"] = "sameLength"
            if y["kind"] is None and y.pop("knownLonger", False):
                y["kind"] = "longer"
            y.pop("knownSame", None)
            y.pop("knownLonger", None)
            if y.pop("lowerOnly", False):
                y["matePlyMax"] = None                   # longer than d; no length known
                y["lenKind"] = "longerThanNode"
            elif y["matePlyMax"] is not None:
                y["lenKind"] = "minimal" if y["lenMinimal"] else "upperBound"
            if y["kind"] is None:
                b = self.ask("yozumeKind", prefix, "verdict", maxlen=d - 1, rulef=cfg.rulef)
                if b.get("verdict") == "mate":
                    y["kind"] = "sameLength"
                elif b.get("verdict") == "notWithin" and refuted(b):
                    y["kind"] = "longer"
                else:
                    y["kind"] = "longer?"        # a mate (any length), its kind not settled
                    self.unknown("yozumeKind", y["path"], w, b, ufz="forbid", maxlen=d, rulef=cfg.rulef)

    def _node_line_keys(self, ml, node):
        """Position keys by move number along the node's own line: the path, then the displayed
        move's continuation (the main line on the displayed line, else KH's canonical PV)."""
        path, ref = node["path"], node["ref"]
        if node["onLine"]:
            line = list(ml)
        else:
            a = self.ask("distantDropLine", path + [ref], "length", pv="canonical", rulef=self.cfg.rulef)
            if not designated(a):
                self.unknown("distantDropLine", list(path), ref, a, ufz="forbid", rulef=self.cfg.rulef,
                             pv="canonical")
                return None
            line = path + [ref] + list(a["pv"])
        pos = [sf.Pos.parse(self.row.sfen)]
        try:
            for mv in line:
                pos.append(pos[-1].play(mv))
        except (ValueError, KeyError, IndexError):
            self.unknown("distantDropLine", list(path), ref, None, ufz="forbid", rulef=self.cfg.rulef,
                         pv="canonical")
            return None
        return [x.key() for x in pos]

    def _distant_branch(self, path, drops):
        """The branch position when the drops are distant drops of one piece on one open line, else None."""
        piece = drops[0][0]
        if not all(m[:2] == piece + "*" for m in drops):
            return None
        branch = sf.play_line(self.row.sfen, list(path))
        king = branch.king("w" if branch.side == "b" else "b")
        squares = [(int(m[2]), ord(m[3]) - 96) for m in drops]
        if king is None or not _one_open_line(branch, king, squares) or not _slides_toward(
                piece, branch.side, king, squares[0]):
            return None
        return branch

    def _distant_drops(self, ml, acc) -> list:
        """遠打の非限定 (the distant-drop exception): at an attack node of R
        (3 or more plies left) the correct moves count as one when all of them are drops of the same
        piece type on one line toward the defender's king, each with the squares between it and the
        king empty, and the line of every non-displayed drop (KH's canonical PV from its child) rejoins
        the node's own line by transposition (the same position at the same move number) at or
        before the mate.  ``mergesIn`` is recorded for information only.
        The exempt items get ``distantDrop: True``; a same-line drop that mates longer stays yozume.  The
        dropped piece must attack the king along the line (rook orthogonal, bishop diagonal, lance forward on
        its file).  A node whose rejoin cannot be decided (a line KH did not give) marks its
        drops ``ddOpen`` and goes to ``unresolved``: the row is unknown unless another yozume decides
        it; a drop proven not to rejoin settles the node as yozume first."""
        cfg = self.cfg
        yozume = acc["yozume"]
        out = []
        by_node = {}
        for y in yozume:
            if y["kind"] == "sameLength" and not y["twin"]:
                by_node.setdefault((y["ply"], tuple(y["path"])), []).append(y)
        nodes = {(nd["ply"], tuple(nd["path"])): nd for nd in self.region_nodes}
        for (p, path), alts in sorted(by_node.items()):
            node = nodes[(p, path)]
            c = node["ref"]
            drops = [c] + [y["move"] for y in alts]
            branch = self._distant_branch(path, drops)
            if branch is None:
                continue
            keys = self._node_line_keys(ml, node)
            merges, ok, open_ = [], True, keys is None
            for y in ([] if keys is None else alts):
                # the drop's designated line: KH's canonical PV from its child, built and proven minimal (a
                # PV that rule B's question gave is not the designated line)
                a = self.ask("distantDropLine", list(path) + [y["move"]], "length", pv="canonical",
                             rulef=cfg.rulef)
                if not designated(a):
                    open_ = True
                    self.unknown("distantDropLine", list(path), y["move"], a, ufz="forbid", rulef=cfg.rulef,
                                 pv="canonical")
                    continue
                # the line stands on the node's
                # own line at the same move number at ANY ply, not only where it first touches that line
                q = same_number_join(keys, p, branch, [y["move"]] + list(a["pv"]))
                if q is None:
                    ok = False                       # proven: this drop does not rejoin, the node is yozume
                    break
                merges.append(q - p)
            if not ok:
                continue
            if open_:
                for y in alts:
                    y["ddOpen"] = True
                    acc["unresolved"].append([p, y["move"]])
                continue
            for y in alts:
                y["distantDrop"] = True
            item = {"ply": p, "drops": sorted(drops), "displayed": c, "mergesIn": merges}
            if not node["onLine"]:
                item["path"] = list(path)
            out.append(item)
        return out

    # -- 3. uchifuzume -------------------------------------------------------------------------
    def uchifuzume(self, n: int, real_known: dict) -> dict:
        """The single shortest route over the attack nodes of R.  At a node (ply
        ``p``, ``d`` plies left) a check ``w`` is a route candidate when relaxed_len(w) < real_len(w)
        (real_len = d for a correct move, infinity when ``w`` does not mate under the real rule) and
        ``p - 1 + relaxed_len(w) <= matePly``.  Shortest total first, then the node nearer the root,
        then R's order (displayed line first), then USI order.  Each node asks one
        ``ufz=allow multipv=all`` listing bounded by ``maxlen`` = what could still beat the best so
        far, and only its mates are examined (their lengths come shortened from the length engine)."""
        cfg = self.cfg
        best = None
        unresolved = []
        visited = []
        for node in self.region_nodes:
            p, d, prefix, c, on = node["ply"], node["d"], node["path"], node["ref"], node["onLine"]
            bound_total = n if best is None else best["length"] - 2
            L = bound_total - (p - 1)
            if L < 1:
                break                             # nodes come by ply: no later node can beat it
            pk = self._pkey(prefix)
            cs = set(node["C"] or []) | ({c} if c else set())
            a = self.ask("ufzFilter", prefix, "length", multipv="all", ufz="allow", maxlen=L, rulef=cfg.rulef)
            visited.append([p, L] if on else [p, L, " ".join(prefix)])
            if a.get("verdict") == "error" or a.get("watchdog"):
                self.unknown("ufzFilter", prefix, None, a, ufz="allow", multipv="all", maxlen=L, rulef=cfg.rulef)
                unresolved.append([p, None])
                continue
            lst = listing(a)
            for w in sorted(lst):
                st, e = lst[w]
                if st in ("unknown", "unsearched", "error"):
                    self.unknown("ufzFilter", prefix, w, e or a, ufz="allow", maxlen=L, rulef=cfg.rulef)
                    unresolved.append([p, w])
                    continue
                if st != "mate":
                    continue
                if not e.get("lenMinimal") or "mateLen" not in e:
                    self.unknown("ufzLength", prefix, w, e, ufz="allow", maxlen=L, rulef=cfg.rulef)
                    unresolved.append([p, w])
                    continue
                ell = int(e["mateLen"])
                total = p - 1 + ell
                if best is not None and total >= best["length"]:
                    continue
                if w in cs:
                    cand, kind = ell < d, "dakai"
                elif w.startswith("P*") and ell == 1:
                    cand, kind = True, "dakai"          # the pawn drop that would mate here
                elif ell == 1:
                    cand, kind = False, "kaihi"         # a mate in one is a real mate in one
                else:
                    kind = "kaihi"
                    known, real_len = real_known.get((pk, w), (None, None))
                    if known in ("nomate", "illegal"):
                        cand = True
                    elif known == "mate" and real_len is not None:
                        cand = ell < real_len
                    else:
                        b = self.ask("ufzReal", prefix + [w], "verdict", maxlen=ell - 1, rulef=cfg.rulef)
                        if b.get("verdict") == "mate":
                            cand = False
                        elif b.get("verdict") == "notWithin" and refuted(b):
                            cand = True
                        else:
                            self.unknown("ufzReal", prefix, w, b, ufz="forbid", maxlen=ell, rulef=cfg.rulef)
                            unresolved.append([p, w])
                            continue
                if cand:
                    best = {"length": total, "gap": n - total, "ply": p, "move": w, "mainMove": c, "kind": kind,
                            "relaxedLen": ell, "pv": list(e.get("pv") or []),
                            "endsPawnDrop": bool(e.get("endsPawnDrop"))}
                    if not on:
                        best["path"] = list(prefix)
        # an unresolved question matters only if it could still beat the route found
        # (a check at ply p cannot make a route shorter than p plies)
        open_ = [u for u in unresolved if best is None or u[0] <= best["length"]]
        if self.region_info["open"]:
            open_.append(["region", None])
        return {"version": "kh-2", "scope": "region", "matePly": n,
                "has": (best is not None) if not open_ else (True if best else None),
                "route": best, "complete": not open_, "unresolved": unresolved, "visited": visited}

    # -- 4. rule C -----------------------------------------------------------------------------
    def rule_c(self, ml: list) -> dict:
        try:
            end = sf.play_line(self.row.sfen, ml)
        except (ValueError, KeyError, IndexError) as e:
            self.findings.append({"kind": "mainLineUnplayable", "error": str(e)})
            return {"leftoverHand": None, "hand": None, "komaAmari": None}
        attacker = sf.Pos.parse(self.row.sfen).side
        h = end.hand_of(attacker)
        left = sum(h.values())
        return {"leftoverHand": left, "hand": end.hand_text(attacker), "komaAmari": left > 0}

    # -- 8. the solution graph (sound rows; KH fork tsume/graph) --------------------------------
    def solution_graph(self, ml: list, n: int, rb: dict | None) -> dict:
        """The record's ``solution`` of a sound row: one ``"graph": true`` question on the row's diagram (rulef 1,
        ``pv=canonical``, ``post=MinLength``), checked and completed here.

        Returns ``{"solution": ..., "info": {...}}`` or ``{"error": <why>, "info": {...}}``.  Errors: KH's own
        ``graphError`` (``budget``, ``nodeCap``, ``inconsistent``, ``mainLineMismatch``...), ``mainLine`` (the
        answer's line or length is not the row's), ``sfen`` (the graph's root is another diagram),
        ``coverage`` (``defenseCoverageVerified`` not true), ``graphFacts`` (the graph cannot be read),
        ``ruleB`` (the graph's rule B disagrees with this module's: :func:`graph_rule_b_problems`), ``hang`` /
        ``restart`` (the question's process was killed or restarted).  The question is counted in the row's
        stats (purpose ``graph``, ``graphNodes`` beside) but never stops the row: the verdict is settled."""
        info = {}
        try:
            a = self.ask("graph", [], "length", row_budget=False, pv="canonical", rulef=1, graph=True)
        except RowHang:
            return {"error": "hang", "info": info}
        except (RowRestart, EngineError):
            return {"error": "restart", "info": info}
        gn = int(a.get("graphNodes") or 0)
        bp = self.stats["byPurpose"]["graph"]
        bp["graphNodes"] = bp.get("graphNodes", 0) + gn
        info = {"nodes": int(a.get("nodes") or 0), "pvNodes": int(a.get("pvNodes") or 0), "graphNodes": gn,
                "graphSize": a.get("graphSize")}
        if a.get("graphError"):
            return {"error": a["graphError"], "info": info}
        sol = a.get("solution")
        if not isinstance(sol, dict):
            return {"error": "noSolution", "info": info}
        if a.get("verdict") != "mate" or list(a.get("pv") or []) != list(ml) or a.get("mateLen") != n \
                or sol.get("matePly") != n:
            self.findings.append({"kind": "graphMainLine", "khLen": a.get("mateLen"), "pv": a.get("pv")})
            return {"error": "mainLine", "info": info}
        g = sol.get("graph") or {}
        root = (g.get("nodes") or {}).get(g.get("root")) or {}
        try:
            same = sf.Pos.parse(root["sfen"]).key() == sf.Pos.parse(self.row.sfen).key()
        except (KeyError, ValueError, IndexError, TypeError):
            same = False
        if not same:
            return {"error": "sfen", "info": info}
        if sol.get("defenseCoverageVerified") is not True:
            return {"error": "coverage", "info": info}
        try:
            facts = sfacts.region_facts(g)
        except (sfacts.GraphError, KeyError, ValueError, IndexError, TypeError) as e:
            self.findings.append({"kind": "graphFacts", "error": str(e)[:200]})
            return {"error": "graphFacts", "info": info}
        problems = graph_rule_b_problems(facts, rb, n)
        if problems:
            self.findings.append({"kind": "graphRuleB", "problems": problems})
            return {"error": "ruleB", "info": info}
        return {"solution": sfacts.with_rule_b_facts(sol, facts), "info": info}

    # -- 7. rule G -------------------------------------------------------------------------------
    def rule_g(self, ml: list, n: int) -> dict:
        """Rule G on the solution tree at the proven length ``n`` (:class:`rule_g.RuleG`)."""
        return rg.RuleG(self, ml, n).run()

    def run(self) -> dict:
        ml, n, problem = self.main_line()
        out = {"mainLine": ml, "len": n, "problem": problem}
        if problem is not None or n not in self.row.accept:
            return out                                    # a length nobody asked for: not judged further
        self.row.mate_ply = n
        rb = out["ruleB"] = self.rule_b(ml, n)
        out["ufz"] = self.uchifuzume(n, rb["realKnown"])
        out["ruleC"] = self.rule_c(ml)
        out["ruleG"] = self.rule_g(ml, n)
        return out


def graph_rule_b_problems(facts: dict, rb: dict | None, n: int) -> list:
    """Where the graph's rule B (``solution_facts.region_facts``, read from the graph) and this module's (``rb``, from
    its own KH questions) disagree on a row found sound; [] when they agree.  Checked: no yozume node below
    the root and one correct move at the root (or the root's exception), the number of merged promotion twins
    (``capturedPromoAltNodes`` = ``mergedTwins``), and the distant drops item by item (ply, drops,
    displayed drop, mergesIn)."""
    out = []
    if facts["yozumeNodes"]:
        out.append("yozumeNodes:%d" % facts["yozumeNodes"])
    if not facts["rootCorrect"] or (len(facts["rootCorrect"]) > 1 and not facts["rootCountsAsOne"]):
        out.append("rootCorrect:%d" % len(facts["rootCorrect"]))
    if facts.get("rootDistance") != n:
        out.append("rootDistance:%s!=%d" % (facts.get("rootDistance"), n))
    if rb is None:
        out.append("noRuleB")
        return out
    twins = len(rb.get("mergedTwins") or [])
    if facts["capturedPromoAltNodes"] != twins:
        out.append("capturedPromoAltNodes:%d!=%d" % (facts["capturedPromoAltNodes"], twins))
    mine = sorted(({"ply": d["ply"], "drops": sorted(d["drops"]), "displayed": d["displayed"],
                    "mergesIn": list(d["mergesIn"])} for d in rb.get("distantDrop") or []),
                  key=lambda d: (d["ply"], d["drops"], d["mergesIn"]))
    if facts["distantDrops"] != mine:
        out.append("distantDrops:%d!=%d" % (len(facts["distantDrops"]), len(mine)))
    return out


def _line_checker(pos: sf.Pos, king, q):
    """The square of the piece beyond ``q`` on the line from ``king`` through ``q`` (every square
    between the king and that piece empty): the sliding checker an interposition drop on ``q``
    blocks.  None when ``q`` is not on a line from the king or nothing stands beyond it."""
    if king is None:
        return None
    dx, dy = q[0] - king[0], q[1] - king[1]
    if (dx, dy) == (0, 0) or not (dx == 0 or dy == 0 or abs(dx) == abs(dy)):
        return None
    sx, sy = (dx > 0) - (dx < 0), (dy > 0) - (dy < 0)
    x, y = king[0] + sx, king[1] + sy
    while 1 <= x <= 9 and 1 <= y <= 9:
        if (x, y) in pos.board:
            return (x, y) if (x, y) != q else None
        x, y = x + sx, y + sy
    return None


def _slides_toward(piece: str, side: str, king, square) -> bool:
    """Whether a ``piece`` (R, B or L) of ``side`` dropped on ``square`` attacks ``king`` along that line: a rook
    orthogonally, a bishop diagonally, a lance forward on the king's file (black's lance below the king, white's
    above).  Other pieces are not sliders."""
    dx, dy = square[0] - king[0], square[1] - king[1]
    if piece == "R":
        return (dx == 0) != (dy == 0)
    if piece == "B":
        return dx != 0 and abs(dx) == abs(dy)
    if piece == "L":
        return dx == 0 and (dy > 0 if side == "b" else dy < 0)
    return False


def _one_open_line(pos: sf.Pos, king, squares) -> bool:
    """All ``squares`` lie on one line (rank, file or diagonal) from ``king``, on the same side of
    it, each with every square between it and the king empty."""
    dirs = set()
    for f, r in squares:
        dx, dy = f - king[0], r - king[1]
        if (dx, dy) == (0, 0) or not (dx == 0 or dy == 0 or abs(dx) == abs(dy)):
            return False
        sx, sy = (dx > 0) - (dx < 0), (dy > 0) - (dy < 0)
        dirs.add((sx, sy))
        x, y = king[0] + sx, king[1] + sy
        while (x, y) != (f, r):
            if (x, y) in pos.board:
                return False
            x, y = x + sx, y + sy
    return len(dirs) == 1


def twin_merges(judge: "RowJudge", node: dict, w: str):
    """True / False: the node's correct moves are the twins ``ref`` / ``w`` and they merge (rule B);
    None: undecidable (C(n) or a P set could not be read, or the answer rests on a reply whose membership of P is
    undecided)."""
    cs, c, d = node["C"], node["ref"], node["d"]
    if cs is None or c is None:
        return None
    if set(cs) != {c, w} or not sf.is_twin(c, w):
        return False                     # a third correct move, or not a twin pair: both stay correct moves
    try:
        p1 = judge.main_replies(node["path"] + [c], d - 1)
        p2 = judge.main_replies(node["path"] + [w], d - 1)
    except RegionCap:
        return None
    if p1 is None or p2 is None:
        return None
    dest = c[2:4]
    merged = bool(p1) and set(p1) == set(p2) and all(r[1] != "*" and r[2:4] == dest for r in p1)
    # P sets read with an open question are supersets of uncertain members; their
    # verdict stands only when it does not rest on an undecided member
    und1 = {r for r in p1 if judge.reply_undecided(node["path"] + [c], d - 1, r)}
    und2 = {r for r in p2 if judge.reply_undecided(node["path"] + [w], d - 1, r)}
    if not und1 and not und2:
        return merged
    sure1, sure2 = set(p1) - und1, set(p2) - und2
    # proven not to merge: a proven member that is a drop or does not capture on the destination, or a proven
    # member of one side that is not even a longest reply of the other (L is complete: a superset of the true L)
    if any(r[1] == "*" or r[2:4] != dest for r in sure1 | sure2):
        return False
    L1 = judge.region_memo.get(("L", judge._pkey(node["path"] + [c]), d - 1), (None, False))[0]
    L2 = judge.region_memo.get(("L", judge._pkey(node["path"] + [w]), d - 1), (None, False))[0]
    if (L2 is not None and sure1 - set(L2)) or (L1 is not None and sure2 - set(L1)):
        return False
    return None


def same_piece(moves: list) -> bool:
    """Every move uses the same piece: board moves from one square (any destination, either promotion), or drops
    of one piece type.  A drop and a board move are two pieces (a gold in hand is not the gold on the board)."""
    def piece(m):
        return ("drop", m[0]) if m[1:2] == "*" else ("board", m[:2])
    return len({piece(m) for m in moves}) <= 1


def same_number_join(line_keys: list, branch_ply: int, start: sf.Pos, line: list):
    """The first move number q (>= ``branch_ply``) at which ``line``, played from the branch position, stands on
    ``line_keys[q]`` (the node's own line's position after move q): the same position at the same move number,
    looked for at every ply of the line, or None."""
    pos = start
    for j, mv in enumerate(line):
        try:
            pos = pos.play(mv)
        except (ValueError, KeyError, IndexError):
            return None
        q = branch_ply + j
        if q < len(line_keys) and pos.key() == line_keys[q]:
            return q
    return None


def designated(a: dict) -> bool:
    """A ``pv=canonical`` answer that is the designated line: a mate, the PV complete and built canonically,
    the length proven minimal."""
    return (a.get("verdict") == "mate" and bool(a.get("pvComplete")) and bool(a.get("pvCanonical"))
            and bool(a.get("mateLenMinimal")) and "mateLen" in a)

# ---- the record ------------------------------------------------------------------------------

def order(reasons) -> list:
    return sorted(set(reasons), key=lambda r: (REASON_ORDER.index(r) if r in REASON_ORDER else 99, r))


def status_of(reasons) -> str:
    rs = set(reasons)
    if rs & INVALID:
        return "invalid"
    if rs & SEARCH and not rs - SEARCH:
        return "unknown"
    if rs & NO_MATE:
        return "nomate"
    if rs & RULE_B:
        return "yozume"
    return "defect" if rs else "sound"


def alternative_mates(rb: dict) -> list:
    """The alternative mates that count against the diagram: the exceptions and the undecided ones aside."""
    return [y for y in rb["yozume"]
            if not (y.get("distantDrop") or y.get("ddOpen") or y.get("mergedTwin") or y.get("twinOpen"))]


def reasons_of(row: Row, res: dict) -> list:
    out = []
    if res.get("problem"):
        out.append(res["problem"])
    elif res.get("len") is not None and res["len"] != row.mate_ply:
        out.append("target_mate_ply_changed")
    rb = res.get("ruleB")
    if rb is not None:
        own = alternative_mates(rb)
        for y in own:
            out.append("first_move_not_unique" if (y["ply"] == 1 and y["kind"] == "sameLength")
                       else "yozume_in_main_line")
        if not own and rb["unresolved"]:
            out.append("rule_b_budget_exhausted")
    if (res.get("ruleC") or {}).get("komaAmari"):
        out.append("koma_amari")
    out.extend((res.get("ruleG") or {}).get("reasons") or [])
    return order(out)


def build_record(row: Row, res: dict, judge: RowJudge) -> dict:
    """The record of one diagram.  ``status``: ``sound`` / ``yozume`` / ``defect`` / ``nomate`` (no mate, or not at
    an accepted length: ``len`` is the proven one) / ``unknown`` (a budget ran out) / ``invalid``."""
    reasons = reasons_of(row, res)
    rb = res.get("ruleB")
    block = None
    if rb is not None:
        block = {"yozume": [dict({"ply": y["ply"], "move": y["move"], "kind": y["kind"],
                                  "matePlyMax": y["matePlyMax"], "lenMinimal": y["lenMinimal"],
                                  "twin": y["twin"], "distantDrop": bool(y.get("distantDrop")),
                                  "mergedTwin": bool(y.get("mergedTwin"))},
                                 **({} if y.get("onLine", True) else {"path": y["path"]})) for y in rb["yozume"]],
                 "checksAsked": rb["checksAsked"], "mergedTwins": rb["mergedTwins"], "distantDrop": rb["distantDrop"],
                 "unresolved": rb["unresolved"], "region": rb["region"]}
    graph = res.get("graph") or {}
    status = status_of(reasons)
    return {"id": row.row_id, "sfen": row.sfen, "matePly": int(row.raw["matePly"]), "accept": list(row.accept),
            "status": status, "reasons": reasons, "len": res.get("len"),
            "mainLine": list(res["mainLine"]) if res.get("mainLine") and not res.get("problem") else None,
            "ruleB": block, "ruleC": res.get("ruleC"), "ruleG": res.get("ruleG"), "uchifuzume": res.get("ufz"),
            "solution": graph.get("solution") if status == "sound" else None, "graphError": graph.get("error"),
            "minimality": None, "findings": judge.findings, "unknowns": judge.unknowns, "stats": judge.stats}


def invalid_reasons(sfen_text: str) -> list:
    pos = sf.Pos.parse(sfen_text)
    att = pos.side
    king = pos.king("w" if att == "b" else "b")
    if pos.king(att) is not None:
        return ["attacker_king_present"]
    if king is None:
        return ["defender_king"]
    return ["defender_already_checked"] if rg.attacked(pos, king, att) else []


def judge_row(worker: Worker, obj: dict) -> dict:
    """The record of one input line (:func:`row_of`), without rule D."""
    row = row_of(obj)
    bad = invalid_reasons(row.sfen)
    if bad:
        return build_record(row, {"problem": bad[0]}, RowJudge(worker, row))
    for attempt in (0, 1):
        j = RowJudge(worker, row)
        try:
            res = j.run()
            break
        except RowRestart:
            if attempt:
                raise EngineError("engine restarted twice in one row: %r" % (row.row_id,)) from None
        except RowBudget:
            res = {"problem": "solver_budget_exhausted"}
            break
    if not reasons_of(row, res):
        res["graph"] = j.solution_graph(res["mainLine"], res["len"], res["ruleB"])     # the verdict is settled
    return build_record(row, res, j)
