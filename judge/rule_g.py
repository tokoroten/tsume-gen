# Copyright (c) 2026 tokoroten
# SPDX-License-Identifier: MIT
"""Rule G (無駄駒: no board piece without a part in the solution) judged from KomoringHeights' answers.  KH does the
searching, this module only asks KH questions and applies the rule, the same one as ``solver/src/inert.rs``.

The solution tree **T** at the proven mate length ``n`` (the main line's length): at an ATTACK node of
distance ``d`` its correct moves C (the checks whose child mates within ``d`` under rule F classical, one
``multipv=all maxlen=d`` listing, the region walk's own question), at a DEFENCE node of distance ``e`` every
reply KH lists (``listMoves``; rule F2's futile drops are not replies) that rule F1 does not flag useless,
each followed at its child's exact distance (``e - 1`` when the child does not mate within ``e - 3``, else
KH's proven rule-F length).  Rule F1 at a node with interposition drops and other replies (one sliding
checker): a drop is useless when the checker's capture on the drop square (either form that is a legal
check) leads to a position mating within ``dist_other`` = 1 + the longest non-drop reply (the judge's
``_f1_filter`` reads the same questions for L(m)).

A board piece (not a king) is **active** when one of these holds; piece identity follows the piece from its
root square through moves and captures:

* (a) it moves, captures or is captured on an edge of T;
* (b) at a node of T it attacks the defender king's square or a square next to it (with that node's
  blockers), or, a defender piece, it stands next to the king;
* (c) at a node of T it is the single blocker between an attacker slider and that zone;
* (d) at an attack node N of T (distance ``d``), for a legal check ``m`` of N that is not correct, a reply
  ``r`` that refutes ``m`` within ``d`` moves it (a defender piece) or captures it (an attacker piece).  A
  drop moves and captures no board piece, so only board replies are asked: ``r`` refutes ``m`` when the
  position after ``m``, ``r`` does not mate within ``d - 2`` (rule F classical; at ``d = 1`` every such reply
  refutes).  Asked only for replies that move or capture a piece (a)-(c) left inert;
* (e) at an attack node N of T (distance ``d``, ``k = n - d``: matePly minus the distance, not the length of the
  path that reached N, which a short reply makes shorter), with the piece X taken off and handed
  unpromoted to the defender (N'), a check ``m`` of N' that is not a legal move of N mates within ``C - (k + 1)``
  in N', ``C`` rule B's effective cap ``max(45, n)`` from the diagram (``rule_cap``: a piece
  that keeps out a longer mate is involved too).  ``m`` is
  not legal in N when it drops on X's square, moves an attacker piece onto X (X the attacker's), slides
  through X's square, or drops a pawn on the file of X, an attacker pawn (二歩); any other check of N' that
  is not a check of N is a pawn drop that mates in N (打ち歩詰め: illegal there) or a move X's removal only
  discovers (legal in N, not asked); with an attacker king KH is asked whether it is a legal move of N.
  Asked only for pieces (a)-(d) left inert.

A piece active under none of them is **inert** (``inert_attacker_piece`` / ``inert_defender_piece``).  A
piece no clause made active whose (d) or (e) question ran out of budget, or any piece left when T could not
be read whole (an open question, :data:`MAX_QUESTIONS`, the row's node budget), is **undecided**
(``rule_g_budget_exhausted``): neither active nor inert, not listed among the inert pieces.  The verdict is
a set of facts about the diagram: it does not depend on the order of the questions (the walk stops early
only when every piece is active).

Squares are indices ``(rank - 1) * 9 + (9 - file)``, pieces labels (``bR``, ``w+P``); attacker entries come first, each
side ascending by square.
"""
from __future__ import annotations

import rule_cap
import sfen as sf
from engine import refuted

INERT_ATTACKER = "inert_attacker_piece"
INERT_DEFENDER = "inert_defender_piece"
BUDGET = "rule_g_budget_exhausted"
#: rule G's reasons (what the reducer's inert sweep looks past)
REASONS = (INERT_ATTACKER, INERT_DEFENDER, BUDGET)
#: KH questions rule G may ask for one diagram; past it the pieces not yet active are undecided
MAX_QUESTIONS = 20_000
MATERIAL_TOTAL = {"P": 18, "L": 4, "N": 4, "S": 4, "G": 4, "B": 2, "R": 2}

# ---- geometry ---------------------------------------------------------------------------------------------

_ORTH = [(0, 1), (0, -1), (1, 0), (-1, 0)]
_DIAG = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
_GOLD = [(0, -1), (-1, -1), (1, -1), (-1, 0), (1, 0), (0, 1)]
#: steps and slides of each piece kind for black (forward = rank - 1); white mirrors the rank
STEPS = {"P": [(0, -1)], "N": [(-1, -2), (1, -2)], "S": [(0, -1), (-1, -1), (1, -1), (-1, 1), (1, 1)],
         "G": _GOLD, "+P": _GOLD, "+L": _GOLD, "+N": _GOLD, "+S": _GOLD, "K": _ORTH + _DIAG,
         "+B": _ORTH, "+R": _DIAG}
SLIDES = {"L": [(0, -1)], "B": _DIAG, "R": _ORTH, "+B": _DIAG, "+R": _ORTH}


def side_of(pc: str) -> str:
    return "b" if pc[-1].isupper() else "w"


def base_letter(pc: str) -> str:
    return pc[-1].upper()


def kind_of(pc: str) -> str:
    return ("+" if pc.startswith("+") else "") + base_letter(pc)


def sq_index(sq) -> int:
    """The square index: rank * 9 + file, file 0 = USI file 9."""
    f, r = sq
    return (r - 1) * 9 + (9 - f)


def sq_of_index(i: int):
    return (9 - i % 9, i // 9 + 1)


def label(pc: str) -> str:
    """b / w, '+' when promoted, the letter."""
    return side_of(pc) + ("+" if pc.startswith("+") else "") + base_letter(pc)


def usi_sq(usi2: str):
    return (int(usi2[0]), ord(usi2[1]) - 96)


def on_board(f: int, r: int) -> bool:
    return 1 <= f <= 9 and 1 <= r <= 9


def cheb(a, b) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def piece_attacks(board: dict, frm, target) -> bool:
    """The piece on ``frm`` attacks ``target`` with the blockers of ``board``."""
    pc = board[frm]
    flip = 1 if side_of(pc) == "b" else -1
    k = kind_of(pc)
    for dx, dy in STEPS.get(k, []):
        if (frm[0] + dx, frm[1] + dy * flip) == target:
            return True
    for dx, dy in SLIDES.get(k, []):
        x, y = frm[0] + dx, frm[1] + dy * flip
        while on_board(x, y):
            if (x, y) == target:
                return True
            if (x, y) in board:
                break
            x, y = x + dx, y + dy * flip
    return False


def attacked(pos: sf.Pos, target, by: str) -> bool:
    return any(side_of(pc) == by and sq != target and piece_attacks(pos.board, sq, target)
               for sq, pc in pos.board.items())


def zone_of(king) -> list:
    out = [king]
    for dx, dy in _ORTH + _DIAG:
        if on_board(king[0] + dx, king[1] + dy):
            out.append((king[0] + dx, king[1] + dy))
    return out


def classify(pos: sf.Pos, attacker: str, origins: dict, active: set):
    """Clauses (b) and (c) at one node of T: ``origins`` maps the current
    square of each tracked piece to its root square; the root squares made active go to ``active``."""
    if all(o in active for o in origins.values()):
        return
    defender = "w" if attacker == "b" else "b"
    king = pos.king(defender)
    if king is None:
        return
    zone = zone_of(king)
    board = pos.board
    for sq, o in origins.items():
        if o in active:
            continue
        pc = board.get(sq)
        if pc is None:
            continue
        # (b): the piece attacks a square of the zone, or (a defender piece) stands next to the king
        if any(t != sq and piece_attacks(board, sq, t) for t in zone):
            active.add(o)
        elif side_of(pc) != attacker and cheb(sq, king) == 1:
            active.add(o)
    # (c): the single blocker on an attacker slider's line into the zone
    for sq, pc in board.items():
        if side_of(pc) != attacker:
            continue
        flip = 1 if side_of(pc) == "b" else -1
        for dx, dy in SLIDES.get(kind_of(pc), []):
            x, y = sq[0] + dx, sq[1] + dy * flip
            blockers, blocker = 0, None
            while on_board(x, y):
                t = (x, y)
                if blockers == 1 and t in zone:
                    o = origins.get(blocker)
                    if o is not None:
                        active.add(o)
                    break
                if t in board:
                    blockers += 1
                    if blockers > 1:
                        break
                    blocker = t
                x, y = x + dx, y + dy * flip


def advance(origins: dict, usi: str):
    """(new origins, root square of the tracked piece that moved, of the one captured) after ``usi``
    (kings are not tracked, a drop lands on an empty square)."""
    to = usi_sq(usi[2:4])
    captured = origins.get(to)
    nxt = dict(origins)
    if captured is not None:
        del nxt[to]
    mover = None
    if usi[1] != "*":
        frm = usi_sq(usi[0:2])
        mover = origins.get(frm)
        nxt.pop(frm, None)
        if mover is not None:
            nxt[to] = mover
    return nxt, mover, captured


def involved(origins: dict, usi: str):
    """(mover, captured) root squares of ``usi`` without the new map."""
    captured = origins.get(usi_sq(usi[2:4]))
    mover = None if usi[1] == "*" else origins.get(usi_sq(usi[0:2]))
    return mover, captured


def okey(origins: dict) -> tuple:
    return tuple(sorted(origins.items()))


def between(a, b) -> list:
    """The squares strictly between ``a`` and ``b`` on one rank, file or diagonal ([] otherwise)."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    if (dx, dy) == (0, 0) or not (dx == 0 or dy == 0 or abs(dx) == abs(dy)):
        return []
    sx, sy = (dx > 0) - (dx < 0), (dy > 0) - (dy < 0)
    out, x, y = [], a[0] + sx, a[1] + sy
    while (x, y) != b:
        out.append((x, y))
        x, y = x + sx, y + sy
    return out


def normalize(pos: sf.Pos, attacker: str) -> sf.Pos:
    """every non-king piece absent from the board and both hands goes to the
    defender's hand (a promoted board piece counts as its base piece)."""
    p = pos.copy()
    seen = dict.fromkeys(MATERIAL_TOTAL, 0)
    for pc in p.board.values():
        b = base_letter(pc)
        if b != "K":
            seen[b] += 1
    for k, v in p.hands.items():
        seen[k.upper()] += v
    defender_lower = attacker == "b"
    for b, total in MATERIAL_TOTAL.items():
        missing = total - seen[b]
        if missing > 0:
            key = b.lower() if defender_lower else b
            p.hands[key] = p.hands.get(key, 0) + missing
    return p


def line_checker(pos: sf.Pos, king, q):
    """The square of the piece beyond ``q`` on the line from ``king`` through ``q`` (every square between
    the king and that piece empty): the sliding checker an interposition drop on ``q`` blocks."""
    if king is None:
        return None
    dx, dy = q[0] - king[0], q[1] - king[1]
    if (dx, dy) == (0, 0) or not (dx == 0 or dy == 0 or abs(dx) == abs(dy)):
        return None
    sx, sy = (dx > 0) - (dx < 0), (dy > 0) - (dy < 0)
    x, y = king[0] + sx, king[1] + sy
    while on_board(x, y):
        if (x, y) in pos.board:
            return (x, y) if (x, y) != q else None
        x, y = x + sx, y + sy
    return None


def structurally_illegal(n_pos: sf.Pos, usi: str, x_sq, attacker: str):
    """Whether the move ``usi`` (a check of N without X) is certainly not legal in N because of X alone:
    True (a drop on X, an attacker move onto its own X, a slide through X, a pawn drop on the file of X, an
    attacker pawn), False (a capture of X, a defender piece: legal in N), None (ask KH)."""
    x_pc = n_pos.board[x_sq]
    own = side_of(x_pc) == attacker
    to = usi_sq(usi[2:4])
    if usi[1] == "*":
        if to == x_sq:
            return True
        if usi[0] == "P" and own and kind_of(x_pc) == "P" and x_sq[0] == to[0]:
            return True
        return None
    frm = usi_sq(usi[0:2])
    if to == x_sq:
        return own
    if x_sq in between(frm, to):
        return True
    return None


# ---- the judgement ------------------------------------------------------------------------------------------

class _Cap(Exception):
    """More than :data:`MAX_QUESTIONS` rule-G questions."""


class RuleG:
    """Rule G of one diagram on one :class:`judge.RowJudge` (its KH process, table, memo and stats).  ``ml``
    is the designated main line, ``n`` its proven length."""

    def __init__(self, j, ml: list, n: int):
        self.j = j
        self.cfg = j.cfg
        self.ml = list(ml)
        self.n = n
        self.root = sf.Pos.parse(j.row.sfen)
        self.attacker = self.root.side
        self.defender = "w" if self.attacker == "b" else "b"
        self.tracked = {sq: sq for sq, pc in self.root.board.items() if base_letter(pc) != "K"}
        self.active: set = set()
        self.by = {}                          # root square -> clause that made it active (a-c / d / e)
        self.undecided_d: set = set()
        self.open: list = []                  # why T (or a clause) could not be read whole
        self.seen: set = set()
        self.attack_nodes: list = []          # (path, d, origins), the walk's order
        self.info = {"attackNodes": 0, "defenseNodes": 0, "wrongChecks": 0, "dReplies": 0, "eChecks": 0}
        self.q0 = j.questions()
        self.n0 = j.spent()
        self._pos: dict = {}
        self._def: dict = {}

    # -- asking -----------------------------------------------------------------------------------------
    def ask(self, purpose: str, path: list, engine: str = "verdict", at: str | None = None, play: list | None = None,
            **fields) -> dict:
        a = self.j.ask(purpose, path, engine, at=at, play=play, **fields)
        if self.j.questions() - self.q0 > MAX_QUESTIONS:
            raise _Cap()
        return a

    def pos(self, path: list) -> sf.Pos:
        k = tuple(path)
        p = self._pos.get(k)
        if p is None:
            p = self._pos[k] = sf.Pos.parse(self.j.position(path))
        return p

    def done(self) -> bool:
        return len(self.active) == len(self.tracked)

    def _mark(self, origins, clause: str):
        for o in origins:
            if o is not None and o not in self.active:
                self.active.add(o)
                self.by[o] = clause

    def _classify(self, path, origins):
        before = set(self.active)
        classify(self.pos(path), self.attacker, origins, self.active)
        for o in self.active - before:
            self.by[o] = "abc"

    # -- the tree -----------------------------------------------------------------------------------------
    def listing(self, path: list, d: int):
        """(correct, wrong) checks of the attack node: the ``multipv=all maxlen=d`` listing (the region walk's
        ``regionCorrect`` question); None when a check is open."""
        a = self.ask("ruleGCorrect", path, "verdict", multipv="all", maxlen=d, rulef=self.cfg.rulef)
        if a.get("verdict") == "error" or a.get("watchdog"):
            return None
        correct, wrong = [], []
        for w, (st, _e) in sorted(_listing(a).items()):
            if st == "mate":
                correct.append(w)
            elif st in ("nomate", "notWithin"):
                wrong.append(w)
            else:
                return None
        return correct, wrong

    def _defense(self, path: list, e: int) -> dict | None:
        """The replies of a defence node (KH's ``listMoves``, F2's futile drops left out), memoized."""
        k = (self.j._pkey(path), e)
        if k in self._def:
            return self._def[k]
        q = self.ask("ruleGReplies", path, "verdict", listMoves=True, nodes=1, rulef=self.cfg.rulef)
        reps = q.get("rootMoves")
        node = None if reps is None else {"replies": sorted(reps), "dist": {}, "children": {}, "useless": {}}
        self._def[k] = node
        return node

    def _child_moves(self, path, e, node, r):
        """The checks of the child of the drop ``r`` (its capture forms are read there)."""
        if r not in node["children"]:
            if e - 3 >= 1:
                self.dist(path, e, r)            # the bounded question carries listMoves for a drop
            if r not in node["children"]:
                c = self.ask("ruleGReplies", path + [r], "verdict", listMoves=True, nodes=1, rulef=self.cfg.rulef)
                node["children"][r] = c.get("rootMoves")
        return node["children"][r]

    def dist(self, path: list, e: int, r: str):
        """The exact distance of the child of reply ``r`` (None when open): ``e - 1`` when it does not mate
        within ``e - 3``, else KH's proven rule-F length."""
        node = self._defense(path, e)
        if r in node["dist"]:
            return node["dist"][r]
        cfg = self.cfg
        if e - 3 < 1:
            d = e - 1
        else:
            # the region walk's regionLongest question (a drop carries listMoves under rule F1: the same memo)
            extra = {"listMoves": True} if (cfg.rulef == 1 and r[1] == "*") else {}
            a = self.ask("ruleGLongest", path + [r], "verdict", maxlen=e - 3, rulef=cfg.rulef, **extra)
            if extra:
                node["children"][r] = a.get("rootMoves")
            v = a.get("verdict")
            if v == "notWithin" and refuted(a):
                d = e - 1
            elif v == "mate":
                b = self.ask("ruleGLen", path + [r], "length", rulef=cfg.rulef)
                if b.get("verdict") == "mate" and b.get("mateLenMinimal") and "mateLen" in b:
                    d = int(b["mateLen"])
                else:
                    d = None
            else:
                d = None
        node["dist"][r] = d
        return d

    def useless(self, path: list, e: int, r: str):
        """Rule F1 on the reply ``r`` (True / False, None when open)."""
        node = self._defense(path, e)
        if r in node["useless"]:
            return node["useless"][r]
        out = False
        reps = node["replies"]
        others = [o for o in reps if o[1] != "*"]
        if r[1] == "*" and others and self.cfg.rulef == 1:
            pos = self.pos(path)
            king = pos.king(pos.side)
            s = line_checker(pos, king, usi_sq(r[2:4]))
            if s is not None:
                # dist_other: 1 + the longest non-drop reply (e when one of them is longest)
                dists = []
                for o in others:
                    do = self.dist(path, e, o)
                    if do is None:
                        out = None
                        break
                    dists.append(do)
                    if do == e - 1:
                        break
                if out is not None:
                    dist_other = 1 + max(dists)
                    base = "%d%s%s" % (s[0], chr(s[1] + 96), r[2:4])
                    checks = self._child_moves(path, e, node, r)
                    if checks is None:
                        out = None
                    else:
                        for form in (base, base + "+"):
                            if form not in checks:
                                continue
                            a = self.ask("ruleGF1", path + [r, form], "verdict", maxlen=dist_other,
                                         rulef=self.cfg.rulef)
                            v = a.get("verdict")
                            if v == "mate":
                                out = True
                                break
                            if not refuted(a):
                                out = None           # no form mates (yet) and one is open: undecided
        node["useless"][r] = out
        return out

    def tree_replies(self, path: list, e: int):
        """[(reply, child distance)] of T at a defence node of distance ``e`` (None when open)."""
        if e == 0:
            return []
        node = self._defense(path, e)
        if node is None:
            return None
        out = []
        for r in node["replies"]:
            u = self.useless(path, e, r)
            if u is None:
                return None
            if u:
                continue
            d = self.dist(path, e, r)
            if d is None:
                return None
            out.append((r, d))
        return out

    def _main_line_pass(self):
        """(a)-(c) along the displayed main line first, a part of T (each move checked to be an edge of T:
        the attacker's in C, the defender's a reply that is not useless whose child is at distance e - 1).
        It asks the questions the region walk already asked (memoized), so a diagram whose pieces all take
        part on the main line needs nothing else."""
        origins = dict(self.tracked)
        path = []
        self._classify(path, origins)
        for i, mv in enumerate(self.ml):
            rem = self.n - i
            if i % 2 == 0:
                lst = self.listing(path, rem)
                if lst is None or mv not in lst[0]:
                    return
            else:
                if self._defense(path, rem) is None or mv not in self._defense(path, rem)["replies"]:
                    return
                if self.useless(path, rem, mv) is not False or self.dist(path, rem, mv) != rem - 1:
                    return
            origins, mover, captured = advance(origins, mv)
            self._mark((mover, captured), "abc")
            path = path + [mv]
            self._classify(path, origins)
            if self.done():
                return

    def visit_attack(self, path: list, d: int, origins: dict):
        if self.done():
            return
        k = ("A", self.j._pkey(path), d, okey(origins))
        if k in self.seen:
            return
        self.seen.add(k)
        self.attack_nodes.append((path, d, origins))
        self.info["attackNodes"] += 1
        self._classify(path, origins)
        lst = self.listing(path, d)
        if lst is None:
            self.open.append(["attack", path, d])
            return
        for c in lst[0]:
            nxt, mover, captured = advance(origins, c)
            self._mark((mover, captured), "abc")
            self.visit_defense(path + [c], d - 1, nxt)

    def visit_defense(self, path: list, e: int, origins: dict):
        if self.done():
            return
        k = ("D", self.j._pkey(path), e, okey(origins))
        if k in self.seen:
            return
        self.seen.add(k)
        self.info["defenseNodes"] += 1
        self._classify(path, origins)
        reps = self.tree_replies(path, e)
        if reps is None:
            self.open.append(["defense", path, e])
            return
        for r, dr in reps:
            nxt, mover, captured = advance(origins, r)
            self._mark((mover, captured), "abc")
            self.visit_attack(path + [r], dr, nxt)

    # -- clause (d) ---------------------------------------------------------------------------------------
    def clause_d(self):
        for path, d, origins in self.attack_nodes:
            if self.done():
                return
            if all(o in self.active for o in origins.values()):
                continue
            lst = self.listing(path, d)
            if lst is None:
                continue                                       # already open (the walk recorded it)
            for m in lst[1]:
                after, _mv, _cp = advance(origins, m)
                if all(o in self.active for o in after.values()):
                    continue
                self.info["wrongChecks"] += 1
                q = self.ask("ruleGReplies", path + [m], "verdict", listMoves=True, nodes=1, rulef=self.cfg.rulef)
                reps = q.get("rootMoves")
                if reps is None:
                    self.open.append(["wrongCheck", path, m])
                    continue
                for r in sorted(reps):
                    if r[1] == "*":
                        continue                               # a drop moves and captures no board piece
                    pieces = [o for o in involved(after, r) if o is not None and o not in self.active]
                    if not pieces:
                        continue
                    self.info["dReplies"] += 1
                    if d == 1:
                        held = True                            # D at bound 0: every non-futile reply refutes
                    else:
                        a = self.ask("ruleGRefute", path + [m, r], "verdict", maxlen=d - 2, rulef=self.cfg.rulef)
                        v = a.get("verdict")
                        # a cut-off no is undecided, not held
                        held = True if refuted(a) else (False if v == "mate" else None)
                    if held:
                        self._mark(pieces, "d")
                    elif held is None:
                        self.undecided_d.update(pieces)

    # -- clause (e) ---------------------------------------------------------------------------------------
    def clause_e(self, sq) -> str:
        """``active`` / ``inert`` / ``undecided`` for the piece on root square ``sq`` (left inert by (a)-(d))."""
        undecided = False
        nodes, taken = [], set()
        for path, d, _o in self.attack_nodes:
            k = (self.j._pkey(path), d)
            if k not in taken:
                taken.add(k)
                nodes.append((path, d))
        for path, d in nodes:
            n_pos = self.pos(path)
            if sq not in n_pos.board:
                continue
            without = n_pos.copy()
            del without.board[sq]
            without = normalize(without, self.attacker)
            king = without.king(self.defender)
            if king is None or attacked(without, king, self.attacker):
                continue
            lst = self.listing(path, d)
            if lst is None:
                undecided = True
                continue
            legal_checks = set(lst[0]) | set(lst[1])
            a = self.ask("ruleGOccChecks", [], "verdict", at=without.sfen(), listMoves=True, nodes=1,
                         rulef=self.cfg.rulef)
            checks = a.get("rootMoves")
            if checks is None:
                undecided = True
                continue
            for m in sorted(checks):
                if m in legal_checks:
                    continue
                ill = structurally_illegal(n_pos, m, sq, self.attacker)
                if ill is None:
                    ill = self._illegal_otherwise(n_pos, m)
                if not ill:
                    continue
                self.info["eChecks"] += 1
                after = without.play(m)
                # mate within C - (k + 1), k = matePly - d (not the path's length: T keeps short replies, so a node
                # below one is reached in fewer plies than n - d)
                b = self.ask("ruleGOcc", [], "verdict", at=after.sfen(),
                             maxlen=rule_cap.bound_after_check(self.n, self.n - d), rulef=self.cfg.rulef)
                v = b.get("verdict")
                if v == "mate":
                    return "active"
                if not refuted(b):                     # a cut-off no is undecided
                    undecided = True
        return "undecided" if undecided else "inert"

    def _illegal_otherwise(self, n_pos: sf.Pos, m: str) -> bool:
        """Whether the check ``m`` of N' (not a check of N, X not in its way) is illegal in N.  Without an
        attacker king an attacker move's legality depends on X only through its square, its path and 二歩
        (structurally_illegal), and on the rest of the board only through 打ち歩詰め: a pawn drop that checks in
        N' checks in N too (the pawn's attack does not depend on X), so one missing from N's checks is illegal
        there (a pawn-drop mate); any other such move is legal in N and only discovered by X's removal (not in
        clause (e)).  With an attacker king (rule A's genre) a pin or a square X covers can matter: KH is asked
        (the move as a ``moves`` prefix of N: an illegal one answers an error).  Without an
        attacker king KH cannot be asked: after a legal non-check it would read the defender as the attacker of a
        board with no king for it."""
        if n_pos.king(self.attacker) is None:
            return m[0] == "P" and m[1] == "*"
        b = self.ask("ruleGLegal", [], "verdict", at=n_pos.sfen(), play=[m], nodes=1)
        return b.get("verdict") == "error" and "illegal move" in str(b.get("error", ""))

    # -- the whole ---------------------------------------------------------------------------------------
    def run(self) -> dict:
        stop = None
        verdicts = {}
        try:
            self._main_line_pass()
            if not self.done():
                self.visit_attack([], self.n, dict(self.tracked))
            if not self.done():
                self.clause_d()
            for sq in sorted(self.tracked, key=sq_index):
                if sq in self.active:
                    continue
                verdicts[sq] = self.clause_e(sq)
                if verdicts[sq] == "active":
                    self._mark([sq], "e")
        except _Cap:
            stop = "maxQuestions"
        except Exception as ex:  # the row's node budget (judge.RowBudget): stop, the rest undecided
            if type(ex).__name__ != "RowBudget":
                raise
            stop = "rowBudget"
        return self.report(verdicts, stop)

    def report(self, verdicts: dict, stop) -> dict:
        att, dfn, und_a, und_d = [], [], [], []
        for sq in sorted(self.tracked, key=sq_index):
            if sq in self.active:
                continue
            pc = self.root.board[sq]
            entry = {"square": sq_index(sq), "piece": label(pc)}
            own = side_of(pc) == self.attacker
            v = verdicts.get(sq)
            if v == "inert" and not self.open and stop is None and sq not in self.undecided_d:
                (att if own else dfn).append(entry)
            else:
                (und_a if own else und_d).append(entry)
        reasons = ([INERT_ATTACKER] if att else []) + ([INERT_DEFENDER] if dfn else []) + \
                  ([BUDGET] if (und_a or und_d) else [])
        by = {}
        for c in self.by.values():
            by[c] = by.get(c, 0) + 1
        return {"reasons": reasons, "inert": att + dfn, "undecided": und_a + und_d,
                "pieces": len(self.tracked), "activeBy": by, "stop": stop,
                "open": [[o[0], " ".join(o[1]), o[2]] for o in self.open[:10]], "openCount": len(self.open),
                "tree": dict(self.info), "questions": self.j.questions() - self.q0,
                "nodes": self.j.spent() - self.n0}


def _listing(a: dict) -> dict:
    """move -> (state, entry) of a multipv answer (judge.listing, repeated here to keep this module free of
    the judge's import)."""
    out = {}
    for key, st in (("mates", "mate"), ("refuted", "nomate"), ("notWithin", "notWithin"), ("unknown", "unknown"),
                    ("errors", "error")):
        for e in a.get(key, []):
            # a refusal with a depth cutoff is not decided (as judge.listing)
            out[e["move"]] = ("unknown", e) if st in ("nomate", "notWithin") and e.get("depthCutoff") else (st, e)
    for m in a.get("unsearched", []):
        out[m] = ("unsearched", None)
    return out
