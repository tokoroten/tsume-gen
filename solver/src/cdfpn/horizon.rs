//! The kind of a disproof (`probe --engine cdfpn`'s `disproofKind`, owner
//! request 2026-11-16): after the prober refuted "mate within `b`?", was the
//! refutation independent of the bound (**checks exhausted**: no bound, however
//! large, gives a mate) or did some checking sequence reach the bound
//! (**horizon**: a deeper mate may exist)?
//!
//! # How
//!
//! A walk *after* the search, which reads the prober's tables and generates
//! moves but never writes a table, never spends the budget and never touches
//! the counters: every verdict, length and node count is the search's, and
//! the walk runs only when the probe command asks for it.
//!
//! The walk proves a stronger fact than the search did: "**never mate**", at
//! any bound.  By induction on the walk (each claim built only from claims
//! already proven):
//!
//! * an attack node with no legal check is never mate;
//! * an attack node is never mate when every check's defense node is never
//!   mate;
//! * a defense node is never mate when one of its replies that the
//!   classical AND node counts (not a drop rule F2 proves futile; on a credit
//!   line, a reply other than the interposition drops) leads to an attack
//!   node that is never mate -- in particular a reply after which the
//!   attacker has no check;
//! * on a credit line, a drop `r` refutes at every bound when `C_r` (the
//!   attack node after the drop) is never mate and `Sub(r, q)` fails at every
//!   bound: either every capture form's `E` is never mate (or there is no
//!   capture form), or `Witness(q)` is disproven in the table (every other
//!   reply's attack node mates within `q - 2`, which stays true at every
//!   larger bound) **and** the defense node is refuted in the table at the
//!   walk's bound (monotonicity covers the bounds below).
//!
//! The verdicts rule F2 and the credit line depend on are facts about the
//! position, not the bound, so "never mate" is a fact about the position.
//! The tables only steer the walk: at a defense node it tries the replies
//! whose attack node the tables hold refuted first (near the leaves, where
//! the leaf search keeps no entries, every reply), then the other replies (the
//! refutation the tables hold may have used the bound where another reply
//! refutes for good).  The walk's bound follows the tables' refuted bounds,
//! so its proofs are found within about the probed depth.  Its steps are
//! capped at a quarter of the search's node count plus 2^20 (measured on the
//! ply-17 study's first 200 lines: the same split as a cap of the whole node
//! count, at about half the extra CPU).
//!
//! The answer is **conservative**: `ChecksExhausted` is a proof that raising
//! the bound can never give a mate; `Horizon` means only that the walk found
//! no such proof -- some checking line reached the bound, or the refutation
//! the tables hold used the bound somewhere (another defence that refutes
//! for good may exist), or an entry the walk needed was evicted, or the
//! walk's own step cap ran out.  With `--prober-threads > 1` the tables
//! differ from one thread's, so the kind may differ in those conservative
//! cases (the verdicts never do).
//!
//! # Repetitions (千日手, 2026-11-27, coordinator item E2)
//!
//! A position the walk meets again on its own path (board, hands and side to
//! move) is a cycle of checks and replies: the attacker checks at every move,
//! so following it is perpetual check, never a mate.  The walk takes such a
//! position as never mate **on that path** (coinduction: the claims of the
//! nodes on the cycle, each made from the others, form a set closed under the
//! rules above, so the defender can stay inside it for ever and is never
//! mated at any bound).  The claim depends on the path, so it is kept apart
//! from the position's own fact: a node whose proof used a position still
//! open above it (Tarjan's low link below its own depth) is answered "never
//! mate" to its parent but not remembered in the walk's `free` set; only the
//! node at which the cycle closes (low link at its own depth or below none)
//! is, once its whole proof holds.  A failure is never a proof, so the walk's
//! `failed` set stays a cache of "could not prove" as before (a failure that
//! met a repetition is still not remembered).  Until 1.9.0 (2026-11-26) a
//! repetition counted as reaching the horizon; now more refutations are
//! `ChecksExhausted`.  The walk counts the repetitions it meets
//! ([`ClassicalProber::walk_repetitions`]).

use std::collections::HashSet;

use super::*;

/// The kind of a `REFUTED` answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DisproofKind {
    /// Not mate at any bound: every checking line ends in a position where
    /// the attacker has no check (or every check is refuted for good).
    ChecksExhausted,
    /// The walk found no bound-free refutation: a deeper mate may exist.
    Horizon,
}

impl DisproofKind {
    pub fn as_str(self) -> &'static str {
        match self {
            DisproofKind::ChecksExhausted => "checksExhausted",
            DisproofKind::Horizon => "horizon",
        }
    }
}

/// The walk's recursion depth cap (a deeper claim is not attempted).
const WALK_DEPTH_MAX: u32 = 96;

/// The walk's step cap: this share of the search's node count, plus [`WALK_STEPS_EXTRA`].
const WALK_STEPS_SHARE: u64 = 4;

/// The walk's step cap beyond its share of the search's node count.
const WALK_STEPS_EXTRA: u64 = 1 << 20;

/// The replies of a defense node as the classical AND node counts them.
enum Replies {
    /// No legal reply: mate in check, never mate out of check.
    None { in_check: bool },
    /// Every reply an F2-futile drop: mate at every bound.
    AllFutile,
    /// The replies whose attack node is a child, and the interposition drops
    /// of a credit line (empty off one).
    Moves { plain: Vec<Move>, drops: Vec<Move> },
}

#[derive(Default)]
struct Walk {
    /// `(kind tag, position hash)` proven never mate.
    free: HashSet<(u64, u128)>,
    /// `(kind tag, position hash, bound)` the walk could not prove.
    failed: HashSet<(u64, u128, u32)>,
    /// On the walk's path, with the depth it was opened at (a repetition is
    /// a cycle of checks: never mate on that path, module docs).
    open: std::collections::HashMap<(u64, u128), u32>,
    /// The smallest depth of an open node the current frame's proof used
    /// (`None`: none); a node whose proof used one above itself is not
    /// remembered as free.
    low: Option<u32>,
    steps: u64,
    limit: u64,
    /// Times the walk met a position on its path; a failure that met one is
    /// not remembered (it depends on the path, not the position).
    cycles: u64,
    /// Nodes proven never mate on the walk's path only (their proof used an
    /// open node above them), so not remembered in `free` (measurement and
    /// tests).
    withheld: u64,
    /// Test-only ([`set_repetitions_never_mate_for_tests`]): `false` takes a
    /// repetition as no proof, the rule before 1.9.0.
    cycles_free: bool,
}

/// One open frame of the walk ([`Walk::open_node`]).
struct Frame {
    /// The low link of the frame outside.
    outer: Option<u32>,
    /// [`Walk::cycles`] when the node was opened.
    cycles: u64,
}

thread_local! {
    static REPETITIONS_NEVER_MATE: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Test-only: whether the disproof walk takes a repetition on its path as
/// never mate on that path (the default, `true`, 1.9.0) or as no proof
/// (`false`, the rule before 1.9.0), on this thread.  The tests use it to show
/// that a `checksExhausted` needs the cycle (`tests/disproof_kind.rs`).
#[doc(hidden)]
pub fn set_repetitions_never_mate_for_tests(on: bool) {
    REPETITIONS_NEVER_MATE.with(|cell| cell.set(on));
}

impl Walk {
    /// Enters node `id` at `depth`: the saved low link of the frame outside.
    fn enter(&mut self, id: (u64, u128), depth: u32) -> Option<u32> {
        self.open.insert(id, depth);
        self.low.take()
    }

    /// Leaves node `id` (entered at `depth`, `outer` from [`Walk::enter`]):
    /// whether its answer may be remembered (its proof used no open node
    /// above it), and the outer frame's low link updated.
    fn leave(&mut self, id: (u64, u128), depth: u32, outer: Option<u32>) -> bool {
        self.open.remove(&id);
        let low = self.low.filter(|&low| low < depth);
        self.low = match (outer, low) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        low.is_none()
    }

    /// A repetition of the open node `id`: never mate on this path.
    fn repeat(&mut self, id: (u64, u128)) -> Option<bool> {
        let &depth = self.open.get(&id)?;
        self.cycles += 1;
        if !self.cycles_free {
            return Some(false);
        }
        self.low = Some(self.low.map_or(depth, |low| low.min(depth)));
        Some(true)
    }

    /// The answer node `id` has without expanding it: remembered never mate,
    /// remembered failed at `bound`, or a repetition of an open node.
    fn lookup(&mut self, id: (u64, u128), bound: u32) -> Option<bool> {
        if self.free.contains(&id) {
            return Some(true);
        }
        if self.failed.contains(&(id.0, id.1, bound)) {
            return Some(false);
        }
        self.repeat(id)
    }

    /// Opens node `id` at `depth` before its children are walked.
    fn open_node(&mut self, id: (u64, u128), depth: u32) -> Frame {
        let cycles = self.cycles;
        Frame {
            outer: self.enter(id, depth),
            cycles,
        }
    }

    /// Closes node `id` (opened at `depth` as `frame`, walked at `bound`)
    /// with its answer `free`: never mate is remembered only where the cycle
    /// closes (its proof used no open node above it, module docs), a failure
    /// only when it met no repetition.
    fn close_node(&mut self, id: (u64, u128), bound: u32, depth: u32, frame: Frame, free: bool) {
        let closed = self.leave(id, depth, frame.outer);
        if free {
            if closed {
                self.free.insert(id);
            } else {
                self.withheld += 1;
            }
        } else if self.cycles == frame.cycles {
            self.failed.insert((id.0, id.1, bound));
        }
    }
}

impl ClassicalProber {
    /// The kind of the refutation the last question left in the tables:
    /// call right after `mate_within(position, bound)` answered `REFUTED`
    /// (before a `reset`), with `root` the position that was asked.
    pub fn disproof_kind(&mut self, root: &Position, bound: u32) -> DisproofKind {
        self.disproof_kind_limited(root, bound, WALK_STEPS_EXTRA)
    }

    /// [`ClassicalProber::disproof_kind`] with `extra` walk steps beyond the
    /// share of the search's node count (the default is 2^20).  A smaller cap
    /// only turns more answers into the conservative `Horizon`; a
    /// `ChecksExhausted` is a proof under every cap.  The rule B gate's
    /// per-check measurement ([`crate::rule_b_deep`]) uses a small one.
    pub fn disproof_kind_limited(
        &mut self,
        root: &Position,
        bound: u32,
        extra: u64,
    ) -> DisproofKind {
        let mut walk = Walk {
            limit: (self.stats.nodes / WALK_STEPS_SHARE).saturating_add(extra),
            cycles_free: REPETITIONS_NEVER_MATE.with(std::cell::Cell::get),
            ..Walk::default()
        };
        let mut pos = root.clone();
        let seen = crate::assume::violations();
        let free = if pos.side == self.attacker {
            self.walk_attack(&mut pos, bound, 0, &mut walk)
        } else {
            self.walk_defense(&mut pos, bound, 0, &mut walk)
        } && crate::assume::violations() == seen;
        self.walk_repetitions = walk.cycles;
        self.walk_withheld = walk.withheld;
        if free {
            DisproofKind::ChecksExhausted
        } else {
            DisproofKind::Horizon
        }
    }

    /// The attacker's checks of `pos` (USI order), for the trees of
    /// [`crate::rule_b_deep`] (`--rule-b-emit-proof-trees`).
    pub fn tree_checks(&mut self, pos: &Position) -> Vec<Move> {
        let mut work = pos.clone();
        self.walk_checks(&mut work)
    }

    /// The defence node's replies as the classical AND node counts them (USI
    /// order; a drop rule F2 proves futile left out, a credit line's
    /// interposition drops kept), for the trees of [`crate::rule_b_deep`]:
    /// `None` when every reply is an F2-futile drop (mate at every bound),
    /// empty when there is no legal reply.
    pub fn tree_replies(&mut self, pos: &Position) -> Option<Vec<Move>> {
        let mut work = pos.clone();
        match self.walk_replies(&mut work) {
            Replies::None { .. } => Some(Vec::new()),
            Replies::AllFutile => None,
            Replies::Moves { mut plain, drops } => {
                plain.extend(drops);
                Move::sort_usi(&mut plain);
                Some(plain)
            }
        }
    }

    /// The largest bound `>= bound` at which the tables hold the real node
    /// `kind` at `pos` refuted, if any (read only).
    fn refuted_at(&self, pos: &Position, kind: Kind, bound: u32) -> Option<u32> {
        let hash = pos.hash();
        let oracle = crate::solver::oracle_key_of(hash);
        let below = match self.par.as_ref() {
            None => self.intervals.get(&oracle).map(|entry| entry.refuted_below),
            Some(par) => par.facts.get(&oracle).map(|hit| unpack_fact(hit.d).1),
        };
        if let Some(below) = below {
            if below > 0 && u32::from(below) > bound {
                return Some(u32::from(below) - 1);
            }
        }
        let node = Node {
            kind,
            bound,
            drop: Move::drop(0, 0),
        };
        let (_, dn, _, _) = self.read(&node_key(&node, hash));
        (dn == 0).then_some(bound)
    }

    /// The checks of `pos` (USI order).
    fn walk_checks(&mut self, pos: &mut Position) -> Vec<Move> {
        let range = self.buf.gen_checks(pos, self.pawn_drop_mate_illegal);
        let mut checks = self.buf.buf[range.clone()].to_vec();
        self.buf.buf.truncate(range.start);
        Move::sort_usi(&mut checks);
        checks
    }

    /// Whether the attacker has a check in `pos`.
    fn has_check(&mut self, pos: &mut Position) -> bool {
        let range = self.buf.gen_checks(pos, self.pawn_drop_mate_illegal);
        let any = !range.is_empty();
        self.buf.buf.truncate(range.start);
        any
    }

    /// The defense node's replies as [`ClassicalProber::expand_defense_into`]
    /// counts them (at a bound of 2 or more).
    fn walk_replies(&mut self, pos: &mut Position) -> Replies {
        let safety = Safety::new(pos);
        let range = self.buf.gen_legal_with(pos, true, &safety);
        Move::sort_usi(&mut self.buf.buf[range.clone()]);
        let count = range.len();
        if count == 0 {
            self.buf.buf.truncate(range.start);
            return Replies::None {
                in_check: pos.is_in_check(pos.side),
            };
        }
        let fbase = self.futile_buf.len();
        let classical = self.futility.classify_on(
            &mut self.buf,
            self.attacker,
            pos,
            range.clone(),
            &mut self.futile_buf,
            safety.check_line(),
        );
        let moves = self.buf.buf[range.clone()].to_vec();
        let futile: Vec<bool> = if classical {
            self.futile_buf[fbase..fbase + count]
                .iter()
                .map(Option::is_some)
                .collect()
        } else {
            Vec::new()
        };
        self.futile_buf.truncate(fbase);
        self.buf.buf.truncate(range.start);
        if classical {
            if futile.iter().all(|&f| f) {
                return Replies::AllFutile;
            }
            let plain = moves
                .iter()
                .zip(futile.iter())
                .filter(|(_, &f)| !f)
                .map(|(&m, _)| m)
                .collect();
            return Replies::Moves {
                plain,
                drops: Vec::new(),
            };
        }
        match search::credit_line(pos, self.attacker, &moves) {
            Some(line) => {
                let (drops, plain) = moves.iter().partition(|&&m| line.interposes(m));
                Replies::Moves { plain, drops }
            }
            None => Replies::Moves {
                plain: moves,
                drops: Vec::new(),
            },
        }
    }

    /// Whether the walk may claim anything more (steps and depth left);
    /// counts a step.
    fn walk_step(walk: &mut Walk, depth: u32) -> bool {
        walk.steps += 1;
        walk.steps <= walk.limit && depth <= WALK_DEPTH_MAX
    }

    /// Whether the attack node `pos` (walked at `bound`) is never mate.
    fn walk_attack(&mut self, pos: &mut Position, bound: u32, depth: u32, walk: &mut Walk) -> bool {
        let id = (Kind::Attack.tag(), pos.hash());
        if let Some(free) = walk.lookup(id, bound) {
            return free;
        }
        if !Self::walk_step(walk, depth) {
            return false;
        }
        let checks = self.walk_checks(pos);
        if checks.is_empty() {
            walk.free.insert(id);
            return true;
        }
        if bound == 0 {
            walk.failed.insert((id.0, id.1, bound));
            return false;
        }
        let at = self.refuted_at(pos, Kind::Attack, bound).unwrap_or(bound);
        let frame = walk.open_node(id, depth);
        let mut free = true;
        for m in checks {
            let undo = pos.make(m);
            let child = self.walk_defense(pos, at - 1, depth + 1, walk);
            pos.unmake(m, undo);
            if !child {
                free = false;
                break;
            }
        }
        walk.close_node(id, bound, depth, frame, free);
        free
    }

    /// Whether the defense node `pos` (walked at `bound`) is never mate.
    fn walk_defense(
        &mut self,
        pos: &mut Position,
        bound: u32,
        depth: u32,
        walk: &mut Walk,
    ) -> bool {
        let id = (Kind::Defense.tag(), pos.hash());
        if let Some(free) = walk.lookup(id, bound) {
            return free;
        }
        if !Self::walk_step(walk, depth) {
            return false;
        }
        let (plain, drops) = match self.walk_replies(pos) {
            Replies::None { in_check } => {
                if !in_check {
                    walk.free.insert(id);
                } else {
                    walk.failed.insert((id.0, id.1, bound));
                }
                return !in_check;
            }
            Replies::AllFutile => {
                walk.failed.insert((id.0, id.1, bound));
                return false;
            }
            Replies::Moves { plain, drops } => (plain, drops),
        };
        // A reply after which the attacker has no check refutes for good.
        for &m in &plain {
            let undo = pos.make(m);
            let none = !self.has_check(pos);
            pos.unmake(m, undo);
            if none {
                walk.free.insert(id);
                return true;
            }
        }
        if bound == 0 {
            walk.failed.insert((id.0, id.1, bound));
            return false;
        }
        let refuted = self.refuted_at(pos, Kind::Defense, bound);
        let at = refuted.unwrap_or(bound);
        let frame = walk.open_node(id, depth);
        let mut free = false;
        for &m in &plain {
            let undo = pos.make(m);
            // Below bound 2 the leaf search keeps no entries: try every reply.
            let child = if at - 1 <= 1 {
                Some(at - 1)
            } else {
                self.refuted_at(pos, Kind::Attack, at - 1)
            };
            let child_free = child.is_some_and(|b| self.walk_attack(pos, b, depth + 1, walk));
            pos.unmake(m, undo);
            if child_free {
                free = true;
                break;
            }
        }
        // Then the replies the tables do not hold refuted (the refutation
        // they hold may have used the bound where another reply refutes for
        // good; every claim is a proof, the step cap bounds the cost).
        if !free && at - 1 > 1 {
            for &m in &plain {
                let undo = pos.make(m);
                let child_free = self.refuted_at(pos, Kind::Attack, at - 1).is_none()
                    && self.walk_attack(pos, at - 1, depth + 1, walk);
                pos.unmake(m, undo);
                if child_free {
                    free = true;
                    break;
                }
            }
        }
        if !free && at >= 2 {
            for &r in &drops {
                let gate = Node {
                    kind: Kind::Gate,
                    bound: at,
                    drop: r,
                };
                let (_, dn, _, _) = self.read(&node_key(&gate, pos.hash()));
                if dn != 0 {
                    continue;
                }
                if self.walk_gate(pos, at, r, refuted.is_some(), depth, walk) {
                    free = true;
                    break;
                }
            }
        }
        walk.close_node(id, bound, depth, frame, free);
        free
    }

    /// Whether the credit-line drop `r` of the defense node `pos` refutes at
    /// every bound (`Gate(r, b)` false for every `b`); `refuted` when the
    /// tables hold the defense node refuted at `bound`.
    fn walk_gate(
        &mut self,
        pos: &mut Position,
        bound: u32,
        r: Move,
        refuted: bool,
        depth: u32,
        walk: &mut Walk,
    ) -> bool {
        let undo = pos.make(r);
        let c_free = self.walk_attack(pos, bound - 1, depth + 1, walk);
        pos.unmake(r, undo);
        if !c_free {
            return false;
        }
        let q = bound & !1;
        if refuted {
            let witness = Node {
                kind: Kind::Witness,
                bound: q,
                drop: Move::drop(0, 0),
            };
            let (_, dn, _, _) = self.read(&node_key(&witness, pos.hash()));
            if dn == 0 {
                return true;
            }
        }
        // Every capture form's `E` never mate (none: `Ecap` fails at every bound).
        let Some(line) = sliding_check_line(pos, self.attacker) else {
            return false;
        };
        let undo = pos.make(r);
        let forms = capture_forms_of(&mut self.buf, self.attacker, pos, line.checker, r.to);
        let mut free = true;
        for form in forms.iter().flatten() {
            let undo_form = pos.make(*form);
            let e_free = self.walk_defense(pos, q, depth + 1, walk);
            pos.unmake(*form, undo_form);
            if !e_free {
                free = false;
                break;
            }
        }
        pos.unmake(r, undo);
        free
    }
}

/// The walk's bookkeeping (Codex review r2, 2026-11-27, item 4) on synthetic
/// AND/OR graphs: the same [`Walk`] methods as the prober's walk
/// ([`Walk::lookup`], [`Walk::open_node`], [`Walk::close_node`]), with the
/// node's own rule (an attack node never mate when every child is, a defence
/// node when one child is) in place of move generation.
#[cfg(test)]
mod bookkeeping {
    use super::Walk;

    /// A synthetic node: attack (`true`) or defence, and its children.  An
    /// attack node without children has no check (never mate); a defence node
    /// without children is mate.
    struct G(Vec<(bool, Vec<usize>)>);

    fn id(node: usize, attack: bool) -> (u64, u128) {
        (u64::from(attack), node as u128)
    }

    fn walk(g: &G, node: usize, depth: u32, w: &mut Walk) -> bool {
        let (attack, children) = &g.0[node];
        let key = id(node, *attack);
        if let Some(free) = w.lookup(key, 1) {
            return free;
        }
        if children.is_empty() {
            if *attack {
                w.free.insert(key);
            } else {
                w.failed.insert((key.0, key.1, 1));
            }
            return *attack;
        }
        let frame = w.open_node(key, depth);
        let free = if *attack {
            children.iter().all(|&c| walk(g, c, depth + 1, w))
        } else {
            children.iter().any(|&c| walk(g, c, depth + 1, w))
        };
        w.close_node(key, 1, depth, frame, free);
        free
    }

    fn new_walk() -> Walk {
        Walk {
            limit: u64::MAX,
            cycles_free: true,
            ..Walk::default()
        }
    }

    /// A closed cycle of checks is never mate, and its root is remembered.
    #[test]
    fn a_closed_cycle_is_never_mate() {
        // 0 attack -> 1 defence -> 2 attack -> 3 defence -> 0.
        let g = G(vec![
            (true, vec![1]),
            (false, vec![2]),
            (true, vec![3]),
            (false, vec![0]),
        ]);
        let mut w = new_walk();
        assert!(walk(&g, 0, 0, &mut w));
        assert_eq!(w.cycles, 1);
        assert!(w.free.contains(&id(0, true)));
        // Taken as no proof (before 1.9.0), the same cycle is no proof.
        let mut w = Walk {
            cycles_free: false,
            ..new_walk()
        };
        assert!(!walk(&g, 0, 0, &mut w));
    }

    /// A node proven never mate only through an open node above it is not
    /// remembered: when that node then fails, the same node reached on
    /// another path is walked again and fails too (remembering it would make
    /// the root "never mate", which it is not).
    #[test]
    fn a_node_proven_only_on_its_path_does_not_enter_free() {
        // 0 defence: replies 1, 5.
        // 1 attack: checks 2 and 4.  2 defence -> 3 attack -> 7 defence -> 1
        //   (a cycle through 1).  4 defence: mate.  So 1 mates.
        // 5 attack: check 6 defence -> 3 (the node proven only on 1's path).
        // 3 -> 7 -> 1 mates: 3 mates, 5 mates, 0 mates.
        let g = G(vec![
            (false, vec![1, 5]),
            (true, vec![2, 4]),
            (false, vec![3]),
            (true, vec![7]),
            (false, vec![]),
            (true, vec![6]),
            (false, vec![3]),
            (false, vec![1]),
        ]);
        let mut w = new_walk();
        assert!(!walk(&g, 0, 0, &mut w), "0 mates");
        assert!(!w.free.contains(&id(3, true)));
        assert!(!w.free.contains(&id(2, false)));
        assert!(w.withheld >= 2, "{}", w.withheld);
        assert!(w.cycles >= 1);
    }

    /// A failure that met a repetition is not remembered, so a later,
    /// path-independent proof is still found and remembered.
    #[test]
    fn a_failed_cycle_dependent_branch_then_a_path_independent_proof() {
        // 0 defence: replies 1, 4.
        // 1 attack: checks 2 (defence -> 0, a repetition) and 3 (mate): 1 mates,
        //   a failure that met the cycle.
        // 4 attack: check 5 defence -> 6 attack without a check: never mate.
        let g = G(vec![
            (false, vec![1, 4]),
            (true, vec![2, 3]),
            (false, vec![0]),
            (false, vec![]),
            (true, vec![5]),
            (false, vec![6]),
            (true, vec![]),
        ]);
        let mut w = new_walk();
        assert!(walk(&g, 0, 0, &mut w));
        assert!(
            !w.failed.contains(&(1, 1, 1)),
            "the cycle-dependent failure is not remembered"
        );
        assert!(!w.free.contains(&id(1, true)));
        for (node, attack) in [(0, false), (4, true), (5, false), (6, true)] {
            assert!(w.free.contains(&id(node, attack)), "{node}");
        }
        // A failure that met no repetition is remembered.
        assert!(w.failed.contains(&(0, 3, 1)));
    }
}
