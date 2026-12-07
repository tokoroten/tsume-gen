//! Hand dominance for the plain mode ([`super::NoMateProver::with_hand_dominance`]).
//!
//! Two positions with the same board and side to move differ only in the
//! hands.  If the attacker holds at least as much in one (and so, the pieces
//! being conserved, the defender at most as much), every mate of the weaker
//! one is a mate of the stronger one, and every never-mate of the stronger
//! one is a never-mate of the weaker one (the formal model's
//! `HandRules.hand_dominance`, `hand_dominance_noMate`; a pawn's check is
//! adjacent, so a drop-pawn mate does not depend on the defender's hand).
//! This holds for plain mates at any length, not for rule F's lengths, so it
//! is used only by the plain mode, and only by the search: the certificates
//! are checked without it.
//!
//! * **Proof pieces**: a proof records the attacker's pieces it needs; it
//!   proves every position of the same board whose attacker holds at least
//!   those.  Through a check, the child's pieces plus the piece dropped, less
//!   the piece captured.  Through a defence, the most any reply needs, and
//!   every piece of a type the defender lacks and could drop to interpose
//!   (given to the defender, it would be a new reply).
//! * **Disproof pieces**: a disproof records the most the attacker may hold;
//!   it disproves every position of the same board whose attacker holds at
//!   most that.  Through a defence, the reply's child's pieces, less what the
//!   defender must keep for a drop reply.  Through the checks, the least any
//!   check allows, plus the piece dropped, less the piece captured, and no
//!   piece of a type the attacker lacks and could drop to check.  A disproof
//!   that used a repetition (closed at its cycle's root) records the exact
//!   hand.
//! * **Inferior repetition**: a position met on the search's own path with the
//!   same board and side to move where the attacker held at least as much is
//!   the attacker's failure on that path, as a repetition (any mate through it
//!   is a mate played from the earlier, stronger position directly).

use super::key::{Key, Map};
use super::{Move, Position};

/// The attacker's hand (`P L N S G B R`).
pub(super) type Hand = [u8; 7];

/// The most a disproof allows of a type: any number.
pub(super) const ANY: u8 = u8::MAX;

/// The key of a board: the node's kind (so the side to move) and the
/// squares, no hands (`Key::board`; compared whole, Codex review r3).
pub(super) type BoardKey = Key;

/// A solved position's facts for its board.
#[derive(Clone, Copy, Debug)]
pub(super) struct Fact {
    /// Proof pieces (a proof) or disproof pieces (a disproof).
    pub pieces: Hand,
    pub proof: bool,
    /// [`super::Entry::order`] of a proof.
    pub order: u32,
}

impl Fact {
    /// Whether the fact holds for a position of its board whose attacker
    /// holds `hand`.
    pub fn covers(&self, hand: &Hand) -> bool {
        if self.proof {
            hand.iter().zip(&self.pieces).all(|(h, p)| h >= p)
        } else {
            hand.iter().zip(&self.pieces).all(|(h, p)| h <= p)
        }
    }
}

/// The dominance tables.
#[derive(Default)]
pub(super) struct Dom {
    pub facts: Map<BoardKey, Vec<Fact>>,
    /// Hands of path-dependent disproofs (the checker's hints).
    pub hinted: Map<BoardKey, Vec<Hand>>,
}

impl Dom {
    /// A proof covering `hand` (the one found first), or a disproof.
    pub fn lookup(&self, board: BoardKey, hand: &Hand) -> Option<Fact> {
        let facts = self.facts.get(&board)?;
        let proof = facts
            .iter()
            .filter(|f| f.proof && f.covers(hand))
            .min_by_key(|f| f.order);
        proof
            .or_else(|| facts.iter().find(|f| !f.proof && f.covers(hand)))
            .copied()
    }

    /// The least order of a proof covering `hand` below `bound`.
    pub fn proof_order(&self, board: BoardKey, hand: &Hand, bound: u32) -> Option<u32> {
        self.facts
            .get(&board)?
            .iter()
            .filter(|f| f.proof && f.order < bound && f.covers(hand))
            .map(|f| f.order)
            .min()
    }

    pub fn add(&mut self, board: BoardKey, fact: Fact) {
        self.facts.entry(board).or_default().push(fact);
    }

    /// Whether a disproof or a path-dependent disproof covers `hand`.
    pub fn hints(&self, board: BoardKey, hand: &Hand) -> bool {
        let solved = self
            .facts
            .get(&board)
            .is_some_and(|fs| fs.iter().any(|f| !f.proof && f.covers(hand)));
        solved
            || self
                .hinted
                .get(&board)
                .is_some_and(|hs| hs.iter().any(|h| hand.iter().zip(h).all(|(a, b)| a <= b)))
    }
}

/// `hand` of a position: the attacker's.
pub(super) fn hand_of(pos: &Position, attacker: u8) -> Hand {
    pos.hands[attacker as usize]
}

/// The attacker's hand change from `parent` to `child` (child minus parent).
fn delta(parent: &Hand, child: &Hand) -> [i16; 7] {
    let mut d = [0i16; 7];
    for t in 0..7 {
        d[t] = i16::from(child[t]) - i16::from(parent[t]);
    }
    d
}

/// Proof pieces of an attack node through the check to a child needing
/// `child`.
pub(super) fn proof_through_check(node: &Hand, child_hand: &Hand, child: &Hand) -> Hand {
    let d = delta(node, child_hand);
    let mut p = [0u8; 7];
    for t in 0..7 {
        p[t] = (i16::from(child[t]) - d[t]).clamp(0, i16::from(node[t])) as u8;
    }
    p
}

/// Disproof pieces of an attack node from one check's child allowing `child`.
pub(super) fn disproof_through_check(node: &Hand, child_hand: &Hand, child: &Hand) -> Hand {
    let d = delta(node, child_hand);
    let mut p = [0u8; 7];
    for t in 0..7 {
        p[t] = if child[t] == ANY {
            ANY
        } else {
            (i16::from(child[t]) - d[t]).clamp(i16::from(node[t]), i16::from(ANY - 1)) as u8
        };
    }
    p
}

/// The piece types (indices) a side could drop in `pos` if it held one of
/// each type it lacks: those whose drop the generator `gen` (the side's
/// moves: checks for the attacker, legal replies for the defender) yields.
pub(super) fn droppable_lacking(
    pos: &Position,
    side: u8,
    mut gen: impl FnMut(&mut Position) -> Vec<Move>,
) -> [bool; 7] {
    let mut probe = pos.clone();
    let mut lacking = [false; 7];
    for (count, lacks) in probe.hands[side as usize].iter_mut().zip(&mut lacking) {
        if *count == 0 {
            *count = 1;
            *lacks = true;
        }
    }
    let mut out = [false; 7];
    if !lacking.iter().any(|&l| l) {
        return out;
    }
    probe.refresh();
    for m in gen(&mut probe) {
        if m.is_drop() && lacking[m.piece as usize] {
            out[m.piece as usize] = true;
        }
    }
    out
}
