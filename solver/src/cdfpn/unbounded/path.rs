//! The open path's positions (ubfast, 2026-11-30): one open-addressed table
//! of fixed size, indexed by the board (the kind and the squares, no hands),
//! so that a position on the path (a repetition) and the open positions of a
//! board (hand dominance's inferior repetition) are found on one probe run,
//! without the hash maps' inserts and removals per node.
//!
//! The path is a stack: an entry is removed only when it is the latest one
//! still in the table, so no probe run of an entry still present ever passed
//! over its slot after it was filled (any entry that did was inserted later,
//! and is gone), and emptying the slot breaks no run.  Lookups compare the
//! whole key; the table never decides by a hash.

use super::dominance::Hand;
use super::key::Key;

/// Slots: twice [`super::MAX_DEPTH`] rounded up to a power of two, so the
/// load stays below a half on the deepest path.
const SLOTS: usize = 2048;
const _: () = assert!(SLOTS >= 2 * super::MAX_DEPTH as usize && SLOTS.is_power_of_two());

#[derive(Clone, Copy)]
struct Slot {
    key: Key,
    depth: u32,
    hand: Hand,
}

pub(super) struct PathTable {
    slots: Vec<Option<Slot>>,
}

impl Default for PathTable {
    fn default() -> Self {
        Self {
            slots: vec![None; SLOTS],
        }
    }
}

impl PathTable {
    fn start(board: Key) -> usize {
        (board.digest() as usize) & (SLOTS - 1)
    }

    /// Pushes the open node `key` at `depth` (the attacker's hand `hand`).
    pub(super) fn insert(&mut self, key: Key, depth: u32, hand: Hand) {
        let mut i = Self::start(key.board());
        while self.slots[i].is_some() {
            i = (i + 1) & (SLOTS - 1);
        }
        self.slots[i] = Some(Slot { key, depth, hand });
    }

    /// Pops the open node `key` (the latest one in the table).
    pub(super) fn remove(&mut self, key: Key) {
        let mut i = Self::start(key.board());
        while let Some(s) = self.slots[i] {
            if s.key == key {
                self.slots[i] = None;
                return;
            }
            i = (i + 1) & (SLOTS - 1);
        }
        debug_assert!(false, "a popped node is on the path");
    }

    /// The depth of `key` on the path.
    pub(super) fn depth_of(&self, key: Key) -> Option<u32> {
        let mut i = Self::start(key.board());
        while let Some(s) = self.slots[i] {
            if s.key == key {
                return Some(s.depth);
            }
            i = (i + 1) & (SLOTS - 1);
        }
        None
    }

    /// The shallowest open node of the board `board` whose attacker held at
    /// least `hand` of every type (hand dominance's inferior repetition).
    pub(super) fn inferior(&self, board: Key, hand: &Hand) -> Option<u32> {
        let mut i = Self::start(board);
        let mut best: Option<u32> = None;
        while let Some(s) = self.slots[i] {
            if s.key.board() == board && hand.iter().zip(&s.hand).all(|(a, b)| a <= b) {
                best = Some(best.map_or(s.depth, |d| d.min(s.depth)));
            }
            i = (i + 1) & (SLOTS - 1);
        }
        best
    }

    pub(super) fn clear(&mut self) {
        self.slots.iter_mut().for_each(|s| *s = None);
    }
}
