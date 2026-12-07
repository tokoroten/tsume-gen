//! Full position keys of the unbounded prover's tables (Codex review r3,
//! 2026-11-28): every table compares the whole position, never a hash alone,
//! so two positions with the same hash can never share an entry.
//!
//! A [`Key`] packs a node's position and kind into 448 bits: the 81 squares
//! (5 bits each), the kind (2 bits; it fixes the side to move: an attack node
//! and a gate have the attacker to move, a defence node the defender), and
//! both hands (41 bits: the two pawn counts jointly in 9 bits, lance to gold
//! 3 bits a colour, bishop and rook 2).  That holds every position whose
//! squares hold valid piece codes (no promoted gold or king), with at most one
//! king a side, and whose material is within a shogi set's ([`fits`]): on
//! those the key is injective (an empty square's code 15 is that of a promoted
//! black king, which [`fits`] refuses; Codex review r4).  The prover answers
//! `Unknown` for any other root ([`super::NoMateProver::prove`]), and moves
//! keep all of it.
//!
//! The tables hash a key with [`Build`], whose output tests may cut to a few
//! bits ([`set_hash_bits_for_tests`]) to force collisions: the answers must
//! not change, since equality is always on the whole key.

use std::cell::Cell;
use std::hash::{BuildHasher, Hash, Hasher};

use super::Kind;
use crate::piece::{
    color_of, is_promoted, promotable_type, ptype, EMPTY, FLAG_PRESENT, MATERIAL_TOTAL, PT_K,
};
use crate::position::Position;

/// A node's whole position and kind (module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Key([u64; 7]);

/// The first bit of the kind; the squares are below it.
const KIND_BIT: usize = 405;
/// The first bit of the hands.
const HAND_BIT: usize = 407;
/// The bits of the hands in the last word (`HAND_BIT` is 384 + 23).
const BOARD_MASK_LAST: u64 = (1 << (HAND_BIT - 384)) - 1;
/// The code of an empty square (that of a promoted black king, which never
/// occurs).
const EMPTY_CODE: u64 = 15;

#[inline]
fn put(w: &mut [u64; 7], bit: usize, width: usize, v: u64) {
    let (i, s) = (bit / 64, bit % 64);
    w[i] |= v << s;
    if s + width > 64 {
        w[i + 1] |= v >> (64 - s);
    }
}

/// Writes `v` into the `width` bits at `bit`, clearing them first.
#[inline]
fn set(w: &mut [u64; 7], bit: usize, width: usize, v: u64) {
    let (i, s) = (bit / 64, bit % 64);
    let mask = (1u64 << width) - 1;
    w[i] &= !(mask << s);
    if s + width > 64 {
        w[i + 1] &= !(mask >> (64 - s));
    }
    put(w, bit, width, v);
}

/// Writes both hands of `pos` into the (clear) hand bits.
#[inline]
fn put_hands(w: &mut [u64; 7], pos: &Position) {
    let h = &pos.hands;
    put(w, HAND_BIT, 9, u64::from(h[0][0]) * 19 + u64::from(h[1][0]));
    let mut bit = HAND_BIT + 9;
    for t in 1..7 {
        let width = if t < 5 { 3 } else { 2 };
        for hand in h {
            put(w, bit, width, u64::from(hand[t]));
            bit += width;
        }
    }
    debug_assert_eq!(bit, 448);
}

impl Key {
    /// The key of `pos` as a node of kind `kind`.
    pub(super) fn of(kind: Kind, pos: &Position) -> Self {
        debug_assert!(fits(pos), "the material is beyond a shogi set's");
        let mut w = [0u64; 7];
        for (i, &c) in pos.board.iter().enumerate() {
            let v = if c == EMPTY {
                EMPTY_CODE
            } else {
                u64::from(c & 31)
            };
            put(&mut w, 5 * i, 5, v);
        }
        put(&mut w, KIND_BIT, 2, kind as u64);
        put_hands(&mut w, pos);
        Key(w)
    }

    /// The key of the position `after` as a node of kind `kind`, where
    /// `after` is the position this key's after `mv` (ubfast, 2026-11-30):
    /// only the squares `mv` touched, the kind and the hands are written, so
    /// the key equals [`Key::of`]`(kind, after)` (tests compare the two on
    /// random lines) without the 81 squares.
    #[inline]
    pub(super) fn after(self, kind: Kind, mv: crate::position::Move, after: &Position) -> Self {
        let mut w = self.0;
        let code = |c: u8| {
            if c == EMPTY {
                EMPTY_CODE
            } else {
                u64::from(c & 31)
            }
        };
        set(
            &mut w,
            5 * mv.to as usize,
            5,
            code(after.board[mv.to as usize]),
        );
        if !mv.is_drop() {
            set(
                &mut w,
                5 * mv.from as usize,
                5,
                code(after.board[mv.from as usize]),
            );
        }
        Key(w).with_kind(kind).with_hands(after)
    }

    /// This key with the kind `kind`.
    #[inline]
    pub(super) fn with_kind(self, kind: Kind) -> Self {
        let mut w = self.0;
        set(&mut w, KIND_BIT, 2, kind as u64);
        Key(w)
    }

    /// This key with the hands of `pos`.
    #[inline]
    fn with_hands(self, pos: &Position) -> Self {
        let mut w = self.0;
        w[6] &= BOARD_MASK_LAST;
        put_hands(&mut w, pos);
        Key(w)
    }

    /// The node's kind.
    pub(super) fn kind(self) -> Kind {
        match (self.0[KIND_BIT / 64] >> (KIND_BIT % 64)) & 3 {
            0 => Kind::Attack,
            1 => Kind::Defense,
            _ => Kind::Gate,
        }
    }

    /// The key of the node's board: the kind and the squares, no hands (hand
    /// dominance compares hands on one board).
    pub(super) fn board(self) -> Self {
        let mut w = self.0;
        w[6] &= BOARD_MASK_LAST;
        Key(w)
    }

    pub(super) fn digest(&self) -> u64 {
        let mut h: u64 = 0x243f_6a88_85a3_08d3;
        for &x in &self.0 {
            h = (h ^ x).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            h ^= h >> 29;
        }
        h
    }
}

impl Hash for Key {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.digest());
    }
}

/// Whether `pos` has a [`Key`] of its own: every square empty or a valid
/// piece code (present, no bits beyond the colour, no promoted gold or king),
/// at most one king a side, and the material (board and hands, by unpromoted
/// type) within a shogi set's, so that the hands fit.  On such positions
/// [`Key::of`] is injective.
pub(super) fn fits(pos: &Position) -> bool {
    let mut total = [0u32; 8];
    let mut kings = [0u32; 2];
    for &c in &pos.board {
        if c == EMPTY {
            continue;
        }
        if c & FLAG_PRESENT == 0 || c & !63 != 0 || (is_promoted(c) && !promotable_type(ptype(c))) {
            return false;
        }
        if ptype(c) == PT_K {
            kings[usize::from(color_of(c))] += 1;
        }
        total[usize::from(ptype(c))] += 1;
    }
    if kings.iter().any(|&k| k > 1) {
        return false;
    }
    for hand in &pos.hands {
        for t in 0..7 {
            total[t] += u32::from(hand[t]);
        }
    }
    (0..7).all(|t| total[t] <= u32::from(MATERIAL_TOTAL[t]))
}

/// The material of `pos` by unpromoted type (board and both hands, kings
/// included): constant along every line of play, so the defender's hand is
/// fixed by the board and the attacker's hand only among positions of equal
/// material, which hand dominance assumes.
pub(super) fn material(pos: &Position) -> [u32; 8] {
    let mut total = [0u32; 8];
    for &c in &pos.board {
        if c != EMPTY {
            total[usize::from(ptype(c))] += 1;
        }
    }
    for hand in &pos.hands {
        for t in 0..7 {
            total[t] += u32::from(hand[t]);
        }
    }
    total
}

thread_local! {
    static MASK: Cell<u64> = const { Cell::new(u64::MAX) };
}

/// Tests only: the tables built from now on on this thread keep only the
/// low `bits` of every hash (`None`: all of them), so that many keys collide.
/// The answers, the statistics and the certificates must not change.
pub fn set_hash_bits_for_tests(bits: Option<u32>) {
    let mask = match bits {
        Some(b) if b < 64 => (1u64 << b) - 1,
        _ => u64::MAX,
    };
    MASK.with(|m| m.set(mask));
}

/// The tables' hasher ([`Key`]'s digest, mixed; module docs).
#[derive(Clone, Copy, Debug)]
pub(super) struct Build {
    mask: u64,
}

impl Default for Build {
    fn default() -> Self {
        Self {
            mask: MASK.with(Cell::get),
        }
    }
}

impl BuildHasher for Build {
    type Hasher = KeyHasher;
    fn build_hasher(&self) -> KeyHasher {
        KeyHasher {
            h: 0,
            mask: self.mask,
        }
    }
}

pub(super) struct KeyHasher {
    h: u64,
    mask: u64,
}

impl Hasher for KeyHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }
    fn write_u64(&mut self, x: u64) {
        self.h = (self.h.rotate_left(26) ^ x).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    fn write_u32(&mut self, x: u32) {
        self.write_u64(u64::from(x));
    }
    fn write_u8(&mut self, x: u8) {
        self.write_u64(u64::from(x));
    }
    fn write_usize(&mut self, x: usize) {
        self.write_u64(x as u64);
    }
    fn finish(&self) -> u64 {
        let mut z = self.h;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) & self.mask
    }
}

/// A map keyed by [`Key`]s (or pairs with one) with [`Build`].
pub(super) type Map<K, V> = std::collections::HashMap<K, V, Build>;
/// A set of [`Key`]s with [`Build`].
pub(super) type Set<K> = std::collections::HashSet<K, Build>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sfen::parse_sfen;

    #[test]
    fn a_key_is_the_whole_position_and_kind() {
        let a = parse_sfen("4k1gR1/9/3S5/9/9/9/9/9/9 b r2b3g3s4n4l18p 1").unwrap();
        let b = parse_sfen("4k1gR1/9/3S5/9/9/9/9/9/9 b r2b3g3s4n4l17p 1").unwrap();
        let ka = Key::of(Kind::Attack, &a);
        assert_eq!(ka.kind(), Kind::Attack);
        assert_eq!(Key::of(Kind::Gate, &a).kind(), Kind::Gate);
        assert_ne!(ka, Key::of(Kind::Gate, &a));
        assert_ne!(ka, Key::of(Kind::Attack, &b));
        assert_eq!(ka.board(), Key::of(Kind::Attack, &b).board());
        assert_eq!(ka.board().kind(), Kind::Attack);
        assert!(fits(&a));
    }

    /// ubfast (2026-11-30): the incremental key of a child is the whole
    /// key, on random lines of play (drops, captures, promotions, both
    /// sides) from several roots, for every kind.
    #[test]
    fn the_key_after_a_move_is_the_key_of_the_position_after_it() {
        let roots = [
            "4k1gR1/9/3S5/9/9/9/9/9/9 b r2b3g3s4n4l18p 1",
            "9/9/9/9/9/9/2+R4+N1/7SR/7k1 b 2b4g3s3n4l18p 1",
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
            "9/9/8+B/6+B1k/6g2/8S/6+R2/9/9 w r3g3s4n4l18p 1",
        ];
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut checked = 0;
        for root in roots {
            for _ in 0..40 {
                let mut pos = parse_sfen(root).unwrap();
                let mut key = Key::of(Kind::Attack, &pos);
                for _ in 0..30 {
                    let moves = crate::legal_moves_sorted(&pos);
                    if moves.is_empty() {
                        break;
                    }
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    let m = moves[(seed % moves.len() as u64) as usize];
                    pos.make(m);
                    for kind in [Kind::Attack, Kind::Defense, Kind::Gate] {
                        assert_eq!(
                            key.after(kind, m, &pos),
                            Key::of(kind, &pos),
                            "{root} {m:?}"
                        );
                        checked += 1;
                    }
                    key = key.after(Kind::Defense, m, &pos);
                }
            }
        }
        assert!(checked > 1000);
    }

    /// Codex review r4 (2026-11-28): on the positions [`fits`] takes, the key
    /// tells every piece apart -- each type, promoted or not, of either colour
    /// on one square, against the empty square and each other -- and the kind
    /// (the side to move); a promoted gold or king (a promoted black king's
    /// code is the empty square's), a code without its present bit or with
    /// stray bits, and a second king of a side are refused.
    #[test]
    fn the_key_is_injective_where_it_fits() {
        use crate::piece::{code, BLACK, PT_G, WHITE};
        let base = parse_sfen("4k4/9/9/9/9/9/9/9/9 b 2p 1").unwrap();
        let square = 40; // 5e, empty in `base`
        assert_eq!(base.board[square], EMPTY);
        let mut seen = vec![(Key::of(Kind::Attack, &base), "empty".to_string())];
        for color in [BLACK, WHITE] {
            for t in 0..8u8 {
                for promoted in [false, true] {
                    let mut pos = base.clone();
                    pos.board[square] = code(color, t, promoted);
                    let legal = (!promoted || promotable_type(t)) && !(t == PT_K && color == WHITE);
                    assert_eq!(
                        fits(&pos),
                        legal,
                        "colour {color} type {t} promoted {promoted}"
                    );
                    if legal {
                        seen.push((
                            Key::of(Kind::Attack, &pos),
                            format!("{color}/{t}/{promoted}"),
                        ));
                    }
                }
            }
        }
        for (i, (ka, a)) in seen.iter().enumerate() {
            for (kb, b) in &seen[i + 1..] {
                assert_ne!(ka, kb, "{a} and {b}");
            }
        }
        // The alias the code space allowed: a promoted black king is 15.
        let mut alias = base.clone();
        alias.board[square] = code(BLACK, PT_K, true);
        assert_eq!(alias.board[square] & 31, 15);
        assert!(!fits(&alias));
        let mut gold = base.clone();
        gold.board[square] = code(WHITE, PT_G, true);
        assert!(!fits(&gold));
        // Not a piece code: no present bit, or bits beyond the colour.
        for bad in [
            5u8,
            15,
            64 | code(BLACK, 0, false),
            128 | code(WHITE, 3, false),
        ] {
            let mut pos = base.clone();
            pos.board[square] = bad;
            assert!(!fits(&pos), "{bad:#x}");
        }
        // A second king of a side (and of each side: one each is fine).
        let mut two = base.clone();
        two.board[square] = base.board[4];
        assert!(!fits(&two));
        let mut both = base.clone();
        both.board[square] = code(BLACK, PT_K, false);
        assert!(fits(&both));
        both.board[0] = code(BLACK, PT_K, false);
        assert!(!fits(&both));
        // The side to move is the kind's: the same board and hands, another kind.
        let mut white = base.clone();
        white.side = WHITE;
        assert_eq!(Key::of(Kind::Attack, &white), Key::of(Kind::Attack, &base));
        assert_ne!(Key::of(Kind::Defense, &white), Key::of(Kind::Attack, &base));
        assert_ne!(Key::of(Kind::Gate, &base), Key::of(Kind::Defense, &base));
    }
}
