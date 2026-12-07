//! The unbounded no-mate prover (rule B, stage 1): "is this position never
//! mate, at any bound?", answered without a ply bound, deterministically, on
//! one thread, within a node budget.
//!
//! The design follows the published literature -- df-pn (Nagai 2002), the
//! graph-history-interaction problem and its path-dependent disproofs
//! (Kishimoto & Müller 2004), the threshold controlling algorithm (Kishimoto
//! 2010) -- and a reading of the design of KomoringHeights (GPLv3); no code
//! of KomoringHeights is used.
//!
//! # Two modes, one question
//!
//! "Mate at some length" does not depend on rule F: the classical futile
//! interposition changes how long a mate is, never whether there is one (the
//! formal model's `unbounded_equiv`).  So the question has two searches:
//!
//! * [`NoMateProver::plain`]: plain AND/OR, every legal reply a defence.  Its
//!   `Mate` and its `NeverMate` both come with a certificate.
//! * [`NoMateProver::new`]: rule F's counting, below.  Its `NeverMate` comes
//!   with a certificate; its `Mate` is conservative (a gate) and no verdict.
//! * [`NoMateProver::with_hand_dominance`] on the plain mode: the search also
//!   uses other hands on the same board (module `dominance`).  Sound for the
//!   plain question only, never for rule F's lengths; the certificates do not
//!   use it.
//!
//! The table has a cap ([`TABLE_CAP`]): reaching it drops the unsolved
//! entries, which only steer the search.
//!
//! # The search
//!
//! A df-pn over attack nodes (the attacker to move), defence nodes (the
//! defender to move, in check) and, with rule F, **gates** (below), keyed by
//! the **position alone** (board, hands, side to move; no bound), children in
//! USI order.
//!
//! * With rule F the defence node's replies are counted as the classical AND
//!   node counts them, the rule the disproof walk uses (`cdfpn/horizon.rs`): a
//!   drop rule F2 proves futile is no reply, and every reply futile is mate.
//!   On a credit line an interposition drop `r` refutes for good only through
//!   its gate: the attack node `C_r` after it never mate **and** every capture
//!   form's defence node `E` never mate (then no `E` ever makes `r` useless,
//!   rule F).  A gate aggregates like an attack node (never mate when all its
//!   parts are, mate -- `r` no escape -- when one part mates).
//! * A position met again **on the search's own path** is the attacker's
//!   failure on that path (perpetual check is no mate).  The disproof it gives
//!   depends on the path, so it carries the depth of the open node it met
//!   (Tarjan's low link): passed up and kept by the frames on the path, never
//!   written to the table as a disproof, until it reaches the node at that
//!   depth, where the cycle closes: the disproof is then the position's own
//!   (its proof used no open node above it) and is written.  A path-dependent
//!   disproof leaves only a hint (for the checker), never a value
//!   the search trusts.
//! * A proof (mate) never uses a repetition, so it is the position's own.
//! * Leaves found when the parent is expanded: an attack node without a check
//!   is never mate, a defence node without a counted reply is mate (the 1-ply
//!   mate test of the parent).
//! * TCA (threshold controlling): a node whose children include one on the
//!   path or held path-dependent runs its child on thresholds one larger, so
//!   that the search does not stall on a cycle.
//! * A path deeper than [`MAX_DEPTH`] stops the search: unknown, never a
//!   disproof.
//!
//! # The verdict
//!
//! The search's answer is not the verdict; a certificate checked by
//! [`verify_certificate`] is (the certificates' section at the end).  The
//! certificates are those of the formal specification (`noMateCertOK`,
//! `escapeCertOK`, `mateCertOK`), over the plain game and whole positions, so
//! an error in the search (its path handling, TCA, the table) can only turn
//! an answer into `Unknown`.  For `NeverMate` the search's [`Checker`] first
//! finds a **closed set** `S` of attack positions around the root (every
//! check from a member has a legal reply back into `S`), reading the table
//! for hints only; such a set has no mate at any length.  For the plain
//! mode's `Mate` the proof is read from the table in the order proofs were
//! found, which is the certificate's rank.
//!
//! # Determinism
//!
//! One thread, USI order, a node budget; the tables are maps read by key only
//! (never iterated).  The answer and every count are a function of the
//! position and the budget, whatever `--prober-threads` says: the prover
//! shares no state with the classical prober.

use std::collections::HashMap;

mod dominance;
mod key;
mod path;
pub mod pool;
pub mod split;

use self::dominance::{hand_of, BoardKey, Dom, Fact, Hand, ANY};
pub use self::key::set_hash_bits_for_tests;
use self::key::{Build, Key, Map, Set};
use super::search::credit_line;
use crate::movegen::{MoveBuf, Safety};
use crate::position::{Move, Position};
use crate::solver::{capture_forms_of, sliding_check_line, Futility};

/// Infinity for proof and disproof numbers.
const INF: u32 = u32::MAX;
/// The largest threshold.
const TOP: u32 = INF - 1;
/// The deepest path the search follows; deeper is unknown.
pub const MAX_DEPTH: u32 = 1_000;
/// Checker steps per search node of the budget, plus [`CHECKER_STEPS_EXTRA`].
const CHECKER_STEPS_SHARE: u64 = 4;
const CHECKER_STEPS_EXTRA: u64 = 1 << 20;
/// "No open node used" for a disproof's low link.
const NONE: u32 = u32::MAX;
/// A checker member without a chosen reply.
const NO_CHOICE: u32 = u32::MAX;
/// The no-mate certificate's tag (`<tag>.<base64url>`, [`verify_certificate`]).
pub const CERTIFICATE_VERSION: &str = "nm2";
/// The mate certificate's tag (the plain mode's `Mate`).
pub const MATE_CERTIFICATE_VERSION: &str = "m1";

/// The prover's answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoMate {
    /// Never mate at any bound: the search disproved it and the checker
    /// verified a closed set.
    NeverMate,
    /// The search found a mate (of some length; no bound).  In the plain
    /// mode ([`NoMateProver::plain`]) a mate certificate backs it; in the
    /// rule F mode it is conservative (a credit gate's part mating) and no
    /// verdict.
    Mate,
    /// The budget, the depth cap or the checker stopped it.
    Unknown,
}

impl NoMate {
    pub fn as_str(self) -> &'static str {
        match self {
            NoMate::NeverMate => "neverMate",
            NoMate::Mate => "mate",
            NoMate::Unknown => "unknown",
        }
    }
}

/// Counters of one [`NoMateProver`] (measurement).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NoMateStats {
    /// Nodes expanded by the search.
    pub nodes: u64,
    /// Children met on the search's own path.
    pub repetitions: u64,
    /// Path-dependent disproofs closed at their cycle's root (written).
    pub promoted: u64,
    /// Path-dependent disproofs passed up unwritten.
    pub tainted: u64,
    /// Positions in the checker's closed set (0 when not checked).
    pub closed_set: u64,
    /// Checker steps.
    pub checker_steps: u64,
    /// Attack positions of the certificate's closed set (no-mate) or proof
    /// (mate); 0 without a certificate.
    pub certificate_positions: u64,
    /// The certificate's choices (bytes of the varints before base64).
    pub certificate_bytes: u64,
    /// A certified `Mate` (the plain mode's, or a rule F mode's expanded): the
    /// most plies to mate along its proof (an upper bound on the mate's
    /// length; plain mates within `k` are rule F mates within `k`).  0
    /// otherwise.
    pub mate_proof_plies: u32,
    /// Hand dominance: children settled by another position's fact.
    pub dominated: u64,
    /// Hand dominance: children cut as an inferior repetition on the path.
    pub inferior: u64,
    /// Table collections (the table reached its cap).
    pub collections: u64,
    /// A split job (v2): attack nodes settled by a shared fact.
    pub shared_hits: u64,
    /// Superior repetitions (round 5, [`NoMateProver::with_pump`]): attack
    /// children met on the path with the same board and a strictly larger
    /// attacker's hand, taken as the attacker's win on that path.
    pub pumped: u64,
    /// Path-dependent proofs passed up unwritten (through a superior
    /// repetition whose ancestor was still open).
    pub pump_tainted: u64,
    /// Attack positions of the last mate certificate that took a pump's
    /// check (the cycle unrolled, [`MateProof`]); 0: the certificate uses no
    /// superior repetition.
    pub pump_unrolled: u64,
    /// Ancestors of superior repetitions proved (the path-dependent proofs
    /// that reached the node they leaned on).
    pub pump_resolved: u64,
    /// The lazy interposition drops ([`NoMateProver::with_lazy_drops`]):
    /// drops expanded after the drop of the piece before them on the same
    /// square was proved.
    pub lazy_late: u64,
    /// The lazy promotions ([`NoMateProver::with_lazy_promotions`]): moves
    /// without promotion expanded after the promotion was decided (a
    /// defender's proved, an attacker's disproved).
    pub lazy_promo_late: u64,
    /// Of `lazy_late` and `lazy_promo_late`: the deferred moves expanded by
    /// the fallback ([`NoMateProver::with_lazy_fallback`]), their group's
    /// latest child still open but past the threshold.
    pub lazy_fallback: u64,
}

/// The table's default cap in entries ([`NoMateProver::set_table_cap`]): the
/// unsolved entries are dropped when it is reached (they only steer the
/// search), the solved ones kept; the search stops (unknown) when the solved
/// ones alone fill three quarters of it.  Kept below seven eighths of a
/// power of two: 2^25 buckets of 73 bytes (a 448-bit key, the entry and the
/// control byte), about 2.45 GB, taken at once at an eighth of the cap
/// ([`RESERVE_AT`]) and kept at that size through every collection
/// ([`NoMateProver::collect`]; measured 2026-11-28 on the bench's C0001, rule
/// F mode: peak 7.0 GB before, 2.6 GB after).
pub const TABLE_CAP: usize = 28_000_000;

/// The table takes its cap's buckets when it holds a `1 / RESERVE_AT` of
/// the cap ([`NoMateProver::write`]): a prover that stays small never
/// allocates them (rule B's 2,000,000-node rung asks many provers, possibly
/// on many threads), one that grows does it while the old table is small
/// (2^22 buckets, about 0.3 GB).
const RESERVE_AT: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Kind {
    Attack,
    Defense,
    Gate,
}

// The key of a node: its kind and its whole position (a gate: the position
// after its drop), `key::Key`.

#[derive(Clone, Copy, Debug)]
struct Entry {
    pn: u32,
    dn: u32,
    /// A proof's place in the order proofs were found (`pn == 0` only): a
    /// proved node's proof uses only proofs found before it, which is the
    /// rank of the mate certificate.
    order: u32,
}

/// The replies of a defence node as counted (module docs).
enum Replies {
    /// Mate: no legal reply in check, or every reply an F2-futile drop.
    Mated,
    /// Not in check without a reply: never mate (cannot follow a check).
    Stalemate,
    /// The plain replies, and on a credit line its interposition drops and the
    /// checker's square.
    Moves {
        plain: Vec<Move>,
        drops: Vec<Move>,
        checker: u8,
    },
}

/// Move generation and rule F's counting, shared by the search and the checker.
struct Rules {
    buf: MoveBuf,
    futility: Futility,
    futile_buf: Vec<Option<u32>>,
    attacker: u8,
    /// Plain AND/OR: every legal reply is a reply (no rule F).
    plain: bool,
}

impl Rules {
    fn new(attacker: u8, plain: bool) -> Self {
        Self {
            buf: MoveBuf::new(),
            futility: Futility::new(),
            futile_buf: Vec::new(),
            attacker,
            plain,
        }
    }

    /// Every legal reply (USI order): the game of the certificates.
    fn legal_replies(&mut self, pos: &mut Position) -> Vec<Move> {
        let safety = Safety::new(pos);
        let range = self.buf.gen_legal_with(pos, true, &safety);
        Move::sort_usi(&mut self.buf.buf[range.clone()]);
        let moves = self.buf.buf[range.clone()].to_vec();
        self.buf.buf.truncate(range.start);
        moves
    }

    /// The attacker's checks (USI order).
    fn checks(&mut self, pos: &mut Position) -> Vec<Move> {
        let range = self.buf.gen_checks(pos, true);
        let mut checks = self.buf.buf[range.clone()].to_vec();
        self.buf.buf.truncate(range.start);
        Move::sort_usi(&mut checks);
        checks
    }

    /// The number of the attacker's checks.
    fn count_checks(&mut self, pos: &mut Position) -> u32 {
        let range = self.buf.gen_checks(pos, true);
        let n = range.len() as u32;
        self.buf.buf.truncate(range.start);
        n
    }

    /// Whether the attacker has a check.
    fn has_check(&mut self, pos: &mut Position) -> bool {
        let range = self.buf.gen_checks(pos, true);
        let any = !range.is_empty();
        self.buf.buf.truncate(range.start);
        any
    }

    /// The counted replies (USI order).
    fn replies(&mut self, pos: &mut Position) -> Replies {
        let safety = Safety::new(pos);
        let range = self.buf.gen_legal_with(pos, true, &safety);
        Move::sort_usi(&mut self.buf.buf[range.clone()]);
        let count = range.len();
        if count == 0 {
            self.buf.buf.truncate(range.start);
            return if pos.is_in_check(pos.side) {
                Replies::Mated
            } else {
                Replies::Stalemate
            };
        }
        if self.plain {
            let plain = self.buf.buf[range.clone()].to_vec();
            self.buf.buf.truncate(range.start);
            return Replies::Moves {
                plain,
                drops: Vec::new(),
                checker: 0,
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
            let plain: Vec<Move> = moves
                .iter()
                .zip(futile.iter())
                .filter(|(_, &f)| !f)
                .map(|(&m, _)| m)
                .collect();
            return if plain.is_empty() {
                Replies::Mated
            } else {
                Replies::Moves {
                    plain,
                    drops: Vec::new(),
                    checker: 0,
                }
            };
        }
        let line = credit_line(pos, self.attacker, &moves);
        match (line, sliding_check_line(pos, self.attacker)) {
            (Some(line), Some(slider)) => {
                let (drops, plain) = moves.iter().partition(|&&m| line.interposes(m));
                Replies::Moves {
                    plain,
                    drops,
                    checker: slider.checker,
                }
            }
            _ => Replies::Moves {
                plain: moves,
                drops: Vec::new(),
                checker: 0,
            },
        }
    }

    /// The plain mode's leaf width of the defence node `pos`: `None` when it
    /// is mated (no legal reply in check), `Some(0)` when it is not in check
    /// without a reply (stalemate), else the legal replies less those the
    /// lazy plan defers (`drops`: a square's drops after the first; `promo`:
    /// a bishop's, rook's or pawn's move without promotion beside the one
    /// with it), the deferred drops counted back with `count`: the width
    /// `lazy_plan` gives, without sorting or lists.
    fn plain_width(
        &mut self,
        pos: &mut Position,
        drops: bool,
        promo: bool,
        count: bool,
    ) -> Option<u32> {
        use crate::piece::{PT_B, PT_P, PT_R};
        let safety = Safety::new(pos);
        let range = self.buf.gen_legal_with(pos, true, &safety);
        let moves = &self.buf.buf[range.clone()];
        let n = moves.len() as u32;
        if n == 0 {
            self.buf.buf.truncate(range.start);
            return if pos.is_in_check(pos.side) {
                None
            } else {
                Some(0)
            };
        }
        let mut deferred_drops = 0u32;
        let mut deferred_promo = 0u32;
        if drops {
            // Drops on a square beyond its first.
            let mut seen = [0u8; 81];
            for m in moves.iter().filter(|m| m.is_drop()) {
                seen[m.to as usize] += 1;
            }
            deferred_drops = seen.iter().map(|&c| u32::from(c.saturating_sub(1))).sum();
        }
        if promo {
            for m in moves.iter() {
                if m.is_drop() || !m.promote || ![PT_B, PT_R, PT_P].contains(&m.piece) {
                    continue;
                }
                let other = Move {
                    promote: false,
                    ..*m
                };
                if moves.contains(&other) {
                    deferred_promo += 1;
                }
            }
        }
        self.buf.buf.truncate(range.start);
        let waiting = if count { deferred_drops } else { 0 };
        Some((n - deferred_drops - deferred_promo + waiting).max(1))
    }

    /// The capture forms of the drop `r` on `pos` (the position after it),
    /// the checker on `checker`.
    fn capture_forms(&mut self, pos: &mut Position, checker: u8, r: Move) -> Vec<Move> {
        capture_forms_of(&mut self.buf, self.attacker, pos, checker, r.to)
            .into_iter()
            .flatten()
            .collect()
    }
}

/// One child in a frame.
struct Child {
    /// The move to it (`None`: a gate's attack part, the gate's own position).
    mv: Option<Move>,
    key: Key,
    /// A gate: the checker's square.
    checker: u8,
    /// A path-dependent disproof this frame holds for the child.
    local: Option<(u32, u32, u32)>,
    /// Hand dominance: the child's board and the attacker's hand there.
    board: BoardKey,
    hand: Hand,
    /// The child's place among the node's moves without the lazy delays
    /// (the eager order): ties between children go to the lower, so a
    /// deferred move expanded late is chosen as the eager search would
    /// (round 8: the check without promotion sorts before the promoting one).
    rank: u32,
}

/// The unbounded no-mate prover.  Every table entry is a fact about a
/// position, so one prover may answer several questions of one attacker.
pub struct NoMateProver {
    rules: Rules,
    tt: Map<Key, Entry>,
    /// The nodes a path-dependent disproof was found at (for the checker only;
    /// the search never reads them).
    hints: Set<Key>,
    path: path::PathTable,
    budget: u64,
    aborted: bool,
    stats: NoMateStats,
    /// The drop of the gate about to be expanded (its capture square).
    gate_drop: Option<Move>,
    /// The certificate of the last `NeverMate` ([`verify_certificate`]).
    certificate: Option<String>,
    /// Path-dependent disproofs by the exact path that reached them (its id
    /// in `trie`): the low link.  A claim made on one path holds whenever the
    /// same path is open again (the same open nodes at the same depths), so
    /// the search reuses it there and nowhere else.
    on_path: Map<u32, u32>,
    /// The paths of `on_path` and their prefixes, interned: (the id of the
    /// path to the parent, or [`ROOT_PATH`]; the node's key) -> the id of the
    /// path to the node.  Equal ids are equal paths, compared whole (Codex
    /// review r3, 2026-11-28: no path digest).
    trie: Map<(u32, Key), u32>,
    /// The open path: each node's key and its id in `trie` (`None`: not
    /// interned yet).
    stack: Vec<(Key, Option<u32>)>,
    /// Proofs found so far ([`Entry::order`]).
    proofs: u32,
    /// Hand dominance ([`NoMateProver::with_hand_dominance`]).
    dominance: bool,
    /// The 1 + epsilon threshold switching at OR-like nodes (the plain mode;
    /// the rule F mode with [`NoMateProver::with_switching`]).
    switching: bool,
    dom: Dom,
    /// Hand dominance: the pieces of each solved node ([`dominance::Fact`]).
    pieces: Map<Key, Hand>,
    /// The material of the roots the dominance tables were built from
    /// ([`key::material`]; `None` before the first question).
    material: Option<[u32; 8]>,
    /// A split job's assumption ([`split`]): attack positions taken as never
    /// mate (the other live attack nodes of the frontier, members of the
    /// union whose closedness the composed certificate shows), and, after a
    /// `NeverMate`, the job's relative closed set (`relative`).
    assumed: Option<std::collections::HashSet<FullKey>>,
    /// A split job's `NeverMate`: (defence position, its reply) of the closed
    /// set relative to `assumed`, and the assumed positions it reached.
    relative: Option<Relative>,
    /// A split job's shared facts ([`split::Shared`], v2): attack positions
    /// never mate by a published closed set, taken as disproved by the search
    /// and as members by the checker.
    external: Option<std::sync::Arc<split::Shared>>,
    /// The superior repetition ([`NoMateProver::with_pump`]).
    pump: bool,
    /// The open attack nodes by board: depth, the attacker's hand and the
    /// defender's (the pump's ancestors).
    pump_path: Map<BoardKey, Vec<(u32, Hand, Hand)>>,
    /// Path-dependent proofs by the exact path that reached them (the mirror
    /// of `on_path`): the shallowest open ancestor they lean on.
    on_path_proof: Map<u32, u32>,
    /// The checks that proved attack nodes through a path-dependent proof
    /// (a pump's cycle, its root included), by board: the attacker's hand
    /// and the check.  Read by the mate certificate's walk to unroll the
    /// cycle ([`MateProof`]).
    pump_moves: Map<BoardKey, Vec<(Hand, Move)>>,
    /// The lazy interposition drops ([`NoMateProver::with_lazy_drops`]).
    lazy_drops: bool,
    /// The lazy drops' version 2: a defence node's pn counts each drop not
    /// yet expanded as 1 ([`NoMateProver::with_lazy_drops_counted`]).
    lazy_count: bool,
    /// The lazy promotions ([`NoMateProver::with_lazy_promotions`]): at
    /// attack nodes, at defence nodes.
    lazy_promo: (bool, bool),
    /// The lazy fallback ([`NoMateProver::with_lazy_fallback`]); all 0: off
    /// (a deferred move waits for its group's latest child to be decided).
    lazy_fallback: LazyFallback,
    /// Ties between children go to the eager order's first
    /// ([`NoMateProver::with_eager_ties`]; else to the first expanded).
    eager_ties: bool,
    /// The lazy fallback's measure of a node with deferred moves: the
    /// deepest ply and the nodes its groups' latest children reached and
    /// spent, over every visit (cleared by a collection).
    lazy_marks: Map<Key, LazyMark>,
    /// The deepest path depth a `mid` reached (the lazy fallback's depth).
    deepest: u32,
    /// The drops `expand` deferred, for [`NoMateProver::mid`] to take.
    deferred: Vec<LazyGroup>,
    table_cap: usize,
    /// Collections so far: a path id taken before one is void after it
    /// (Codex review r4, 2026-11-28: [`NoMateProver::collect`] clears `trie`,
    /// and ids restart from 0).
    generation: u64,
    /// Tests: collect at every this many nodes entered with a path id (0:
    /// never), between the id's lookup and its push.
    #[cfg(test)]
    collect_every_for_tests: u64,
    /// Tests: (nodes entered with an id, ids checked against the trie when
    /// pushed, ids voided by a collection in between).
    #[cfg(test)]
    ids_for_tests: (u64, u64, u64),
}

/// The parent id of a root's path in [`NoMateProver::trie`].
const ROOT_PATH: u32 = u32::MAX;

impl NoMateProver {
    /// The prover with rule F's counting of replies (futile drops are no
    /// reply, credit drops go through gates).
    pub fn new(attacker: u8) -> Self {
        Self::with_rules(Rules::new(attacker, false))
    }

    /// The prover of plain AND/OR: every legal reply is a defence, no rule F.
    /// "Mate at some length" is the same question with or without rule F
    /// (the classical futile interposition changes a mate's length, never
    /// whether one exists), so this mode answers the same "never mate?", and
    /// its `Mate` comes with a mate certificate.
    pub fn plain(attacker: u8) -> Self {
        Self::with_rules(Rules::new(attacker, true))
    }

    fn with_rules(rules: Rules) -> Self {
        let rules_plain = rules.plain;
        Self {
            rules,
            tt: Map::default(),
            hints: Set::default(),
            path: path::PathTable::default(),
            budget: 0,
            aborted: false,
            stats: NoMateStats::default(),
            gate_drop: None,
            certificate: None,
            on_path: Map::default(),
            trie: Map::default(),
            stack: Vec::new(),
            proofs: 0,
            dominance: false,
            switching: rules_plain,
            dom: Dom::default(),
            pieces: Map::default(),
            material: None,
            assumed: None,
            relative: None,
            external: None,
            pump: false,
            pump_path: Map::default(),
            on_path_proof: Map::default(),
            pump_moves: Map::default(),
            lazy_drops: false,
            lazy_count: false,
            lazy_promo: (false, false),
            lazy_fallback: LazyFallback::OFF,
            eager_ties: false,
            lazy_marks: Map::default(),
            deepest: 0,
            deferred: Vec::new(),
            table_cap: TABLE_CAP,
            generation: 0,
            #[cfg(test)]
            collect_every_for_tests: 0,
            #[cfg(test)]
            ids_for_tests: (0, 0, 0),
        }
    }

    /// Hand dominance in the search (module `dominance`): proofs and
    /// disproofs of other hands on the same board and the inferior repetition
    /// on the path; in the plain mode also proof and disproof pieces.  In the
    /// rule F mode (the combined prover, [`NoMateProver::combined`]) a solved
    /// defence node records the exact hand: its counted replies are not its
    /// legal ones, so no pieces are read off them; an attack node's pieces
    /// come from its checks as in the plain mode.  Sound for the unbounded
    /// question in both modes (the formal model's
    /// `ruleF_unbounded_dominance`, `ruleF_unbounded_dominance_noMate`: rule F
    /// does not change whether a mate exists at some length), never for rule
    /// F's lengths; the certificates are checked without it.
    pub fn with_hand_dominance(mut self) -> Self {
        self.dominance = true;
        self
    }

    /// The superior repetition (round 5, owner 2026-11-29; the formal
    /// model's `PumpCycle.lean`, `LCert.sound`, `pump_drain`): an attack
    /// position met on the search's path with the same board and side to
    /// move as an open ancestor, the attacker holding at least as much of
    /// every type and more of one (so the defender holds that much less), is
    /// the attacker's win on that path -- the mirror of the inferior
    /// repetition.  Such a proof leans on its ancestor: it is passed up
    /// unwritten until the ancestor is proved (`LCert.sound_of_anc`), as the
    /// disproofs that lean on a repetition are.  A `Mate` through it is
    /// certified by an ordinary `m1`: the cycle unrolled until the defender
    /// cannot pay ([`MateProof`], at most [`PUMP_STEPS`] positions, else
    /// unknown).  Only with hand dominance in the plain mode (the formal
    /// model's game); a no-op elsewhere.
    pub fn with_pump(mut self) -> Self {
        self.pump = true;
        self
    }

    /// The lazy expansion of interposition drops (owner 2026-11-29, after
    /// KomoringHeights v0.5.0's description; no code of it read): at a
    /// defence node the drops on one square are expanded one piece at a time,
    /// pawn, knight, lance, silver, bishop, rook, gold, the next once the one
    /// before it is proved; moves and the king's escapes from the start.  The
    /// node's pn counts its expanded children only, it is proved only when
    /// every drop is expanded and proved, and disproved by any expanded
    /// child: the same verdicts and certificates (a proof is the eager one's,
    /// its pieces read off every reply).  Every mode (rule F's gates are
    /// children like any other: a gate is proved or not on its own).
    pub fn with_lazy_drops(mut self) -> Self {
        self.lazy_drops = true;
        self
    }

    /// The lazy drops, version 2 (owner 2026-11-29): as
    /// [`NoMateProver::with_lazy_drops`], but a defence node's pn is its
    /// expanded children's plus 1 for each drop not yet expanded (its dn
    /// stays the expanded children's least), so the way to a mate is
    /// estimated about as without the delay.  A leaf's pn is its number of
    /// replies, as without.
    pub fn with_lazy_drops_counted(mut self) -> Self {
        self.lazy_drops = true;
        self.lazy_count = true;
        self
    }

    /// The lazy promotions (owner 2026-11-29): a bishop's, rook's or
    /// pawn's move that may promote or not is expanded promoting first.  At
    /// a defence node the move without promotion is added once the promotion
    /// is proved (mate); at an attack node the check without promotion once
    /// the promoting check is disproved.  A delay, never a cut: the
    /// defender's non-promotion can change whether a pawn-drop mate is legal,
    /// and the attacker's non-promotion can be the only mate (the formal
    /// model's `promo_counterexample`).  Silver, knight and lance moves are
    /// expanded both ways from the start.  The node is solved the other way
    /// only once both are expanded, so the verdicts and certificates are the
    /// eager ones'.
    pub fn with_lazy_promotions(mut self) -> Self {
        self.lazy_promo = (true, true);
        self
    }

    /// The lazy promotions at attack nodes (`attack`), at defence nodes
    /// (`defence`), or both ([`NoMateProver::with_lazy_promotions`]).
    /// Round 8 (2026-11-30): the attack side's delay was what hid mates in
    /// the measurements (the check without promotion waits behind a
    /// promoting check that may never resolve), the defence side's cost
    /// nothing; the ladder's default is the defence side only.
    pub fn with_lazy_promotions_on(mut self, attack: bool, defence: bool) -> Self {
        self.lazy_promo = (attack, defence);
        self
    }

    /// The lazy drops' and promotions' fallback (owner 2026-11-29, "delay,
    /// never cut"): a group's next deferred move is expanded also while its
    /// latest child is still open, once one of `fallback`'s triggers fires
    /// ([`LazyFallback`]).  Without it a latest child that never resolves
    /// hides the rest for ever (round 7: `4k4/9/9/9/4+r4/4R4/9/9/4K4 b - 1`
    /// mates in 3,102 nodes eager, and not in 20M with the promotions
    /// delayed).  Every trigger reads the table or the prover's own counts,
    /// so the expansion is deterministic like the rest.
    pub fn with_lazy_fallback(mut self, fallback: LazyFallback) -> Self {
        self.lazy_fallback = fallback;
        self
    }

    /// Ties between children (the same pn at an attack node, the same dn at
    /// a defence node) go to the first in the eager order ([`Child::rank`]),
    /// not the first expanded (round 8, 2026-11-30): a deferred move
    /// expanded late is then chosen as the search without the delays would.
    /// Without the lazy delays the two orders are one (the same search).
    /// Round 7's lazy search had it off: the check without promotion, added
    /// last, lost every tie to the promoting one, whose subtree may never
    /// resolve (`4k4/9/9/9/4+r4/4R4/9/9/4K4 b - 1`).
    pub fn with_eager_ties(mut self) -> Self {
        self.eager_ties = true;
        self
    }

    fn pump_on(&self) -> bool {
        self.pump && self.dominance && self.rules.plain
    }

    /// The rule F mode with the 1 + epsilon threshold switching of the plain
    /// mode (finds mates sooner, disproves somewhat fewer).
    pub fn with_switching(mut self) -> Self {
        self.switching = true;
        self
    }

    /// The combined prover for rule B's unbounded question: rule F's counting
    /// of replies, hand dominance and threshold switching.  Its `NeverMate`
    /// and its `Mate` both come with a plain certificate (the mate expanded,
    /// [`Expand`]), or the answer is uncertified.
    pub fn combined(attacker: u8) -> Self {
        Self::new(attacker).with_hand_dominance().with_switching()
    }

    /// The table's cap in entries ([`TABLE_CAP`]).
    pub fn set_table_cap(&mut self, entries: usize) {
        self.table_cap = entries.max(1);
    }

    /// Whether this is the plain mode ([`NoMateProver::plain`]).
    pub fn is_plain(&self) -> bool {
        self.rules.plain
    }

    pub fn stats(&self) -> NoMateStats {
        self.stats
    }

    /// The certificate of the last answer: a no-mate certificate for
    /// [`NoMate::NeverMate`], a mate certificate for the plain mode's
    /// [`NoMate::Mate`], `None` otherwise ([`verify_certificate`]).
    pub fn certificate(&self) -> Option<&str> {
        self.certificate.as_deref()
    }

    /// "Is `root` never mate?" with `budget` search nodes in all (cumulative:
    /// a second call with a larger budget continues the first).  `root` is a
    /// defence node (the defender to move, in check) or an attack node.
    pub fn prove(&mut self, root: &Position, budget: u64) -> NoMate {
        let seen = crate::assume::violations();
        let answer = self.prove_checked(root, budget);
        if crate::assume::violations() == seen {
            return answer;
        }
        // A fact the search relies on failed (`crate::assume`): no answer,
        // and no table built on it.
        self.tt.clear();
        self.hints.clear();
        self.path.clear();
        self.on_path.clear();
        self.on_path_proof.clear();
        self.pump_path.clear();
        self.pump_moves.clear();
        self.trie.clear();
        self.stack.clear();
        self.lazy_marks.clear();
        self.dom = Dom::default();
        self.pieces.clear();
        self.material = None;
        self.generation += 1;
        self.certificate = None;
        self.stats.certificate_positions = 0;
        self.stats.certificate_bytes = 0;
        self.stats.mate_proof_plies = 0;
        self.stats.pump_unrolled = 0;
        NoMate::Unknown
    }

    fn prove_checked(&mut self, root: &Position, budget: u64) -> NoMate {
        let kind = if root.side == self.rules.attacker {
            Kind::Attack
        } else {
            Kind::Defense
        };
        if !key::fits(root) {
            // Beyond a shogi set's material: no key holds it.
            self.certificate = None;
            return NoMate::Unknown;
        }
        self.enter_root(root);
        let key = Key::of(kind, root);
        self.budget = budget;
        self.aborted = false;
        self.certificate = None;
        self.stats.certificate_positions = 0;
        self.stats.certificate_bytes = 0;
        self.stats.mate_proof_plies = 0;
        self.stats.pump_unrolled = 0;
        let mut pos = root.clone();
        loop {
            if let Some(e) = self.tt.get(&key) {
                if e.pn == 0 {
                    return self.mate(root, key);
                }
                if e.dn == 0 {
                    break;
                }
            }
            if self.aborted || self.stats.nodes >= self.budget {
                return NoMate::Unknown;
            }
            let id = self.trie.get(&(ROOT_PATH, key)).copied();
            let (pn, dn, _) = self.mid(&mut pos, key, 0, TOP, TOP, 0, id);
            if pn == 0 {
                return self.mate(root, key);
            }
            if dn == 0 {
                break;
            }
            if self.aborted || dn == INF {
                return NoMate::Unknown;
            }
        }
        let limit = budget
            .saturating_mul(CHECKER_STEPS_SHARE)
            .saturating_add(CHECKER_STEPS_EXTRA);
        let mut checker = Checker::new(self.rules.attacker, &self.tt, &self.hints, limit);
        if self.dominance {
            checker.dom = Some(&self.dom);
        }
        checker.assumed = self.assumed.as_ref();
        checker.external = self.external.as_deref();
        let ok = checker.verify(root);
        self.stats.closed_set = checker.set.len() as u64;
        self.stats.checker_steps = checker.steps;
        if !ok {
            return NoMate::Unknown;
        }
        if checker.assumed.is_some() {
            // A split job: its closed set leans on the assumed positions, so
            // it is no certificate alone; the split composes and verifies the
            // union ([`split`]).
            let relative = checker.relative_choices(root);
            drop(checker);
            return match relative {
                Some(r) => {
                    self.relative = Some(r);
                    NoMate::NeverMate
                }
                None => NoMate::Unknown,
            };
        }
        let Some((choices, positions)) = checker.no_mate_choices(root) else {
            return NoMate::Unknown;
        };
        drop(checker);
        self.hand_out(
            root,
            CERTIFICATE_VERSION,
            &choices,
            positions,
            NoMate::NeverMate,
        )
    }

    /// The answer `Mate` for `root` (proved, `key`): in the plain mode with
    /// its mate certificate, which must verify (else `Unknown`).
    fn mate(&mut self, root: &Position, key: Key) -> NoMate {
        if !self.rules.plain {
            return self.expanded_mate(root);
        }
        let mut pos = root.clone();
        let mut proof = MateProof {
            rules: Rules::new(self.rules.attacker, true),
            table: &self.tt,
            dom: self.dominance.then_some(&self.dom),
            done: HashMap::new(),
            choices: Vec::new(),
            pump: self.pump_on().then_some(&self.pump_moves),
            open: std::collections::HashSet::new(),
            steps: 0,
            unrolled: 0,
        };
        let height = match key.kind() {
            Kind::Attack => proof.attack(&mut pos, 0),
            _ => proof.defense(&mut pos, 0, true),
        };
        let Some(height) = height else {
            return NoMate::Unknown;
        };
        // Plies to mate along the proof, at most (from the root's side).
        let plies = match key.kind() {
            Kind::Attack => 2 * height - 1,
            _ => 2 * height,
        };
        let positions = proof.done.len() as u64;
        let unrolled = proof.unrolled;
        let choices = std::mem::take(&mut proof.choices);
        let answer = self.hand_out(
            root,
            MATE_CERTIFICATE_VERSION,
            &choices,
            positions,
            NoMate::Mate,
        );
        if answer == NoMate::Mate {
            self.stats.mate_proof_plies = plies;
            self.stats.pump_unrolled = unrolled;
        }
        answer
    }

    /// Encodes a certificate, verifies it on its own (the re-check a stored
    /// row gets later) and hands it out with `answer`, or `Unknown`.
    fn hand_out(
        &mut self,
        root: &Position,
        tag: &str,
        choices: &[u32],
        positions: u64,
        answer: NoMate,
    ) -> NoMate {
        let (cert, bytes) = certificate_string(tag, choices);
        if verify_certificate(root, self.rules.attacker, &cert) != Some(answer) {
            return NoMate::Unknown;
        }
        self.stats.certificate_positions = positions;
        self.stats.certificate_bytes = bytes;
        self.certificate = Some(cert);
        answer
    }

    /// The value of a node from the table (unsolved: `(1, 1)`).
    fn read(&self, key: Key) -> (u32, u32) {
        match self.tt.get(&key) {
            Some(e) => (e.pn, e.dn),
            _ => (1, 1),
        }
    }

    #[allow(dead_code)]
    fn solved(&self, key: Key) -> bool {
        self.tt.get(&key).is_some_and(|e| e.pn == 0 || e.dn == 0)
    }

    fn write(&mut self, key: Key, pn: u32, dn: u32) {
        let order = match self.tt.get(&key) {
            Some(e) if e.pn == 0 => e.order,
            _ if pn == 0 => {
                self.proofs += 1;
                self.proofs
            }
            _ => 0,
        };
        self.tt.insert(key, Entry { pn, dn, order });
        if self.tt.len() == self.table_cap / RESERVE_AT && self.tt.capacity() < self.table_cap {
            // The table will likely fill to its cap: take the cap's buckets
            // now, while the old table is small, instead of doubling at
            // half of them with both tables alive (2026-11-28).  Answers do
            // not read the table's capacity or order.
            self.tt.reserve(self.table_cap - self.tt.len());
        }
        if self.tt.len() > self.table_cap {
            self.collect();
        }
    }

    /// Drops the unsolved entries and the path-dependent claims (both only
    /// steer the search); stops the search when the solved entries alone fill
    /// three quarters of the cap.
    /// Before a question: hand dominance compares the attacker's hands on one
    /// board, which orders the positions only when the material is the same
    /// (the defender holds the rest).  A root of other material than the
    /// questions before it starts the dominance tables afresh; the table of
    /// whole positions ([`Key`] holds both hands) stays.
    fn enter_root(&mut self, root: &Position) {
        let material = key::material(root);
        if self.material.is_some_and(|m| m != material) {
            self.dom = Dom::default();
            self.pieces.clear();
            self.pump_moves.clear();
        }
        self.material = Some(material);
    }

    fn collect(&mut self) {
        self.stats.collections += 1;
        self.generation += 1;
        // Rebuilt, not retained in place (2026-11-28, the Mac's 7.6 GB): a
        // `retain` leaves its erased slots as tombstones, and the first insert
        // past them grows the table to twice its buckets (the kept entries
        // are more than half of them), with the old and the new table alive
        // at once.  The kept entries go out to a vector of exactly their
        // number, the old table is freed, and a table of the cap's buckets
        // takes them back: at most the vector and one table at a time.  The
        // same entries either way (no answer reads the table's order).
        let old = std::mem::take(&mut self.tt);
        let kept = old.values().filter(|e| e.pn == 0 || e.dn == 0).count();
        let mut solved = Vec::with_capacity(kept);
        solved.extend(old.into_iter().filter(|(_, e)| e.pn == 0 || e.dn == 0));
        let mut tt = Map::with_capacity_and_hasher(self.table_cap, Build::default());
        tt.extend(solved);
        self.tt = tt;
        self.on_path.clear();
        self.on_path_proof.clear();
        self.trie.clear();
        // The open nodes' marks go with their entries.
        self.lazy_marks = Map::default();
        for open in &mut self.stack {
            open.1 = None;
        }
        if self.tt.len() > self.table_cap / 4 * 3 {
            self.aborted = true;
        }
    }

    /// Hand dominance: records a solved node's fact (its pieces).
    fn record(&mut self, pos: &Position, key: Key, pieces: Hand) {
        let Some(e) = self.tt.get(&key).copied() else {
            return;
        };
        if self.pieces.contains_key(&key) || (e.pn != 0 && e.dn != 0) {
            return;
        }
        self.pieces.insert(key, pieces);
        let fact = Fact {
            pieces,
            proof: e.pn == 0,
            order: e.order,
        };
        let _ = pos;
        self.dom.add(key.board(), fact);
    }

    /// Hand dominance: the pieces of a leaf (no check: never mate; no reply:
    /// mate; not in check without a reply: never mate, exactly).
    fn leaf_pieces(&mut self, pos: &Position, kind: Kind, proof: bool) -> Hand {
        let attacker = self.rules.attacker;
        let hand = hand_of(pos, attacker);
        match (kind, proof) {
            (Kind::Attack, false) => {
                let rules = &mut self.rules;
                let lack = dominance::droppable_lacking(pos, attacker, |p| rules.checks(p));
                let mut dp = [ANY; 7];
                for t in 0..7 {
                    if lack[t] || hand[t] > 0 {
                        dp[t] = if lack[t] { hand[t] } else { ANY };
                    }
                }
                dp
            }
            (Kind::Defense, true) => {
                let rules = &mut self.rules;
                let lack =
                    dominance::droppable_lacking(pos, 1 - attacker, |p| rules.legal_replies(p));
                let mut pp = [0u8; 7];
                for t in 0..7 {
                    if lack[t] {
                        pp[t] = hand[t];
                    }
                }
                pp
            }
            _ => hand,
        }
    }

    /// Hand dominance: a searched node's pieces from its children's.
    fn node_pieces(
        &mut self,
        pos: &Position,
        kind: Kind,
        children: &[Child],
        values: &[(u32, u32, u32)],
        cpieces: &[Option<Hand>],
        low: u32,
    ) -> Hand {
        let attacker = self.rules.attacker;
        let hand = hand_of(pos, attacker);
        let proof = values.iter().any(|v| v.0 == 0) && kind == Kind::Attack
            || kind == Kind::Defense && values.iter().all(|v| v.0 == 0);
        match (kind, proof) {
            (Kind::Attack, true) => (0..children.len())
                .find(|&i| values[i].0 == 0 && cpieces[i].is_some())
                .map_or(hand, |i| {
                    dominance::proof_through_check(&hand, &children[i].hand, &cpieces[i].unwrap())
                }),
            (Kind::Defense, true) => {
                if cpieces.iter().any(Option::is_none) {
                    return hand;
                }
                let mut pp = self.leaf_pieces(pos, Kind::Defense, true);
                for c in cpieces.iter().flatten() {
                    for t in 0..7 {
                        pp[t] = pp[t].max(c[t]);
                    }
                }
                pp
            }
            _ if low != NONE => hand,
            (Kind::Attack, false) => {
                if cpieces.iter().any(Option::is_none) {
                    return hand;
                }
                let mut dp = self.leaf_pieces(pos, Kind::Attack, false);
                for (c, p) in children.iter().zip(cpieces.iter().flatten()) {
                    let through = dominance::disproof_through_check(&hand, &c.hand, p);
                    for t in 0..7 {
                        dp[t] = dp[t].min(through[t]);
                    }
                }
                dp
            }
            (Kind::Defense, false) => {
                let Some(i) = (0..children.len())
                    .find(|&i| values[i].1 == 0 && values[i].2 == NONE && cpieces[i].is_some())
                else {
                    return hand;
                };
                let mut dp = cpieces[i].unwrap();
                if let Some(m) = children[i].mv.filter(|m| m.is_drop()) {
                    let t = m.piece as usize;
                    let keep = hand[t] + pos.hands[1 - attacker as usize][t] - 1;
                    dp[t] = dp[t].min(keep);
                }
                dp
            }
            _ => hand,
        }
    }

    /// The child of `pos` reached by `mv` (made) with `key`.
    /// The deferred groups' first children among `children` (their index).
    fn place_deferred(&mut self, children: &[Child]) {
        for g in &mut self.deferred {
            g.cur = children
                .iter()
                .position(|c| c.mv == Some(g.first))
                .expect("a lazy group's first move is expanded");
        }
    }

    fn child(&self, mv: Option<Move>, key: Key, checker: u8, pos: &Position) -> Child {
        let (board, hand) = if self.dominance {
            (key.board(), hand_of(pos, self.rules.attacker))
        } else {
            (key, [0; 7])
        };
        Child {
            mv,
            key,
            checker,
            local: None,
            board,
            hand,
            rank: 0,
        }
    }

    /// Writes the value of a leaf found without searching it: an attack node
    /// without a check (never mate), a defence node without a counted reply
    /// (mate).  A node seen for the first time otherwise starts from its
    /// mobility (df-pn+'s initial values): an attack node's dn is its number
    /// of checks, a defence node's pn its number of counted replies.
    fn leaf(&mut self, pos: &mut Position, key: Key) {
        if self.tt.contains_key(&key) {
            return;
        }
        match key.kind() {
            Kind::Attack => {
                let checks = if self.lazy_promo.0 {
                    let all = self.rules.checks(pos);
                    lazy_plan(&all, &[], 0, false, true, true).0.len() as u32
                } else {
                    self.rules.count_checks(pos)
                };
                if checks == 0 {
                    self.write(key, INF, 0);
                    if self.dominance {
                        let dp = self.leaf_pieces(pos, Kind::Attack, false);
                        self.record(pos, key, dp);
                    }
                } else {
                    self.write(key, 1, checks);
                }
            }
            Kind::Defense if self.rules.plain => {
                // The plain mode's width without sorting or lists (ubfast,
                // 2026-11-30): the count `lazy_plan` gives, from the legal
                // replies as generated.
                match self.rules.plain_width(
                    pos,
                    self.lazy_drops,
                    self.lazy_promo.1,
                    self.lazy_count,
                ) {
                    None => {
                        self.write(key, 0, INF);
                        if self.dominance {
                            let pp = self.leaf_pieces(pos, Kind::Defense, true);
                            self.record(pos, key, pp);
                        }
                    }
                    Some(0) => {
                        self.write(key, INF, 0);
                        if self.dominance {
                            self.record(pos, key, hand_of(pos, self.rules.attacker));
                        }
                    }
                    Some(width) => self.write(key, width, 1),
                }
            }
            Kind::Defense => match self.rules.replies(pos) {
                Replies::Mated => {
                    self.write(key, 0, INF);
                    if self.dominance {
                        // Rule F: mate may be every reply futile, not none:
                        // the exact hand (no pieces read off the replies).
                        let pp = if self.rules.plain {
                            self.leaf_pieces(pos, Kind::Defense, true)
                        } else {
                            hand_of(pos, self.rules.attacker)
                        };
                        self.record(pos, key, pp);
                    }
                }
                Replies::Stalemate => {
                    self.write(key, INF, 0);
                    if self.dominance {
                        self.record(pos, key, hand_of(pos, self.rules.attacker));
                    }
                }
                Replies::Moves { plain, drops, .. } => {
                    let width = if self.lazy_drops || self.lazy_promo.1 {
                        let (now, groups) =
                            lazy_plan(&plain, &drops, 0, self.lazy_drops, self.lazy_promo.1, false);
                        // Version 2: the drops not yet expanded count 1 each.
                        let waiting: usize = groups
                            .iter()
                            .filter(|g| self.lazy_count && g.first.is_drop())
                            .map(|g| g.rest.len())
                            .sum();
                        now.len() + waiting
                    } else {
                        plain.len() + drops.len()
                    };
                    self.write(key, width.max(1) as u32, 1)
                }
            },
            Kind::Gate => {}
        }
    }

    /// The children of `pos` (of kind `kind`; a gate's `checker` and drop
    /// square from its parent), or the node's own value when it is a leaf.
    fn expand(
        &mut self,
        pos: &mut Position,
        parent: Key,
        checker: u8,
    ) -> Result<Vec<Child>, (u32, u32)> {
        let mut children = Vec::new();
        match parent.kind() {
            Kind::Attack => {
                let checks = self.rules.checks(pos);
                if checks.is_empty() {
                    return Err((INF, 0));
                }
                let full = checks.clone();
                let checks = if self.lazy_promo.0 {
                    let (now, groups) = lazy_plan(&checks, &[], 0, false, true, true);
                    self.deferred = groups;
                    now
                } else {
                    checks
                };
                for mv in checks {
                    let undo = pos.make(mv);
                    let key = parent.after(Kind::Defense, mv, pos);
                    self.leaf(pos, key);
                    children.push(self.child(Some(mv), key, 0, pos));
                    pos.unmake(mv, undo);
                }
                rank_children(&mut children, &full);
                self.place_deferred(&children);
            }
            Kind::Defense => {
                let (plain, drops, line_checker) = match self.rules.replies(pos) {
                    Replies::Mated => return Err((0, INF)),
                    Replies::Stalemate => return Err((INF, 0)),
                    Replies::Moves {
                        plain,
                        drops,
                        checker,
                    } => (plain, drops, checker),
                };
                // The eager order (plain replies, then drops), for the ranks.
                let full: Vec<Move> = plain.iter().chain(drops.iter()).copied().collect();
                // The lazy drops and promotions: the first of each group now,
                // the rest deferred in their order.
                let (plain, drops) = if self.lazy_drops || self.lazy_promo.1 {
                    let (now, groups) = lazy_plan(
                        &plain,
                        &drops,
                        line_checker,
                        self.lazy_drops,
                        self.lazy_promo.1,
                        false,
                    );
                    self.deferred = groups;
                    let plain: Vec<Move> = plain.into_iter().filter(|m| now.contains(m)).collect();
                    let drops: Vec<Move> = drops.into_iter().filter(|m| now.contains(m)).collect();
                    (plain, drops)
                } else {
                    (plain, drops)
                };
                for mv in plain {
                    let undo = pos.make(mv);
                    let key = parent.after(Kind::Attack, mv, pos);
                    self.leaf(pos, key);
                    children.push(self.child(Some(mv), key, 0, pos));
                    pos.unmake(mv, undo);
                }
                for mv in drops {
                    let undo = pos.make(mv);
                    let key = parent.after(Kind::Gate, mv, pos);
                    pos.unmake(mv, undo);
                    children.push(self.child(Some(mv), key, line_checker, pos));
                }
                rank_children(&mut children, &full);
                self.place_deferred(&children);
            }
            Kind::Gate => {
                // The attack node after the drop, then every capture form's
                // defence node.
                let own = parent.with_kind(Kind::Attack);
                self.leaf(pos, own);
                children.push(self.child(None, own, 0, pos));
                for form in self.forms_here(pos, checker) {
                    let undo = pos.make(form);
                    let key = own.after(Kind::Defense, form, pos);
                    self.leaf(pos, key);
                    children.push(self.child(Some(form), key, 0, pos));
                    pos.unmake(form, undo);
                }
                for (i, c) in children.iter_mut().enumerate() {
                    c.rank = i as u32;
                }
            }
        }
        Ok(children)
    }

    /// The capture forms at a gate's position (set by [`NoMateProver::mid`]
    /// before it expands the gate: [`NoMateProver::gate_drop`]).
    fn forms_here(&mut self, pos: &mut Position, checker: u8) -> Vec<Move> {
        let Some(r) = self.gate_drop.take() else {
            return Vec::new();
        };
        self.rules.capture_forms(pos, checker, r)
    }

    /// The id of the path to the open node's child `key` in
    /// [`NoMateProver::trie`] (`None`: not interned, so no claim was made on
    /// it).
    fn child_path(&self, key: Key) -> Option<u32> {
        let parent = self.stack.last()?.1?;
        self.trie.get(&(parent, key)).copied()
    }

    /// A path-dependent disproof made on the path to the open node's child
    /// `key`.
    fn on_path_of(&self, key: Key) -> Option<&u32> {
        self.on_path.get(&self.child_path(key)?)
    }

    /// A path-dependent proof made on the path to the open node's child
    /// `key` (the superior repetition).
    fn on_path_proof_of(&self, key: Key) -> Option<&u32> {
        self.on_path_proof.get(&self.child_path(key)?)
    }

    /// The superior repetition of the attack child `c` (of the open node
    /// `pos`, by its move): the depth of the deepest open attack node of its
    /// board whose attacker held at most as much of every type and less of
    /// one.  Checks the formal model's premises (`MAPPING.md` §2, 13): the
    /// same board (the key's), the attacker's hand up by Δ ≥ 0, Δ ≠ 0, and
    /// the defender's down by Δ (the pieces are conserved).
    fn superior_on_path(&self, pos: &mut Position, c: &Child) -> Option<u32> {
        let open = self.pump_path.get(&c.board)?;
        let (depth, _, def) = open
            .iter()
            .filter(|(_, h, _)| c.hand.iter().zip(h).all(|(a, b)| a >= b) && c.hand != *h)
            .max_by_key(|(d, _, _)| *d)
            .copied()?;
        let ancestor = open.iter().find(|(d, _, _)| *d == depth)?.1;
        let mv = c.mv?;
        let undo = pos.make(mv);
        let child_def = hand_of(pos, 1 - self.rules.attacker);
        let same_board = Key::of(Kind::Attack, pos).board() == c.board;
        pos.unmake(mv, undo);
        let paid = (0..7).all(|t| {
            u16::from(child_def[t]) + u16::from(c.hand[t] - ancestor[t]) == u16::from(def[t])
        });
        if !crate::assume::holds(crate::assume::Fact::PumpShift, same_board && paid) {
            return None;
        }
        Some(depth)
    }

    /// The id of the open path (the whole stack), interning it.
    fn path_id(&mut self) -> u32 {
        let mut parent = ROOT_PATH;
        for i in 0..self.stack.len() {
            let (key, id) = self.stack[i];
            let id = match id {
                Some(id) => id,
                None => {
                    let next = self.trie.len() as u32;
                    let id = *self.trie.entry((parent, key)).or_insert(next);
                    self.stack[i].1 = Some(id);
                    id
                }
            };
            parent = id;
        }
        parent
    }

    /// The value of the open node `pos`'s child `c` as the node sees it:
    /// (pn, dn, low), the pieces of a solved child (hand dominance), and
    /// whether the value leans on the path (TCA: a held path-dependent
    /// answer, a repetition, an inferior or superior position on the path).
    fn child_value(
        &mut self,
        pos: &mut Position,
        c: &Child,
        pump_read: bool,
    ) -> ((u32, u32, u32), Option<Hand>, bool) {
        if let Some(v) = c.local {
            return (v, None, true);
        }
        if let Some(d) = self.path.depth_of(c.key) {
            self.stats.repetitions += 1;
            return ((INF, 0, d), None, true);
        }
        if let Some(&low) = self.on_path_of(c.key) {
            return ((INF, 0, low), None, true);
        }
        if let Some(&low) = self.on_path_proof_of(c.key) {
            return ((0, INF, low), None, true);
        }
        let (pn, dn) = self.read(c.key);
        if !self.dominance || c.key.kind() == Kind::Gate {
            return ((pn, dn, NONE), None, false);
        }
        if pn == 0 || dn == 0 {
            return ((pn, dn, NONE), self.pieces.get(&c.key).copied(), false);
        }
        if let Some(f) = self.dom.lookup(c.board, &c.hand) {
            self.stats.dominated += 1;
            let v = if f.proof {
                (0, INF, NONE)
            } else {
                (INF, 0, NONE)
            };
            return (v, Some(f.pieces), false);
        }
        if let Some(d) = self
            .path
            .inferior(c.board, &c.hand)
            .filter(|_| self.dominance)
        {
            self.stats.inferior += 1;
            return ((INF, 0, d), None, true);
        }
        if pump_read && c.key.kind() == Kind::Attack {
            if let Some(d) = self.superior_on_path(pos, c) {
                self.stats.pumped += 1;
                return ((0, INF, d), None, true);
            }
        }
        ((pn, dn, NONE), None, false)
    }

    /// One df-pn step at `pos` of kind `kind` on the given thresholds at path
    /// depth `depth`: (pn, dn, low), `low` the depth of the shallowest open
    /// node a disproof used ([`NONE`]: none).
    #[allow(clippy::too_many_arguments)]
    fn mid(
        &mut self,
        pos: &mut Position,
        key: Key,
        checker: u8,
        thpn: u32,
        thdn: u32,
        depth: u32,
        id: Option<u32>,
    ) -> (u32, u32, u32) {
        let kind = key.kind();
        debug_assert!(key == Key::of(kind, pos), "a node's key is its position's");
        if depth >= MAX_DEPTH {
            self.aborted = true;
            return (1, 1, NONE);
        }
        self.stats.nodes += 1;
        self.deepest = self.deepest.max(depth);
        if kind == Kind::Attack {
            if let Some(shared) = &self.external {
                if shared.contains(&full_key(pos)) {
                    // A published closed set's member: never mate, whatever
                    // the path (`NTable.neverMate`).
                    self.stats.shared_hits += 1;
                    self.write(key, INF, 0);
                    if self.dominance {
                        let hand = hand_of(pos, self.rules.attacker);
                        self.record(pos, key, hand);
                    }
                    return (INF, 0, NONE);
                }
            }
        }
        let generation = self.generation;
        #[cfg(test)]
        if id.is_some() {
            self.ids_for_tests.0 += 1;
            let every = self.collect_every_for_tests;
            if every > 0 && self.ids_for_tests.0 % every == 0 {
                self.collect();
            }
        }
        self.deferred.clear();
        let mut children = match self.expand(pos, key, checker) {
            Ok(children) => children,
            Err((pn, dn)) => {
                self.write(key, pn, dn);
                if self.dominance {
                    let pieces = if !self.rules.plain && kind == Kind::Defense {
                        hand_of(pos, self.rules.attacker)
                    } else if pn == 0 || pos.is_in_check(pos.side) || kind == Kind::Attack {
                        self.leaf_pieces(pos, kind, pn == 0)
                    } else {
                        hand_of(pos, self.rules.attacker)
                    };
                    self.record(pos, key, pieces);
                }
                return (pn, dn, NONE);
            }
        };
        let or_like = kind != Kind::Defense;
        // The id was looked up before `expand`, whose leaf writes may collect:
        // then it is void (the trie is cleared and ids restart).
        #[cfg(test)]
        if generation != self.generation && id.is_some() {
            self.ids_for_tests.2 += 1;
        }
        let id = id.filter(|_| self.generation == generation);
        #[cfg(test)]
        {
            if let Some(id) = id {
                let parent = match self.stack.last() {
                    None => Some(ROOT_PATH),
                    Some(open) => open.1,
                };
                assert_eq!(
                    parent.and_then(|p| self.trie.get(&(p, key)).copied()),
                    Some(id),
                    "a pushed path id is the trie's"
                );
                self.ids_for_tests.1 += 1;
            }
        }
        let board = key.board();
        let hand = hand_of(pos, self.rules.attacker);
        self.path.insert(key, depth, hand);
        self.stack.push((key, id));
        // The pump's ancestors are the open attack nodes; the superior
        // repetition is read at a defence node, of its replies (attack nodes).
        let pump = self.pump_on() && kind == Kind::Attack;
        let pump_read = self.pump_on() && kind == Kind::Defense;
        if pump {
            let def = hand_of(pos, 1 - self.rules.attacker);
            self.pump_path
                .entry(board)
                .or_default()
                .push((depth, hand, def));
        }
        let mut lazy = std::mem::take(&mut self.deferred);
        let mut result;
        // The children's values, read once when the node is entered and kept
        // while it is open (ubfast, 2026-11-30, the plain mode): after a
        // descent only the child just searched (and a lazy child when it is
        // added) is read again, unless that child was decided, which may
        // decide its siblings (a transposition, a dominance fact): then all
        // are.  A sibling's entry that changed otherwise is seen on the
        // node's next visit: the search's order, never its soundness (a value
        // read is a fact or a bound; the verdict is the certificate's).
        let mut values = Vec::with_capacity(children.len());
        let mut cpieces: Vec<Option<Hand>> = Vec::with_capacity(children.len());
        let mut tcas: Vec<bool> = Vec::with_capacity(children.len());
        for c in &children {
            let (v, pieces, t) = self.child_value(pos, c, pump_read);
            values.push(v);
            cpieces.push(pieces);
            tcas.push(t);
        }
        loop {
            let tca = tcas.iter().any(|&t| t);
            // The lazy drops and promotions: a group whose latest child is
            // decided (a defence's proved, an attack's disproved) gets its
            // next; then the values again.
            let mut grown = false;
            let fb = self.lazy_fallback;
            let mark = if fb.on() && !lazy.is_empty() {
                self.lazy_marks.get(&key).copied().unwrap_or_default()
            } else {
                LazyMark::default()
            };
            let marked =
                (fb.nodes > 0 && mark.spent >= fb.nodes) || (fb.depth > 0 && mark.deep >= fb.depth);
            for g in &mut lazy {
                let (cpn, cdn, _) = values[g.cur];
                let decided = if g.on_disproof { cdn == 0 } else { cpn == 0 };
                // The fallback: the latest child still open, but a trigger
                // fired.
                let stuck = !decided
                    && cpn != 0
                    && cdn != 0
                    && (marked || (fb.pn > 0 && if g.on_disproof { cpn } else { cdn } >= fb.pn));
                if !decided && !stuck {
                    continue;
                }
                let Some(p) = g.rest.pop() else {
                    continue;
                };
                let undo = pos.make(p.mv);
                let child = if p.gate {
                    let key = key.after(Kind::Gate, p.mv, pos);
                    pos.unmake(p.mv, undo);
                    self.child(Some(p.mv), key, p.checker, pos)
                } else if g.on_disproof {
                    let key = key.after(Kind::Defense, p.mv, pos);
                    self.leaf(pos, key);
                    let c = self.child(Some(p.mv), key, 0, pos);
                    pos.unmake(p.mv, undo);
                    c
                } else {
                    let key = key.after(Kind::Attack, p.mv, pos);
                    self.leaf(pos, key);
                    let c = self.child(Some(p.mv), key, 0, pos);
                    pos.unmake(p.mv, undo);
                    c
                };
                let mut child = child;
                child.rank = p.rank;
                g.cur = children.len();
                let (v, pieces, t) = self.child_value(pos, &child, pump_read);
                values.push(v);
                cpieces.push(pieces);
                tcas.push(t);
                children.push(child);
                if p.mv.is_drop() {
                    self.stats.lazy_late += 1;
                } else {
                    self.stats.lazy_promo_late += 1;
                }
                if stuck {
                    self.stats.lazy_fallback += 1;
                }
                grown = true;
            }
            if grown {
                continue;
            }
            result = aggregate(or_like, &values);
            if self.lazy_count && kind == Kind::Defense && result.0 != 0 {
                // Version 2: a drop not yet expanded counts 1 toward the pn.
                let waiting: u32 = lazy
                    .iter()
                    .filter(|g| g.first.is_drop())
                    .map(|g| g.rest.len() as u32)
                    .sum();
                result.0 = result.0.saturating_add(waiting);
            }
            let (pn, dn, _) = result;
            if pn == 0
                || dn == 0
                || pn >= thpn
                || dn >= thdn
                || self.aborted
                || self.stats.nodes >= self.budget
            {
                break;
            }
            let (best, second) = select(or_like, &values, self.eager_ties.then_some(&children[..]));
            let (cpn, cdn, _) = values[best];
            // An OR-like node's child (attack, gate) gets a pn threshold.  With
            // switching (the plain mode, and `with_switching`) it switches once
            // a sibling is a quarter better (the 1 + epsilon trick), which finds
            // mates an order of magnitude sooner; without (the rule F mode's
            // default) it keeps the node's, which disproves more there
            // (oss-bench-1128b at 2M nodes: 942 against 923 of set B, but 487
            // against 591 mates of set A).
            let (mut cthpn, mut cthdn) = if or_like {
                let switch = if self.switching {
                    thpn.min(second.saturating_add(1 + second / 4))
                } else {
                    thpn
                };
                (switch, (thdn - dn).saturating_add(cdn))
            } else {
                (
                    (thpn - pn).saturating_add(cpn),
                    thdn.min(second.saturating_add(1)),
                )
            };
            if tca {
                cthpn = cthpn.saturating_add(1).min(TOP);
                cthdn = cthdn.saturating_add(1).min(TOP);
            }
            let child = &children[best];
            let (mv, ckey, cchecker) = (child.mv, child.key, child.checker);
            let ckind = ckey.kind();
            let cpath = self.child_path(child.key);
            // The lazy fallback's counts: a descent below a group's latest
            // child while the group still defers.
            let measured = (fb.nodes > 0 || fb.depth > 0)
                && lazy.iter().any(|g| g.cur == best && !g.rest.is_empty());
            let (outer, nodes_before) = (self.deepest, self.stats.nodes);
            if measured {
                self.deepest = depth;
            }
            let (rpn, rdn, rlow) = match mv {
                // A gate's attack part: the gate's own position.
                None => self.mid(pos, ckey, 0, cthpn, cthdn, depth + 1, cpath),
                Some(mv) => {
                    let undo = pos.make(mv);
                    if ckind == Kind::Gate {
                        self.gate_drop = Some(mv);
                    }
                    let r = self.mid(pos, ckey, cchecker, cthpn, cthdn, depth + 1, cpath);
                    pos.unmake(mv, undo);
                    r
                }
            };
            if measured {
                let reached = self.deepest - depth;
                let spent = self.stats.nodes - nodes_before;
                self.deepest = outer.max(self.deepest);
                if self.lazy_marks.len() >= self.table_cap / 4 {
                    // Bounded beside the table (deterministic: a count).
                    self.lazy_marks.clear();
                }
                let m = self.lazy_marks.entry(key).or_default();
                m.deep = m.deep.max(reached);
                m.spent = m.spent.saturating_add(spent);
            }
            children[best].local =
                ((rdn == 0 || rpn == 0) && rlow != NONE).then_some((rpn, rdn, rlow));
            // A child decided by this descent may decide its siblings too
            // (a transposition, a dominance fact of its board): then every
            // child is read again, else only the child searched.
            // The rule F modes read every child each time, as before (their
            // never-mate proofs at the ladder's last rungs lost to the
            // kept values on bench200, ubfast 2026-11-30).
            let all = rpn == 0 || rdn == 0 || !self.rules.plain;
            for i in 0..children.len() {
                if i == best || all {
                    let (v, pieces, t) = self.child_value(pos, &children[i], pump_read);
                    values[i] = v;
                    cpieces[i] = pieces;
                    tcas[i] = t;
                }
            }
        }
        self.path.remove(key);
        if pump {
            if let Some(open) = self.pump_path.get_mut(&board) {
                open.pop();
                if open.is_empty() {
                    self.pump_path.remove(&board);
                }
            }
        }
        let (pn, dn, low) = result;
        if pn == 0 && low == depth {
            // The ancestor a superior repetition leaned on, proved: its proof
            // is its own (`LCert.sound_of_anc`).
            self.stats.pump_resolved += 1;
        }
        if pn == 0 && low != NONE && kind == Kind::Attack {
            // Proved through a path-dependent proof (a pump's cycle): the
            // check, for the certificate's unrolling.
            if let Some(i) = (0..children.len())
                .filter(|&i| values[i].0 == 0)
                .max_by_key(|&i| values[i].2)
            {
                if let Some(mv) = children[i].mv {
                    self.pump_moves.entry(board).or_default().push((hand, mv));
                }
            }
        }
        if pn == 0 && low < depth {
            // Path-dependent (`LCert.sound_of_anc`): up, unwritten, until the
            // ancestor it leans on is proved.
            self.stats.pump_tainted += 1;
            let id = self.path_id();
            self.on_path_proof.insert(id, low);
            self.stack.pop();
            return (0, INF, low);
        }
        if dn == 0 && low < depth {
            // Path-dependent: up, unwritten (a hint for the checker).
            self.stats.tainted += 1;
            self.hints.insert(key);
            if self.dominance {
                self.dom.hinted.entry(board).or_default().push(hand);
            }
            let id = self.path_id();
            self.on_path.insert(id, low);
            self.stack.pop();
            return (INF, 0, low);
        }
        self.stack.pop();
        if (dn == 0 || pn == 0) && low != NONE {
            self.stats.promoted += 1;
        }
        self.write(key, pn, dn);
        if self.dominance && (pn == 0 || dn == 0) && kind != Kind::Gate {
            // Rule F: a defence node's counted replies are not its legal ones
            // (futile drops, gates): the exact hand.
            let pieces = if !self.rules.plain && kind == Kind::Defense {
                hand_of(pos, self.rules.attacker)
            } else {
                self.node_pieces(pos, kind, &children, &values, &cpieces, low)
            };
            self.record(pos, key, pieces);
        }
        (pn, dn, NONE)
    }
}

/// A deferred child ([`NoMateProver::with_lazy_drops`],
/// [`NoMateProver::with_lazy_promotions`]).
struct Pending {
    mv: Move,
    /// A rule F gate (on a credit line), else a plain reply or a check.
    gate: bool,
    checker: u8,
    /// Its place in the eager order ([`Child::rank`]).
    rank: u32,
}

/// One group of lazy children: a square's interposition drops, or a move's
/// promotion and non-promotion.  The latest expanded (its child's index) and
/// the rest, the next last.
struct LazyGroup {
    first: Move,
    cur: usize,
    rest: Vec<Pending>,
    /// An attack node's group: the next once the latest is disproved (else a
    /// defence node's: once it is proved).
    on_disproof: bool,
}

/// The lazy fallback's triggers ([`NoMateProver::with_lazy_fallback`]),
/// each 0 for off; the next deferred move of a group is expanded once any
/// fires.  Counted at the node that holds the deferred moves (where the
/// choice is made), over every visit of this prover since the last
/// collection, below its groups' latest children only:
///
/// * `pn`: the latest child's number that the deferred move could lower,
///   read off the table: at an attack node the latest check's pn (the
///   check without promotion may be the mate), at a defence node the latest
///   reply's dn (a later reply may be the refutation).
/// * `nodes`: the nodes spent below the latest children.
/// * `depth`: the deepest ply reached below them, counted from the node
///   (the child is ply 1).  Under transpositions a ply is a path's: the
///   deepest path depth any of this prover's own descents through those
///   children reached, which is deterministic (one prover is one thread).
///
/// Once `nodes` or `depth` fires at a node it stays fired (the counts only
/// grow), so the node is eager from then on: every deferred move expanded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LazyFallback {
    pub pn: u32,
    pub nodes: u64,
    pub depth: u32,
}

impl LazyFallback {
    /// No fallback (round 7's lazy search).
    pub const OFF: Self = Self {
        pn: 0,
        nodes: 0,
        depth: 0,
    };

    fn on(&self) -> bool {
        *self != Self::OFF
    }
}

/// A node's measures for [`LazyFallback`].
#[derive(Clone, Copy, Default)]
struct LazyMark {
    deep: u32,
    spent: u64,
}

/// The lazy drops' order by piece type (`PT_*`): pawn, knight, lance,
/// silver, bishop, rook, gold.
const LAZY_RANK: [u8; 8] = [0, 2, 1, 3, 6, 4, 5, 7];

/// The lazy plan of a node's moves (`plain`, then rule F's `gates`): the
/// moves to expand now, in their order, and the groups of the deferred.
/// `drops`: a square's drops one piece at a time; `promo`: a bishop's,
/// rook's or pawn's move without promotion after the one with it, when both
/// are among the moves; `attack`: the groups wait for a disproof.
fn lazy_plan(
    plain: &[Move],
    gates: &[Move],
    checker: u8,
    drops: bool,
    promo: bool,
    attack: bool,
) -> (Vec<Move>, Vec<LazyGroup>) {
    use crate::piece::{PT_B, PT_P, PT_R};
    let all: Vec<(bool, Move)> = plain
        .iter()
        .map(|&m| (false, m))
        .chain(gates.iter().map(|&m| (true, m)))
        .collect();
    let mut groups: Vec<LazyGroup> = Vec::new();
    let pend = |gate: bool, mv: Move| Pending {
        mv,
        gate,
        checker: if gate { checker } else { 0 },
        rank: all.iter().position(|&(_, m)| m == mv).unwrap_or(usize::MAX) as u32,
    };
    if drops {
        let mut by_square: Vec<(u8, Vec<Pending>)> = Vec::new();
        for &(gate, mv) in all.iter().filter(|(_, m)| m.is_drop()) {
            match by_square.iter_mut().find(|(sq, _)| *sq == mv.to) {
                Some((_, v)) => v.push(pend(gate, mv)),
                None => by_square.push((mv.to, vec![pend(gate, mv)])),
            }
        }
        for (_, mut v) in by_square {
            // Stable: one piece type has one drop per square.
            v.sort_by_key(|p| LAZY_RANK[p.mv.piece as usize]);
            let first = v.remove(0).mv;
            if v.is_empty() {
                continue;
            }
            v.reverse();
            groups.push(LazyGroup {
                first,
                cur: usize::MAX,
                rest: v,
                on_disproof: attack,
            });
        }
    }
    if promo {
        for &(_, mv) in &all {
            if mv.is_drop() || !mv.promote || ![PT_B, PT_R, PT_P].contains(&mv.piece) {
                continue;
            }
            let other = Move {
                promote: false,
                ..mv
            };
            if let Some(&(gate, om)) = all.iter().find(|(_, m)| *m == other) {
                groups.push(LazyGroup {
                    first: mv,
                    cur: usize::MAX,
                    rest: vec![pend(gate, om)],
                    on_disproof: attack,
                });
            }
        }
    }
    let now = all
        .iter()
        .map(|&(_, m)| m)
        .filter(|m| !groups.iter().any(|g| g.rest.iter().any(|p| p.mv == *m)))
        .collect();
    (now, groups)
}

/// Sets the children's ranks ([`Child::rank`]): their places in `full`, the
/// node's moves in the eager order, of which the children's moves are a
/// subsequence (the lazy plan keeps the order).
fn rank_children(children: &mut [Child], full: &[Move]) {
    let mut at = 0;
    for c in children {
        let mv = c.mv.expect("a node's child has a move");
        while full[at] != mv {
            at += 1;
        }
        c.rank = at as u32;
        at += 1;
    }
}

/// A node's (pn, dn, low) from its children's: `or_like` (an attack node or
/// a gate: mate when one child mates, never mate when every child is), else a
/// defence node.
fn aggregate(or_like: bool, values: &[(u32, u32, u32)]) -> (u32, u32, u32) {
    if or_like {
        let pn = values.iter().map(|v| v.0).min().unwrap_or(INF);
        let dn = values.iter().fold(0u32, |a, v| a.saturating_add(v.1));
        let low = if dn == 0 {
            values.iter().map(|v| v.2).min().unwrap_or(NONE)
        } else if pn == 0 {
            // A proving check: the one that leans least (its own if there is
            // one; the superior repetition's mirror of the defence below).
            values
                .iter()
                .filter(|v| v.0 == 0)
                .map(|v| v.2)
                .max()
                .unwrap_or(NONE)
        } else {
            NONE
        };
        (pn, dn, low)
    } else {
        let pn = values.iter().fold(0u32, |a, v| a.saturating_add(v.0));
        let dn = values.iter().map(|v| v.1).min().unwrap_or(INF);
        // A disproving reply: the position's own if there is one, else the one
        // whose cycle closes deepest.
        let low = if dn == 0 {
            let lows = values.iter().filter(|v| v.1 == 0).map(|v| v.2);
            if lows.clone().any(|l| l == NONE) {
                NONE
            } else {
                lows.max().unwrap_or(NONE)
            }
        } else if pn == 0 {
            // Every reply proved: the shallowest ancestor any of them leans on.
            values.iter().map(|v| v.2).min().unwrap_or(NONE)
        } else {
            NONE
        };
        (pn, dn, low)
    }
}

/// The child to search (the smallest pn of an OR-like node, the smallest dn of
/// a defence node; the first on ties) and the second smallest value.
fn select(or_like: bool, values: &[(u32, u32, u32)], ranks: Option<&[Child]>) -> (usize, u32) {
    let of = |v: &(u32, u32, u32)| if or_like { v.0 } else { v.1 };
    let mut best = 0;
    for (i, v) in values.iter().enumerate() {
        // Ties to the first, or with `ranks` to the eager order's first
        // ([`NoMateProver::with_eager_ties`]).
        let tie_wins = ranks.is_some_and(|c| c[i].rank < c[best].rank);
        if of(v) < of(&values[best]) || (of(v) == of(&values[best]) && tie_wins) {
            best = i;
        }
    }
    let second = values
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != best)
        .map(|(_, v)| of(v))
        .min()
        .unwrap_or(INF);
    (best, second)
}

/// The search's own check of a closed set (module docs): a depth-first walk
/// over the plain game (every legal reply a defence) that takes the positions
/// it has entered as members (coinduction) and rolls back every member added
/// since a position whose obligation fails.  It finds the set; the
/// certificate it yields is what decides ([`verify_certificate`]).
struct Checker<'a> {
    rules: Rules,
    table: &'a Map<Key, Entry>,
    hints: &'a Set<Key>,
    /// Hand dominance's disproofs and hints (the search's; hints only).
    dom: Option<&'a Dom>,
    /// The members in the order they were admitted, each defence position
    /// with the index of the reply that keeps it in the set ([`NO_CHOICE`]
    /// until known).
    set: Vec<(Key, u32)>,
    /// A member's place in `set`.
    member: Map<Key, usize>,
    steps: u64,
    limit: u64,
    /// A split job's assumed never-mate positions (never walked).
    assumed: Option<&'a std::collections::HashSet<FullKey>>,
    /// A split job's shared facts (v2): members of published closed sets.
    external: Option<&'a split::Shared>,
    /// Tests: take every node as hinted (the checker must still refuse a
    /// position that mates).
    #[cfg(test)]
    all_hinted: bool,
}

impl<'a> Checker<'a> {
    fn new(attacker: u8, table: &'a Map<Key, Entry>, hints: &'a Set<Key>, limit: u64) -> Self {
        Self {
            rules: Rules::new(attacker, true),
            table,
            hints,
            dom: None,
            set: Vec::new(),
            member: Map::default(),
            steps: 0,
            limit,
            assumed: None,
            external: None,
            #[cfg(test)]
            all_hinted: false,
        }
    }

    fn verify(&mut self, root: &Position) -> bool {
        let mut pos = root.clone();
        if root.side == self.rules.attacker {
            self.attack(&mut pos, 0)
        } else {
            self.defense(&mut pos, 0)
        }
    }

    fn admit(&mut self, key: Key) {
        self.member.insert(key, self.set.len());
        self.set.push((key, NO_CHOICE));
    }

    fn rollback(&mut self, mark: usize) {
        for (key, _) in self.set.drain(mark..) {
            self.member.remove(&key);
        }
    }

    /// The chosen reply of a member defence position.
    fn choice(&self, pos: &Position) -> Option<u32> {
        let &i = self.member.get(&Key::of(Kind::Defense, pos))?;
        let c = self.set[i].1;
        (c != NO_CHOICE).then_some(c)
    }

    /// The no-mate certificate of a verified set (the certificates' section):
    /// the choices in the order of its walk, and the number of its attack
    /// positions.  `None` when the set does not cover the walk (the answer is
    /// then unknown).
    fn no_mate_choices(&mut self, root: &Position) -> Option<(Vec<u32>, u64)> {
        let mut choices = Vec::new();
        let mut seen: std::collections::HashSet<FullKey> = std::collections::HashSet::new();
        let mut queue = std::collections::VecDeque::new();
        let reply = |checker: &mut Self, d: &mut Position, choices: &mut Vec<u32>| {
            let c = checker.choice(d)?;
            let m = *checker.rules.legal_replies(d).get(c as usize)?;
            choices.push(c);
            let mut a = d.clone();
            a.make(m);
            Some(a)
        };
        if root.side == self.rules.attacker {
            seen.insert(full_key(root));
            queue.push_back(root.clone());
        } else {
            let a = reply(self, &mut root.clone(), &mut choices)?;
            seen.insert(full_key(&a));
            queue.push_back(a);
        }
        while let Some(mut a) = queue.pop_front() {
            for m in self.rules.checks(&mut a) {
                let mut d = a.clone();
                d.make(m);
                let next = reply(self, &mut d, &mut choices)?;
                if seen.insert(full_key(&next)) {
                    queue.push_back(next);
                }
            }
        }
        Some((choices, seen.len() as u64))
    }

    fn is_assumed(&self, pos: &Position) -> bool {
        let key = full_key(pos);
        self.assumed.is_some_and(|a| a.contains(&key))
            || self.external.is_some_and(|s| s.contains(&key))
    }

    /// A shared fact (v2): never mate on its own, no assumption to track.
    fn is_shared(&self, key: &FullKey) -> bool {
        self.external.is_some_and(|s| s.contains(key))
    }

    /// A split job's closed set relative to its assumed positions: every
    /// (defence position, reply) of the walk from `root` (an attack
    /// position), the assumed positions not walked, and those reached.
    fn relative_choices(&mut self, root: &Position) -> Option<Relative> {
        let mut pairs = Vec::new();
        let mut used = Vec::new();
        let mut seen: std::collections::HashSet<FullKey> = std::collections::HashSet::new();
        let mut queue = std::collections::VecDeque::new();
        if root.side != self.rules.attacker {
            return None;
        }
        seen.insert(full_key(root));
        queue.push_back(root.clone());
        while let Some(mut a) = queue.pop_front() {
            for m in self.rules.checks(&mut a) {
                let mut d = a.clone();
                d.make(m);
                let c = self.choice(&d)?;
                let r = *self.rules.legal_replies(&mut d).get(c as usize)?;
                pairs.push((full_key(&d), c));
                let mut next = d.clone();
                next.make(r);
                let k = full_key(&next);
                if !seen.insert(k) {
                    continue;
                }
                if self.is_shared(&k) {
                    continue;
                }
                if self.is_assumed(&next) {
                    used.push(k);
                } else {
                    queue.push_back(next);
                }
            }
        }
        // The attack positions of the set (walked), for publishing.
        let attacks: Vec<FullKey> = seen
            .into_iter()
            .filter(|k| !used.contains(k) && !self.is_shared(k))
            .collect();
        Some((pairs, used, attacks))
    }

    fn step(&mut self, depth: u32) -> bool {
        self.steps += 1;
        self.steps <= self.limit && depth < MAX_DEPTH
    }

    /// Whether the search disproved or hinted the attack position `pos`
    /// (`key`), itself or by hand dominance (worth trying).
    fn hinted(&self, key: Key, pos: &Position) -> bool {
        #[cfg(test)]
        if self.all_hinted {
            return true;
        }
        self.hints.contains(&key)
            || self.table.get(&key).is_some_and(|e| e.dn == 0)
            || self
                .dom
                .is_some_and(|d| d.hints(key.board(), &hand_of(pos, self.rules.attacker)))
    }

    /// Every check of the attack position leads into the set.
    fn attack(&mut self, pos: &mut Position, depth: u32) -> bool {
        let key = Key::of(Kind::Attack, pos);
        if self.member.contains_key(&key) || self.is_assumed(pos) {
            return true;
        }
        if !self.step(depth) {
            return false;
        }
        let checks = self.rules.checks(pos);
        let mark = self.set.len();
        self.admit(key);
        for m in checks {
            let undo = pos.make(m);
            let ok = self.defense(pos, depth + 1);
            pos.unmake(m, undo);
            if !ok {
                self.rollback(mark);
                return false;
            }
        }
        true
    }

    /// A legal reply of the defence position leads into the set.
    fn defense(&mut self, pos: &mut Position, depth: u32) -> bool {
        let key = Key::of(Kind::Defense, pos);
        if self.member.contains_key(&key) {
            return true;
        }
        if !self.step(depth) {
            return false;
        }
        let replies = self.rules.legal_replies(pos);
        if replies.is_empty() {
            return false;
        }
        let mark = self.set.len();
        self.admit(key);
        // First a reply into the set or with no check after it, then the
        // replies the search disproved or hinted.
        for (i, &m) in replies.iter().enumerate() {
            let undo = pos.make(m);
            let child = key.after(Kind::Attack, m, pos);
            let member = self.member.contains_key(&child);
            let done = member || self.is_assumed(pos) || !self.rules.has_check(pos);
            if done && !member {
                self.admit(child);
            }
            pos.unmake(m, undo);
            if done {
                self.set[mark].1 = i as u32;
                return true;
            }
        }
        for (i, &m) in replies.iter().enumerate() {
            let undo = pos.make(m);
            let child = key.after(Kind::Attack, m, pos);
            let ok = self.hinted(child, pos) && self.attack(pos, depth + 1);
            pos.unmake(m, undo);
            if ok {
                self.set[mark].1 = i as u32;
                return true;
            }
        }
        self.rollback(mark);
        false
    }
}

/// The mate certificate of a proved node, read from the search's table: at
/// an attack position the check to the defence position proved first, at a
/// defence position every legal reply (each proved before it).  Proofs only
/// use proofs found before them ([`Entry::order`]), so the walk never meets
/// a position it is still in.
struct MateProof<'a> {
    rules: Rules,
    table: &'a Map<Key, Entry>,
    /// Hand dominance's proofs (a proof of a weaker hand on the same board).
    dom: Option<&'a Dom>,
    /// Proved attack positions and their height (attacker moves to mate
    /// along the proof, at most).
    done: HashMap<FullKey, u32>,
    choices: Vec<u32>,
    /// The pump's checks by board ([`NoMateProver::with_pump`]): an attack
    /// position without a proof of its own takes the check of a cycle
    /// position of its board whose attacker held at most as much, and its
    /// replies are walked unranked; `open` stops a walk that meets itself,
    /// `steps` one that grows past [`PUMP_STEPS`] (the answer is then
    /// unknown).  The certificate is verified whole afterwards.
    pump: Option<&'a Map<BoardKey, Vec<(Hand, Move)>>>,
    open: std::collections::HashSet<FullKey>,
    steps: u64,
    /// Attack positions that took a pump's check.
    unrolled: u64,
}

/// The most attack positions one unrolled pump certificate walks.
pub const PUMP_STEPS: u64 = 2_000_000;

impl MateProof<'_> {
    /// The pump's check for `pos` (an index into `checks`), if any.
    fn pump_check(&self, pos: &Position, checks: &[Move]) -> Option<usize> {
        let facts = self.pump?.get(&Key::of(Kind::Attack, pos).board())?;
        let hand = hand_of(pos, self.rules.attacker);
        facts
            .iter()
            .filter(|(h, _)| hand.iter().zip(h).all(|(a, b)| a >= b))
            .find_map(|(_, mv)| checks.iter().position(|m| m == mv))
    }

    /// The order of a proof of `pos` (of kind `kind`) found before `bound`:
    /// its own, else the first one of a weaker hand on its board.
    fn order(&self, key: Key, pos: &Position, bound: u32) -> Option<u32> {
        let own = self
            .table
            .get(&key)
            .filter(|e| e.pn == 0 && e.order < bound)
            .map(|e| e.order);
        own.or_else(|| {
            let dom = self.dom?;
            dom.proof_order(key.board(), &hand_of(pos, self.rules.attacker), bound)
        })
    }

    fn attack(&mut self, pos: &mut Position, depth: u32) -> Option<u32> {
        let full = full_key(pos);
        if let Some(&h) = self.done.get(&full) {
            return Some(h);
        }
        let akey = Key::of(Kind::Attack, pos);
        let own = self.order(akey, pos, u32::MAX);
        if own.is_none() && self.pump.is_none() {
            return None;
        }
        if depth >= MAX_DEPTH {
            return None;
        }
        let checks = self.rules.checks(pos);
        let mut best: Option<(u32, usize)> = None;
        if let Some(own) = own {
            for (i, &m) in checks.iter().enumerate() {
                let undo = pos.make(m);
                let o = self.order(akey.after(Kind::Defense, m, pos), pos, own);
                pos.unmake(m, undo);
                if let Some(o) = o {
                    if best.is_none_or(|(b, _)| o < b) {
                        best = Some((o, i));
                    }
                }
            }
        }
        // The pump: the cycle's check, its replies unranked.
        let (i, ranked) = match best {
            Some((_, i)) => (i, true),
            None => (self.pump_check(pos, &checks)?, false),
        };
        if !ranked {
            self.unrolled += 1;
        }
        if self.pump.is_some() {
            self.steps += 1;
            if self.steps > PUMP_STEPS || !self.open.insert(full) {
                return None;
            }
        }
        self.choices.push(i as u32);
        let m = checks[i];
        let undo = pos.make(m);
        let h = self.defense(pos, depth + 1, ranked);
        pos.unmake(m, undo);
        self.open.remove(&full);
        let h = h? + 1;
        self.done.insert(full, h);
        Some(h)
    }

    /// The defence position's height (the most attacker moves after it).
    /// `ranked`: its check was chosen by the proofs' order (each reply proved
    /// before it); else a pump's (each reply walked, a proof or the pump).
    fn defense(&mut self, pos: &mut Position, depth: u32, ranked: bool) -> Option<u32> {
        let replies = self.rules.legal_replies(pos);
        if replies.is_empty() {
            return pos.is_in_check(pos.side).then_some(0);
        }
        let dkey = Key::of(Kind::Defense, pos);
        let own = if ranked {
            self.order(dkey, pos, u32::MAX)?
        } else {
            u32::MAX
        };
        let mut height = 0;
        for m in replies {
            let undo = pos.make(m);
            let h = match self.order(dkey.after(Kind::Attack, m, pos), pos, own) {
                Some(_) => self.attack(pos, depth + 1),
                None if !ranked => self.attack(pos, depth + 1),
                None => None,
            };
            pos.unmake(m, undo);
            height = height.max(h?);
        }
        Some(height)
    }
}

/// The rule F mode's `Mate` made a plain mate certificate (`m1`): the
/// rule F proof read from the table (and hand dominance's proofs of weaker
/// hands), the credited and futile interpositions played out.  Rule F's win
/// is a plain win (`RuleF.unbounded_equiv`, the formal model's `win_plain`):
/// a futile or credited drop is answered by its capture chain, which mates.
/// Where the table has no proof (the positions inside a capture chain), a
/// small plain search within [`EXPAND_PLIES`] plies decides the check.  The
/// certificate is checked by [`verify_certificate`] as any other; a walk that
/// fails or runs past [`EXPAND_STEPS`] leaves the answer uncertified
/// (`Mate`, no certificate).
struct Expand<'a> {
    rules: Rules,
    table: &'a Map<Key, Entry>,
    dom: Option<&'a Dom>,
    attacker: u8,
    closed: std::collections::HashSet<FullKey>,
    closed_log: Vec<FullKey>,
    open: std::collections::HashSet<FullKey>,
    choices: Vec<u32>,
    /// The plain search's memo: (position, plies) -> mates within them.
    memo: HashMap<(FullKey, u32), bool>,
    steps: u64,
    limit: u64,
}

/// The most plies the expander's plain search reads below a position the
/// table has no proof of.
const EXPAND_PLIES: u32 = 15;
/// The expander's work cap (positions visited, plain search included).
const EXPAND_STEPS: u64 = 20_000_000;

impl Expand<'_> {
    fn proved(&self, kind: Kind, pos: &Position) -> Option<u32> {
        let key = Key::of(kind, pos);
        let own = self.table.get(&key).filter(|e| e.pn == 0).map(|e| e.order);
        own.or_else(|| {
            self.dom?
                .proof_order(key.board(), &hand_of(pos, self.attacker), u32::MAX)
        })
    }

    fn step(&mut self) -> bool {
        self.steps += 1;
        self.steps <= self.limit
    }

    /// Plain: the attacker to move mates within `plies` (odd).
    fn mates_within(&mut self, pos: &mut Position, plies: u32) -> bool {
        if plies == 0 || !self.step() {
            return false;
        }
        let k = (full_key(pos), plies);
        if let Some(&v) = self.memo.get(&k) {
            return v;
        }
        let mut found = false;
        for m in self.rules.checks(pos) {
            let undo = pos.make(m);
            let ok = self.defended_within(pos, plies - 1);
            pos.unmake(m, undo);
            if ok {
                found = true;
                break;
            }
        }
        self.memo.insert(k, found);
        found
    }

    /// Plain: the defender to move (in check) is mated within `plies` (even).
    fn defended_within(&mut self, pos: &mut Position, plies: u32) -> bool {
        let replies = self.rules.legal_replies(pos);
        if replies.is_empty() {
            return pos.is_in_check(pos.side);
        }
        if plies < 2 {
            return false;
        }
        for m in replies {
            let undo = pos.make(m);
            let ok = self.mates_within(pos, plies - 1);
            pos.unmake(m, undo);
            if !ok {
                return false;
            }
        }
        true
    }

    fn attack(&mut self, pos: &mut Position, depth: u32) -> bool {
        let full = full_key(pos);
        if self.closed.contains(&full) {
            return true;
        }
        if depth >= MAX_DEPTH || self.open.contains(&full) || !self.step() {
            return false;
        }
        let checks = self.rules.checks(pos);
        self.open.insert(full);
        // First the checks whose defence node the table proves, in the order
        // the proofs were found; then, by the plain search, the checks that
        // mate within the fewest plies.
        let mut cands: Vec<(u32, usize)> = Vec::new();
        for (i, &m) in checks.iter().enumerate() {
            let undo = pos.make(m);
            if let Some(o) = self.proved(Kind::Defense, pos) {
                cands.push((o, i));
            }
            pos.unmake(m, undo);
        }
        cands.sort_unstable();
        let mut tried = vec![false; checks.len()];
        for (_, i) in cands {
            tried[i] = true;
            if self.try_check(pos, &checks, i, depth, full) {
                return true;
            }
            if self.steps > self.limit {
                self.open.remove(&full);
                return false;
            }
        }
        let mut plies = 1;
        while plies <= EXPAND_PLIES && self.steps <= self.limit {
            for i in 0..checks.len() {
                if tried[i] {
                    continue;
                }
                let m = checks[i];
                let undo = pos.make(m);
                let ok = self.defended_within(pos, plies - 1);
                pos.unmake(m, undo);
                if ok {
                    tried[i] = true;
                    if self.try_check(pos, &checks, i, depth, full) {
                        return true;
                    }
                }
            }
            plies += 2;
        }
        self.open.remove(&full);
        false
    }

    fn defense(&mut self, pos: &mut Position, depth: u32) -> bool {
        let replies = self.rules.legal_replies(pos);
        if replies.is_empty() {
            return pos.is_in_check(pos.side);
        }
        for m in replies {
            let undo = pos.make(m);
            let ok = self.attack(pos, depth + 1);
            pos.unmake(m, undo);
            if !ok {
                return false;
            }
        }
        true
    }
}

impl Expand<'_> {
    /// Tries the check `checks[i]` at the open attack position `full`: on
    /// success it is closed, else every choice and closing since is undone.
    fn try_check(
        &mut self,
        pos: &mut Position,
        checks: &[Move],
        i: usize,
        depth: u32,
        full: FullKey,
    ) -> bool {
        let mark = (self.choices.len(), self.closed_log.len());
        self.choices.push(i as u32);
        let m = checks[i];
        let undo = pos.make(m);
        let ok = self.defense(pos, depth + 1);
        pos.unmake(m, undo);
        if ok {
            self.open.remove(&full);
            self.closed.insert(full);
            self.closed_log.push(full);
            return true;
        }
        self.choices.truncate(mark.0);
        for k in self.closed_log.drain(mark.1..) {
            self.closed.remove(&k);
        }
        false
    }
}

impl NoMateProver {
    /// The rule F mode's `Mate` with a plain certificate when the expander
    /// finds one ([`Expand`]), else `Mate` without one.
    fn expanded_mate(&mut self, root: &Position) -> NoMate {
        let mut walk = Expand {
            rules: Rules::new(self.rules.attacker, true),
            table: &self.tt,
            dom: self.dominance.then_some(&self.dom),
            attacker: self.rules.attacker,
            closed: Default::default(),
            closed_log: Vec::new(),
            open: Default::default(),
            choices: Vec::new(),
            memo: HashMap::new(),
            steps: 0,
            limit: EXPAND_STEPS,
        };
        let mut pos = root.clone();
        let ok = if root.side == self.rules.attacker {
            walk.attack(&mut pos, 0)
        } else {
            pos.is_in_check(pos.side) && walk.defense(&mut pos, 0)
        };
        let steps = walk.steps;
        let positions = walk.closed.len() as u64;
        let choices = std::mem::take(&mut walk.choices);
        drop(walk);
        self.stats.checker_steps = steps;
        if !ok {
            return NoMate::Mate;
        }
        let (cert, bytes) = certificate_string(MATE_CERTIFICATE_VERSION, &choices);
        if verify_certificate(root, self.rules.attacker, &cert) != Some(NoMate::Mate) {
            return NoMate::Mate;
        }
        // The plies along the expanded strategy, measured on the certificate
        // itself (Codex review r5, 4): an upper bound on the mate's length.
        let Some(plies) = mate_certificate_plies(root, self.rules.attacker, &cert) else {
            return NoMate::Mate;
        };
        self.stats.certificate_positions = positions;
        self.stats.certificate_bytes = bytes;
        self.stats.mate_proof_plies = plies;
        self.certificate = Some(cert);
        NoMate::Mate
    }
}

// --- Certificates -------------------------------------------------------
//
// The certificates are those of the formal specification's checkers (a
// finite game: the attacker's checks, the defender's legal replies, both in
// USI order; positions compared whole -- board, both hands, side to move --
// never by hash).  Each is a list of move indices, written as LEB128 varints,
// base64url without padding, after its tag and a dot.  They depend only on
// the rules of moves, never on rule F or the search, so a stored certificate
// can be checked again later by [`verify_certificate`] alone.
//
// * No mate (`nm2`, `noMateCertOK` / `escapeCertOK`): a closed set S of
//   attack positions.  From a defence root, first the index of the reply that
//   enters S; from an attack root, the root is in S.  Then the members of S in
//   the order they were first reached, and for each member every check in
//   order, the index of one reply of the position after the check; the
//   position after that reply is in S (new ones are appended; a reply back to
//   any member, cycles included, is allowed).  Every index must be used.
//   Such an S has no mate at any length.
// * Mate (`m1`, `mateCertOK`): a proof walked depth first.  At an attack
//   position not yet proved, the index of its check; at the defence position
//   after it every legal reply in order (none: the defender is in check,
//   mate).  An attack position reached again is proved already (a closed
//   entry); one still being walked is refused (no rank decreases), so the
//   walk is the ranked certificate with the ranks left implicit.

/// The whole position: board, hands, side to move.
type FullKey = [u8; 96];

/// A split job's closed set relative to its assumptions: (defence position,
/// reply) pairs, and the assumed positions it reached.
type Relative = (Vec<(FullKey, u32)>, Vec<FullKey>, Vec<FullKey>);

fn full_key(pos: &Position) -> FullKey {
    let mut k = [0u8; 96];
    k[..81].copy_from_slice(&pos.board);
    k[81..88].copy_from_slice(&pos.hands[0]);
    k[88..95].copy_from_slice(&pos.hands[1]);
    k[95] = pos.side;
    k
}

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

/// `<tag>.` and the choices as base64url varints, and the varints' bytes.
fn certificate_string(tag: &str, choices: &[u32]) -> (String, u64) {
    let mut bytes = Vec::with_capacity(choices.len());
    for &c in choices {
        let mut v = c;
        loop {
            let low = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                bytes.push(low);
                break;
            }
            bytes.push(low | 0x80);
        }
    }
    let mut out = String::with_capacity(tag.len() + 1 + bytes.len() * 4 / 3 + 4);
    out.push_str(tag);
    out.push('.');
    for chunk in bytes.chunks(3) {
        let n = chunk
            .iter()
            .enumerate()
            .fold(0u32, |a, (i, &b)| a | (u32::from(b) << (16 - 8 * i)));
        for i in 0..=chunk.len() {
            out.push(B64[((n >> (18 - 6 * i)) & 63) as usize] as char);
        }
    }
    (out, bytes.len() as u64)
}

/// The choices of a certificate's body, or `None` when it is malformed.
fn certificate_choices(body: &str) -> Option<Vec<u32>> {
    let mut bits = 0u32;
    let mut nbits = 0;
    let mut bytes = Vec::with_capacity(body.len() * 3 / 4);
    for ch in body.bytes() {
        let v = B64.iter().position(|&b| b == ch)? as u32;
        bits = (bits << 6) | v;
        nbits += 6;
        if nbits >= 8 {
            nbits -= 8;
            bytes.push((bits >> nbits) as u8);
            bits &= (1 << nbits) - 1;
        }
    }
    // Leftover bits of the last character must be zero (one spelling).
    if bits != 0 {
        return None;
    }
    let mut choices = Vec::new();
    let mut v = 0u32;
    let mut shift = 0;
    for b in bytes {
        if shift > 28 {
            return None;
        }
        v |= u32::from(b & 0x7f) << shift;
        if b & 0x80 == 0 {
            choices.push(v);
            v = 0;
            shift = 0;
        } else {
            shift += 7;
        }
    }
    (shift == 0).then_some(choices)
}

/// What `cert` (from [`NoMateProver::certificate`], or stored) proves about
/// `root` for `attacker`: `Some(NeverMate)` when it is a valid no-mate
/// certificate, `Some(Mate)` when it is a valid mate certificate, `None`
/// otherwise.  The check searches nothing and trusts nothing but the rules of
/// moves, so its answer is the proof, whoever made the certificate.
pub fn verify_certificate(root: &Position, attacker: u8, cert: &str) -> Option<NoMate> {
    let (tag, body) = cert.split_once('.')?;
    let choices = certificate_choices(body)?;
    let mut replay = Replay {
        rules: Rules::new(attacker, true),
        choices,
        next: 0,
    };
    let ok = match tag {
        CERTIFICATE_VERSION => replay.no_mate(root),
        MATE_CERTIFICATE_VERSION => replay.mate(root),
        _ => return None,
    };
    (ok && replay.next == replay.choices.len()).then_some(if tag == CERTIFICATE_VERSION {
        NoMate::NeverMate
    } else {
        NoMate::Mate
    })
}

/// The walks of [`verify_certificate`].
struct Replay {
    rules: Rules,
    choices: Vec<u32>,
    next: usize,
}

impl Replay {
    fn take(&mut self) -> Option<usize> {
        let c = *self.choices.get(self.next)?;
        self.next += 1;
        Some(c as usize)
    }

    /// The position after the named reply of `d`.
    fn reply(&mut self, d: &mut Position) -> Option<Position> {
        let c = self.take()?;
        let m = *self.rules.legal_replies(d).get(c)?;
        let mut a = d.clone();
        a.make(m);
        Some(a)
    }

    /// `noMateCertOK` (an attack root) or `escapeCertOK` (a defence root).
    fn no_mate(&mut self, root: &Position) -> bool {
        let mut members: std::collections::HashSet<FullKey> = std::collections::HashSet::new();
        let mut queue = std::collections::VecDeque::new();
        let first = if root.side == self.rules.attacker {
            root.clone()
        } else {
            match self.reply(&mut root.clone()) {
                Some(a) => a,
                None => return false,
            }
        };
        members.insert(full_key(&first));
        queue.push_back(first);
        while let Some(mut a) = queue.pop_front() {
            for m in self.rules.checks(&mut a) {
                let mut d = a.clone();
                d.make(m);
                let Some(next) = self.reply(&mut d) else {
                    return false;
                };
                if members.insert(full_key(&next)) {
                    queue.push_back(next);
                }
            }
        }
        true
    }

    /// `mateCertOK`, the ranks implicit in the walk's order.
    fn mate(&mut self, root: &Position) -> bool {
        self.mate_plies(root).is_some()
    }

    /// [`Self::mate`] with the most plies to mate along the certificate's
    /// strategy, from the root's side (`None`: it does not check).
    fn mate_plies(&mut self, root: &Position) -> Option<u32> {
        let mut walk = MateWalk {
            closed: HashMap::new(),
            open: std::collections::HashSet::new(),
        };
        let mut pos = root.clone();
        if root.side == self.rules.attacker {
            walk.attack(self, &mut pos, 0)
        } else if pos.is_in_check(pos.side) {
            walk.defense(self, &mut pos, 0)
        } else {
            None
        }
    }
}

/// The walk of a mate certificate: each proved attack position with its
/// plies to mate (the most over the defender's replies), so a position met
/// again counts its own plies wherever it is met.
struct MateWalk {
    closed: HashMap<FullKey, u32>,
    open: std::collections::HashSet<FullKey>,
}

impl MateWalk {
    fn attack(&mut self, replay: &mut Replay, pos: &mut Position, depth: u32) -> Option<u32> {
        let full = full_key(pos);
        if let Some(&plies) = self.closed.get(&full) {
            return Some(plies);
        }
        if depth >= MAX_DEPTH || !self.open.insert(full) {
            return None;
        }
        let c = replay.take()?;
        let &m = replay.rules.checks(pos).get(c)?;
        let undo = pos.make(m);
        let below = self.defense(replay, pos, depth + 1);
        pos.unmake(m, undo);
        self.open.remove(&full);
        let plies = below? + 1;
        self.closed.insert(full, plies);
        Some(plies)
    }

    fn defense(&mut self, replay: &mut Replay, pos: &mut Position, depth: u32) -> Option<u32> {
        let replies = replay.rules.legal_replies(pos);
        if replies.is_empty() {
            return pos.is_in_check(pos.side).then_some(0);
        }
        let mut most = 0;
        for m in replies {
            let undo = pos.make(m);
            let below = self.attack(replay, pos, depth + 1);
            pos.unmake(m, undo);
            most = most.max(below? + 1);
        }
        Some(most)
    }
}

/// The most plies to mate along a mate certificate's strategy (`m1`), from
/// `root`'s side to move: an upper bound on the mate's length.  `None` when
/// `cert` is not a mate certificate that [`verify_certificate`] accepts.
pub fn mate_certificate_plies(root: &Position, attacker: u8, cert: &str) -> Option<u32> {
    let (tag, body) = cert.split_once('.')?;
    if tag != MATE_CERTIFICATE_VERSION {
        return None;
    }
    let mut replay = Replay {
        rules: Rules::new(attacker, true),
        choices: certificate_choices(body)?,
        next: 0,
    };
    let plies = replay.mate_plies(root)?;
    (replay.next == replay.choices.len()).then_some(plies)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sfen::parse_sfen;

    fn check_trusting_everything(sfen: &str) -> bool {
        let pos = parse_sfen(sfen).unwrap();
        let table = Map::default();
        let hints = Set::default();
        let mut checker = Checker::new(pos.side, &table, &hints, 1 << 20);
        checker.all_hinted = true;
        checker.verify(&pos)
    }

    /// The checker decides by the moves alone: told that every node is
    /// disproved, it still refuses a mate and accepts a never-mate position.
    #[test]
    fn the_checker_trusts_no_hint() {
        // Mates in 3 and 5 (tests/disproof_kind.rs).
        for sfen in [
            "6G1k/9/9/6N2/6+B2/9/9/9/9 b - 1",
            "4+B1k2/2+R6/9/9/3R5/9/9/9/9 b b4g4s4n4l18p 1",
            "k8/2G6/2R6/9/9/9/9/9/9 b - 1",
        ] {
            assert!(!check_trusting_everything(sfen), "{sfen}");
        }
        // A lone rook and a lone gold: never mate.
        for sfen in ["8k/9/9/9/7R1/9/9/9/9 b - 1", "8k/9/9/9/9/9/9/9/9 b G 1"] {
            assert!(check_trusting_everything(sfen), "{sfen}");
        }
    }

    /// Codex review r4 (2026-11-28): a collection between a child's path-id
    /// lookup and its push voids the id (the trie is cleared, ids restart), so
    /// no stale id aliases a rebuilt path.  Collections forced every few
    /// expansions on KomoringHeights' repetition example (path-dependent
    /// claims, so ids are interned): every id pushed is the trie's, some were
    /// voided, and the answer is the one without the forced collections.
    #[test]
    fn a_collection_voids_the_path_ids_taken_before_it() {
        let root = parse_sfen("4k1gR1/9/3S5/9/9/9/9/9/9 b r2b3g3s4n4l18p 1").unwrap();
        let mut child = root.clone();
        let m = crate::movegen::legal_moves_sorted(&child)
            .into_iter()
            .find(|m| m.to_usi().as_str() == "2a3a")
            .unwrap();
        child.make(m);
        let mut plain = NoMateProver::new(root.side);
        let want = plain.prove(&child, 2_000_000);
        assert_eq!(want, NoMate::NeverMate);
        let mut voided = 0;
        for every in [1, 2, 3] {
            let mut forced = NoMateProver::new(root.side);
            forced.collect_every_for_tests = every;
            let got = forced.prove(&child, 2_000_000);
            assert!(
                got == want || got == NoMate::Unknown,
                "every {every}: {got:?}"
            );
            let (entered, checked, void) = forced.ids_for_tests;
            assert!(entered > 0, "every {every}: no node entered with an id");
            assert_eq!(checked + void, entered, "every {every}");
            if every > 1 {
                assert!(checked > 0, "every {every}: no id checked");
            }
            voided += void;
        }
        assert!(voided > 0, "no collection fell between a lookup and a push");
    }

    // tools/lean-tsume/MAPPING.md (branch wip/lean-tsume-1128) section 2,
    // item 4 (2026-11-29): one prover asked of roots of
    // different material (here a pawn fewer in the defender's hand, the same
    // board and attacker's hand) starts its dominance tables afresh, and
    // answers as a fresh prover does; a root of the same material keeps them.
    #[test]
    fn a_root_of_other_material_starts_the_dominance_tables_afresh() {
        let at = |sfen: &str| {
            let mut pos = parse_sfen(sfen).unwrap();
            let m = crate::movegen::legal_moves_sorted(&pos)
                .into_iter()
                .find(|m| m.to_usi().as_str() == "2a3a")
                .unwrap();
            pos.make(m);
            pos
        };
        let full = at("4k1gR1/9/3S5/9/9/9/9/9/9 b r2b3g3s4n4l18p 1");
        let less = at("4k1gR1/9/3S5/9/9/9/9/9/9 b r2b3g3s4n4l17p 1");
        assert_ne!(key::material(&full), key::material(&less));
        let mut prover = NoMateProver::plain(0).with_hand_dominance();
        assert_eq!(prover.prove(&full, 2_000_000), NoMate::NeverMate);
        assert!(!prover.pieces.is_empty() && !prover.dom.facts.is_empty());
        prover.enter_root(&full);
        assert!(
            !prover.pieces.is_empty(),
            "the same material keeps the tables"
        );
        prover.enter_root(&less);
        assert!(prover.pieces.is_empty() && prover.dom.facts.is_empty());
        let mut reused = NoMateProver::plain(0).with_hand_dominance();
        reused.prove(&full, 2_000_000);
        let got = reused.prove(&less, 4_000_000);
        let mut fresh = NoMateProver::plain(0).with_hand_dominance();
        assert_eq!(got, fresh.prove(&less, 2_000_000));
        assert_eq!(
            reused.certificate().is_some(),
            fresh.certificate().is_some()
        );
    }

    /// Codex review r4 (2026-11-28): a root without a key of its own (two
    /// kings of a side, a promoted gold) is `Unknown`, never searched.
    #[test]
    fn a_root_without_a_key_is_unknown() {
        for sfen in ["4k4/9/9/9/4K4/9/9/9/K8 b G 1", "4k4/9/9/9/9/9/9/9/9 b G 1"] {
            let mut pos = parse_sfen(sfen).unwrap();
            if !sfen.contains('K') {
                pos.board[40] = crate::piece::code(crate::piece::WHITE, crate::piece::PT_G, true);
            }
            for mut prover in [NoMateProver::new(0), NoMateProver::plain(0)] {
                assert_eq!(prover.prove(&pos, 100_000), NoMate::Unknown, "{sfen}");
                assert_eq!(prover.stats().nodes, 0, "{sfen}");
            }
        }
    }
}
