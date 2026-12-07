//! Run-time checks of facts about shogi that the proofs about the solver take
//! as given: a credited capture of an interposition is a check by the
//! checker; an interposition is a drop strictly between a lone sliding
//! checker and the king; a checking pawn drop stands next to the king; the
//! interval tables never say "mate within m" below a bound they refuted; one
//! position has at most [`MAX_MOVES`] moves.
//!
//! A failed check is a bug.  A debug build panics.  A release build counts
//! it ([`violations`]), and every search that saw the count move answers
//! `Unknown` instead of its verdict and drops the tables it built, so no
//! answer rests on a broken fact.  The count is process-wide (a parallel
//! prober's helpers and the input-parallel workers share it): a violation
//! anywhere turns every question open at the time `Unknown`, which is
//! conservative, and nothing changes while no check fails.
//!
//! [`set_broken_for_tests`] makes one fact fail on this thread, for the tests
//! of the `Unknown` paths; a process that uses it must not run other searches
//! at the same time (the count is shared).
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The most legal moves of one shogi position.
pub const MAX_MOVES: usize = 593;

/// The facts checked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fact {
    /// A credited capture form moves the checker onto the interposition and
    /// gives check.
    CaptureChecks,
    /// The check line of an interposition: one sliding checker of the
    /// attacker, on a line with the king, the squares strictly between empty
    /// and exactly the line's, at most seven of them.
    InterpositionLine,
    /// A checking pawn drop is on the square in front of the king.
    PawnCheckAdjacent,
    /// An interval entry: no mate bound below its "refuted below".
    IntervalOrder,
    /// A generator's output is at most [`MAX_MOVES`] moves.
    MoveCount,
    /// A superior repetition (the unbounded prover's pump): the same board
    /// as its ancestor and the defender's hand down by what the attacker's
    /// went up (`PumpCycle.lean`, `MAPPING.md` §2, 13).
    PumpShift,
}

impl Fact {
    pub fn as_str(self) -> &'static str {
        match self {
            Fact::CaptureChecks => "captureChecks",
            Fact::InterpositionLine => "interpositionLine",
            Fact::PawnCheckAdjacent => "pawnCheckAdjacent",
            Fact::IntervalOrder => "intervalOrder",
            Fact::MoveCount => "moveCount",
            Fact::PumpShift => "pumpShift",
        }
    }
}

static VIOLATIONS: AtomicU64 = AtomicU64::new(0);
static ANY_BROKEN: AtomicBool = AtomicBool::new(false);

thread_local! {
    static BROKEN: Cell<Option<Fact>> = const { Cell::new(None) };
}

/// `cond`, the check of `fact`; a `false` is a violation (module docs).
#[inline]
pub fn holds(fact: Fact, cond: bool) -> bool {
    if cond && !(ANY_BROKEN.load(Ordering::Relaxed) && broken(fact)) {
        return true;
    }
    violated(fact);
    false
}

#[cold]
fn broken(fact: Fact) -> bool {
    BROKEN.with(Cell::get) == Some(fact)
}

#[cold]
#[inline(never)]
fn violated(fact: Fact) {
    if cfg!(debug_assertions) && !broken(fact) {
        panic!("a fact the solver relies on failed: {}", fact.as_str());
    }
    VIOLATIONS.fetch_add(1, Ordering::Relaxed);
}

/// Violations so far in this process.  A search compares the count before
/// and after it.
#[inline]
pub fn violations() -> u64 {
    VIOLATIONS.load(Ordering::Relaxed)
}

/// Tests only: every check of `fact` fails on this thread from now on
/// (`None`: none).
#[doc(hidden)]
pub fn set_broken_for_tests(fact: Option<Fact>) {
    BROKEN.with(|b| b.set(fact));
    if fact.is_some() {
        ANY_BROKEN.store(true, Ordering::Relaxed);
    }
}
