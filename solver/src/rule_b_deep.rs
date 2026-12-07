//! Rule B's **longer alternatives** (`PIPELINE_VERSION` 0.18.0, owner decision
//! 2026-11-26): on the main-line region `R`, at every attack node except the
//! final move, a check other than the correct moves that forces mate **at any
//! length** is yozume (`yozume_in_main_line`).
//!
//! Until 0.17.0 rule B only counted the *correct* moves (mate at the node's own
//! distance); a check that mated in more plies was not yozume, and the gate
//! never asked about one that mated beyond its ply bound.  The paper's appendix
//! figure A·1 (c) (21 plies) had three such checks (moves 13, 15 and 19 mate in
//! 25, 31 and 23).  TSUME started as an n-ply mate game (mate in exactly n
//! plies, any other length a wrong answer), and the earlier definition followed
//! that judgment; it differs from the convention (owner 2026-11-27, replacing
//! the 11-26 wording "a solver bug"), so the catalogue and the published HF v5
//! may hold yozume.
//!
//! # What is asked
//!
//! For every attack node `n` of `R` with distance `d >= 3` (the root included)
//! and every check `w` of `n` that is not correct (`w` is move number `k` of
//! the diagram):
//!
//! 1. the graph records `w` as `MATE` (a longer mate within the gate's bound):
//!    yozume;
//! 2. otherwise (`REFUTED` within the gate's bound) the classical df-pn prober
//!    first re-asks the gate's own question, "mate within `r - 1`?" (`r` the
//!    node's remaining bound), and reads the kind of the refutation from its
//!    tables ([`ClassicalProber::disproof_kind_limited`]).  `checksExhausted` is
//!    a proof that no bound gives a mate: not yozume, nothing more is asked;
//! 3. otherwise "mate within `cap - k`?" from the position after `w`, so that
//!    the alternative mate ends within `cap` plies **of the diagram**
//!    ([`RULE_B_DEEP_CAP`] = 45, `--rule-b-deep-cap`; owner default
//!    2026-11-27, the cap the Mac check used; `cap` is the effective cap
//!    `max(cap, max_ply)`, [`effective_cap`], since a mate within the gate's
//!    own bound is yozume in step 1 whatever the cap), on the budget ladder
//!    [`RULE_B_DEEP_BUDGETS`] (10M, then on to 50M on the same tables and
//!    threads -- never again on one thread).  `MATE`: yozume.  `REFUTED`: not
//!    yozume -- with the kind `checksExhausted` a proof at every bound, with
//!    `horizon` a **bounded refutation** (no mate within the cap; recorded
//!    with `boundedAt`, so a later deeper re-check can find it).  A bounded
//!    refutation is then asked of the unbounded prover ([`UNBOUNDED_LADDER`]):
//!    a certified never mate clears the check (`checksExhausted`), anything
//!    else leaves it unresolved (the default since 2026-11-28, owner; the
//!    bounded variant `--rule-b-bounded`, [`set_strict`]`(false)`, clears it
//!    for the TypeScript parity checks and the Web demo).  `UNKNOWN` after the
//!    last rung: unresolved.
//!    Unless another check is yozume, an unresolved check makes the gate say
//!    `rule_b_budget_exhausted` (a budget-dependent reason, like
//!    `rule_g_budget_exhausted`: status `unknown`, the reducer's
//!    `reduction.minimality` `unverified`).
//!
//! Step 2 never decides anything step 3 would not (a `checksExhausted` proof is
//! a refutation at every bound); it only saves the deep question and gives the
//! record its per-move kind.  The kind of a deep refutation is conservative
//! and may depend on the prober's tables (and so on `--prober-threads`); a
//! `horizon` goes to the unbounded prover, which is deterministic and shares
//! nothing with the prober, so a verdict can differ with the threads only
//! where a budget runs out -- as everywhere else (`docs/compute-plan.md`).  In
//! the bounded variant the verdict is a function of the position and the cap.
//!
//! **Mates first** (item E1, owner 2026-11-27): step 2 runs for every check
//! first; then every check left for step 3 is asked on a small budget
//! ([`RULE_B_PROBE_BUDGET`], 200,000 nodes, fresh tables), in the record's
//! order (move number, node, move); the first `MATE` settles the diagram.  A
//! `REFUTED` there is that check's answer (exact at any budget).  Only the
//! checks the small budget left open go up the ladder, in the same order, each
//! on fresh tables, and the first `MATE` there settles it.  The verdict is the
//! one of asking every check on the ladder (a mate proven on the small budget
//! is proven on the ladder, the same search stopped later; a check the small
//! budget leaves open is asked on the ladder), so the order changes only the
//! cost and which check the record names as the mate.  (In the 1.9.0 trial
//! 99.3 % of the gate's CPU was step 3, three quarters of it bounded
//! refutations of checks before the one that mates,
//! `reports/work/rejudge-trial-1127/README.md` in the main tree.)
//!
//! Once one check is proven yozume the verdict is settled, and the deep
//! question (step 3) is not asked of the checks after it, or of the ones the
//! small budget left open (they are recorded `"skipped"`); step 2 still runs
//! for every check, so the record's counts of step 2 cover the whole region.
//!
//! **Repetitions** (item E2): the disproof walk takes a position it meets
//! again on its own path as never mate on that path (a cycle of checks is
//! perpetual check; `crate::cdfpn::horizon`), so more refutations prove
//! `checksExhausted` and fewer are bounded.  The df-pn search itself does not
//! cut repetitions: its table keys a node by position and bound, and a
//! path-dependent "no mate" stored there is the graph-history interaction
//! (GHI) -- another path to the same node may mate, and the miss would be a
//! missed yozume.  The bounded search needs no cut to end (the bound falls at
//! every move), so the cut would save only nodes; it is left out.  Each entry
//! whose deep question ran records `repetitions: {search, walk}` (positions
//! met again on the search's path, counted without cutting, and by the
//! walk).  The final move (distance 1) is exempt and
//! its checks are not asked about (owner 2026-11-26).
//!
//! # The record (`extra.ruleBWrongChecks`, measurement)
//!
//! `{"version":2,"deepCap":45,"strict":false,"exhausted":N,"checks":[...]}`
//! (`deepCap` the effective cap, [`effective_cap`]):
//! `exhausted` counts the wrong checks step 2 proved; `checks` lists every
//! other wrong check (the ones the gate refuted only up to its horizon, and
//! the longer mates within its bound) as `{"ply":13,"usi":"S*4c",
//! "gateKind":"horizon","deep":"mate","matePly":13,"detour":false}`: `ply` the
//! move number of `w` (1 for the root's checks), `gateKind` `"horizon"` (step
//! 2 found no proof) or `null` (the graph records a longer mate), `deep` one
//! of `"mate"`, `"noMate"`, `"unknown"`, `"skipped"` (`"mate"` for a longer
//! mate in the graph); with `"mate"`, `matePly` (the alternative's length from
//! `n`, `null` when the length could not be read within the measurement's
//! budget) and `detour` (the mating line found -- the prober's line, longest
//! resistance -- passes through a position of the designated main line:
//! board, hands and side to move; a 迂回手順 the owner may later exempt.  It is
//! still yozume); with `"noMate"`, `deepKind` (`"checksExhausted"` or
//! `"horizon"`) and, for `"horizon"`, `boundedAt` (the cap, plies of the
//! diagram).  Since version 2 (2026-11-27, owner item A) a `"mate"` entry also
//! carries `line`: the mating line in USI, from `w` itself to the mate (so
//! `matePly` moves long; the diagram's ply of the mate is `ply - 1 +
//! matePly`), the same line `detour` walks.  Since version 3 (Codex review
//! r2, 2026-11-27) a `"mate"` entry without a line says why: `"line": null`
//! with `"lineMissing"`, `"budget"` (the line's prober ran out of its fixed
//! budget) or `"notWalked"` (a mate after the first one of the record, which
//! alone is walked); and the record carries `configuredDeepCap` (the cap
//! before `max(cap, maxPly)`; `deepCap` is the effective one).  The line is
//! built after every question on a **single-thread prober of its own** (never
//! the gate's, which `--prober-threads` may make parallel), fresh, on a fixed
//! budget, so it is a function of the position, the check and the cap: the
//! same bytes at any `--prober-threads` (given the same entry; which entry is
//! the first mate can itself depend on a budget-out of the gate's prober).
//! Nothing reads it to decide.
//!
//! With `--rule-b-emit-proof-trees` the trees behind these answers go to
//! `extra.ruleBProofTrees` ([`crate::rule_b_trees`]), built after every
//! question on the same single-thread prober and their own budget, so the
//! option changes no other byte.

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU8, AtomicUsize, Ordering};

use serde_json::{json, Value};

use crate::cdfpn::{ClassicalProber, DisproofKind};
use crate::exact::{correct_moves, SolutionFacts};
use crate::movegen::{gives_check, legal_moves_sorted};
use crate::position::{Position, Usi};
use crate::solver::{Graph, Outcome};

/// The cap of rule B's deep question: an alternative mate counts when it ends
/// within this many plies **of the diagram** (owner default 2026-11-27, the
/// Mac check's cap).  `--rule-b-deep-cap` overrides it ([`set_deep_cap`]).
pub const RULE_B_DEEP_CAP: u32 = 45;

/// The bounded re-proof of an oracle's mate (`--rule-b-oracle`): "mate
/// within the oracle's length" on this many nodes of our classical prober
/// (one rung), then the engine's certificate checked by us, then our ladder.
// bench200's 5e29 4h4g (48 plies): 50M nodes did not prove it, the engine's
// m1 (rulef 0, 8.4M + 3.3M nodes, 17 s) did (kh-integrate-1130, 2026-12-01).
pub const ORACLE_REPROOF_BUDGET: [u64; 1] = [10_000_000];

thread_local! {
    /// Tests: the oracle re-proof's budget on this thread.
    static ORACLE_REPROOF_FOR_TESTS: Cell<Option<u64>> = const { Cell::new(None) };
}

/// Tests only: the bounded re-proof's budget of an oracle mate on this
/// thread in place of [`ORACLE_REPROOF_BUDGET`] (`None`: that), so that a
/// test can make it run out.
#[doc(hidden)]
pub fn set_oracle_reproof_budget_for_tests(nodes: Option<u64>) {
    ORACLE_REPROOF_FOR_TESTS.with(|cell| cell.set(nodes));
}

/// The deep question's budget ladder: the first rung, then on to the last on
/// the same tables (cumulative node counts).
pub const RULE_B_DEEP_BUDGETS: [u64; 2] = [10_000_000, 50_000_000];

/// The small budget of the first round of deep questions (item E1, owner
/// 2026-11-27): every wrong check is asked "mate within the cap?" on this
/// many nodes before any goes up [`RULE_B_DEEP_BUDGETS`].
pub const RULE_B_PROBE_BUDGET: u64 = 200_000;

/// The budget of step 2 (the gate's own question asked again).
const GATE_QUESTION_BUDGET: u64 = 10_000_000;

/// Walk steps of step 2's kind beyond its share of the question's nodes.
const GATE_KIND_EXTRA_STEPS: u64 = 1 << 16;

/// Nodes the mating line of a yozume alternative (its length and `detour`)
/// may spend beyond the deep question (measurement only).
const LINE_BUDGET: u64 = 4_000_000;

/// `lineMissing`: the line's own prober ran out of [`LINE_BUDGET`].
pub const LINE_MISSING_BUDGET: &str = "budget";
/// `lineMissing`: the check is a mate after the one that settled the diagram
/// (only the first mate of the record is walked).
pub const LINE_MISSING_NOT_WALKED: &str = "notWalked";
/// `lineMissing`: the mate is the unbounded prover's (its proof is the `m1`
/// certificate in `unbounded`, of no bounded length, so no line is walked).
pub const LINE_MISSING_UNBOUNDED: &str = "unbounded";

/// `lineMissing`: the mate is the external oracle's, proved by its `m1`
/// certificate that our checker verified (`--rule-b-oracle`): no bounded
/// line was walked (our bounded re-proof within its length had failed).
pub const LINE_MISSING_ORACLE: &str = "oracleCertificate";

/// `lineMissing`: the mate is the external oracle's, taken on its word
/// (owner 2026-12-01, the production default: our bounded re-proof within its
/// length ran out, and no certificate is asked; `oracle.reproof: "kh"`).
pub const LINE_MISSING_KH: &str = "oracle";

/// `yozumeDetail` of a mate the unbounded prover found: the deep question had
/// refuted the check up to the cap, so the mate is longer than the cap.
pub const YOZUME_BEYOND_CAP: &str = "beyondCap";
/// `yozumeDetail` of a mate the unbounded prover found after the deep question
/// ran out of budget (its length is not known to exceed the cap).
pub const YOZUME_PAST_BUDGET: &str = "pastBudget";
/// `yozumeDetail` of a mate the unbounded prover found under
/// [`FirstPass::Only`], whose proof is longer than the plies the cap leaves:
/// no bounded question was asked, so nothing is known of a mate within the
/// cap (record version 7).
pub const YOZUME_NO_BOUNDED: &str = "noBoundedQuestion";

/// Rule B's budget-out (0.18.0): a deep question ran out of its last rung and
/// no other wrong check mates.  A budget-dependent reason, like
/// `rule_g_budget_exhausted`.
pub const RULE_B_BUDGET_EXHAUSTED: &str = "rule_b_budget_exhausted";

/// The record's shape (`extra.ruleBWrongChecks.version`): 3 since Codex
/// review r2 (2026-11-27): a `"mate"` entry carries `line`, or `line: null`
/// with `lineMissing` saying why, and the record carries `configuredDeepCap`;
/// the line and the proof trees come from a single-thread prober of their own,
/// so they are the same bytes at any `--prober-threads`.  2 (earlier the same
/// day): `line` on a `"mate"` entry, `null` unexplained.  1 before.  4
/// (2026-11-28, stage 1): an entry the unbounded prover was asked about
/// carries `unbounded` (`mode`, `verdict`, `nodes`, `closedSet`,
/// `certificate`).  5 (2026-11-28): the unbounded prover's verified mate is
/// yozume: the entry turns `"mate"` with `matePly: null`, `line: null`,
/// `lineMissing: "unbounded"` and `yozumeDetail` (`"beyondCap"` or
/// `"pastBudget"`); `unbounded` also carries `certificateBytes` and, for a
/// mate, `mateProofPlies` (an upper bound on its length).  6: `unbounded`
/// keeps `certificateBytes` only, the certificate itself goes to `solve
/// --emit-certificates` ([`RuleBDeep::certificates_json`]).  7 (ubfast,
/// 2026-11-30): `yozumeDetail` may be `"noBoundedQuestion"`
/// ([`YOZUME_NO_BOUNDED`], `--rule-b-unbounded-first only`), and a mate of the
/// unbounded ladder whose proof ends within the cap's plies is walked like a
/// bounded mate there (`unbounded` kept, no `yozumeDetail`).  8 (the
/// KomoringHeights re-judge, 2026-11-30, `--rule-b-oracle`): the record
/// carries `oracle` (the engine's id, budget, hash, audit rate) and an entry
/// the oracle was asked about carries `oracle` (`verdict`, `nodes`,
/// `mateLen`, `reproof`, `reproofNodes`, `audit`, `error`); a `noMate` /
/// `checksExhausted` entry may then rest on the oracle's `nomate` instead of
/// a verified `nm2` (owner 2026-11-30).  9 (the yozume list's phase 2,
/// 2026-12-01, `--rule-b-enumerate`): after the deciding yozume the main
/// line's remaining checks are asked too ([`set_enumerate`]); an entry may be
/// `deep: "oracleMate"` (the oracle's mate, not verified by us, never counted
/// as yozume) with `oracle.pv` and `oracle.enumerated`, and the record says
/// `enumerate: {oracleNodes, reproofNodes}` (its budgets).  10 (owner
/// 2026-12-01, certificates not needed in production): an oracle mate our
/// bounded re-proof did not reach is taken as it is (`oracle.reproof: "kh"`,
/// `lineMissing: "oracle"`), and about 1 % of them are audited by our
/// unbounded ladder (`oracle.audit`; `disagree` = our certified never mate);
/// the `m1` path (`reproof: "certificate"`) only with
/// `--rule-b-oracle-cert-steps` / `--rule-b-oracle-cert-nodes`.
pub const RECORD_VERSION: u32 = 10;

/// `--rule-b-enumerate` (phase 2 of the yozume list, owner 2026-12-01).
static ENUMERATE: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// Tests: [`set_enumerate`] on this thread.
    static ENUMERATE_FOR_TESTS: Cell<Option<bool>> = const { Cell::new(None) };
}

/// `--rule-b-enumerate`: under the oracle (`--rule-b-oracle`, the strict
/// reading's `Only` pass), a row settled as yozume goes on asking the main
/// line's checks the first mate left `skipped` ([`check_with`]'s
/// enumeration).  Measurement only: the verdict is the same either way.
pub fn set_enumerate(on: bool) {
    ENUMERATE.store(on, Ordering::Relaxed);
}

/// Tests only: [`set_enumerate`] on this thread (`None`: the process's).
#[doc(hidden)]
pub fn set_enumerate_for_tests(on: Option<bool>) {
    ENUMERATE_FOR_TESTS.with(|cell| cell.set(on));
}

/// Whether `--rule-b-enumerate` is on.
pub fn enumerate() -> bool {
    ENUMERATE_FOR_TESTS
        .with(Cell::get)
        .unwrap_or_else(|| ENUMERATE.load(Ordering::Relaxed))
}

/// The oracle's mates (after the deciding yozume) re-proved by our bounded
/// prover, the list's heaviest first (design Q3, owner 2026-12-01).
pub const ENUMERATE_REPROOFS: usize = 10;

/// `--rule-b-enumerate-oracle-nodes`'s default: the oracle's node budget a
/// question of the enumeration (in place of `--rule-b-oracle-nodes`).
/// bench200 (2026-12-01): 414 of its 457 no-mates and 89 of its 105 mates
/// took at most 1M nodes; at 20M the enumeration cost +363 % weighted CPU.
pub const ENUMERATE_ORACLE_NODES: u64 = 1_000_000;

/// `--rule-b-enumerate-reproof-nodes`'s default: the node budget of each
/// re-proof of the list's first [`ENUMERATE_REPROOFS`] oracle mates (in place
/// of [`LINE_BUDGET`]).
pub const ENUMERATE_REPROOF_NODES: u64 = 1_000_000;

static ENUMERATE_BUDGETS: std::sync::Mutex<(u64, u64)> =
    std::sync::Mutex::new((ENUMERATE_ORACLE_NODES, ENUMERATE_REPROOF_NODES));

thread_local! {
    /// Tests: [`set_enumerate_budgets`] on this thread.
    static ENUMERATE_BUDGETS_FOR_TESTS: Cell<Option<(u64, u64)>> = const { Cell::new(None) };
}

/// `--rule-b-enumerate-oracle-nodes` and `--rule-b-enumerate-reproof-nodes`:
/// the enumeration's own budgets (the oracle's nodes a question, our
/// re-proof's nodes a mate), each at least 1.
pub fn set_enumerate_budgets(oracle_nodes: u64, reproof_nodes: u64) {
    *ENUMERATE_BUDGETS.lock().unwrap() = (oracle_nodes.max(1), reproof_nodes.max(1));
}

/// Tests only: [`set_enumerate_budgets`] on this thread (`None`: the
/// process's).
#[doc(hidden)]
pub fn set_enumerate_budgets_for_tests(budgets: Option<(u64, u64)>) {
    ENUMERATE_BUDGETS_FOR_TESTS.with(|cell| cell.set(budgets));
}

/// The enumeration's budgets in force: (the oracle's nodes, the re-proof's).
pub fn enumerate_budgets() -> (u64, u64) {
    ENUMERATE_BUDGETS_FOR_TESTS
        .with(Cell::get)
        .unwrap_or_else(|| *ENUMERATE_BUDGETS.lock().unwrap())
}

static DEEP_CAP: AtomicU32 = AtomicU32::new(RULE_B_DEEP_CAP);

/// Sets the cap of every gate from now on (`--rule-b-deep-cap`).  Verdicts
/// depend on it, so a run with another value says so in its solver id.
pub fn set_deep_cap(ply: u32) {
    DEEP_CAP.store(ply.max(1), Ordering::Relaxed);
}

/// The cap a gate searched at `max_ply` uses: `max(cap, max_ply)` (plies of
/// the diagram).  `extra.ruleBWrongChecks.deepCap` is this value.
pub fn effective_cap(cap: u32, max_ply: u32) -> u32 {
    cap.max(max_ply)
}

/// The cap in force (before [`effective_cap`]).
pub fn deep_cap() -> u32 {
    DEEP_CAP.load(Ordering::Relaxed)
}

thread_local! {
    /// 0: off (the CLI: every question on its own budget, the ladder); else
    /// the total node budget of one gate, rule B's questions included
    /// ([`set_node_pool`]).  Per thread: the browser's gate runs on one
    /// thread, and two host tests on two threads do not see each other's.
    static NODE_POOL: Cell<u64> = const { Cell::new(0) };
    /// The pool left to the [`check`] running on this thread (`None`: off).
    static POOL_LEFT: Cell<Option<u64>> = const { Cell::new(None) };
    /// Tests: a ladder in place of [`UNBOUNDED_LADDER`] on this thread.
    static LADDER_FOR_TESTS: std::cell::RefCell<Option<Vec<(UnboundedMode, u64)>>> =
        const { std::cell::RefCell::new(None) };
}

/// `--rule-b-unbounded-budget` (tests only): one rung of plain search with
/// hand dominance on this many nodes in place of [`UNBOUNDED_LADDER`]; 0 is
/// the ladder.
static UNBOUNDED_BUDGET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Sets `--rule-b-unbounded-budget` for every gate from now on (`None`: the
/// ladder).  Verdicts depend on it: the records say `+ub<N>`.
#[doc(hidden)]
pub fn set_unbounded_budget(nodes: Option<u64>) {
    UNBOUNDED_BUDGET.store(nodes.map_or(0, |n| n.max(1)), Ordering::Relaxed);
}

/// Test-only: caps every rung of [`UNBOUNDED_LADDER`] at this many nodes
/// ([`capped_ladder`]), the modes kept in order, so that a test suite's gates
/// do not climb to the last rungs on checks no rung settles.  Real runs leave
/// it unset; a strict run with it carries `+uc<N>` (the ingest refuses it).
// Added 2026-11-29 for the quick tier's cargo tests (tools/test-tiers/run.ts):
// on the 129 diagrams of those tests no check needs more than 2M nodes of a
// rung (reports/work/rule-b-stage1/uc-compare.py).
pub const UNBOUNDED_CAP_ENV: &str = "TSUME_RULE_B_UNBOUNDED_CAP_FOR_TESTS";

/// The cap of [`UNBOUNDED_CAP_ENV`], read once: ASCII digits (whitespace
/// around ignored), at least 1; anything else is no cap.
pub fn unbounded_test_cap() -> Option<u64> {
    static CAP: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var(UNBOUNDED_CAP_ENV)
            .ok()
            .and_then(|text| parse_unbounded_test_cap(&text))
    })
}

/// [`unbounded_test_cap`]'s parse of the variable's value.
pub fn parse_unbounded_test_cap(text: &str) -> Option<u64> {
    let text = text.trim_matches(|c: char| c.is_ascii_whitespace());
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    text.parse::<u64>().ok().map(|cap| cap.max(1))
}

/// [`UNBOUNDED_LADDER`] with every rung's budget at most `cap`, and a rung
/// that then repeats the one before it (same mode, same budget) left out.
pub fn capped_ladder(cap: u64) -> Vec<(UnboundedMode, u64)> {
    let mut out: Vec<(UnboundedMode, u64)> = Vec::new();
    for &(mode, budget) in &UNBOUNDED_LADDER {
        let rung = (mode, budget.min(cap));
        if out.last() != Some(&rung) {
            out.push(rung);
        }
    }
    out
}

/// The unbounded ladder in force: this thread's test ladder, else
/// `--rule-b-unbounded-budget`'s rung, else [`UNBOUNDED_LADDER`] (capped by
/// [`UNBOUNDED_CAP_ENV`] when it is set).
fn unbounded_ladder() -> Vec<(UnboundedMode, u64)> {
    LADDER_FOR_TESTS
        .with(|cell| cell.borrow().clone())
        .unwrap_or_else(|| match UNBOUNDED_BUDGET.load(Ordering::Relaxed) {
            0 => match unbounded_test_cap() {
                Some(cap) => capped_ladder(cap),
                None => UNBOUNDED_LADDER.to_vec(),
            },
            n => vec![(UnboundedMode::PlainDominance, n)],
        })
}

/// Tests only: the unbounded ladder on this thread (`None`: [`UNBOUNDED_LADDER`]).
#[doc(hidden)]
pub fn set_unbounded_ladder_for_tests(ladder: Option<Vec<(UnboundedMode, u64)>>) {
    LADDER_FOR_TESTS.with(|cell| *cell.borrow_mut() = ladder);
}

/// `--rule-b-unbounded-split`: the expensive rungs of the unbounded ladder
/// ([`UNBOUNDED_SPLIT_FROM`]) are asked split into single-thread jobs on the
/// work-stealing pool ([`crate::cdfpn::unbounded::split`]); off (the
/// default) is the one-thread ladder, byte for byte.
static SPLIT: AtomicBool = AtomicBool::new(false);

/// The threads the run has (`--threads`): the frontier's job count
/// ([`crate::cdfpn::unbounded::split::target_jobs`]).
static SPLIT_THREADS: AtomicUsize = AtomicUsize::new(1);

/// The rungs of the unbounded ladder asked split under
/// `--rule-b-unbounded-split`: those of at least this many nodes (D20, F20,
/// C20, C50 of [`UNBOUNDED_LADDER`]); the cheaper ones (D2) stay one prover
/// on one thread (owner 2026-11-29: "low rungs single-thread, high rungs
/// multi-thread").  A mode's split rungs are one split question on the
/// mode's last rung (its budget the total over the pilot and every job).
pub const UNBOUNDED_SPLIT_FROM: u64 = 20_000_000;

/// The pilot of a split mode whose first rung is already a split one (F20,
/// C20): the mode's prover on one thread on this many nodes, whose tables
/// order the defender's replies of the frontier.
pub const SPLIT_PILOT_BUDGET: u64 = 1_000_000;

thread_local! {
    /// Tests: (split rungs from this many nodes, threads for the job count)
    /// on this thread in place of [`set_unbounded_split`]'s (`Some((0, _))`:
    /// off).
    static SPLIT_FOR_TESTS: Cell<Option<(u64, usize)>> = const { Cell::new(None) };
    /// Tests: the rung-major schedule on this thread in place of
    /// [`set_rung_major`]'s.
    static RUNG_MAJOR_FOR_TESTS: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Sets `--rule-b-unbounded-split` for every gate from now on, and the run's
/// threads (`--threads`, for the frontier's job count).  The verdicts are
/// those of the split questions (another search than one prover's, a
/// function of the position and the budget at up to 16 threads): the
/// records say `+ubs` and `unbounded.split`.
pub fn set_unbounded_split(on: bool, threads: usize) {
    SPLIT.store(on, Ordering::Relaxed);
    SPLIT_THREADS.store(threads.max(1), Ordering::Relaxed);
}

/// Tests only: split rungs of at least `from` nodes (`0`: off) with the job
/// count of `threads` threads, on this thread (`None`: [`set_unbounded_split`]).
#[doc(hidden)]
pub fn set_unbounded_split_for_tests(split: Option<(u64, usize)>) {
    SPLIT_FOR_TESTS.with(|cell| cell.set(split));
}

/// The split in force: (least budget of a split rung, frontier's job count),
/// or `None` (off).
/// The split's settings for the questions of one [`check_with`]: the
/// first rung split, the jobs a frontier aims at, and v2's sharing -- read
/// on the check's thread (a ladder may run on another, whose test settings
/// are not the check's).
type SplitConfig = Option<(u64, usize, bool)>;

fn unbounded_split() -> SplitConfig {
    let (from, threads) = SPLIT_FOR_TESTS.with(Cell::get).unwrap_or_else(|| {
        (
            if SPLIT.load(Ordering::Relaxed) {
                UNBOUNDED_SPLIT_FROM
            } else {
                0
            },
            SPLIT_THREADS.load(Ordering::Relaxed),
        )
    });
    (from > 0).then(|| {
        (
            from,
            crate::cdfpn::unbounded::split::target_jobs(threads),
            crate::cdfpn::unbounded::split::share_on(),
        )
    })
}

/// Whether `--rule-b-unbounded-split` is on (the solver id's `+ubs`).
pub fn unbounded_split_on() -> bool {
    SPLIT.load(Ordering::Relaxed)
}

/// `--rule-b-unbounded-parallel`: the wrong checks of one diagram climb the
/// unbounded ladder at once, each check's ladder a task of the pool
/// ([`crate::cdfpn::unbounded::pool`]) on one thread, its provers on a table
/// of [`crate::cdfpn::unbounded::split::PILOT_TABLE_CAP`] (so the ladders
/// running at once stay within memory).  The record is the check-by-check
/// ladder's at that cap: the checks after the first certified mate are
/// dropped, whatever ran.  `--rule-b-unbounded-split` implies it.
static PARALLEL: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// Tests: [`set_unbounded_parallel`] on this thread.
    static PARALLEL_FOR_TESTS: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Sets `--rule-b-unbounded-parallel` for every gate from now on (records
/// `+ubp`).
pub fn set_unbounded_parallel(on: bool) {
    PARALLEL.store(on, Ordering::Relaxed);
}

/// Tests only: [`set_unbounded_parallel`] on this thread (`None`: the
/// process-wide one).
#[doc(hidden)]
pub fn set_unbounded_parallel_for_tests(on: Option<bool>) {
    PARALLEL_FOR_TESTS.with(|cell| cell.set(on));
}

/// The checks of a diagram run on the pool (`--rule-b-unbounded-parallel`,
/// or the split).
fn unbounded_parallel() -> bool {
    PARALLEL_FOR_TESTS
        .with(Cell::get)
        .unwrap_or_else(|| PARALLEL.load(Ordering::Relaxed))
        || unbounded_split().is_some()
}

/// Whether the pool may get work (`--rule-b-unbounded-parallel` or
/// `--rule-b-unbounded-split`): the record driver's idle workers help it.
pub fn unbounded_pool_on() -> bool {
    PARALLEL.load(Ordering::Relaxed) || SPLIT.load(Ordering::Relaxed)
}

/// When the unbounded-first pass runs ([`set_unbounded_first`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FirstPass {
    Off,
    /// Before item E1's small-budget probe, for every check left for step 3.
    Before,
    /// After E1, for the checks it left open (before the deep ladder).
    After,
    /// Ahead of everything, in place of the bounded questions (ubfast,
    /// 2026-11-30): no "mate within the cap?" is asked of a check under the
    /// strict reading (neither E1's probe nor the 10M/50M ladder).  A
    /// certified mate settles the check at any length (a mate at any length
    /// is yozume, owner 2026-11-28); one whose proof ends within the cap's
    /// plies has its line and `matePly` walked as a bounded mate's.  The
    /// checks it leaves open go to the unbounded ladder alone; only when no
    /// check mates are those the ladder left open asked the bounded ladder
    /// (the fallback, so every mate it proves is still found).  The default
    /// since ubfast (bench200: weighted CPU 7.6 -> 4.5 s a row, the same
    /// verdicts; `docs/experiments/solver-linear-scaling/README.md` §13).
    Only,
}

/// The unbounded-first pass's default budget (nodes of the plain prover with
/// hand dominance): 93 % of the checks bench200's ladder decided needed at
/// most 10,000 (median 155; round 9, 2026-11-30).
pub const UNBOUNDED_FIRST_NODES: u64 = 10_000;

static FIRST: std::sync::Mutex<(FirstPass, u64)> =
    std::sync::Mutex::new((FirstPass::Only, UNBOUNDED_FIRST_NODES));

thread_local! {
    /// Tests: the first pass on this thread in place of [`set_unbounded_first`]'s.
    static FIRST_FOR_TESTS: Cell<Option<(FirstPass, u64)>> = const { Cell::new(None) };
}

/// `--rule-b-unbounded-first` and `--rule-b-unbounded-first-nodes` (round 9,
/// 2026-11-30, the strict reading only, never under the browser's node
/// pool): each wrong check left for the bounded "mate within the cap"
/// questions is asked first of the plain prover with hand dominance on
/// `nodes` nodes (the ladder's lazy search, a small memory permit).  A
/// certified never mate settles the check (`noMate` / `checksExhausted`,
/// its certificate in `unbounded`, asked of no bounded question nor of the
/// ladder); a certified mate whose proof ends within the plies the cap
/// leaves is a mate within the cap (a plain mate is one under rule F too,
/// no longer), recorded as the bounded mate would be (its line and
/// `matePly` walked after every question, the same walk); anything else
/// goes on to the bounded questions and the ladder as before.  The
/// verdicts are the same (both answers are certified; a mate is yozume at
/// any length); which check is named the mate, and `gateKind` /
/// `boundedAt` of the checks it settles, may differ.  Records carry
/// `+ubfb<N>` / `+ubfa<N>`.
pub fn set_unbounded_first(pass: FirstPass, nodes: u64) {
    *FIRST.lock().unwrap() = (pass, nodes.max(1));
}

/// Tests only: the first pass of the checks this thread asks (`None`:
/// [`set_unbounded_first`]'s).
#[doc(hidden)]
pub fn set_unbounded_first_for_tests(first: Option<(FirstPass, u64)>) {
    FIRST_FOR_TESTS.with(|cell| cell.set(first));
}

fn unbounded_first() -> (FirstPass, u64) {
    let (pass, nodes) = FIRST_FOR_TESTS
        .with(Cell::get)
        .unwrap_or_else(|| *FIRST.lock().unwrap());
    // The pass never asks more than the ladder's largest rung (a test
    // ladder, `--rule-b-unbounded-budget`) nor than the stage cap
    // (`--rule-b-unbounded-stage-cap`): with `Only` it stands in for the
    // ladder's first question (ubfast, 2026-11-30).  The real ladder's
    // rungs are far above it.
    let top = unbounded_ladder()
        .iter()
        .map(|r| r.1)
        .max()
        .unwrap_or(nodes);
    let cap = match stage_cap() {
        0 => u64::MAX,
        c => c,
    };
    (pass, nodes.min(top).min(cap).max(1))
}

/// The first pass's question: the ladder's plain mode with hand dominance on
/// `nodes` nodes, its lazy search and pump as the ladder's, a permit of that
/// many entries.
fn ask_first(attacker: u8, root: &Position, nodes: u64) -> LadderState {
    let mut state = LadderState::new();
    state.pump = pump_on();
    state.lazy = Lazy::now();
    let ladder = [(UnboundedMode::PlainDominance, nodes)];
    state.climb_mode(attacker, root, &ladder, None, false);
    state
}

/// Whether the first pass's answer settles a check at `bound` (the plies the
/// cap leaves after it): a certified never mate, or a certified mate whose
/// proof ends within `bound`.
fn first_settles(state: &LadderState, bound: u32, only: bool) -> bool {
    use crate::cdfpn::unbounded::NoMate;
    let a = &state.answer;
    match a.verdict {
        NoMate::NeverMate => a.certificate.is_some(),
        NoMate::Mate => a.certificate.is_some() && (only || a.mate_proof_plies <= bound),
        NoMate::Unknown => false,
    }
}

fn first_answer(state: &LadderState, settled: bool, only: bool) -> FirstAnswer {
    let a = &state.answer;
    FirstAnswer {
        only,
        verdict: a.verdict,
        nodes: a.nodes,
        mate_proof_plies: if a.verdict == crate::cdfpn::unbounded::NoMate::Mate {
            a.mate_proof_plies
        } else {
            0
        },
        settled,
    }
}

/// Writes the first pass's answer into `entry` (the check at `bound`, its
/// moves from the diagram `path`, its position `root`): `true` when it settled
/// the check.
fn apply_first(
    entry: &mut WrongCheck,
    state: LadderState,
    bound: u32,
    path: &[String],
    root: &Position,
    only: bool,
) -> bool {
    use crate::cdfpn::unbounded::NoMate;
    let settled = first_settles(&state, bound, only);
    entry.first = Some(first_answer(&state, settled, only));
    if !settled {
        if only {
            // No bounded question follows: the check goes to the unbounded
            // ladder as one whose deep question ran out.
            entry.deep = Deep::Unknown;
        }
        return false;
    }
    let a = state.answer;
    if a.verdict == NoMate::Mate && a.mate_proof_plies > bound {
        // `Only`: a certified mate whose proof is longer than the cap's
        // plies: yozume, its length not measured (as the ladder's mate).
        entry.deep = Deep::Mate;
        entry.mate_ply = None;
        entry.detour = false;
        entry.line = None;
        entry.line_missing = Some(LINE_MISSING_UNBOUNDED);
        entry.unbounded = Some(Unbounded {
            mode: a.mode,
            verdict: a.verdict,
            nodes: a.nodes,
            closed_set: 0,
            certificate_bytes: a.certificate_bytes,
            certificate: a.certificate,
            mate_proof_plies: a.mate_proof_plies,
            asked_after: Deep::Unknown,
            path: path.to_vec(),
            sfen: crate::sfen::to_sfen(root),
            split: None,
            reused: false,
            skipped: false,
            cut: false,
        });
        return true;
    }
    if a.verdict == NoMate::NeverMate {
        entry.deep = Deep::NoMate(DisproofKind::ChecksExhausted);
        entry.unbounded = Some(Unbounded {
            mode: a.mode,
            verdict: a.verdict,
            nodes: a.nodes,
            closed_set: a.closed_set,
            certificate_bytes: a.certificate_bytes,
            certificate: a.certificate,
            mate_proof_plies: 0,
            asked_after: Deep::Skipped,
            path: path.to_vec(),
            sfen: crate::sfen::to_sfen(root),
            split: None,
            reused: false,
            skipped: false,
            cut: false,
        });
    } else {
        // A mate within the cap: as the bounded question's mate (its line
        // walked after every question).
        entry.deep = Deep::Mate;
        entry.mate_ply = None;
        entry.detour = false;
        entry.line = None;
        entry.line_missing = Some(LINE_MISSING_NOT_WALKED);
    }
    true
}

/// The memory one unbounded prover may reach, a table entry: the bucket (73
/// bytes) and the hand-dominance tables and hints beside it (measured: 4.8 GB
/// at the 28M-entry cap, `UNBOUNDED_LADDER`'s docs).
pub const PROVER_BYTES_PER_ENTRY: u64 = 175;

/// `--rule-b-unbounded-memory-gb`'s default: the unbounded provers alive at
/// once (one a ladder, each counted at its table cap) stay within this many
/// GB (owner 2026-11-29: the PC keeps 5 GB free; bench200 peaked at 20.2 GB
/// with several 5 GB provers alive).  0: no bound.
pub const UNBOUNDED_MEMORY_GB: u64 = 16;

/// The bound in bytes (0: none) and the bytes the provers alive hold.
static MEMORY_LIMIT: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(UNBOUNDED_MEMORY_GB << 30);
static MEMORY_USED: std::sync::Mutex<u64> = std::sync::Mutex::new(0);
static MEMORY_FREED: std::sync::Condvar = std::sync::Condvar::new();

/// Sets `--rule-b-unbounded-memory-gb` (0: no bound; a bound past 2^64
/// bytes is none either, not a wrapped one).
pub fn set_unbounded_memory_gb(gb: u64) {
    MEMORY_LIMIT.store(gb.checked_mul(1 << 30).unwrap_or(0), Ordering::Relaxed);
}

/// The run's worker threads (`--threads`, every thread a record or the pool
/// may use), for the memory bound's default
/// ([`crate::sysmem::default_memory_gb`]); 0: not set (the machine's
/// logical cores).
static RUN_THREADS: AtomicUsize = AtomicUsize::new(0);

/// Sets the run's worker threads (the JSONL stages and `probe` call it
/// before they build a solver).
pub fn set_run_threads(threads: usize) {
    RUN_THREADS.store(threads, Ordering::Relaxed);
}

/// The run's worker threads ([`set_run_threads`]), else the machine's
/// logical cores (`available_parallelism`, which honours the affinity mask
/// and, on Linux, the cgroup's CPU quota).
pub fn run_threads() -> usize {
    match RUN_THREADS.load(Ordering::Relaxed) {
        0 => std::thread::available_parallelism().map_or(1, |n| n.get()),
        n => n,
    }
}

/// A prover's share of the memory bound, given back when dropped.
struct MemoryPermit(u64);

impl MemoryPermit {
    /// Waits until a prover of `entries` table entries fits the bound (one
    /// that alone exceeds it waits for every other to end, then runs).  Only
    /// scheduling: an answer never depends on it.  A ladder holds one permit
    /// at a time and never waits for another ladder while holding it (a split
    /// question's jobs take none: at most one a thread, each of
    /// [`crate::cdfpn::unbounded::split::JOB_TABLE_CAP`] entries), so the
    /// waits end.
    fn acquire(entries: usize) -> Self {
        let limit = MEMORY_LIMIT.load(Ordering::Relaxed);
        if limit == 0 {
            return Self(0);
        }
        let bytes = (entries as u64 * PROVER_BYTES_PER_ENTRY).min(limit);
        let mut used = MEMORY_USED.lock().unwrap();
        while *used > 0 && used.saturating_add(bytes) > limit {
            used = MEMORY_FREED.wait(used).unwrap();
        }
        *used += bytes;
        Self(bytes)
    }
}

impl Drop for MemoryPermit {
    fn drop(&mut self) {
        if self.0 > 0 {
            *MEMORY_USED.lock().unwrap() -= self.0;
            MEMORY_FREED.notify_all();
        }
    }
}

/// Tests: the bytes the unbounded provers alive hold now.
#[doc(hidden)]
pub fn unbounded_memory_in_use() -> u64 {
    *MEMORY_USED.lock().unwrap()
}

static STAGE_CAP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

thread_local! {
    /// Tests: the stage cap on this thread in place of [`set_stage_cap`]'s.
    static STAGE_CAP_FOR_TESTS: Cell<Option<u64>> = const { Cell::new(None) };
}

/// `--rule-b-unbounded-stage-cap N` (round 4, owner 2026-11-29: "long
/// problems stop at stage 1 and go on in stage 2", in nodes, not time): each
/// check's unbounded ladder spends at most `N` nodes over all its modes in
/// this run (a rung beyond it runs to what is left), and a check the cap stops
/// is unknown here, recorded `unbounded.cut: true` and written to the cache
/// as cut: a later stage reading that cache asks it again from the start on
/// the whole ladder.  An answer within the cap is the whole ladder's, nodes
/// included (a rung's search does not depend on its budget until it runs
/// out), so its cache line serves the next stage as before.  The provers'
/// memory permits count the capped budgets, so more ladders run at once
/// under `--rule-b-unbounded-memory-gb`.  0: off.
pub fn set_stage_cap(nodes: u64) {
    STAGE_CAP.store(nodes, Ordering::Relaxed);
}

/// Tests only: the stage cap of the checks this thread asks (`None`:
/// [`set_stage_cap`]'s).
#[doc(hidden)]
pub fn set_stage_cap_for_tests(nodes: Option<u64>) {
    STAGE_CAP_FOR_TESTS.with(|cell| cell.set(nodes));
}

fn stage_cap() -> u64 {
    STAGE_CAP_FOR_TESTS
        .with(Cell::get)
        .unwrap_or_else(|| STAGE_CAP.load(Ordering::Relaxed))
}

static PUMP: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// Tests: the pump on this thread in place of [`set_pump`]'s.
    static PUMP_FOR_TESTS: Cell<Option<bool>> = const { Cell::new(None) };
}

/// `--rule-b-unbounded-pump` (round 5, owner 2026-11-29): the plain mode's
/// provers (D2, D20) take the superior repetition as the attacker's win on
/// the path ([`crate::cdfpn::unbounded::NoMateProver::with_pump`]; the rule F
/// modes do not).  Every `Mate` still comes with a verified `m1`.
pub fn set_pump(on: bool) {
    PUMP.store(on, Ordering::Relaxed);
}

/// Tests only: the pump of the checks this thread asks (`None`: [`set_pump`]'s).
#[doc(hidden)]
pub fn set_pump_for_tests(on: Option<bool>) {
    PUMP_FOR_TESTS.with(|cell| cell.set(on));
}

fn pump_on() -> bool {
    PUMP_FOR_TESTS
        .with(Cell::get)
        .unwrap_or_else(|| PUMP.load(Ordering::Relaxed))
}

/// The lazy drops' default version: 2 (owner 2026-11-29).
pub const LAZY_DROPS_DEFAULT: u8 = 2;

static LAZY_DROPS: AtomicU8 = AtomicU8::new(LAZY_DROPS_DEFAULT);

thread_local! {
    /// Tests: the lazy drops on this thread in place of [`set_lazy_drops`]'s.
    static LAZY_DROPS_FOR_TESTS: Cell<Option<u8>> = const { Cell::new(None) };
}

/// `--rule-b-unbounded-lazy-drops` (owner 2026-11-29): every mode's prover
/// expands a defence node's drops on one square one piece at a time
/// ([`crate::cdfpn::unbounded::NoMateProver::with_lazy_drops`]).  The same
/// verdicts and certificates; other nodes.  `version`: 0 off, 1 the pn of
/// the expanded children only, 2 each drop not yet expanded counted 1
/// ([`crate::cdfpn::unbounded::NoMateProver::with_lazy_drops_counted`]).
/// The default is [`LAZY_DROPS_DEFAULT`] since 2026-11-29.
pub fn set_lazy_drops(version: u8) {
    LAZY_DROPS.store(version, Ordering::Relaxed);
}

/// Tests only: the lazy drops of the checks this thread asks (`None`:
/// [`set_lazy_drops`]'s).
#[doc(hidden)]
pub fn set_lazy_drops_for_tests(version: Option<u8>) {
    LAZY_DROPS_FOR_TESTS.with(|cell| cell.set(version));
}

fn lazy_drops_on() -> u8 {
    LAZY_DROPS_FOR_TESTS
        .with(Cell::get)
        .unwrap_or_else(|| LAZY_DROPS.load(Ordering::Relaxed))
}

/// The lazy promotions' default: version 2, the defence side only (round 8,
/// 2026-11-30; version 1, both sides, the default of 2026-11-29).
pub const LAZY_PROMO_DEFAULT: u8 = 2;

static LAZY_PROMO: AtomicU8 = AtomicU8::new(LAZY_PROMO_DEFAULT);

thread_local! {
    /// Tests: the lazy promotions on this thread in place of
    /// [`set_lazy_promo`]'s.
    static LAZY_PROMO_FOR_TESTS: Cell<Option<u8>> = const { Cell::new(None) };
}

/// `--rule-b-unbounded-lazy-promo[=0|1|2]` (owner 2026-11-29, round 6):
/// every mode's prover expands a bishop's, rook's or pawn's move without
/// promotion after the one with it is decided
/// ([`crate::cdfpn::unbounded::NoMateProver::with_lazy_promotions_on`]).
/// `version`: 0 off, 1 at attack and defence nodes (round 7's default), 2
/// at defence nodes only (the default since round 8, [`LAZY_PROMO_DEFAULT`]).
/// The same verdicts and certificates; other nodes.
pub fn set_lazy_promo(version: u8) {
    LAZY_PROMO.store(version, Ordering::Relaxed);
}

/// Tests only: the lazy promotions of the checks this thread asks (`None`:
/// [`set_lazy_promo`]'s).
#[doc(hidden)]
pub fn set_lazy_promo_for_tests(version: Option<u8>) {
    LAZY_PROMO_FOR_TESTS.with(|cell| cell.set(version));
}

fn lazy_promo_on() -> u8 {
    LAZY_PROMO_FOR_TESTS
        .with(Cell::get)
        .unwrap_or_else(|| LAZY_PROMO.load(Ordering::Relaxed))
}

/// The eager order's ties' default: on (round 8, 2026-11-30;
/// [`crate::cdfpn::unbounded::NoMateProver::with_eager_ties`]).
pub const LAZY_TIES_DEFAULT: bool = true;

static LAZY_TIES: AtomicBool = AtomicBool::new(LAZY_TIES_DEFAULT);

/// `--[no-]rule-b-unbounded-lazy-ties`: ties between children go to the
/// eager order's first (no effect without a lazy delay: the same search).
pub fn set_lazy_ties(on: bool) {
    LAZY_TIES.store(on, Ordering::Relaxed);
}

/// The lazy fallback's default: a group's next deferred move once the
/// search below its latest child has reached 10 plies (round 8, 2026-11-30,
/// the owner's depth trigger; [`crate::cdfpn::unbounded::LazyFallback`]).
pub const LAZY_FALLBACK_DEFAULT: crate::cdfpn::unbounded::LazyFallback =
    crate::cdfpn::unbounded::LazyFallback {
        pn: 0,
        nodes: 0,
        depth: 10,
    };

static LAZY_FALLBACK: std::sync::Mutex<crate::cdfpn::unbounded::LazyFallback> =
    std::sync::Mutex::new(LAZY_FALLBACK_DEFAULT);

/// `--rule-b-unbounded-lazy-fallback-depth` and `-pn` (round 8): the lazy
/// fallback of every mode's prover (all 0: off, round 7's lazy search).
pub fn set_lazy_fallback(fallback: crate::cdfpn::unbounded::LazyFallback) {
    *LAZY_FALLBACK.lock().unwrap() = fallback;
}

/// The lazy search of one check's ladder (`--rule-b-unbounded-lazy-*`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Lazy {
    drops: u8,
    promo: u8,
    ties: bool,
    fallback: crate::cdfpn::unbounded::LazyFallback,
}

impl Lazy {
    fn now() -> Self {
        Self {
            drops: lazy_drops_on(),
            promo: lazy_promo_on(),
            ties: LAZY_TIES.load(Ordering::Relaxed),
            fallback: *LAZY_FALLBACK.lock().unwrap(),
        }
    }

    /// `prover` with this lazy search.
    fn apply(
        self,
        mut p: crate::cdfpn::unbounded::NoMateProver,
    ) -> crate::cdfpn::unbounded::NoMateProver {
        match self.drops {
            0 => {}
            1 => p = p.with_lazy_drops(),
            _ => p = p.with_lazy_drops_counted(),
        }
        match self.promo {
            0 => {}
            1 => p = p.with_lazy_promotions(),
            _ => p = p.with_lazy_promotions_on(false, true),
        }
        if self.drops > 0 || self.promo > 0 {
            if self.ties {
                p = p.with_eager_ties();
            }
            p = p.with_lazy_fallback(self.fallback);
        }
        p
    }

    /// The ladder key's part (other searches, other cache lines).
    fn key(self) -> String {
        let mut k = String::new();
        match self.drops {
            0 => {}
            1 => k.push_str("|lazy"),
            v => k.push_str(&format!("|lazy{v}")),
        }
        match self.promo {
            0 => {}
            1 => k.push_str("|promo"),
            v => k.push_str(&format!("|promo{v}")),
        }
        if self.drops > 0 || self.promo > 0 {
            if self.ties {
                k.push_str("|ties");
            }
            let f = self.fallback;
            for (n, v) in [
                ("fp", u64::from(f.pn)),
                ("fn", f.nodes),
                ("fd", u64::from(f.depth)),
            ] {
                if v > 0 {
                    k.push_str(&format!("|{n}{v}"));
                }
            }
        }
        k
    }
}

static RUNG_MAJOR: AtomicBool = AtomicBool::new(false);

/// `--rule-b-unbounded-rung-major`: the checks of one diagram climb the
/// unbounded ladder together, one mode's rungs for every open check before
/// any check goes on to the next mode, and the first certified mate stops
/// them all (the checks left are recorded `unbounded.skipped: "decided"`).
/// The verdict is the one of the check-by-check ladder (each check's answer
/// at each mode is the same; a certified mate is yozume whichever check it
/// is); which checks are asked, and so the record's entries and the cost,
/// differ.  Off by default; the records say `+ubr`.
pub fn set_rung_major(on: bool) {
    RUNG_MAJOR.store(on, Ordering::Relaxed);
}

/// Whether `--rule-b-unbounded-rung-major` is on (the solver id's `+ubr`).
pub fn rung_major_on() -> bool {
    RUNG_MAJOR.load(Ordering::Relaxed)
}

/// Tests only: the rung-major schedule on this thread (`None`: [`set_rung_major`]'s).
#[doc(hidden)]
pub fn set_rung_major_for_tests(on: Option<bool>) {
    RUNG_MAJOR_FOR_TESTS.with(|cell| cell.set(on));
}

fn rung_major() -> bool {
    RUNG_MAJOR_FOR_TESTS
        .with(Cell::get)
        .unwrap_or_else(|| RUNG_MAJOR.load(Ordering::Relaxed))
}

/// The ladder as the cache keys it: `mode:nodes` rungs, comma separated,
/// `|cap<entries>` when the checks run at once (`--rule-b-unbounded-parallel`,
/// the provers' smaller table) and `|split<from>/<jobs>` when the split is on.
fn ladder_key(ladder: &[(UnboundedMode, u64)], split: SplitConfig, capped: bool) -> String {
    let mut key = ladder
        .iter()
        .map(|(mode, nodes)| format!("{}:{nodes}", mode.as_str()))
        .collect::<Vec<_>>()
        .join(",");
    if capped && split.is_some() {
        key.push_str(&format!(
            "|cap{}",
            crate::cdfpn::unbounded::split::PILOT_TABLE_CAP
        ));
    }
    if let Some((from, jobs, share)) = split {
        key.push_str(&format!("|split{from}/{jobs}"));
        if share {
            key.push_str("|share");
        }
    }
    key
}

/// One answer of the unbounded ladder as the cache holds it
/// (`--rule-b-unbounded-cache-in` / `-out`).
#[derive(Clone, Debug, PartialEq, Eq)]
struct CachedAnswer {
    mode: UnboundedMode,
    verdict: crate::cdfpn::unbounded::NoMate,
    nodes: u64,
    closed_set: u64,
    certificate: Option<String>,
    certificate_bytes: u64,
    mate_proof_plies: u32,
    /// The split question's counts, when the answer is one.
    split: Option<crate::cdfpn::unbounded::split::SplitStats>,
    /// Stopped by `--rule-b-unbounded-stage-cap` (an unknown that is no
    /// answer of the whole ladder: asked again when read back).
    cut: bool,
}

type CacheKey = (u8, String, String);
type CacheMap = std::collections::HashMap<CacheKey, CachedAnswer>;

/// The answers read by [`load_unbounded_cache`]: (attacker, ladder, SFEN of
/// the position after the check) -> answer.
static CACHE_IN: std::sync::RwLock<Option<CacheMap>> = std::sync::RwLock::new(None);
/// `--rule-b-unbounded-cache-out`: the file.
static CACHE_OUT: std::sync::Mutex<Option<(std::path::PathBuf, std::fs::File)>> =
    std::sync::Mutex::new(None);

fn parse_mode(text: &str) -> Option<UnboundedMode> {
    [
        UnboundedMode::PlainDominance,
        UnboundedMode::RuleF,
        UnboundedMode::RuleFDominance,
    ]
    .into_iter()
    .find(|m| m.as_str() == text)
}

fn parse_verdict(text: &str) -> Option<crate::cdfpn::unbounded::NoMate> {
    use crate::cdfpn::unbounded::NoMate;
    [NoMate::NeverMate, NoMate::Mate, NoMate::Unknown]
        .into_iter()
        .find(|v| v.as_str() == text)
}

/// `unbounded.split` of a record (and of a cache line).
fn split_json(s: &crate::cdfpn::unbounded::split::SplitStats) -> Value {
    let mut v = json!({
        "jobs": s.jobs,
        "rounds": s.rounds,
        "nodes": s.nodes,
        "wastedNodes": s.wasted,
        "maxJobNodes": s.max_job_nodes,
        "frontier": s.frontier,
        "replans": s.replans,
    });
    if s.shared {
        // v2 (shared facts) only, so a v1 record keeps its bytes.
        v["shared"] = json!({
            "sets": s.published_sets,
            "positions": s.published_positions,
            "hits": s.shared_hits,
        });
    }
    v
}

fn parse_split_stats(v: &Value) -> Option<crate::cdfpn::unbounded::split::SplitStats> {
    let n = |k: &str| v.get(k).and_then(Value::as_u64);
    Some(crate::cdfpn::unbounded::split::SplitStats {
        jobs: n("jobs")?,
        rounds: u32::try_from(n("rounds")?).ok()?,
        nodes: n("nodes")?,
        wasted: n("wastedNodes")?,
        max_job_nodes: n("maxJobNodes")?,
        frontier: n("frontier")?,
        replans: n("replans")?,
        shared: v.get("shared").is_some(),
        published_sets: v
            .pointer("/shared/sets")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        published_positions: v
            .pointer("/shared/positions")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        shared_hits: v
            .pointer("/shared/hits")
            .and_then(Value::as_u64)
            .unwrap_or(0),
    })
}

/// One cache line ([`cache_line`]) read back, or `None` when it is not one.
fn parse_cache_line(line: &str) -> Option<(CacheKey, CachedAnswer)> {
    let v: Value = serde_json::from_str(line).ok()?;
    let attacker = u8::try_from(v.get("attacker")?.as_u64()?).ok()?;
    let ladder = v.get("ladder")?.as_str()?.to_string();
    let sfen = v.get("sfen")?.as_str()?.to_string();
    let answer = CachedAnswer {
        mode: parse_mode(v.get("mode")?.as_str()?)?,
        verdict: parse_verdict(v.get("verdict")?.as_str()?)?,
        nodes: v.get("nodes")?.as_u64()?,
        closed_set: v.get("closedSet")?.as_u64()?,
        certificate: match v.get("certificate") {
            Some(Value::String(c)) => Some(c.clone()),
            Some(Value::Null) | None => None,
            Some(_) => return None,
        },
        certificate_bytes: v.get("certificateBytes")?.as_u64()?,
        mate_proof_plies: u32::try_from(v.get("mateProofPlies")?.as_u64()?).ok()?,
        split: match v.get("split") {
            None | Some(Value::Null) => None,
            Some(s) => Some(parse_split_stats(s)?),
        },
        cut: v.get("cut").and_then(Value::as_bool).unwrap_or(false),
    };
    Some(((attacker, ladder, sfen), answer))
}

/// The cache line of one answer: `{"attacker","ladder","sfen","mode",
/// "verdict","nodes","closedSet","certificate","certificateBytes",
/// "mateProofPlies","split"}`.
fn cache_line(key: &CacheKey, a: &CachedAnswer) -> String {
    let mut v = json!({
        "attacker": key.0,
        "ladder": key.1,
        "sfen": key.2,
        "mode": a.mode.as_str(),
        "verdict": a.verdict.as_str(),
        "nodes": a.nodes,
        "closedSet": a.closed_set,
        "certificate": a.certificate,
        "certificateBytes": a.certificate_bytes,
        "mateProofPlies": a.mate_proof_plies,
        "split": a.split.as_ref().map(split_json),
    });
    if a.cut {
        // Only a cut line says so: the lines of a run without the stage cap
        // keep their bytes.
        v["cut"] = json!(true);
    }
    v.to_string()
}

/// `--rule-b-unbounded-cache-in`: reads the answers of earlier runs (files
/// of `--rule-b-unbounded-cache-out`, in order; a later line of the same key
/// wins) for every gate from now on.  A check whose position after it, its
/// attacker and the ladder in force (the split included) match a line is
/// not asked again: an `unknown` is taken as it is (the same rungs ran out
/// before; the question is history-free, the formal model's
/// `mate_iff_mateNR`), a `mate` or `neverMate` only when its certificate
/// verifies again here ([`crate::cdfpn::unbounded::verify_certificate`]),
/// else the check is asked.  Such an entry says `unbounded.reused: true`.
/// Returns the number of answers read; a line that is not one is an error.
pub fn load_unbounded_cache(paths: &[String]) -> std::io::Result<usize> {
    let mut map = CacheMap::new();
    for path in paths {
        let text = std::fs::read_to_string(path)?;
        for (n, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let (key, answer) = parse_cache_line(line).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("{path}:{}: not an unbounded cache line", n + 1),
                )
            })?;
            map.insert(key, answer);
        }
    }
    let count = map.len();
    *CACHE_IN.write().unwrap() = Some(map);
    Ok(count)
}

/// `--rule-b-unbounded-cache-out`: every answer the unbounded ladder gives
/// from now on (not the reused ones, not a check left `skipped`) is
/// appended to `path` (created, or truncated) as a line of its own.
/// [`finish_unbounded_cache`] sorts the file at the end of the run.
pub fn open_unbounded_cache_out(path: &str) -> std::io::Result<()> {
    let file = std::fs::File::create(path)?;
    *CACHE_OUT.lock().unwrap() = Some((std::path::PathBuf::from(path), file));
    Ok(())
}

/// Closes `--rule-b-unbounded-cache-out`: its lines sorted and duplicates
/// dropped, so a run's file is a function of its answers.
pub fn finish_unbounded_cache() -> std::io::Result<()> {
    let Some((path, file)) = CACHE_OUT.lock().unwrap().take() else {
        return Ok(());
    };
    drop(file);
    let text = std::fs::read_to_string(&path)?;
    let mut lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    lines.sort_unstable();
    lines.dedup();
    let mut out = lines.join("\n");
    if !out.is_empty() {
        out.push('\n');
    }
    std::fs::write(&path, out)
}

/// Tests only: forgets the cache read and closes the cache written.
#[doc(hidden)]
pub fn reset_unbounded_cache_for_tests() {
    *CACHE_IN.write().unwrap() = None;
    *CACHE_OUT.lock().unwrap() = None;
}

fn cache_lookup(key: &CacheKey) -> Option<CachedAnswer> {
    CACHE_IN.read().unwrap().as_ref()?.get(key).cloned()
}

fn cache_store(key: &CacheKey, answer: &CachedAnswer) {
    use std::io::Write;
    let mut out = CACHE_OUT.lock().unwrap();
    if let Some((path, file)) = out.as_mut() {
        let line = cache_line(key, answer);
        if let Err(e) = writeln!(file, "{line}") {
            eprintln!(
                "tsume-solver: --rule-b-unbounded-cache-out {}: {e}",
                path.display()
            );
        }
    }
}

/// One check on the unbounded ladder: where it is and what it said so far.
struct LadderState {
    /// The next rung to ask.
    rung: usize,
    answer: CachedAnswer,
    /// Asked at least one mode, or reused.
    asked: bool,
    /// Taken from `--rule-b-unbounded-cache-in`.
    reused: bool,
    /// `--rule-b-unbounded-stage-cap` of this check (0: none).
    limit: u64,
    /// `--rule-b-unbounded-pump` of this check.
    pump: bool,
    /// `--rule-b-unbounded-lazy-*` of this check.
    lazy: Lazy,
}

impl LadderState {
    fn new() -> Self {
        Self {
            rung: 0,
            answer: CachedAnswer {
                mode: UnboundedMode::PlainDominance,
                verdict: crate::cdfpn::unbounded::NoMate::Unknown,
                nodes: 0,
                closed_set: 0,
                certificate: None,
                certificate_bytes: 0,
                mate_proof_plies: 0,
                split: None,
                cut: false,
            },
            asked: false,
            reused: false,
            limit: 0,
            pump: false,
            lazy: Lazy::default(),
        }
    }

    /// The ladder is done for this check: an answer, or no rung left.
    fn done(&self, ladder: &[(UnboundedMode, u64)]) -> bool {
        self.rung >= ladder.len() || self.answer.verdict != crate::cdfpn::unbounded::NoMate::Unknown
    }

    /// The rungs of the next mode, on a fresh prover of that mode (the
    /// ladder's order; the rungs of one mode continue one prover).  With
    /// `split` (least budget of a split rung, frontier's job count) the
    /// mode's rungs from the first split one on are one split question on
    /// its last rung, the prover so far its pilot.
    fn climb_mode(
        &mut self,
        attacker: u8,
        root: &Position,
        ladder: &[(UnboundedMode, u64)],
        split: SplitConfig,
        capped: bool,
    ) {
        // A ladder holds a prover and its memory permit: while it waits for its
        // split jobs it runs jobs only, never another ladder.
        crate::cdfpn::unbounded::pool::as_ladder(|| {
            self.climb_mode_in(attacker, root, ladder, split, capped)
        })
    }

    fn climb_mode_in(
        &mut self,
        attacker: u8,
        root: &Position,
        ladder: &[(UnboundedMode, u64)],
        split: SplitConfig,
        capped: bool,
    ) {
        use crate::cdfpn::unbounded::split::{prove_split, MakeProver};
        use crate::cdfpn::unbounded::NoMate;
        let mode = ladder[self.rung].0;
        let end = (self.rung..ladder.len())
            .find(|&r| ladder[r].0 != mode)
            .unwrap_or(ladder.len());
        // `--rule-b-unbounded-stage-cap`: the nodes this check may still
        // spend in this run (the split is not cut).
        let left = if self.limit > 0 && split.is_none() {
            self.limit.saturating_sub(self.answer.nodes)
        } else {
            u64::MAX
        };
        if left == 0 {
            self.answer.cut = true;
            self.rung = ladder.len();
            return;
        }
        let split_at =
            split.and_then(|(from, _, _)| (self.rung..end).find(|&r| ladder[r].1 >= from));
        // The split's pilots (`capped` with the split on): the cheap modes'
        // provers on a smaller table; the combined prover (C20, C50: the
        // rungs that need the table) keeps the one-thread ladder's.  Without
        // the split every prover keeps the one-thread ladder's table, under
        // the memory bound (round 2, 2026-11-29: the smaller table lost two
        // D20 never-mates of bench200, 10.4M and 12.4M nodes).
        let small = capped && split.is_some() && mode != UnboundedMode::RuleFDominance;
        let cap = if small {
            crate::cdfpn::unbounded::split::PILOT_TABLE_CAP
        } else {
            crate::cdfpn::unbounded::TABLE_CAP
        };
        // At most about one entry a node: the mode's last rung bounds it.
        let entries = cap
            .min(usize::try_from(ladder[end - 1].1).unwrap_or(usize::MAX))
            .min(usize::try_from(left).unwrap_or(usize::MAX));
        let _permit = MemoryPermit::acquire(entries);
        let (pump, lazy) = (self.pump, self.lazy);
        let mut prover = mode.prover(attacker);
        if pump {
            prover = prover.with_pump();
        }
        prover = lazy.apply(prover);
        if small {
            prover.set_table_cap(cap);
        }
        let mut verdict = NoMate::Unknown;
        let mut cut = false;
        while self.rung < end && Some(self.rung) != split_at {
            let rung = ladder[self.rung].1;
            verdict = prover.prove(root, rung.min(left));
            self.rung += 1;
            if verdict != NoMate::Unknown {
                break;
            }
            if rung > left || (rung == left && self.rung < ladder.len()) {
                // The stage cap: the rest of the ladder is the next stage's.
                cut = true;
                break;
            }
        }
        self.asked = true;
        if cut {
            self.rung = ladder.len();
        }
        if let (Some(_), NoMate::Unknown, Some((from, jobs, share))) = (split_at, verdict, split) {
            let last = ladder[end - 1].1;
            let pilot = SPLIT_PILOT_BUDGET.min(from).min(last);
            if prover.stats().nodes < pilot {
                verdict = prover.prove(root, pilot);
            }
            self.rung = end;
            if verdict == NoMate::Unknown {
                let make: MakeProver = std::sync::Arc::new(move || {
                    let mut p = mode.prover(attacker);
                    if pump {
                        p = p.with_pump();
                    }
                    lazy.apply(p)
                });
                let budget = last.saturating_sub(prover.stats().nodes);
                let out = prove_split(&mut prover, &make, root, budget, jobs, share);
                let a = &mut self.answer;
                a.mode = mode;
                a.verdict = out.verdict;
                a.nodes += prover.stats().nodes + out.stats.nodes;
                a.closed_set = if out.verdict == NoMate::NeverMate {
                    out.positions
                } else {
                    0
                };
                a.certificate_bytes = out.certificate_bytes;
                a.mate_proof_plies = out.mate_proof_plies;
                a.certificate = out.certificate;
                a.split = Some(out.stats);
                return;
            }
        }
        let stats = prover.stats();
        let a = &mut self.answer;
        a.mode = mode;
        a.verdict = verdict;
        a.nodes += stats.nodes;
        a.closed_set = stats.closed_set;
        a.certificate_bytes = stats.certificate_bytes;
        a.mate_proof_plies = stats.mate_proof_plies;
        a.certificate = prover.certificate().map(str::to_string);
        a.split = None;
        a.cut = cut;
        // The rule F mode's `Mate` is no verdict, and the plain one's is a
        // certified mate: either way the ladder stops.
    }
}

/// Caps rule B's questions by one gate's total node budget (the browser's
/// gate, `tools/tsume-solver-wasm`, owner 2026-11-27 for `/generate`): a
/// [`check`] that starts after the gate spent `spent` nodes asks its
/// questions -- step 2, the deep question's ladder, the mating line -- on what
/// is left of `nodes`, so the gate and rule B together stay within it.  A
/// question the pool cannot pay for runs out of budget like one past the last
/// rung (the deep question: `rule_b_budget_exhausted`; step 2: no proof, so the
/// deep question is asked, on what is left).  0 turns it off (the CLI's
/// default: the ladder of [`RULE_B_DEEP_BUDGETS`]).  Counted in nodes, never
/// time.  The cap ([`set_deep_cap`]) is the CLI's.  The setting is this
/// thread's (the gate's thread).
pub fn set_node_pool(nodes: u64) {
    NODE_POOL.with(|cell| cell.set(nodes));
}

/// `budget` limited by what is left of the pool after `used` nodes of this
/// check (`budget` itself when the pool is off).
fn pooled(budget: u64, used: u64) -> u64 {
    match POOL_LEFT.with(Cell::get) {
        Some(left) => budget.min(left.saturating_sub(used)),
        None => budget,
    }
}

static STRICT: AtomicBool = AtomicBool::new(true);

/// The strict reading, the default since 2026-11-28 (owner, Codex review r3):
/// a deep refutation that is not a bound-free proof (`horizon` at the cap) is
/// asked of the unbounded prover, and one it does not prove never mate leaves
/// the check unresolved.  `false` is the bounded variant
/// (`--rule-b-bounded`, the TypeScript parity checks and the Web demo): such a
/// refutation clears the check.
pub fn set_strict(strict: bool) {
    STRICT.store(strict, Ordering::Relaxed);
}

thread_local! {
    /// Tests: the reading on this thread in place of [`set_strict`]'s.
    static STRICT_FOR_TESTS: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Tests only: the reading of the gates this thread runs (`None`: the
/// process-wide one of [`set_strict`]), so that one test binary can run both
/// readings at once.
#[doc(hidden)]
pub fn set_strict_for_tests(strict: Option<bool>) {
    STRICT_FOR_TESTS.with(|cell| cell.set(strict));
}

/// Whether the strict reading is in force (the default).
pub fn strict() -> bool {
    STRICT_FOR_TESTS
        .with(Cell::get)
        .unwrap_or_else(|| STRICT.load(Ordering::Relaxed))
}

/// The outcome of the deep question (step 3), or what stood in for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Deep {
    /// A mate (any length within the cap, a longer mate in the graph, or the
    /// unbounded prover's certified mate at a length not measured).
    Mate,
    /// No mate within the cap; the kind of that refutation.
    NoMate(DisproofKind),
    /// The last rung ran out.
    Unknown,
    /// Not asked: an earlier check was already yozume.
    Skipped,
    /// `--rule-b-enumerate`, after the deciding yozume: the oracle's mate,
    /// not verified by us (never counted as yozume; the list's
    /// `evidence: "kh"`).
    OracleMate,
}

impl Deep {
    pub fn as_str(self) -> &'static str {
        match self {
            Deep::Mate => "mate",
            Deep::NoMate(_) => "noMate",
            Deep::Unknown => "unknown",
            Deep::Skipped => "skipped",
            Deep::OracleMate => "oracleMate",
        }
    }
}

/// One wrong check the gate did not prove refuted for good.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WrongCheck {
    /// The move number of the check (1 = the root's).
    pub ply: u32,
    pub usi: Usi,
    /// Step 2's kind; `None` when the graph records a longer mate.
    pub gate_kind: Option<DisproofKind>,
    pub deep: Deep,
    /// With [`Deep::Mate`]: the alternative's length from its attack node.
    pub mate_ply: Option<u32>,
    /// With [`Deep::Mate`]: the mating line passes through a position of the
    /// designated main line.
    pub detour: bool,
    /// With [`Deep::Mate`]: the mating line found (USI, from the wrong check
    /// itself to the mate; the prober's line, longest resistance), `None`
    /// when it could not be read within the measurement's budget or the check
    /// was not walked (after an earlier yozume).
    pub line: Option<Vec<Usi>>,
    /// With [`Deep::Mate`] and no `line`: why ([`LINE_MISSING_BUDGET`] or
    /// [`LINE_MISSING_NOT_WALKED`]); the record's `lineMissing` (Codex review
    /// r2, 2026-11-27, item 3: a missing line is said, never implied).
    pub line_missing: Option<&'static str>,
    /// Measurement (item E2): positions the deep question met again on its
    /// own path -- (the df-pn search's, the disproof walk's) -- over both
    /// rounds; `None` when it was not asked.
    pub repetitions: Option<(u64, u64)>,
    /// The unbounded no-mate prover's answer ([`crate::cdfpn::unbounded`],
    /// stage 1, 2026-11-28), when it was asked: for a check the deep question
    /// left unknown, and under the strict reading (the default) for one refuted only up to the
    /// cap.  `NeverMate` turns the check into `noMate` / `checksExhausted`.
    pub unbounded: Option<Unbounded>,
    /// The classical prober's nodes of the check's bounded steps (round 9,
    /// 2026-11-30, measurement: the record's `gateNodes`, `probeNodes`,
    /// `boundedNodes`).
    pub nodes: CheckNodes,
    /// The unbounded-first pass's answer, when it was asked
    /// ([`set_unbounded_first`]; the record's `unboundedFirst`).
    pub first: Option<FirstAnswer>,
    /// The external oracle's answer and what we did with it
    /// (`--rule-b-oracle`, [`crate::rule_b_oracle`]; the record's `oracle`).
    pub oracle: Option<OracleCheck>,
}

/// Our re-proof of an oracle's mate ([`OracleCheck::reproof`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reproof {
    /// Our classical prober proved "mate within the oracle's length".
    Bounded,
    /// It refuted it (the oracle's length is not ours; our ladder asked).
    Refuted,
    /// It ran out of budget (our ladder asked).
    Unknown,
    /// The bounded re-proof did not prove it, and the engine's own `m1`
    /// certificate (asked again with `cert`) passed our checker
    /// (`verify_certificate`: the engine's checks, every defender reply
    /// ours): the KH-guided proof.
    Certificate,
    /// The bounded re-proof ran out and the engine's mate was taken as it
    /// is (owner 2026-12-01: certificates are not needed in production; a
    /// sample is audited by our unbounded ladder).
    Kh,
}

impl Reproof {
    pub fn as_str(self) -> &'static str {
        match self {
            Reproof::Bounded => "bounded",
            Reproof::Refuted => "refuted",
            Reproof::Unknown => "unknown",
            Reproof::Certificate => "certificate",
            Reproof::Kh => "kh",
        }
    }
}

/// Our unbounded ladder's answer on an audited oracle `nomate`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Audit {
    /// A certified never mate: the oracle agrees with us.
    Agree,
    /// A certified mate: the oracle was wrong (the check is yozume).
    Disagree,
    /// Our ladder ran out.
    Unknown,
}

impl Audit {
    pub fn as_str(self) -> &'static str {
        match self {
            Audit::Agree => "agree",
            Audit::Disagree => "disagree",
            Audit::Unknown => "unknown",
        }
    }
}

/// One check's oracle question (`--rule-b-oracle`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OracleCheck {
    /// `"mate"`, `"nomate"`, `"unknown"`, `"error"`, or `"wide"` (more than
    /// [`crate::rule_b_oracle::MAX_REPLIES`] defender replies: not asked).
    pub verdict: &'static str,
    /// The engine's search nodes.
    pub nodes: u64,
    /// `"mate"`: the engine's length (plies from the position after the check).
    pub mate_len: Option<u32>,
    /// `"error"`: the engine's reason.
    pub error: Option<String>,
    /// `"mate"`: our re-proof and its prober nodes.
    pub reproof: Option<(Reproof, u64)>,
    /// [`Reproof::Certificate`]: the engine's `m1`, verified by us (to
    /// `solve --emit-certificates`; the record keeps its size): (the
    /// certificate, the moves from the diagram to the check, the SFEN after
    /// them).
    pub certificate: Option<(String, Vec<String>, String)>,
    /// [`Reproof::Certificate`]: the bounded re-proof's outcome before it.
    pub bounded_reproof: Option<Reproof>,
    /// `"nomate"` in the audit's sample: our ladder's answer.
    pub audit: Option<Audit>,
    /// `"mate"` asked by the enumeration: the engine's PV (USI, from the
    /// position after the check).
    pub pv: Option<Vec<String>>,
    /// Asked by the enumeration (`--rule-b-enumerate`), after the deciding
    /// yozume: the answer decides nothing.
    pub enumerated: bool,
    /// The engine's `pvComplete` (fork bcc59596), when it said.
    pub pv_complete: Option<bool>,
    /// The engine's `depthCutoff` (fork bcc59596): a `nomate` with it is
    /// read as `unknown`.
    pub depth_cutoff: bool,
    /// The question ran past `--rule-b-oracle-watchdog-secs` (the process
    /// was killed): `unknown`, as a budget-out.
    pub watchdog: bool,
    /// The engine's `ttFull` (entries evicted from its full table), when
    /// not 0.  Measurement.
    pub tt_full: Option<u64>,
}

impl OracleCheck {
    /// The check goes to our own provers (the unbounded ladder and its
    /// fallback) as without the oracle: not asked, no answer, or a mate we
    /// did not re-prove.
    fn ours(&self) -> bool {
        matches!(self.verdict, "wide" | "error")
            || (self.verdict == "mate"
                && !matches!(
                    self.reproof,
                    Some((Reproof::Bounded | Reproof::Certificate | Reproof::Kh, _))
                ))
    }
}

/// The classical prober's nodes of one wrong check's bounded steps, each
/// `None` when the step was not asked of it: step 2's re-asked gate question
/// (`gateNodes`), the small-budget "mate within the cap" of item E1
/// ([`RULE_B_PROBE_BUDGET`], `probeNodes`) and the deep question's ladder
/// ([`RULE_B_DEEP_BUDGETS`], `boundedNodes`).  Measurement only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CheckNodes {
    pub gate: Option<u64>,
    pub probe: Option<u64>,
    pub bounded: Option<u64>,
}

/// What the unbounded-first pass ([`set_unbounded_first`]) said of a check:
/// the plain prover with hand dominance on a small budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FirstAnswer {
    pub verdict: crate::cdfpn::unbounded::NoMate,
    pub nodes: u64,
    /// A certified mate: the most plies along its proof (0 otherwise).
    pub mate_proof_plies: u32,
    /// The answer settled the check: a certified never mate, or a certified
    /// mate within the cap (asked no bounded question after it).
    pub settled: bool,
    /// [`FirstPass::Only`]: no bounded question was asked of the check
    /// (a certified mate settles it at any length).
    pub only: bool,
}

/// What the unbounded prover said of one wrong check.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unbounded {
    /// The mode of the prover that gave the answer (the last one asked).
    pub mode: UnboundedMode,
    pub verdict: crate::cdfpn::unbounded::NoMate,
    /// Search nodes over the rungs asked (both modes).
    pub nodes: u64,
    /// Positions in the verified closed set (`NeverMate` only).
    pub closed_set: u64,
    /// The certificate of the answer: `nm2` for `NeverMate`, `m1` for `Mate`,
    /// the formal specification's certificates over the plain game, checked
    /// again by [`crate::cdfpn::unbounded::verify_certificate`] alone, in
    /// every mode.  A `Mate` with its verified `m1` certificate makes the
    /// check yozume (a mate at any length); in the rule F modes the mate is
    /// expanded into a plain `m1`, and a `Mate` whose expansion fails carries
    /// none and decides nothing.
    pub certificate: Option<String>,
    /// The certificate's size (bytes of its choices before base64; 0 without).
    pub certificate_bytes: u64,
    /// A certified mate: the most plies to mate along its proof (an upper
    /// bound on its length, not the length); 0 otherwise.
    pub mate_proof_plies: u32,
    /// The deep question's answer before the prover was asked
    /// ([`Deep::Unknown`], or [`Deep::NoMate`] with the horizon kind).
    pub asked_after: Deep,
    /// The moves (USI) from the diagram to the check, the check included:
    /// the position the prover was asked is the diagram after them.
    pub path: Vec<String>,
    /// That position (SFEN).
    pub sfen: String,
    /// The split question's counts (`--rule-b-unbounded-split`), when the
    /// answer is one: the record's `unbounded.split`.
    pub split: Option<crate::cdfpn::unbounded::split::SplitStats>,
    /// Taken from `--rule-b-unbounded-cache-in` (`unbounded.reused`).
    pub reused: bool,
    /// Stopped by `--rule-b-unbounded-stage-cap` (`unbounded.cut: true`;
    /// unknown in this stage, asked again in the next).
    pub cut: bool,
    /// The rung-major schedule stopped the check's ladder because another
    /// check was a certified mate (`unbounded.skipped: "decided"`; the
    /// verdict is then unknown, the nodes those spent).
    pub skipped: bool,
}

impl Unbounded {
    /// A mate backed by its verified certificate: yozume.
    pub fn certified_mate(&self) -> bool {
        self.verdict == crate::cdfpn::unbounded::NoMate::Mate && self.certificate.is_some()
    }
}

/// The unbounded prover's modes ([`UNBOUNDED_LADDER`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnboundedMode {
    /// Plain AND/OR with hand dominance
    /// ([`crate::cdfpn::unbounded::NoMateProver::with_hand_dominance`]).
    PlainDominance,
    /// Rule F's counting ([`crate::cdfpn::unbounded::NoMateProver::new`]).
    RuleF,
    /// The combined prover: rule F's counting with hand dominance and
    /// threshold switching ([`crate::cdfpn::unbounded::NoMateProver::combined`]).
    RuleFDominance,
}

impl UnboundedMode {
    pub fn as_str(self) -> &'static str {
        match self {
            UnboundedMode::PlainDominance => "plainDominance",
            UnboundedMode::RuleF => "ruleF",
            UnboundedMode::RuleFDominance => "ruleFDominance",
        }
    }

    fn prover(self, attacker: u8) -> crate::cdfpn::unbounded::NoMateProver {
        use crate::cdfpn::unbounded::NoMateProver;
        match self {
            UnboundedMode::PlainDominance => NoMateProver::plain(attacker).with_hand_dominance(),
            UnboundedMode::RuleF => NoMateProver::new(attacker),
            UnboundedMode::RuleFDominance => NoMateProver::combined(attacker),
        }
    }
}

/// The unbounded prover's ladder: (mode, cumulative search nodes of that
/// mode's prover), one prover alive at a time (peak resident memory about
/// 4.8 GB at 50M: size 5 GB per prover).  "Never mate at any length" is the
/// same question in every mode (the formal model's `unbounded_equiv`, and for
/// the combined prover `ruleF_unbounded_dominance`), and the modes settle
/// different checks: plain with hand dominance first, settling most and
/// soonest, then rule F's counting alone (no threshold switching, which some
/// of its never-mate proofs need), then the combined prover (rule F's
/// counting, hand dominance, threshold switching; its mates expanded into a
/// plain certificate) for what they left.
// Measured on 1,757 checks (reports/work/ub-ladder-1128, Mac, 2026-11-28):
// this ladder leaves 57 open and decides every check that plain 2M/20M then
// rule F 20M/50M (79 open) or plain 2M/20M then combined 20M/50M (61 open)
// decides; no two modes disagree.  The rule F rung keeps the never-mate
// proofs the combined prover misses (4 there, and G*5a of the promotion twin
// `2b1kg3/4g4/3PN2+R1/4+B4/...` in tests/promotion_twin.rs: 45,298 nodes of
// rule F, unknown after 50M of the combined prover).
pub const UNBOUNDED_LADDER: [(UnboundedMode, u64); 5] = [
    (UnboundedMode::PlainDominance, 2_000_000),
    (UnboundedMode::PlainDominance, 20_000_000),
    (UnboundedMode::RuleF, 20_000_000),
    (UnboundedMode::RuleFDominance, 20_000_000),
    (UnboundedMode::RuleFDominance, 50_000_000),
];

/// What [`check`] found.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RuleBDeep {
    /// The cap the deep questions used (plies of the diagram): the effective
    /// cap, `max(configured_cap, max_ply)`.
    pub deep_cap: u32,
    /// The cap configured (`--rule-b-deep-cap`, the test cap, or the default
    /// [`RULE_B_DEEP_CAP`]), before [`effective_cap`]: the record's
    /// `configuredDeepCap`, which the catalogue checks against the solve
    /// version's `+bd<N>` exactly (Codex review r2, 2026-11-27, item 2; the
    /// effective cap alone can hide a configured cap below it).
    pub configured_cap: u32,
    /// The strict reading was in force (the default; `false`: `--rule-b-bounded`).
    pub strict: bool,
    /// Wrong checks step 2's walk found refuted at every bound (a walk, no
    /// certificate: under the strict reading they are listed in `checks` too
    /// and asked of the unbounded prover).
    pub exhausted: u32,
    /// Every other wrong check (under the strict reading every wrong check),
    /// by ply, then node, then USI.
    pub checks: Vec<WrongCheck>,
    /// Prober nodes over every question (never published as `stats`).
    pub nodes: u64,
    /// With `--rule-b-emit-proof-trees`: the node cap in force and the tree of
    /// every wrong check asked about ([`crate::rule_b_trees`]).
    pub trees: Option<(u32, Vec<crate::rule_b_trees::Tree>)>,
    /// The external oracle in force (`--rule-b-oracle`), when it was asked.
    pub oracle: Option<crate::rule_b_oracle::OracleConfig>,
    /// `--rule-b-enumerate` ran (the row was yozume under the oracle): the
    /// main line's checks after the deciding one were asked too, on these
    /// budgets ([`enumerate_budgets`]).
    pub enumerated: Option<(u64, u64)>,
}

impl RuleBDeep {
    /// The certificates of the unbounded prover's answers, one per check that
    /// has one, in the checks' order: `{"ply","usi","path","sfen",
    /// "kind":"m1"|"nm2","mode","certificate"}` (`path`: the moves from the
    /// diagram to the check, which is the last; `sfen`: the position after
    /// them, the certificate's root; `solve --emit-certificates`; the record
    /// keeps only their sizes).
    pub fn certificates_json(&self) -> Vec<serde_json::Value> {
        self.checks
            .iter()
            .filter_map(|c| {
                if let Some((cert, path, sfen)) =
                    c.oracle.as_ref().and_then(|o| o.certificate.as_ref())
                {
                    return Some(json!({
                        "ply": c.ply,
                        "usi": c.usi.as_str(),
                        "path": path,
                        "sfen": sfen,
                        "kind": "m1",
                        "mode": "oracle",
                        "certificate": cert,
                    }));
                }
                let u = c.unbounded.as_ref()?;
                let certificate = u.certificate.as_ref()?;
                let kind = match u.verdict {
                    crate::cdfpn::unbounded::NoMate::Mate => "m1",
                    crate::cdfpn::unbounded::NoMate::NeverMate => "nm2",
                    crate::cdfpn::unbounded::NoMate::Unknown => return None,
                };
                Some(json!({
                    "ply": c.ply,
                    "usi": c.usi.as_str(),
                    "path": u.path,
                    "sfen": u.sfen,
                    "kind": kind,
                    "mode": u.mode.as_str(),
                    "certificate": certificate,
                }))
            })
            .collect()
    }

    /// Some wrong check mates: rule B's `yozume_in_main_line`.
    pub fn yozume(&self) -> bool {
        self.checks.iter().any(|c| c.deep == Deep::Mate)
    }
    /// No check mates and one ran out of budget (or, under the strict reading,
    /// was refuted only up to the cap): `rule_b_budget_exhausted`.
    pub fn unresolved(&self) -> bool {
        !self.yozume()
            && self.checks.iter().any(|c| {
                c.deep == Deep::Unknown
                    || (self.strict && c.deep == Deep::NoMate(DisproofKind::Horizon))
            })
    }
    /// The checks refuted only up to the cap (bounded refutations).
    pub fn bounded(&self) -> usize {
        self.checks
            .iter()
            .filter(|c| c.deep == Deep::NoMate(DisproofKind::Horizon))
            .count()
    }
    /// The gate's reason: `yozume_in_main_line` for a longer alternative,
    /// [`RULE_B_BUDGET_EXHAUSTED`] when unresolved, else none.
    pub fn reason(&self) -> Option<&'static str> {
        if self.yozume() {
            Some("yozume_in_main_line")
        } else if self.unresolved() {
            Some(RULE_B_BUDGET_EXHAUSTED)
        } else {
            None
        }
    }
    /// The checks the gate refuted only up to its horizon (step 2 found no
    /// bound-free proof).
    pub fn horizon_refuted(&self) -> impl Iterator<Item = &WrongCheck> {
        self.checks
            .iter()
            .filter(|c| c.gate_kind == Some(DisproofKind::Horizon))
    }
    /// `extra.ruleBProofTrees` with `--rule-b-emit-proof-trees`, else `None`.
    pub fn trees_json(&self) -> Option<Value> {
        self.trees
            .as_ref()
            .map(|(cap, trees)| crate::rule_b_trees::to_json(trees, *cap))
    }

    /// `extra.ruleBWrongChecks` (module docs).
    pub fn to_json(&self) -> Value {
        let checks: Vec<Value> = self
            .checks
            .iter()
            .map(|c| {
                let mut entry = json!({
                    "ply": c.ply,
                    "usi": c.usi.as_str(),
                    "gateKind": c.gate_kind.map(DisproofKind::as_str),
                    "deep": c.deep.as_str(),
                });
                match c.deep {
                    Deep::Mate => {
                        entry["matePly"] = json!(c.mate_ply);
                        entry["detour"] = json!(c.detour);
                        entry["line"] = json!(c
                            .line
                            .as_ref()
                            .map(|line| line.iter().map(Usi::as_str).collect::<Vec<_>>()));
                        if c.line.is_none() {
                            entry["lineMissing"] =
                                json!(c.line_missing.unwrap_or(LINE_MISSING_BUDGET));
                        }
                        if let Some(u) = c
                            .unbounded
                            .as_ref()
                            .filter(|u| u.certified_mate())
                            .filter(|_| c.line_missing == Some(LINE_MISSING_UNBOUNDED))
                        {
                            entry["yozumeDetail"] = json!(if c.first.is_some_and(|f| f.only) {
                                YOZUME_NO_BOUNDED
                            } else if u.asked_after == Deep::Unknown {
                                YOZUME_PAST_BUDGET
                            } else {
                                YOZUME_BEYOND_CAP
                            });
                        }
                    }
                    Deep::NoMate(kind) => {
                        entry["deepKind"] = json!(kind.as_str());
                        if kind == DisproofKind::Horizon {
                            entry["boundedAt"] = json!(self.deep_cap);
                        }
                    }
                    _ => {}
                }
                if let Some((search, walk)) = c.repetitions {
                    entry["repetitions"] = json!({ "search": search, "walk": walk });
                }
                // Round 9 (2026-11-30), additive: the bounded steps' nodes.
                for (key, value) in [
                    ("gateNodes", c.nodes.gate),
                    ("probeNodes", c.nodes.probe),
                    ("boundedNodes", c.nodes.bounded),
                ] {
                    if let Some(v) = value {
                        entry[key] = json!(v);
                    }
                }
                if let Some(f) = &c.first {
                    entry["unboundedFirst"] = json!({
                        "verdict": f.verdict.as_str(),
                        "nodes": f.nodes,
                        "settled": f.settled,
                    });
                    if f.mate_proof_plies > 0 {
                        entry["unboundedFirst"]["mateProofPlies"] = json!(f.mate_proof_plies);
                    }
                }
                if let Some(o) = &c.oracle {
                    entry["oracle"] = json!({ "verdict": o.verdict, "nodes": o.nodes });
                    if let Some(len) = o.mate_len {
                        entry["oracle"]["mateLen"] = json!(len);
                    }
                    if let Some(complete) = o.pv_complete {
                        entry["oracle"]["pvComplete"] = json!(complete);
                    }
                    if o.depth_cutoff {
                        entry["oracle"]["depthCutoff"] = json!(true);
                    }
                    if o.watchdog {
                        entry["oracle"]["watchdog"] = json!(true);
                    }
                    if let Some(n) = o.tt_full {
                        entry["oracle"]["ttFull"] = json!(n);
                    }
                    if let Some(e) = &o.error {
                        entry["oracle"]["error"] = json!(e);
                    }
                    if let Some((r, nodes)) = o.reproof {
                        entry["oracle"]["reproof"] = json!(r.as_str());
                        entry["oracle"]["reproofNodes"] = json!(nodes);
                    }
                    if let Some(b) = o.bounded_reproof {
                        entry["oracle"]["boundedReproof"] = json!(b.as_str());
                    }
                    if let Some(cert) = &o.certificate {
                        // The size of its choices (the base64 text's 3/4).
                        entry["oracle"]["certificateChars"] = json!(cert.0.len());
                    }
                    if let Some(a) = o.audit {
                        entry["oracle"]["audit"] = json!(a.as_str());
                    }
                    if o.enumerated {
                        entry["oracle"]["enumerated"] = json!(true);
                    }
                    if c.deep == Deep::OracleMate {
                        entry["oracle"]["pv"] = json!(o.pv);
                    }
                }
                if let Some(u) = &c.unbounded {
                    entry["unbounded"] = json!({
                        "mode": u.mode.as_str(),
                        "verdict": u.verdict.as_str(),
                        "nodes": u.nodes,
                        "closedSet": u.closed_set,
                        "certificateBytes": u.certificate_bytes,
                    });
                    if u.certified_mate() {
                        entry["unbounded"]["mateProofPlies"] = json!(u.mate_proof_plies);
                    }
                    if let Some(split) = &u.split {
                        entry["unbounded"]["split"] = split_json(split);
                    }
                    if u.reused {
                        entry["unbounded"]["reused"] = json!(true);
                    }
                    if u.skipped {
                        entry["unbounded"]["skipped"] = json!("decided");
                    }
                    if u.cut {
                        entry["unbounded"]["cut"] = json!(true);
                    }
                }
                entry
            })
            .collect();
        let mut out = json!({
            "version": RECORD_VERSION,
            "deepCap": self.deep_cap,
            "configuredDeepCap": self.configured_cap,
            "strict": self.strict,
            "exhausted": self.exhausted,
            "checks": checks,
        });
        if let Some(o) = &self.oracle {
            out["oracle"] = o.to_json();
            // The questions the watchdog cut (an operational guard).
            let cut = self
                .checks
                .iter()
                .filter(|c| c.oracle.as_ref().is_some_and(|o| o.watchdog))
                .count();
            if cut > 0 {
                out["oracleWatchdogs"] = json!(cut);
            }
        }
        if let Some((oracle_nodes, reproof_nodes)) = self.enumerated {
            out["enumerate"] = json!({
                "oracleNodes": oracle_nodes,
                "reproofNodes": reproof_nodes,
            });
        }
        out
    }
}

/// Rule B's longer alternatives over the solved `graph` (the gate's, at its
/// bound `max_ply`; the attacker `attacker` to move at the root), with the
/// designated main line `main_line` (USI, both sides) for `detour`.  See the
/// module docs.  Runs on this thread's gate prober.
pub fn check(graph: &Graph, attacker: u8, max_ply: u32, main_line: &[Usi]) -> RuleBDeep {
    check_after(graph, attacker, max_ply, main_line, 0)
}

/// [`check`] in a gate that has spent `spent` nodes before it (the pool of
/// [`set_node_pool`]).
pub fn check_after(
    graph: &Graph,
    attacker: u8,
    max_ply: u32,
    main_line: &[Usi],
    spent: u64,
) -> RuleBDeep {
    let pool = match NODE_POOL.with(Cell::get) {
        0 => None,
        nodes => Some(nodes.saturating_sub(spent)),
    };
    let before = POOL_LEFT.with(|cell| cell.replace(pool));
    let out = check_on_gate_prober(graph, attacker, max_ply, main_line);
    POOL_LEFT.with(|cell| cell.set(before));
    out
}

fn check_on_gate_prober(graph: &Graph, attacker: u8, max_ply: u32, main_line: &[Usi]) -> RuleBDeep {
    crate::reduce::with_gate_prober(|prober| {
        check_with(
            prober,
            graph,
            attacker,
            max_ply,
            main_line,
            deep_cap(),
            strict(),
        )
    })
}

thread_local! {
    /// The prober the bounded questions of [`on_pool`] run on, one a thread
    /// (never the gate's [`crate::reduce::with_gate_prober`], which the
    /// thread's own record may hold): every question starts it afresh
    /// ([`crate::reduce::reset_gate_prober`]), so its answer does not depend
    /// on which thread asks.
    static POOL_PROBER: std::cell::RefCell<Option<ClassicalProber>> =
        const { std::cell::RefCell::new(None) };
}

/// Whether [`check_with`] asks its bounded questions (step 2, the deep
/// question's probe and ladder) on the work-stealing pool: under
/// `--rule-b-unbounded-parallel`, off the browser's node pool and off the
/// shared-facts measurement (whose questions see the ones before them).
static BOUNDED_POOL_TASKS: AtomicUsize = AtomicUsize::new(0);

/// Tests: the bounded questions asked on the pool so far ([`on_pool`]).
#[doc(hidden)]
pub fn bounded_pool_tasks() -> usize {
    BOUNDED_POOL_TASKS.load(Ordering::Relaxed)
}

fn bounded_on_pool() -> bool {
    unbounded_parallel() && POOL_LEFT.with(Cell::get).is_none() && !crate::reduce::share_facts()
}

/// One bounded question of [`on_pool`]: its index and the prober to ask on.
type Ask<T> = std::sync::Arc<dyn Fn(usize, &mut ClassicalProber) -> T + Send + Sync>;

/// Runs `ask(i, prober)` for `i` in `0..n` on the pool (owner 2026-11-29,
/// round 2: the bounded questions of one diagram on the idle cores), each on
/// the running thread's [`POOL_PROBER`], and returns the answers in order.
/// `mates(&answer)` marks an answer after which the record asks nothing
/// more: a task after the first such one is not asked (`None`), since the
/// caller, applying the answers in order, drops it anyway.  Every answer is
/// the one the caller's serial loop gets (each question starts its prober
/// afresh, with no node pool), so the record is byte-identical.
fn on_pool<T: Send + 'static>(
    n: usize,
    ask: Ask<T>,
    mates: fn(&T) -> bool,
    attacker: u8,
) -> Vec<Option<T>> {
    use crate::cdfpn::unbounded::pool::{self, Kind, Latch, Task};
    use std::sync::{Arc, Mutex};
    let mate_at = Arc::new(AtomicUsize::new(usize::MAX));
    let results: Arc<Mutex<Vec<Option<T>>>> = Arc::new(Mutex::new((0..n).map(|_| None).collect()));
    let latch = Latch::new(n);
    let mut tasks: Vec<Task> = Vec::with_capacity(n);
    for i in 0..n {
        let (ask, mate_at, results, latch) = (
            Arc::clone(&ask),
            Arc::clone(&mate_at),
            Arc::clone(&results),
            Arc::clone(&latch),
        );
        tasks.push(Box::new(move || {
            if mate_at.load(Ordering::Acquire) >= i {
                let got = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    POOL_PROBER.with(|cell| {
                        let mut slot = cell.borrow_mut();
                        let prober = slot.get_or_insert_with(ClassicalProber::configured);
                        crate::reduce::reset_gate_prober(prober, attacker);
                        ask(i, prober)
                    })
                }));
                if let Ok(answer) = got {
                    if mates(&answer) {
                        mate_at.fetch_min(i, Ordering::AcqRel);
                    }
                    results.lock().unwrap()[i] = Some(answer);
                }
            }
            latch.count_down();
        }));
    }
    BOUNDED_POOL_TASKS.fetch_add(n, Ordering::Relaxed);
    pool::submit(Kind::Ladder, tasks);
    latch.wait_helping();
    let mut out = results.lock().unwrap();
    std::mem::take(&mut *out)
}

/// Step 2 of one wrong check (`child`, the defence node after it, at the
/// gate's `bound`): the gate's own question and the kind of its refutation,
/// and the nodes the question took.
fn gate_question(
    prober: &mut ClassicalProber,
    attacker: u8,
    child: &Position,
    bound: u32,
    used: u64,
) -> (Option<DisproofKind>, u64) {
    crate::reduce::reset_gate_prober(prober, attacker);
    let mut work = child.clone();
    let gate = prober.mate_within(&mut work, bound, pooled(GATE_QUESTION_BUDGET, used));
    let nodes = prober.stats().nodes;
    let gate_kind = match gate {
        Outcome::Refuted => Some(prober.disproof_kind_limited(child, bound, GATE_KIND_EXTRA_STEPS)),
        // A mate at the gate's bound (cannot happen on a
        // consistent graph) or a budget-out: no proof.
        _ => Some(DisproofKind::Horizon),
    };
    (gate_kind, nodes)
}

/// [`check`] on a given prober and cap.
pub fn check_with(
    prober: &mut ClassicalProber,
    graph: &Graph,
    attacker: u8,
    max_ply: u32,
    main_line: &[Usi],
    deep_cap: u32,
    strict: bool,
) -> RuleBDeep {
    // The effective cap: `max(cap, max_ply)`.  A mate the gate's own search
    // finds within its bound is yozume whatever the cap (rule B before 0.18.0
    // already counted the correct moves there), so a bound above the cap
    // raises it; the record states the effective value.
    let configured_cap = deep_cap;
    let deep_cap = effective_cap(deep_cap, max_ply);
    // The external oracle (`--rule-b-oracle`) runs under the strict
    // reading's `Only` pass alone (never under the browser's node pool); the
    // record names it whenever it was in force, asked or not.
    let oracle =
        (strict && POOL_LEFT.with(Cell::get).is_none() && unbounded_first().0 == FirstPass::Only)
            .then(crate::rule_b_oracle::config)
            .flatten();
    let mut out = RuleBDeep {
        deep_cap,
        configured_cap,
        strict,
        oracle,
        ..RuleBDeep::default()
    };
    let Some(root) = graph.node(graph.root) else {
        return out;
    };
    let Some(root_distance) = root.distance() else {
        return out;
    };
    // The attack nodes of R with distance >= 3, in the record's order: by
    // ply, then by the USI path from the root (the smallest one when several
    // reach the node), never by the graph's node ids (review F5, 2026-11-27):
    // the order decides which check E1 names as the mate, so it is a function
    // of the position alone.
    let mut facts = SolutionFacts::new(graph, attacker);
    let mut paths: std::collections::HashMap<u32, Vec<String>> = std::collections::HashMap::new();
    paths.insert(graph.root, Vec::new());
    let mut level = vec![graph.root];
    let mut nodes: Vec<(u32, Vec<String>, u32)> = Vec::new();
    while !level.is_empty() {
        level.sort_unstable_by(|a, b| paths[a].cmp(&paths[b]));
        let mut next_level: Vec<u32> = Vec::new();
        for &id in &level {
            let Some(node) = graph.node(id) else {
                continue;
            };
            let path = paths[&id].clone();
            if node.attack() && node.distance().is_some_and(|d| d >= 3) {
                let d = node.distance().unwrap_or(0);
                nodes.push((root_distance.saturating_sub(d), path.clone(), id));
            }
            for m in facts.region_moves(node) {
                let Some(next) = m.next() else {
                    continue;
                };
                let mut longer = path.clone();
                longer.push(m.usi().as_str().to_string());
                match paths.get(&next) {
                    Some(known) if *known <= longer => {}
                    Some(_) => {
                        paths.insert(next, longer);
                    }
                    None => {
                        paths.insert(next, longer);
                        next_level.push(next);
                    }
                }
            }
        }
        level = next_level;
    }
    nodes.sort_unstable();
    nodes.dedup_by_key(|(_, _, id)| *id);

    let main_positions = main_line_positions(graph, main_line);
    let tree_cap = crate::rule_b_trees::trees();
    // Every wrong check, in the order of the record (ply, then the node's
    // id, then the move's order): the defence node after it, and its entry
    // in `out.checks` (`None`: proved refuted for good by step 2).
    let mut slots: Vec<(u32, Usi, Position, Option<usize>)> = Vec::new();
    // Each slot's USI path from the diagram, the check included (the
    // certificate's position, `--emit-certificates`).
    let mut slot_paths: Vec<Vec<String>> = Vec::new();
    // The entries still waiting for the deep question: (entry, slot, bound).
    let mut pending: Vec<(usize, usize, u32)> = Vec::new();
    let on_the_pool = bounded_on_pool();
    // Step 2 on the pool (round 2): every check's gate question, asked ahead
    // in the record's order (the serial loop asks every one of them too), and
    // consumed in that order below.
    let mut gate_answers = if on_the_pool {
        let mut asks: Vec<(Position, u32)> = Vec::new();
        for (ply, _, id) in &nodes {
            let Some(node) = graph.node(*id) else {
                continue;
            };
            let correct: Vec<Usi> = correct_moves(node).iter().map(|m| m.usi()).collect();
            let position = node.position();
            let remaining = max_ply.saturating_sub(*ply);
            let mut moves: Vec<_> = node.moves().iter().collect();
            moves.sort_by(|a, b| a.usi().as_str().cmp(b.usi().as_str()));
            for m in moves {
                if correct.contains(&m.usi()) || m.outcome() == Outcome::Mate {
                    continue;
                }
                let mut child = position.clone();
                child.make(m.mv());
                asks.push((child, remaining.saturating_sub(1)));
            }
        }
        let asks = std::sync::Arc::new(asks);
        let n = asks.len();
        let got = if n > 1 {
            on_pool(
                n,
                std::sync::Arc::new(move |i, prober: &mut ClassicalProber| {
                    gate_question(prober, attacker, &asks[i].0, asks[i].1, 0)
                }),
                |_| false,
                attacker,
            )
        } else {
            Vec::new()
        };
        Some(got.into_iter())
    } else {
        None
    };
    for (ply, node_path, id) in nodes {
        let Some(node) = graph.node(id) else {
            continue;
        };
        let correct: Vec<Usi> = correct_moves(node).iter().map(|m| m.usi()).collect();
        let position = node.position();
        // The node's remaining bound in the gate's search.
        let remaining = max_ply.saturating_sub(ply);
        // The node's moves in USI order (the record's order, F5).
        let mut moves: Vec<_> = node.moves().iter().collect();
        moves.sort_by(|a, b| a.usi().as_str().cmp(b.usi().as_str()));
        for m in moves {
            if correct.contains(&m.usi()) {
                continue;
            }
            let mut child = position.clone();
            child.make(m.mv());
            let settled = out.yozume();
            let entry = match m.outcome() {
                Outcome::Mate => {
                    // The line is walked after every question, on the
                    // evidence prober (below); the graph's distance until then.
                    WrongCheck {
                        ply: ply + 1,
                        usi: m.usi(),
                        gate_kind: None,
                        deep: Deep::Mate,
                        mate_ply: m.distance(),
                        detour: false,
                        line: None,
                        line_missing: Some(LINE_MISSING_NOT_WALKED),
                        repetitions: None,
                        unbounded: None,
                        nodes: CheckNodes::default(),
                        first: None,
                        oracle: None,
                    }
                }
                Outcome::Refuted | Outcome::Unknown => {
                    // Step 2: the gate's own question, and its kind.
                    let bound = remaining.saturating_sub(1);
                    let ahead = gate_answers
                        .as_mut()
                        .and_then(|answers| answers.next())
                        .flatten();
                    let (gate_kind, gate_nodes) = match ahead {
                        Some(answer) => answer,
                        None => gate_question(prober, attacker, &child, bound, out.nodes),
                    };
                    out.nodes += gate_nodes;
                    let check_nodes = CheckNodes {
                        gate: Some(gate_nodes),
                        ..CheckNodes::default()
                    };
                    if gate_kind == Some(DisproofKind::ChecksExhausted) {
                        out.exhausted += 1;
                        if !strict {
                            slot_paths.push(
                                node_path
                                    .iter()
                                    .cloned()
                                    .chain([m.usi().as_str().to_string()])
                                    .collect(),
                            );
                            slots.push((ply + 1, m.usi(), child, None));
                            continue;
                        }
                        // Under the strict reading a walk is no proof
                        // (`tools/lean-tsume/MAPPING.md` §2, 7, branch wip/lean-tsume-1128: the theorems
                        // cover certificate-checked no-mates only): listed,
                        // and asked of the unbounded prover below.
                        slot_paths.push(
                            node_path
                                .iter()
                                .cloned()
                                .chain([m.usi().as_str().to_string()])
                                .collect(),
                        );
                        slots.push((ply + 1, m.usi(), child, Some(out.checks.len())));
                        out.checks.push(WrongCheck {
                            ply: ply + 1,
                            usi: m.usi(),
                            gate_kind,
                            deep: Deep::NoMate(DisproofKind::ChecksExhausted),
                            mate_ply: None,
                            detour: false,
                            line: None,
                            line_missing: None,
                            repetitions: None,
                            unbounded: None,
                            nodes: check_nodes,
                            first: None,
                            oracle: None,
                        });
                        continue;
                    }
                    // The deep question is asked below, after every step 2
                    // (E1): `Skipped` until then.
                    if !settled {
                        pending.push((
                            out.checks.len(),
                            slots.len(),
                            // The alternative ends within `deep_cap` plies of
                            // the diagram: `ply + 1` plies are played.
                            deep_cap.saturating_sub(ply + 1),
                        ));
                    }
                    WrongCheck {
                        ply: ply + 1,
                        usi: m.usi(),
                        gate_kind,
                        deep: Deep::Skipped,
                        mate_ply: None,
                        detour: false,
                        line: None,
                        line_missing: None,
                        repetitions: None,
                        unbounded: None,
                        nodes: check_nodes,
                        first: None,
                        oracle: None,
                    }
                }
            };
            slot_paths.push(
                node_path
                    .iter()
                    .cloned()
                    .chain([m.usi().as_str().to_string()])
                    .collect(),
            );
            slots.push((ply + 1, m.usi(), child, Some(out.checks.len())));
            out.checks.push(entry);
        }
    }
    // Item E1 (owner 2026-11-27): mates first.  Every pending check is asked
    // "mate within the cap?" on a small budget ([`RULE_B_PROBE_BUDGET`]), in
    // the record's order; the first mate settles the diagram as yozume and
    // the checks after it stay `skipped`.  A refutation on that budget is the
    // check's answer as it would be on the ladder (a `REFUTED` is exact).
    // Only the checks the small budget left open go up the ladder, in the
    // same order, each on fresh tables as before.  The verdict is the one of
    // asking every check on the ladder: a mate the small budget proves the
    // ladder proves too (the same search, stopped later), and one it does
    // not prove is asked on the ladder.  Which check is recorded as the mate
    // (and which `skipped`) may differ from 1.9.0's first-in-order.
    let mut open: Vec<(usize, usize, u32)> = Vec::new();
    // Round 9 (2026-11-30): the unbounded-first pass before the bounded
    // questions ([`set_unbounded_first`]).  `Before`: ahead of item E1, for
    // every pending check; `After`: between E1 and the deep ladder, for the
    // checks E1 left open.  Its answers are applied in the record's order,
    // where the bounded answer would have been, so the first mate in that
    // order still settles the diagram.
    let first = unbounded_first();
    let first_on = strict && POOL_LEFT.with(Cell::get).is_none() && first.0 != FirstPass::Off;
    // `Only` (ubfast, 2026-11-30): the first pass in place of every bounded
    // question.
    let only = first_on && first.0 == FirstPass::Only;
    let mut firsts: std::collections::HashMap<usize, Option<LadderState>> =
        std::collections::HashMap::new();
    if first_on && matches!(first.0, FirstPass::Before | FirstPass::Only) && !out.yozume() {
        for &(index, slot, _) in &pending {
            firsts.insert(index, Some(ask_first(attacker, &slots[slot].2, first.1)));
        }
    }
    // Applies `index`'s first-pass answer, if any: `true` when it settled the
    // check (no bounded question after it).
    let apply = |out: &mut RuleBDeep,
                 firsts: &mut std::collections::HashMap<usize, Option<LadderState>>,
                 index: usize,
                 slot: usize,
                 bound: u32|
     -> bool {
        let Some(Some(state)) = firsts.get_mut(&index).map(Option::take) else {
            return false;
        };
        apply_first(
            &mut out.checks[index],
            state,
            bound,
            &slot_paths[slot],
            &slots[slot].2,
            only,
        )
    };
    // The checks each round asks (the first pass's settled ones are not).
    let settled_first = |firsts: &std::collections::HashMap<usize, Option<LadderState>>,
                         index: usize,
                         bound: u32| {
        firsts
            .get(&index)
            .and_then(Option::as_ref)
            .is_some_and(|st| first_settles(st, bound, only))
    };
    // `Only`: the first pass's answers in the record's order (the first mate
    // settles the diagram, the checks after it stay `skipped`); no bounded
    // question after them.
    let pending = if only {
        for (index, slot, bound) in pending {
            if out.yozume() {
                break;
            }
            apply(&mut out, &mut firsts, index, slot, bound);
        }
        Vec::new()
    } else {
        pending
    };
    // The external oracle (`--rule-b-oracle`, the KomoringHeights re-judge,
    // owner 2026-11-30), under `Only` alone: the checks the first pass left
    // open are asked of it in the record's order ([`oracle_phase`]); those
    // it does not settle go on to our ladder below as before.
    if only {
        if let Some(cfg) = out.oracle.clone() {
            oracle_phase(
                &mut out,
                prober,
                attacker,
                deep_cap,
                &slots,
                &slot_paths,
                &cfg,
            );
        }
    }
    let e1: Vec<(usize, usize, u32)> = pending
        .iter()
        .copied()
        .filter(|&(i, _, b)| !settled_first(&firsts, i, b))
        .collect();
    // On the pool (round 2): every probe asked ahead, applied in order below
    // (a probe after the first mate is not asked; the loop never reaches it).
    let mut ahead = if on_the_pool && e1.len() > 1 && !out.yozume() {
        deep_on_pool(&slots, &e1, attacker, &[RULE_B_PROBE_BUDGET]).into_iter()
    } else {
        Vec::new().into_iter()
    };
    for (index, slot, bound) in pending {
        if out.yozume() {
            break;
        }
        if apply(&mut out, &mut firsts, index, slot, bound) {
            continue;
        }
        let child = slots[slot].2.clone();
        let before = out.nodes;
        let asked = match ahead.next().flatten() {
            Some((asked, nodes)) => {
                out.nodes += nodes;
                asked
            }
            None => deep_question(
                prober,
                attacker,
                &child,
                bound,
                &[RULE_B_PROBE_BUDGET],
                &mut out.nodes,
            ),
        };
        out.checks[index].nodes.probe = Some(out.nodes - before);
        if asked.deep == Deep::Unknown {
            out.checks[index].repetitions = asked.repetitions;
            open.push((index, slot, bound));
            continue;
        }
        asked.fill(&mut out.checks[index]);
    }
    if first_on && first.0 == FirstPass::After && !out.yozume() {
        for &(index, slot, _) in &open {
            firsts.insert(index, Some(ask_first(attacker, &slots[slot].2, first.1)));
        }
    }
    let deep: Vec<(usize, usize, u32)> = open
        .iter()
        .copied()
        .filter(|&(i, _, b)| !settled_first(&firsts, i, b))
        .collect();
    let mut ahead = if on_the_pool && deep.len() > 1 && !out.yozume() {
        deep_on_pool(&slots, &deep, attacker, &RULE_B_DEEP_BUDGETS).into_iter()
    } else {
        Vec::new().into_iter()
    };
    for (index, slot, bound) in open {
        if out.yozume() {
            // An earlier check on the ladder mated: the rest stay `skipped`.
            out.checks[index].repetitions = None;
            continue;
        }
        if apply(&mut out, &mut firsts, index, slot, bound) {
            continue;
        }
        let answer = ahead.next().flatten();
        let child = slots[slot].2.clone();
        let before = out.checks[index].repetitions.unwrap_or((0, 0));
        let spent = out.nodes;
        let mut asked = match answer {
            Some((asked, nodes)) => {
                out.nodes += nodes;
                asked
            }
            None => deep_question(
                prober,
                attacker,
                &child,
                bound,
                &RULE_B_DEEP_BUDGETS,
                &mut out.nodes,
            ),
        };
        out.checks[index].nodes.bounded = Some(out.nodes - spent);
        asked.repetitions = asked
            .repetitions
            .map(|(search, walk)| (search + before.0, walk + before.1));
        asked.fill(&mut out.checks[index]);
    }
    // The first pass's answers left (an `After` answer of a check whose
    // bounded question was not asked: it is recorded, deciding nothing).
    // `--rule-b-enumerate` asks them again after the deciding yozume: kept.
    let keep_firsts = only && enumerate();
    let mut leftover: std::collections::HashMap<usize, LadderState> =
        std::collections::HashMap::new();
    for (index, state) in firsts {
        if let Some(state) = state {
            out.checks[index].first = Some(first_answer(&state, false, only));
            if keep_firsts {
                leftover.insert(index, state);
            }
        }
    }
    // Stage 1 (2026-11-28): the unbounded no-mate prover, single-thread and
    // deterministic, on its own tables (never the gate's prober), for every
    // check the questions above left unknown and, under the strict reading (the default), for
    // every check refuted only up to the cap: a verified closed set proves the
    // check never mates at any bound (`checksExhausted`).  Not under the
    // browser's node pool (the web is the 15-ply demo).  A check it does not
    // prove keeps its answer.
    if POOL_LEFT.with(Cell::get).is_none() {
        use crate::cdfpn::unbounded::NoMate;
        let ladder = unbounded_ladder();
        let split = unbounded_split();
        let rung_major = rung_major();
        let parallel = unbounded_parallel();
        let pump = pump_on();
        let mut lkey = ladder_key(&ladder, split, parallel);
        if pump {
            // Other searches (and other nodes) than without: their own lines.
            lkey.push_str("|pump");
        }
        let lazy = Lazy::now();
        lkey.push_str(&lazy.key());
        // The checks to ask, in the record's order: (entry, slot, state).
        let limit = stage_cap();
        let mut asks: Vec<(usize, usize, LadderState)> = Vec::new();
        for (s, slot) in slots.iter().enumerate() {
            let Some(index) = slot.3 else {
                continue;
            };
            let check = &out.checks[index];
            // Under the strict reading a `checksExhausted` of a walk (step 2
            // or the deep question) is asked too: only a verified `nm2`
            // clears a check.  One the unbounded-first pass certified never
            // mate is not asked again.
            if check.first.is_some_and(|f| f.settled) {
                continue;
            }
            // The oracle settled it (or left it to the next stage).
            if check.oracle.as_ref().is_some_and(|o| !o.ours()) {
                continue;
            }
            let asked = check.deep == Deep::Unknown
                || (strict
                    && (check.deep == Deep::NoMate(DisproofKind::Horizon)
                        || check.deep == Deep::NoMate(DisproofKind::ChecksExhausted)));
            if asked {
                let mut state = LadderState::new();
                state.limit = limit;
                state.pump = pump;
                state.lazy = lazy;
                asks.push((index, s, state));
            }
        }
        let cache_key =
            |s: usize| -> CacheKey { (attacker, lkey.clone(), crate::sfen::to_sfen(&slots[s].2)) };
        // `--rule-b-unbounded-cache-in`: a check answered before is not asked
        // again (a mate or never mate only with its certificate verified).
        let reuse = |state: &mut LadderState, s: usize| {
            let Some(hit) = cache_lookup(&cache_key(s)) else {
                return;
            };
            let ok = match (hit.verdict, hit.certificate.as_deref()) {
                // A cut check (`--rule-b-unbounded-stage-cap`) is asked again
                // from the start, on this run's ladder.
                (NoMate::Unknown, _) if hit.cut => false,
                (NoMate::Unknown, _) | (NoMate::Mate, None) => true,
                (verdict, Some(cert)) => {
                    crate::cdfpn::unbounded::verify_certificate(&slots[s].2, attacker, cert)
                        == Some(verdict)
                }
                (NoMate::NeverMate, None) => false,
            };
            if ok {
                state.answer = hit;
                state.rung = ladder.len();
                state.asked = true;
                state.reused = true;
            }
        };
        let certified_mate = |state: &LadderState| {
            state.answer.verdict == NoMate::Mate && state.answer.certificate.is_some()
        };
        if !out.yozume() {
            if rung_major {
                // Every open check through one mode before any goes on to the
                // next; the first certified mate stops them all.
                for (_, s, state) in asks.iter_mut() {
                    reuse(state, *s);
                }
                'modes: loop {
                    if asks.iter().any(|(_, _, st)| certified_mate(st)) {
                        break;
                    }
                    let mut climbed = false;
                    for (_, s, state) in asks.iter_mut() {
                        if state.done(&ladder) {
                            continue;
                        }
                        state.climb_mode(attacker, &slots[*s].2, &ladder, split, parallel);
                        climbed = true;
                        if certified_mate(state) {
                            break 'modes;
                        }
                    }
                    if !climbed {
                        break;
                    }
                }
            } else if parallel && asks.len() > 1 {
                // The split: every check's ladder is a task of the pool (one
                // single-thread prover each, near-linear and deterministic per
                // check), its split rungs' jobs too.  The record is the one of
                // the check-by-check ladder: a check after the first certified
                // mate is dropped (not asked), so its answer, and whether it
                // ran at all, changes no byte.
                use crate::cdfpn::unbounded::pool::{self, Kind, Latch, Task};
                use std::sync::{Arc, Mutex};
                for (_, s, state) in asks.iter_mut() {
                    reuse(state, *s);
                }
                let n = asks.len();
                let mate_at = Arc::new(std::sync::atomic::AtomicUsize::new(usize::MAX));
                let results: Arc<Mutex<Vec<Option<LadderState>>>> =
                    Arc::new(Mutex::new((0..n).map(|_| None).collect()));
                let latch = Latch::new(n);
                let ladder_arc = Arc::new(ladder.clone());
                let mut tasks: Vec<Task> = Vec::with_capacity(n);
                for (i, (_, s, state)) in asks.iter_mut().enumerate() {
                    let mut state = std::mem::replace(state, LadderState::new());
                    let root = slots[*s].2.clone();
                    let (mate_at, results, latch, ladder) = (
                        Arc::clone(&mate_at),
                        Arc::clone(&results),
                        Arc::clone(&latch),
                        Arc::clone(&ladder_arc),
                    );
                    tasks.push(Box::new(move || {
                        let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            while !state.done(&ladder) {
                                if mate_at.load(Ordering::Acquire) < i {
                                    break;
                                }
                                state.climb_mode(attacker, &root, &ladder, split, true);
                            }
                            state
                        }));
                        let state = run.unwrap_or_else(|_| LadderState::new());
                        if state.answer.verdict == crate::cdfpn::unbounded::NoMate::Mate
                            && state.answer.certificate.is_some()
                        {
                            mate_at.fetch_min(i, Ordering::AcqRel);
                        }
                        results.lock().unwrap()[i] = Some(state);
                        latch.count_down();
                    }));
                }
                pool::submit(Kind::Ladder, tasks);
                latch.wait_helping();
                let mut done = std::mem::take(&mut *results.lock().unwrap());
                let mut mated = false;
                for (i, (_, _, state)) in asks.iter_mut().enumerate() {
                    let got = done[i].take().expect("every ladder answered");
                    if !mated {
                        *state = got;
                    }
                    mated |= certified_mate(state);
                }
            } else {
                for i in 0..asks.len() {
                    if asks[..i].iter().any(|(_, _, st)| certified_mate(st)) {
                        break;
                    }
                    let (_, s, state) = &mut asks[i];
                    reuse(state, *s);
                    while !state.done(&ladder) {
                        state.climb_mode(attacker, &slots[*s].2, &ladder, split, parallel);
                    }
                }
            }
        }
        for (index, s, state) in asks {
            let finished = state.done(&ladder);
            if state.asked && finished && !state.reused {
                cache_store(&cache_key(s), &state.answer);
            }
            // The check-by-check ladder leaves the checks after a mate as they
            // were; the rung-major one records them `skipped`.
            if !state.asked && !rung_major {
                continue;
            }
            let skipped = !finished;
            let a = state.answer;
            let verdict = if skipped { NoMate::Unknown } else { a.verdict };
            let never = verdict == NoMate::NeverMate;
            let entry = &mut out.checks[index];
            let unbounded = Unbounded {
                mode: a.mode,
                verdict,
                nodes: a.nodes,
                closed_set: if never { a.closed_set } else { 0 },
                certificate_bytes: if a.certificate.is_some() && !skipped {
                    a.certificate_bytes
                } else {
                    0
                },
                certificate: if skipped { None } else { a.certificate },
                mate_proof_plies: 0,
                asked_after: entry.deep,
                path: slot_paths[s].clone(),
                sfen: crate::sfen::to_sfen(&slots[s].2),
                split: a.split,
                reused: state.reused,
                skipped,
                cut: a.cut,
            };
            let mate = unbounded.certified_mate();
            entry.unbounded = Some(Unbounded {
                mate_proof_plies: if mate { a.mate_proof_plies } else { 0 },
                ..unbounded
            });
            if never {
                entry.deep = Deep::NoMate(DisproofKind::ChecksExhausted);
            } else if !mate && entry.deep == Deep::NoMate(DisproofKind::ChecksExhausted) {
                // A walk's "never mate" the ladder did not certify: as a
                // bounded refutation (unresolved under the strict reading).
                entry.deep = Deep::NoMate(DisproofKind::Horizon);
            } else if mate {
                // A mate at some length (owner Q1, 2026-11-28: a mate at any
                // length is yozume), proved by the verified m1 certificate;
                // its length is not measured.  `Only`: one whose proof ends
                // within the plies the cap leaves is walked as a bounded
                // mate (its line and `matePly`, after every question).
                let bound = deep_cap.saturating_sub(entry.ply);
                let within = only && a.mate_proof_plies <= bound;
                entry.deep = Deep::Mate;
                entry.mate_ply = None;
                entry.detour = false;
                entry.line = None;
                entry.line_missing = Some(if within {
                    LINE_MISSING_NOT_WALKED
                } else {
                    LINE_MISSING_UNBOUNDED
                });
            }
        }
    }
    // `Only`: a check the ladder did not ask because an earlier one mated is
    // `skipped`, as one after the first mate of the bounded questions was.
    if only && out.yozume() {
        for c in &mut out.checks {
            if c.deep == Deep::Unknown && c.unbounded.is_none() {
                c.deep = Deep::Skipped;
            }
        }
    }
    // `Only`'s fallback (ubfast, 2026-11-30): when no check mates, the checks
    // the unbounded ladder left open (not those a stage cap cut: the next
    // stage asks them) are asked the bounded deep question, in the record's
    // order on fresh tables up [`RULE_B_DEEP_BUDGETS`] as before `Only`, the
    // first mate settling the diagram.  So every mate the bounded ladder
    // proves is still found: a check it mates is never certified never mate,
    // so it is either the ladder's mate or open here.  Only a mate decides
    // (a bounded refutation is no proof under the strict reading).
    if only && !out.yozume() {
        let fallback: Vec<(usize, usize, u32)> = slots
            .iter()
            .enumerate()
            .filter_map(|(s, slot)| {
                let index = slot.3?;
                let c = &out.checks[index];
                let open = c.deep == Deep::Unknown
                    && c.unbounded.as_ref().is_some_and(|u| {
                        u.verdict == crate::cdfpn::unbounded::NoMate::Unknown && !u.cut
                    });
                open.then(|| (index, s, deep_cap.saturating_sub(c.ply)))
            })
            .collect();
        let mut ahead = if on_the_pool && fallback.len() > 1 {
            deep_on_pool(&slots, &fallback, attacker, &RULE_B_DEEP_BUDGETS).into_iter()
        } else {
            Vec::new().into_iter()
        };
        for (index, slot, bound) in fallback {
            if out.yozume() {
                break;
            }
            let spent = out.nodes;
            let asked = match ahead.next().flatten() {
                Some((asked, nodes)) => {
                    out.nodes += nodes;
                    asked
                }
                None => deep_question(
                    prober,
                    attacker,
                    &slots[slot].2,
                    bound,
                    &RULE_B_DEEP_BUDGETS,
                    &mut out.nodes,
                ),
            };
            let entry = &mut out.checks[index];
            entry.nodes.bounded = Some(out.nodes - spent);
            match asked.deep {
                Deep::Mate => asked.fill(entry),
                // No proof under the strict reading: a bounded refutation.
                Deep::NoMate(_) => {
                    entry.deep = Deep::NoMate(DisproofKind::Horizon);
                    entry.repetitions = asked.repetitions;
                }
                _ => entry.repetitions = asked.repetitions,
            }
        }
    }
    // The evidence (Codex review r2, 2026-11-27, item 3): the mating line of
    // the first mate in the record's order (the one that settled the diagram;
    // a later mate is `notWalked`) and the optional trees, built after every
    // question on a single-thread prober of their own with fixed budgets, so
    // they are a function of the position and the cap at any
    // `--prober-threads` (never the gate's prober, shared or parallel), and
    // turning the trees on changes no other byte: the questions above see the
    // gate's prober exactly as without them.
    let mut evidence: Option<ClassicalProber> = None;
    // An unbounded prover's mate has no bounded line to walk.
    if let Some(index) = out
        .checks
        .iter()
        .position(|c| c.deep == Deep::Mate)
        .filter(|&i| {
            !matches!(
                out.checks[i].line_missing,
                Some(LINE_MISSING_UNBOUNDED | LINE_MISSING_ORACLE | LINE_MISSING_KH)
            )
        })
    {
        let child = slots
            .iter()
            .find(|slot| slot.3 == Some(index))
            .map(|slot| slot.2.clone());
        let entry = &out.checks[index];
        // A mate the graph records: within its distance; a deep one: within
        // the plies the cap leaves after the check.
        let graph_mate = entry.gate_kind.is_none();
        // The oracle's mate we re-proved: within its length.
        let oracle_len = entry
            .oracle
            .as_ref()
            .filter(|o| matches!(o.reproof, Some((Reproof::Bounded, _))))
            .and_then(|o| o.mate_len);
        let bound = if graph_mate {
            entry.mate_ply.map(|d| d.saturating_sub(1))
        } else if let Some(len) = oracle_len {
            Some(len)
        } else {
            Some(deep_cap.saturating_sub(entry.ply))
        };
        if let (Some(child), Some(bound)) = (child, bound) {
            let prober = evidence_prober(&mut evidence, attacker);
            let (mate_ply, detour, line) = mating_line(
                prober,
                attacker,
                &child,
                bound,
                &main_positions,
                &mut out.nodes,
                LINE_BUDGET,
            );
            let entry = &mut out.checks[index];
            // A graph mate keeps the graph's distance when the walk ran out.
            entry.mate_ply = mate_ply.or(if graph_mate { entry.mate_ply } else { None });
            entry.detour = detour;
            entry.line_missing = line.is_none().then_some(LINE_MISSING_BUDGET);
            entry.line = line.map(|rest| std::iter::once(entry.usi).chain(rest).collect());
        }
    }
    // Phase 2 of the yozume list (`--rule-b-enumerate`): the main line's
    // checks after the deciding yozume (measurement only).
    if only && enumerate() && out.yozume() {
        if let Some(cfg) = out.oracle.clone() {
            out.enumerated = Some(enumerate_budgets());
            enumerate_phase(
                &mut out,
                &mut evidence,
                attacker,
                deep_cap,
                &slots,
                &slot_paths,
                graph,
                main_line,
                &main_positions,
                leftover,
                &cfg,
            );
        }
    }
    out.trees = tree_cap.map(|cap| {
        let mut spent = 0u64;
        let trees = slots
            .into_iter()
            .filter_map(|(ply, usi, child, entry)| {
                let mates = match entry.map(|i| out.checks[i].deep) {
                    // The unbounded prover's mate: its proof is the certificate.
                    Some(Deep::Mate)
                        if matches!(
                            entry.and_then(|i| out.checks[i].line_missing),
                            Some(LINE_MISSING_UNBOUNDED | LINE_MISSING_KH)
                        ) =>
                    {
                        None
                    }
                    None => Some(false),
                    Some(Deep::Mate) => Some(true),
                    Some(Deep::NoMate(_)) => Some(false),
                    Some(Deep::Unknown | Deep::Skipped | Deep::OracleMate) => None,
                }?;
                Some(crate::rule_b_trees::build(
                    evidence_prober(&mut evidence, attacker),
                    attacker,
                    &child,
                    ply,
                    usi,
                    deep_cap.saturating_sub(ply),
                    mates,
                    cap,
                    &mut spent,
                ))
            })
            .collect();
        (cap, trees)
    });
    out
}

/// The oracle's part of [`check_with`] (`--rule-b-oracle`,
/// [`crate::rule_b_oracle`]), after the unbounded-first pass under
/// [`FirstPass::Only`]:
///
/// 1. a check step 2's walk refuted at every bound (listed under the strict
///    reading, asked of no first pass) is asked the first pass now, as the
///    other checks were;
/// 2. every check still open, in the record's order, is asked of the oracle
///    (not one whose defender has more than
///    [`crate::rule_b_oracle::MAX_REPLIES`] replies): a `mate` of length N is
///    re-proved by our classical prober ("mate within N", fresh tables up
///    [`RULE_B_DEEP_BUDGETS`]) and, proved, settles the diagram (the checks
///    after it stay `skipped`); a `nomate` is taken as never mate; an
///    `unknown` stays unknown (unresolved, the next stage); an `error`, a
///    wide position or a mate we did not re-prove goes to our unbounded
///    ladder after this, as without the oracle;
/// 3. the audit: a `nomate` in the sample
///    ([`crate::rule_b_oracle::audit_sampled`]) is asked of our whole
///    unbounded ladder; a certified mate there turns the check yozume
///    (`audit: "disagree"`, said on stderr; the ingest refuses the record), a
///    certified never mate is kept beside the oracle's answer.
fn oracle_phase(
    out: &mut RuleBDeep,
    prober: &mut ClassicalProber,
    attacker: u8,
    deep_cap: u32,
    slots: &[(u32, Usi, Position, Option<usize>)],
    slot_paths: &[Vec<String>],
    cfg: &crate::rule_b_oracle::OracleConfig,
) {
    use crate::cdfpn::unbounded::NoMate;
    use crate::rule_b_oracle::{self as oracle, Verdict};
    // 1. The walk's never mates: the first pass.
    if !out.yozume() {
        let (_, first_nodes) = unbounded_first();
        for (s, slot) in slots.iter().enumerate() {
            let Some(index) = slot.3 else {
                continue;
            };
            let c = &out.checks[index];
            if c.deep != Deep::NoMate(DisproofKind::ChecksExhausted)
                || c.first.is_some()
                || c.unbounded.is_some()
            {
                continue;
            }
            let bound = deep_cap.saturating_sub(c.ply);
            let state = ask_first(attacker, &slot.2, first_nodes);
            apply_first(
                &mut out.checks[index],
                state,
                bound,
                &slot_paths[s],
                &slot.2,
                true,
            );
            if out.yozume() {
                break;
            }
        }
    }
    // 2. The oracle, in the record's order; the first mate we re-prove stops.
    for (s, slot) in slots.iter().enumerate() {
        if out.yozume() {
            break;
        }
        let Some(index) = slot.3 else {
            continue;
        };
        let c = &out.checks[index];
        if c.deep != Deep::Unknown || c.unbounded.is_some() || c.oracle.is_some() {
            continue;
        }
        let child = &slot.2;
        let mut asked = OracleCheck {
            verdict: "wide",
            nodes: 0,
            mate_len: None,
            error: None,
            reproof: None,
            certificate: None,
            bounded_reproof: None,
            audit: None,
            pv: None,
            enumerated: false,
            pv_complete: None,
            depth_cutoff: false,
            watchdog: false,
            tt_full: None,
        };
        if legal_moves_sorted(child).len() <= oracle::MAX_REPLIES {
            let answer = oracle::ask(child);
            asked.verdict = answer.verdict.as_str();
            asked.nodes = answer.nodes;
            asked.pv_complete = answer.pv_complete;
            asked.depth_cutoff = answer.depth_cutoff;
            asked.watchdog = answer.watchdog;
            asked.tt_full = answer.tt_full;
            match answer.verdict {
                Verdict::Mate { len, .. } => {
                    asked.mate_len = len;
                    // Without the engine's length (its PV did not reach the
                    // mate): the plies the cap leaves after the check.
                    let len = len.unwrap_or_else(|| deep_cap.saturating_sub(slot.0));
                    let mut nodes = 0;
                    // One rung: past it the engine's certificate (below) is
                    // far cheaper than our prober's next 40M nodes.
                    let proof = deep_question(
                        prober,
                        attacker,
                        child,
                        len,
                        &[ORACLE_REPROOF_FOR_TESTS
                            .with(Cell::get)
                            .unwrap_or(ORACLE_REPROOF_BUDGET[0])],
                        &mut nodes,
                    );
                    out.nodes += nodes;
                    let reproof = match proof.deep {
                        Deep::Mate => Reproof::Bounded,
                        Deep::NoMate(_) => Reproof::Refuted,
                        _ => Reproof::Unknown,
                    };
                    asked.reproof = Some((reproof, nodes));
                    let entry = &mut out.checks[index];
                    entry.nodes.bounded = Some(nodes);
                    if reproof == Reproof::Bounded {
                        proof.fill(entry);
                    } else if reproof == Reproof::Unknown && !cfg.certify() {
                        // The production default (owner 2026-12-01): the
                        // engine's mate, as it is (audited below by sample).
                        asked.bounded_reproof = Some(reproof);
                        asked.reproof = Some((Reproof::Kh, nodes));
                        entry.deep = Deep::Mate;
                        entry.mate_ply = None;
                        entry.detour = false;
                        entry.line = None;
                        entry.line_missing = Some(LINE_MISSING_KH);
                    } else if cfg.certify() {
                        // The KH-guided proof: the engine's m1, checked by
                        // us (every defender reply), before our ladder.
                        let certified = oracle::ask_certified(child);
                        asked.nodes += certified.nodes;
                        if let Some(cert) = certified.certificate.filter(|cert| {
                            crate::cdfpn::unbounded::verify_certificate(child, attacker, cert)
                                == Some(NoMate::Mate)
                        }) {
                            asked.bounded_reproof = Some(reproof);
                            asked.reproof = Some((Reproof::Certificate, nodes));
                            asked.certificate =
                                Some((cert, slot_paths[s].clone(), crate::sfen::to_sfen(child)));
                            entry.deep = Deep::Mate;
                            entry.mate_ply = None;
                            entry.detour = false;
                            entry.line = None;
                            entry.line_missing = Some(LINE_MISSING_ORACLE);
                        }
                    }
                }
                Verdict::NoMate => {
                    out.checks[index].deep = Deep::NoMate(DisproofKind::ChecksExhausted);
                }
                Verdict::Unknown => {}
                Verdict::Error(e) => asked.error = Some(e),
            }
        }
        out.checks[index].oracle = Some(asked);
    }
    // 3. The audit: the engine's no-mates, and the mates taken on its word.
    for (s, slot) in slots.iter().enumerate() {
        let Some(index) = slot.3 else {
            continue;
        };
        let taken = out.checks[index]
            .oracle
            .as_ref()
            .is_some_and(|o| matches!(o.reproof, Some((Reproof::Kh, _))));
        if !taken
            && out.checks[index]
                .oracle
                .as_ref()
                .is_none_or(|o| o.verdict != "nomate")
        {
            continue;
        }
        let sfen = crate::sfen::to_sfen(&slot.2);
        if !oracle::audit_sampled(&sfen, cfg.audit_per_mille) {
            continue;
        }
        let ladder = unbounded_ladder();
        let mut state = LadderState::new();
        state.pump = pump_on();
        state.lazy = Lazy::now();
        while !state.done(&ladder) {
            state.climb_mode(attacker, &slot.2, &ladder, None, false);
        }
        let a = state.answer;
        let certified = a.certificate.is_some();
        let audit = match (a.verdict, taken) {
            (NoMate::NeverMate, false) | (NoMate::Mate, true) if certified => Audit::Agree,
            (NoMate::Mate, false) | (NoMate::NeverMate, true) if certified => Audit::Disagree,
            _ => Audit::Unknown,
        };
        let entry = &mut out.checks[index];
        if let Some(o) = entry.oracle.as_mut() {
            o.audit = Some(audit);
        }
        if audit == Audit::Unknown {
            continue;
        }
        entry.unbounded = Some(Unbounded {
            mode: a.mode,
            verdict: a.verdict,
            nodes: a.nodes,
            closed_set: if a.verdict == NoMate::NeverMate {
                a.closed_set
            } else {
                0
            },
            certificate_bytes: a.certificate_bytes,
            certificate: a.certificate,
            mate_proof_plies: if a.verdict == NoMate::Mate {
                a.mate_proof_plies
            } else {
                0
            },
            asked_after: Deep::NoMate(DisproofKind::ChecksExhausted),
            path: slot_paths[s].clone(),
            sfen: sfen.clone(),
            split: None,
            reused: false,
            skipped: false,
            cut: false,
        });
        if audit == Audit::Disagree && taken {
            // The engine's mate, our certified never mate: should not
            // happen; the check follows our proof and the ingest refuses
            // the record (`audit: "disagree"`).
            eprintln!(
                "tsume-solver: rule B oracle DISAGREES at {sfen} (check {} at ply {}): it said mate, our certified nm2 never mates",
                entry.usi.as_str(),
                entry.ply
            );
            entry.deep = Deep::NoMate(DisproofKind::ChecksExhausted);
            entry.mate_ply = None;
            entry.line = None;
            entry.line_missing = None;
        } else if audit == Audit::Disagree {
            eprintln!(
                "tsume-solver: rule B oracle DISAGREES at {sfen} (check {} at ply {}): it said nomate, our certified m1 mates",
                entry.usi.as_str(),
                entry.ply
            );
            entry.deep = Deep::Mate;
            entry.mate_ply = None;
            entry.detour = false;
            entry.line = None;
            entry.line_missing = Some(LINE_MISSING_UNBOUNDED);
        }
    }
}

/// Phase 2 of the yozume list (`--rule-b-enumerate`, owner 2026-12-01,
/// `docs/catalog/YOZUME_LIST.md` §6), after the deciding yozume and its
/// evidence walk: every check of a **main-line** attack node the first mate
/// left unasked (`skipped`, and under the strict reading a walk's
/// `checksExhausted` the first pass never saw) is asked in the record's
/// order:
///
/// 1. the first pass (its answer computed ahead when there is one, else asked
///    now on the same nodes): a certified answer is ours (`mate` / `noMate`);
/// 2. otherwise the oracle on `--rule-b-enumerate-oracle-nodes`
///    ([`ENUMERATE_ORACLE_NODES`]; not past [`crate::rule_b_oracle::MAX_REPLIES`]):
///    `mate` is [`Deep::OracleMate`] (its length and PV, unverified),
///    `nomate` is `noMate` / `checksExhausted` (no audit: it decides
///    nothing), `unknown` / `error` / wide stay `unknown` (the list's
///    `unresolved`);
/// 3. the main line's mating checks in the list's severity order
///    ([`crate::yozume_list::severity_order`]): the oracle's mates among the
///    first [`ENUMERATE_REPROOFS`] are re-proved by our bounded prover at the
///    oracle's length on the evidence prober (the fixed
///    `--rule-b-enumerate-reproof-nodes`, [`ENUMERATE_REPROOF_NODES`]); a
///    proof makes the check `mate` with our `matePly` and line
///    (`oracle.reproof: "bounded"`), else the oracle's values stay
///    (`reproof: "unknown"`).
///
/// The deciding check is not touched, so the verdict (`yozume_in_main_line`)
/// is the same with and without the enumeration.
#[allow(clippy::too_many_arguments)]
fn enumerate_phase(
    out: &mut RuleBDeep,
    evidence: &mut Option<ClassicalProber>,
    attacker: u8,
    deep_cap: u32,
    slots: &[(u32, Usi, Position, Option<usize>)],
    slot_paths: &[Vec<String>],
    graph: &Graph,
    main_line: &[Usi],
    main_positions: &HashSet<u128>,
    mut leftover: std::collections::HashMap<usize, LadderState>,
    cfg: &crate::rule_b_oracle::OracleConfig,
) {
    use crate::rule_b_oracle::{self as oracle, Verdict};
    let _ = cfg;
    let Some(root) = graph.node(graph.root).map(|n| n.position()) else {
        return;
    };
    // The main line's positions (0: the diagram).
    let mut main_keys = vec![root.hash()];
    let mut position = root.clone();
    for usi in main_line {
        let Some(m) = legal_moves_sorted(&position)
            .into_iter()
            .find(|m| m.to_usi() == *usi)
        else {
            break;
        };
        position.make(m);
        main_keys.push(position.hash());
    }
    // Whether slot `s`'s check is played from the main line's attack node.
    let on_main = |s: usize, ply: u32| -> bool {
        let Some(&want) = main_keys.get((ply.max(1) - 1) as usize) else {
            return false;
        };
        let path = &slot_paths[s];
        let mut p = root.clone();
        for usi in &path[..path.len().saturating_sub(1)] {
            let Some(m) = legal_moves_sorted(&p)
                .into_iter()
                .find(|m| m.to_usi().as_str() == usi)
            else {
                return false;
            };
            p.make(m);
        }
        p.hash() == want
    };
    let (_, first_nodes) = unbounded_first();
    let (oracle_nodes, reproof_nodes) = enumerate_budgets();
    let mut mates: Vec<usize> = Vec::new();
    for (s, slot) in slots.iter().enumerate() {
        let Some(index) = slot.3 else {
            continue;
        };
        if !on_main(s, slot.0) {
            continue;
        }
        let c = &out.checks[index];
        if c.deep == Deep::Mate {
            mates.push(index);
            continue;
        }
        let walk_refuted = c.deep == Deep::NoMate(DisproofKind::ChecksExhausted)
            && c.first.is_none()
            && c.unbounded.is_none()
            && c.oracle.is_none();
        if c.deep != Deep::Skipped && !walk_refuted {
            continue;
        }
        let bound = deep_cap.saturating_sub(c.ply);
        let child = &slot.2;
        // 1. The first pass.
        let state = leftover
            .remove(&index)
            .unwrap_or_else(|| ask_first(attacker, child, first_nodes));
        if apply_first(
            &mut out.checks[index],
            state,
            bound,
            &slot_paths[s],
            child,
            true,
        ) {
            if out.checks[index].deep == Deep::Mate {
                mates.push(index);
            }
            continue;
        }
        // 2. The oracle.
        let mut asked = OracleCheck {
            verdict: "wide",
            nodes: 0,
            mate_len: None,
            error: None,
            reproof: None,
            certificate: None,
            bounded_reproof: None,
            audit: None,
            pv: None,
            enumerated: true,
            pv_complete: None,
            depth_cutoff: false,
            watchdog: false,
            tt_full: None,
        };
        let entry = &mut out.checks[index];
        entry.deep = Deep::Unknown;
        if legal_moves_sorted(child).len() <= oracle::MAX_REPLIES {
            let answer = oracle::ask_nodes(child, oracle_nodes);
            asked.verdict = answer.verdict.as_str();
            asked.nodes = answer.nodes;
            asked.pv_complete = answer.pv_complete;
            asked.depth_cutoff = answer.depth_cutoff;
            asked.watchdog = answer.watchdog;
            asked.tt_full = answer.tt_full;
            match answer.verdict {
                Verdict::Mate { len, pv } => {
                    asked.mate_len = len;
                    // A PV cut short is no line to the mate.
                    asked.pv = (answer.pv_complete != Some(false) && len.is_some()).then_some(pv);
                    entry.deep = Deep::OracleMate;
                    entry.mate_ply = None;
                    entry.line = None;
                    entry.line_missing = None;
                    mates.push(index);
                }
                Verdict::NoMate => entry.deep = Deep::NoMate(DisproofKind::ChecksExhausted),
                Verdict::Unknown => {}
                Verdict::Error(e) => asked.error = Some(e),
            }
        }
        entry.oracle = Some(asked);
    }
    // 3. The oracle's mates the list shows first, re-proved by us.
    let checks: Vec<&WrongCheck> = mates.iter().map(|&i| &out.checks[i]).collect();
    let order = crate::yozume_list::severity_order(&root, attacker, main_line, &checks);
    let chosen: Vec<usize> = order
        .into_iter()
        .take(ENUMERATE_REPROOFS)
        .map(|k| mates[k])
        .filter(|&i| out.checks[i].deep == Deep::OracleMate)
        .collect();
    for index in chosen {
        let Some(child) = slots
            .iter()
            .find(|slot| slot.3 == Some(index))
            .map(|slot| slot.2.clone())
        else {
            continue;
        };
        // Without the engine's length: the plies the cap leaves.
        let len = out.checks[index]
            .oracle
            .as_ref()
            .and_then(|o| o.mate_len)
            .unwrap_or_else(|| deep_cap.saturating_sub(out.checks[index].ply));
        let before = out.nodes;
        let prober = evidence_prober(evidence, attacker);
        let (mate_ply, detour, line) = mating_line(
            prober,
            attacker,
            &child,
            len,
            main_positions,
            &mut out.nodes,
            reproof_nodes,
        );
        let spent = out.nodes - before;
        let entry = &mut out.checks[index];
        let proved = mate_ply.is_some();
        if let Some(o) = entry.oracle.as_mut() {
            o.reproof = Some((
                if proved {
                    Reproof::Bounded
                } else {
                    Reproof::Unknown
                },
                spent,
            ));
        }
        if proved {
            entry.deep = Deep::Mate;
            entry.mate_ply = mate_ply;
            entry.detour = detour;
            entry.line_missing = line.is_none().then_some(LINE_MISSING_BUDGET);
            entry.line = line.map(|rest| std::iter::once(entry.usi).chain(rest).collect());
        }
    }
}

/// The deep questions of `asks` ((entry, slot, bound), in the record's order)
/// up `rungs` on the pool ([`on_pool`]): each answer with its nodes, `None`
/// for one after the first mate (not asked).
fn deep_on_pool(
    slots: &[(u32, Usi, Position, Option<usize>)],
    asks: &[(usize, usize, u32)],
    attacker: u8,
    rungs: &[u64],
) -> Vec<Option<(Asked, u64)>> {
    let questions: Vec<(Position, u32)> = asks
        .iter()
        .map(|&(_, slot, bound)| (slots[slot].2.clone(), bound))
        .collect();
    let questions = std::sync::Arc::new(questions);
    let rungs = rungs.to_vec();
    on_pool(
        questions.len(),
        std::sync::Arc::new(move |i, prober: &mut ClassicalProber| {
            let mut nodes = 0;
            let asked = deep_question(
                prober,
                attacker,
                &questions[i].0,
                questions[i].1,
                &rungs,
                &mut nodes,
            );
            (asked, nodes)
        }),
        |(asked, _)| asked.deep == Deep::Mate,
        attacker,
    )
}

/// The answer of one deep question ([`deep_question`]).
struct Asked {
    deep: Deep,
    /// (search, walk) repetitions met (measurement, item E2).
    repetitions: Option<(u64, u64)>,
}

impl Asked {
    /// Writes the answer into the entry of the check `entry` (the line of a
    /// mate is walked later, on the evidence prober).
    fn fill(self, entry: &mut WrongCheck) {
        entry.deep = self.deep;
        entry.mate_ply = None;
        entry.detour = false;
        entry.line = None;
        entry.line_missing = (self.deep == Deep::Mate).then_some(LINE_MISSING_NOT_WALKED);
        entry.repetitions = self.repetitions;
    }
}

/// Step 3 on `child` (the defence node after the wrong check) at `bound`,
/// on fresh tables up the budget ladder `rungs` (cumulative node counts).
fn deep_question(
    prober: &mut ClassicalProber,
    attacker: u8,
    child: &Position,
    bound: u32,
    rungs: &[u64],
    nodes: &mut u64,
) -> Asked {
    crate::reduce::reset_gate_prober(prober, attacker);
    prober.count_repetitions(true);
    let mut verdict = Outcome::Unknown;
    for &rung in rungs.iter() {
        let left = pooled(
            rung.saturating_sub(prober.stats().nodes),
            *nodes + prober.stats().nodes,
        );
        if left == 0 {
            continue;
        }
        let mut work = child.clone();
        verdict = prober.mate_within(&mut work, bound, left);
        if verdict != Outcome::Unknown {
            break;
        }
    }
    *nodes += prober.stats().nodes;
    let search = prober.stats().repetitions;
    prober.count_repetitions(false);
    match verdict {
        Outcome::Mate => Asked {
            deep: Deep::Mate,
            repetitions: Some((search, 0)),
        },
        Outcome::Refuted => {
            let kind = prober.disproof_kind(child, bound);
            Asked {
                deep: Deep::NoMate(kind),
                repetitions: Some((search, prober.walk_repetitions())),
            }
        }
        Outcome::Unknown => Asked {
            deep: Deep::Unknown,
            repetitions: Some((search, 0)),
        },
    }
}

/// The positions of the designated main line: the root and the one after
/// every move.
fn main_line_positions(graph: &Graph, main_line: &[Usi]) -> HashSet<u128> {
    let mut out = HashSet::new();
    let Some(root) = graph.node(graph.root) else {
        return out;
    };
    let mut position = root.position();
    out.insert(position.hash());
    for usi in main_line {
        let Some(m) = legal_moves_sorted(&position)
            .into_iter()
            .find(|m| m.to_usi() == *usi)
        else {
            break;
        };
        position.make(m);
        out.insert(position.hash());
    }
    out
}

/// The evidence prober of one [`check_with`]: a single-thread
/// [`ClassicalProber`] of its own (never the gate's, which may be parallel),
/// emptied for `attacker` with the caps in force; built on first use and
/// dropped with the check.
fn evidence_prober(slot: &mut Option<ClassicalProber>, attacker: u8) -> &mut ClassicalProber {
    let prober = slot.get_or_insert_with(ClassicalProber::new);
    crate::reduce::reset_gate_prober(prober, attacker);
    prober
}

/// The mating line of a check known to mate (the defence node `child` after
/// it mates within `delta`): `prober` (fresh, single-thread) proves it on
/// [`LINE_BUDGET`] and walks it ([`mating_line_on`]).
fn mating_line(
    prober: &mut ClassicalProber,
    attacker: u8,
    child: &Position,
    delta: u32,
    main_positions: &HashSet<u128>,
    nodes: &mut u64,
    budget: u64,
) -> (Option<u32>, bool, Option<Vec<Usi>>) {
    crate::reduce::reset_gate_prober(prober, attacker);
    let mut work = child.clone();
    if prober.mate_within(&mut work, delta, pooled(budget, *nodes)) != Outcome::Mate {
        *nodes += prober.stats().nodes;
        return (None, false, None);
    }
    *nodes += prober.stats().nodes;
    mating_line_on(
        prober,
        attacker,
        child,
        delta,
        main_positions,
        nodes,
        budget,
    )
}

/// On a prober whose tables hold "`child` mates within `upper`": the
/// alternative's length (`1 +` the child's distance) and whether the line --
/// the first check (USI order) that keeps the mate at attack nodes, the first
/// reply that resists longest at defence nodes -- meets a main-line position,
/// and that line (USI, from `child` to the mate; `None` unless it reached the
/// mate).  The line is a function of the prober's verdicts, so on one prober
/// thread it is deterministic; with `--prober-threads` > 1 the verdicts agree
/// but a question may run out of [`LINE_BUDGET`] on one count and not on
/// another, so the line may then be `None` on one and not the other.
/// Measurement only: `None` / `false` when [`LINE_BUDGET`] runs out.
fn mating_line_on(
    prober: &mut ClassicalProber,
    attacker: u8,
    child: &Position,
    upper: u32,
    main_positions: &HashSet<u128>,
    nodes: &mut u64,
    budget: u64,
) -> (Option<u32>, bool, Option<Vec<Usi>>) {
    let start = prober.stats().nodes;
    let limit = start.saturating_add(pooled(budget, *nodes));
    let mut ask = |prober: &mut ClassicalProber, pos: &Position, bound: u32| -> Option<bool> {
        let left = limit.saturating_sub(prober.stats().nodes);
        if left == 0 {
            return None;
        }
        let mut work = pos.clone();
        match prober.mate_within(&mut work, bound, left) {
            Outcome::Mate => Some(true),
            Outcome::Refuted => Some(false),
            Outcome::Unknown => None,
        }
    };
    // The distance of a position known to mate within `upper`.
    let distance = |prober: &mut ClassicalProber,
                    ask: &mut dyn FnMut(&mut ClassicalProber, &Position, u32) -> Option<bool>,
                    pos: &Position,
                    upper: u32|
     -> Option<u32> {
        let mut bound = if pos.side == attacker { 1 } else { 0 };
        while bound < upper {
            if ask(prober, pos, bound)? {
                return Some(bound);
            }
            bound += 2;
        }
        Some(upper)
    };
    let result = (|| {
        let first = distance(prober, &mut ask, child, upper)?;
        let mut detour = main_positions.contains(&child.hash());
        let mut pos = child.clone();
        let mut d = first;
        let mut steps = 0;
        let mut line: Vec<Usi> = Vec::new();
        // Every step lowers `d` by at least one: `upper` steps reach the
        // mate (the effective cap, not the default one, review F5).
        while d > 0 && steps <= upper {
            steps += 1;
            let moves = legal_moves_sorted(&pos);
            let next = if pos.side == attacker {
                let mut found = None;
                for m in moves.into_iter().filter(|&m| gives_check(&pos, m)) {
                    let mut after = pos.clone();
                    after.make(m);
                    if ask(prober, &after, d - 1)? {
                        found = Some((m, after));
                        break;
                    }
                }
                found
            } else {
                // The first reply whose child needs the full `d - 1`, else
                // the first whose child mates within it.
                let mut longest = None;
                let mut any = None;
                for m in moves {
                    let mut after = pos.clone();
                    after.make(m);
                    if !ask(prober, &after, d - 1)? {
                        continue;
                    }
                    if d < 3 || !ask(prober, &after, d - 3)? {
                        longest = Some((m, after));
                        break;
                    }
                    if any.is_none() {
                        any = Some((m, after));
                    }
                }
                longest.or(any)
            };
            let Some((m, after)) = next else {
                break;
            };
            line.push(m.to_usi());
            d = distance(prober, &mut ask, &after, d - 1)?;
            pos = after;
            detour |= main_positions.contains(&pos.hash());
        }
        Some((first + 1, detour, (d == 0).then_some(line)))
    })();
    *nodes += prober.stats().nodes.saturating_sub(start);
    match result {
        Some((mate_ply, detour, line)) => (Some(mate_ply), detour, line),
        None => (None, false, None),
    }
}

/// Whether any of `questions` -- (the defence node after a check, the plies
/// left to the cap) -- mates, asked the way rule B asks its deep questions
/// (item E1): every question first on [`RULE_B_PROBE_BUDGET`], in the given
/// order, then the ones left open up [`RULE_B_DEEP_BUDGETS`], each on fresh
/// tables of `prober` (reset to `attacker`); the first `MATE` stops.  Returns
/// `Some(index)` of the first question found mating, else `None`, and whether
/// a question ran out of its last rung (then `None` means "unresolved", not
/// "no mate").  Prober nodes are added to `nodes`.  For rule G's clause (e)
/// at the same cap (owner 2026-11-27).
pub fn first_mate(
    prober: &mut ClassicalProber,
    attacker: u8,
    questions: &[(Position, u32)],
    nodes: &mut u64,
) -> (Option<usize>, bool) {
    let mut open = Vec::new();
    for (index, (child, bound)) in questions.iter().enumerate() {
        match ask_ladder(
            prober,
            attacker,
            child,
            *bound,
            &[RULE_B_PROBE_BUDGET],
            nodes,
        ) {
            Outcome::Mate => return (Some(index), false),
            Outcome::Refuted => {}
            Outcome::Unknown => open.push(index),
        }
    }
    let mut unresolved = false;
    for index in open {
        let (child, bound) = &questions[index];
        match ask_ladder(prober, attacker, child, *bound, &RULE_B_DEEP_BUDGETS, nodes) {
            Outcome::Mate => return (Some(index), false),
            Outcome::Refuted => {}
            Outcome::Unknown => unresolved = true,
        }
    }
    (None, unresolved)
}

/// One question up `rungs` on fresh tables (the pool of [`set_node_pool`]
/// applies).
fn ask_ladder(
    prober: &mut ClassicalProber,
    attacker: u8,
    child: &Position,
    bound: u32,
    rungs: &[u64],
    nodes: &mut u64,
) -> Outcome {
    crate::reduce::reset_gate_prober(prober, attacker);
    let mut verdict = Outcome::Unknown;
    for &rung in rungs {
        let left = pooled(
            rung.saturating_sub(prober.stats().nodes),
            *nodes + prober.stats().nodes,
        );
        if left == 0 {
            continue;
        }
        let mut work = child.clone();
        verdict = prober.mate_within(&mut work, bound, left);
        if verdict != Outcome::Unknown {
            break;
        }
    }
    *nodes += prober.stats().nodes;
    verdict
}
