//! The command line: the clap types of every command and their shared option groups.

use super::*;

/// `--version`: the crate's version and the commit the binary was built from
/// (`build.rs`, the same id as the records' `S-<commit>`), e.g.
/// `tsume-solver 1.0.0 (ec2ef78)`.  Versioning: `README.md`, "Versions".
const VERSION: &str = concat!(
    env!("CARGO_PKG_VERSION"),
    " (",
    env!("TSUME_SOLVER_BUILD"),
    ")"
);

#[derive(Parser)]
#[command(
    name = "tsume-solver",
    about = "Offline strict-tsume solver and pipeline stages",
    version = VERSION
)]
pub(crate) struct Cli {
    #[command(subcommand)]
    pub(crate) command: Command,
}

// `clap` parses this once at start-up, so the size of a variant is irrelevant and
// boxing individual option fields would fight the derive.
#[allow(clippy::large_enum_variant)]
#[derive(Subcommand)]
pub(crate) enum Command {
    /// Print every legal move of a position as sorted USI, one per line.
    Movegen {
        /// Four-field SFEN.  Omit with --stdin.
        sfen: Option<String>,
        /// Read one SFEN per line from stdin and print one JSON object per line.
        #[arg(long)]
        stdin: bool,
    },
    /// Count legal move sequences of exactly <DEPTH> plies.
    Perft { sfen: String, depth: u32 },
    /// Solve one SFEN (or a JSON-lines stream) and print the full solve result.
    SolveSfen {
        sfen: Option<String>,
        #[arg(long, default_value_t = 11)]
        max_ply: u32,
        #[arg(long, default_value_t = 100_000)]
        node_budget: u64,
        /// Attacking side; defaults to the side to move.
        #[arg(long, value_parser = ["b", "w"])]
        attacker: Option<String>,
        /// Disable the strict-tsume defender remainder.
        /// Experimental and hidden from `--help`; using it prints a note on stderr
        /// and tags the `--emit-record` records `+x`.
        // Experimental since 2026-10-22.
        // docs/experiments/solver-cli-audit/README.md §7.4, §8.
        #[arg(long = "no-strict-material", hide = true)]
        no_strict_material: bool,
        /// `pruned` (default; the full graph of a deep solve runs to gigabytes),
        /// `full`, or `none`.
        // `pruned` is the default since 2026-10-22.
        #[arg(long, default_value = "pruned", value_parser = ["full", "pruned", "none"])]
        graph: String,
        /// 無駄合 policy (rule F): `classical` (default: prune plus the classical
        /// 無駄合 reading, a check answered only by futile interposition drops is
        /// mate; what the composition rules use), `prune`, or `keep` (the bare
        /// solver contract).  A stdin request may override it per line with
        /// `"uselessInterposition"`.
        // `classical` is the default since 2026-10-22.
        // Rule F: docs/rules.md.  Classical since PIPELINE_VERSION 0.10.0.  `keep` is packages/solver's default, which
        // diff-solve.ts names explicitly.
        #[arg(long, default_value = "classical", value_parser = ["keep", "prune", "classical"])]
        useless_interposition: String,
        /// Read `{"sfen":…,"maxPly":…,"nodeBudget":…,"strictMaterial":…,
        /// "uselessInterposition":…,"creditBudget":…}` JSON objects, one per
        /// line, from stdin; every field but `sfen` falls back to the flag
        /// above.
        #[arg(long)]
        stdin: bool,
        #[command(flatten)]
        position: PositionParallel,
    },
    /// Strict-tsume normalisation, structural validation and canonical hash.
    Validate {
        #[command(flatten)]
        parallel: Parallel,
    },
    /// Seeded multi-order greedy piece removal.
    Reduce {
        #[arg(long, default_value_t = 8)]
        attempts: u32,
        /// Mate-search ply bound (required).
        // Required since 2026-10-22: a forgotten bound silently judged at 11
        // (docs/experiments/solver-cli-audit/README.md §7.3).
        #[arg(long)]
        max_ply: u32,
        /// Node budget of one search (required).
        // Required since 2026-10-22: a forgotten budget silently ran one or two
        // orders of magnitude below the catalogue's (docs/experiments/solver-cli-audit/README.md §7.3).
        #[arg(long)]
        node_budget: u64,
        /// Overrides the seed derived from `sourceId`.
        #[arg(long)]
        seed: Option<u64>,
        /// Rule D v5: up to K length-preserving reductions (other displayed
        /// main lines) as extra records after each input's main-line-preserving
        /// one.  `0` (the default) keeps one output record per input.
        // The frozen number the catalogue runs pass is 2 (docs/rules.md).
        #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u64).range(0..=tsume_solver::reduce::LENGTH_K as u64))]
        length_k: u64,
        /// Turns rule D v5's rule B entry off: by default an input
        /// refused for rule B alone is let in, its record becomes its best
        /// length-preserving reduction (and up to K_y - 1 more follow), each
        /// step judged by the full acceptance test;
        /// one with no step is rejected `yozume_not_reducible`.
        // owner decision 2026-10-09 17:50 JST.
        /// Experimental and hidden from `--help`; using it prints a note on stderr
        /// and tags the `--emit-record` records `+x`.
        // Experimental since 2026-10-22.
        // docs/experiments/solver-cli-audit/README.md §7.4, §8.
        #[arg(long = "no-rule-b-entry", hide = true)]
        no_rule_b_entry: bool,
        /// The C/G entry, the rule C / G repair.  Off by default and not part of
        /// the frozen rule D: an
        /// input refused for rules C and/or G alone (`koma_amari`, `inert_*`;
        /// together with rule B's reasons when the rule B entry is on) is
        /// repaired -- spare attacker hand units handed back, inert pieces
        /// swept, each step judged with only those defects set aside -- until
        /// it passes the full test, then reduced like a rule B entry input to
        /// its fixpoint: length-preserving outputs only (`reduction.entry`
        /// `rule-cg-relaxed`, `reduction.minimality` as for every reduction),
        /// or `cg_not_repairable`.  Every output is gated again by `solve`.
        // owner decision 2026-10-10, owner-approved as a formal option 2026-11-10:
        // the production judge repairs koma-amari and uninvolved pieces with it;
        // the public pipeline never passes it (docs/experiments/cg-repair/README.md).
        #[arg(long = "cg-entry")]
        cg_entry: bool,
        // owner 2026-11-22: the workshop's pinned pieces and square rules.
        /// Squares whose piece is never taken off: comma-separated board
        /// squares 0-80 (`rank * 9 + file`, file 0 is USI file 9) and `81 + k`
        /// for every attacker hand unit of type `k` (`P L N S G B R`).  The
        /// verdicts are unchanged; the result is minimal among the other
        /// pieces (`reduction.minimality` proves that much).  Absent: the
        /// reducer as it was, byte for byte.  Not with `--emit-record`: an
        /// emitted record's minimality is over every piece.
        #[arg(long = "keep-squares", value_parser = parse_keep_squares)]
        keep_squares: Option<tsume_solver::reduce::KeepSquares>,
        // owner-approved 2026-09-25.
        /// Concurrent acceptance tests per record:
        /// the attempts and speculative greedy steps of one record run on this
        /// many threads, each search on its own diagram with a solver of its
        /// own.  Candidates are committed in the sequential order, so the
        /// output does not depend on this value.  Memory is about `jobs` times
        /// one reduce's.  Not with `--prober-threads` > 1.  `--threads` still
        /// schedules whole records.
        #[arg(long, default_value_t = 1)]
        jobs: usize,
        #[command(flatten)]
        ladder: BudgetLadder,
        #[command(flatten)]
        negatives: NegativesArgs,
        #[command(flatten)]
        budget_outs: BudgetOutsArgs,
        #[command(flatten)]
        record: RecordArgs,
        #[command(flatten)]
        parallel: Parallel,
        #[command(flatten)]
        position: PositionParallel,
    },
    /// Exact solve, uniqueness/coverage gates, features and runtime graph.
    Solve {
        /// Mate-search ply bound (required, or `--max-ply-from-record`).
        // Required since 2026-10-22: a forgotten bound silently judged at 11
        // (docs/experiments/solver-cli-audit/README.md §7.3).
        #[arg(long, required_unless_present = "max_ply_from_record")]
        max_ply: Option<u32>,
        /// Each record's own `targetMatePly` is its bound (in place of
        /// `--max-ply`), so one run judges diagrams of every length; a record
        /// without it is an error.  Each record is what a run at
        /// `--max-ply <its targetMatePly>` gives, byte for byte.
        // Owner 2026-11-29 (round 3: the ply groups of a batch at once, so
        // one group's long diagram no longer idles the cores).
        #[arg(long, conflicts_with = "max_ply")]
        max_ply_from_record: bool,
        /// Node budget of one search (required).
        // Required since 2026-10-22: a forgotten budget silently ran one or two
        // orders of magnitude below the catalogue's (docs/experiments/solver-cli-audit/README.md §7.3).
        #[arg(long)]
        node_budget: u64,
        /// Accepted and ignored: the gate's designated main line
        /// ([`tsume_solver::exact::designated_main_line`], the Clean-first walk
        /// of the full graph) is always written as `extra.designatedMainLine`
        /// (USI, empty when rules B and C were never evaluated) and
        /// `extra.designatedMainLineLeftoverHand` on every record the gate
        /// solved, accepted or rejected, yozume included.
        // Ignored since 2026-10-22; kept (and listed in --help) so callers that
        // also drive older binaries, where it is still needed, keep one command
        // line.
        // owner 2026-10-11: the catalogue keeps a main line for every row
        // (docs/catalog/INGEST.md).
        #[arg(long)]
        emit_main_line: bool,
        /// Experimental.  Writes the certificates of rule B's unbounded
        /// answers to this JSONL
        /// file, in input order: one line per certified answer,
        /// `{"canonicalHash","sourceId","ply","usi","kind":"m1"|"nm2","mode",
        /// "certificate"}` (`ply` and `usi` name the wrong check of the main
        /// line).  The records keep only `certificateBytes`.
        #[arg(long)]
        emit_certificates: Option<String>,
        /// Reads rule B's unbounded answers of earlier runs (files of
        /// `--rule-b-unbounded-cache-out`; repeatable): a check whose position
        /// after it, attacker and ladder (the split included) match an answer
        /// is not asked again.  An `unknown` is taken as it is (the same rungs
        /// ran out before), a `mate` / `neverMate` only when its certificate
        /// verifies again; the entry says `unbounded.reused: true`.  For the
        /// second stage of a two-stage run, which asks the first stage's
        /// questions again.
        // Owner 2026-11-29 (no duplicate unbounded work across stages).
        #[arg(long)]
        rule_b_unbounded_cache_in: Vec<String>,
        /// Writes every answer rule B's unbounded ladder gives (not the
        /// reused ones) to this JSONL file, one line each, sorted at the end
        /// (`{"attacker","ladder","sfen","mode","verdict","nodes",
        /// "closedSet","certificate","certificateBytes","mateProofPlies",
        /// "split"}`).
        #[arg(long)]
        rule_b_unbounded_cache_out: Option<String>,
        #[command(flatten)]
        record: RecordArgs,
        #[command(flatten)]
        parallel: Parallel,
        #[command(flatten)]
        position: PositionParallel,
    },
    /// Measurement only: probe each input line (a record or a bare SFEN) for a
    /// forced mate within `--max-ply` and its length; one small JSON object per
    /// line, nothing published.
    ///
    /// `dfpn` (the df-pn prober), `exact-probe` (`exact::minimum_mate_validate`,
    /// rules off) and `cdfpn` (the classical df-pn prober under rule F
    /// classical, `cdfpn::entry_probe`; its `pv` is always empty).
    ///
    /// `cdfpn` rows also carry `disproofKind` (null unless `DISPROVEN`):
    /// `checksExhausted` -- no mate at any bound (every checking line runs out
    /// of checks, a proof; a deeper `--max-ply` cannot mate) -- or `horizon`
    /// -- some checking line reached `--max-ply` (or no bound-free refutation
    /// was found; a deeper mate may exist).  Measurement only: the other
    /// fields are unchanged.
    // docs/generation.md §5.5.  cdfpn is the RL entry since 2026-10-10; split
    // out of `solve --engine` on 2026-10-22 (docs/experiments/solver-cli-audit/README.md §7.6, §8).
    Probe {
        /// `dfpn`, `exact-probe`, `cdfpn`, or the unbounded no-mate prover
        /// (`unbounded-rulef`: rule F's counting; `unbounded-dominance`: plain
        /// AND/OR with hand dominance; `unbounded-combined`: rule F's counting
        /// with hand dominance and threshold switching), which ignores
        /// `--max-ply`.
        // The unbounded engines: measurement for the OSS bench (2026-11-28).
        #[arg(long, value_parser = ["dfpn", "exact-probe", "cdfpn", "unbounded-rulef", "unbounded-dominance", "unbounded-combined"])]
        engine: String,
        /// Mate-search ply bound.
        #[arg(long)]
        max_ply: u32,
        /// Node budget per input line.
        #[arg(long)]
        node_budget: u64,
        #[command(flatten)]
        parallel: Parallel,
        #[command(flatten)]
        position: PositionParallel,
    },
    /// Rule D over records a generator already accepted (`extend`, `distill`
    /// output): the standard `reduce` stage, then a re-solve only when pieces
    /// came off.
    ///
    /// Each record is reduced and re-solved under the bound its own solve used
    /// (`solution.stats.maxPly`), so a mixed stream keeps every record's gate.
    /// A record the reducer or the re-solve rejects (a node budget, in practice)
    /// is written back unchanged with `extra.reduceAccepted.outcome = "fallback"`
    /// and the reasons.  Rejected input records pass through untouched.
    ///
    /// `--emit-record`: the side record of every output diagram
    /// and, when pieces came off, of the input as a reducible one, judged by
    /// the publishing gate at the record's bound and `--node-budget` (an
    /// `unchanged` or `fallback` record, which the command does not re-solve,
    /// is judged again on a copy for its record).  The record's `route`
    /// defaults to `reduce`; an input record's own override or
    /// `--record-route` names the generator.
    // The override: extra.catalogProducer (producer.route).
    ReduceAccepted {
        /// Node budget of one search (required).
        // Required since 2026-10-22: a forgotten budget silently ran one or two
        // orders of magnitude below the catalogue's (docs/experiments/solver-cli-audit/README.md §7.3).
        #[arg(long)]
        node_budget: u64,
        /// Randomised greedy orders; the fewest-piece result wins.
        #[arg(long, default_value_t = 8)]
        attempts: u32,
        /// Rule D v5: also emit up to K length-preserving reductions, each
        /// solved by the same gate, after the record (only those it accepts).
        /// `0` (the default) keeps one output record per input.
        #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u64).range(0..=tsume_solver::reduce::LENGTH_K as u64))]
        length_k: u64,
        // owner-approved 2026-09-25.
        /// Concurrent acceptance tests per record:
        /// the attempts and speculative greedy steps of one record run on this
        /// many threads, each search on its own diagram with a solver of its
        /// own.  Candidates are committed in the sequential order, so the
        /// output does not depend on this value.  Memory is about `jobs` times
        /// one reduce's.  Not with `--prober-threads` > 1.  `--threads` still
        /// schedules whole records.
        #[arg(long, default_value_t = 1)]
        jobs: usize,
        #[command(flatten)]
        ladder: BudgetLadder,
        #[command(flatten)]
        budget_outs: BudgetOutsArgs,
        #[command(flatten)]
        record: RecordArgs,
        #[command(flatten)]
        parallel: Parallel,
        #[command(flatten)]
        position: PositionParallel,
    },
    // Spec 9.1.7, spec 10.
    /// Generate tsume puzzles from mating positions.
    ///
    /// Reads SFEN lines or JSONL PipelineRecords (any stage), one position per
    /// record, and writes solved-stage records for the best strict-valid variants.
    Distill {
        /// Base seed (required).
        // Required since 2026-10-22: the time-based default broke reproducibility
        // (spec §35).
        #[arg(long)]
        seed: u64,
        /// Randomised greedy operator orders per source.
        // Spec 10.4.
        #[arg(long, default_value_t = 16)]
        attempts: u32,
        // docs/generation.md §2.6.
        /// Opt in to `distill-v2`: rule B relaxed
        /// on chain steps and one `relocate` (operator f, the rule-C repair).
        /// **Off by default** -- without it `distill` reproduces `distill-v1`
        /// byte for byte and stamps `distill-v1` in the provenance.
        #[arg(long)]
        distill_v2: bool,
        /// Accept variants whose minimum mate length differs from the source's
        /// (shorter or longer; the bound is `--max-ply`).  Each emitted record
        /// carries the variant's own `matePly`, and the provenance records
        /// `allowLengthChange: true`.  **Off by default**: without it the length
        /// stays the source's.
        // owner 2026-10-29, for sources whose fixed-length distill found nothing;
        // without it the output is byte for byte the same as before the flag
        // came back.
        #[arg(long)]
        allow_length_change: bool,
        /// Origin dataset id of **bare SFEN** input lines, e.g. `own` or
        /// `yaneuraou-2020-12-25` (`solver/README.md`, "Provenance").  Required together
        /// with `--origin-class` when any input line is a bare SFEN; JSONL input
        /// carries its own provenance and ignores both flags.
        #[arg(long)]
        origin: Option<String>,
        /// Origin class of bare SFEN input lines.  Required with `--origin`.
        #[arg(long, value_parser = tsume_solver::jsonl::ORIGIN_CLASSES)]
        origin_class: Option<String>,
        /// Mate-search ply bound (required).
        // Required since 2026-10-22: a forgotten bound silently judged at 11
        // (docs/experiments/solver-cli-audit/README.md §7.3).
        #[arg(long)]
        max_ply: u32,
        #[arg(long, default_value_t = 250_000)]
        node_budget: u64,
        /// Upper bound on search nodes spent per source position.
        #[arg(long, default_value_t = 4_000_000)]
        max_nodes: u64,
        /// Delete far board pieces while the source-length mate survives, before
        /// the variant search (`crate::prestrip`).  Off by default.
        #[arg(long, default_value_t = false)]
        prestrip: bool,
        /// Engine behind the per-step existence/minimal-length checks: `exact`
        /// (default) or `dfpn`.  The
        /// emitted record's verdict, graph and stats always come from the exact
        /// solver.
        // docs/generation.md §5.5.
        #[arg(long, default_value = "exact", value_parser = ["exact", "dfpn"])]
        probe: String,
        /// Node budget of one df-pn probe.  Ignored with `--probe exact`.
        #[arg(long, default_value_t = 1_000_000)]
        dfpn_node_budget: u64,
        /// Write the run counters (wall, measured CPU, records) to this JSON file.
        #[arg(long)]
        stats_out: Option<String>,
        #[command(flatten)]
        negatives: NegativesArgs,
        #[command(flatten)]
        budget_outs: BudgetOutsArgs,
        #[command(flatten)]
        record: RecordArgs,
        #[command(flatten)]
        parallel: Parallel,
    },
    /// Verification of the df-pn rule B pre-filter (`src/rule_b_probe.rs`).
    ///
    /// Reads `{"id":…,"sfen":…,"matePly":N}` JSON lines (any `id` value is passed
    /// through; `sourceId`, `normalizedSfen` / `sourceSfen` and `targetMatePly`
    /// are accepted too, and a bare SFEN line takes `--mate-ply`) and writes one
    /// `{"id","verdict":"reject"|"inconclusive","reason","nodes","plyReached"}`
    /// line per input, in input order.  The rules are distill's final rules
    /// (`TsumeRules::puzzle()`, rule F classical), so the walk enforces rule B at
    /// every length (since rules version 0.12.0).  Publishes nothing.
    RuleBProbe {
        /// df-pn node budget of one position, over every probe of its walk.
        #[arg(long, default_value_t = 200_000)]
        node_budget: u64,
        /// Target mate length for lines that carry none.
        #[arg(long)]
        mate_ply: Option<u32>,
        /// Write the run counters (verdicts, reasons, nodes, wall and CPU) here.
        #[arg(long)]
        stats_out: Option<String>,
        #[command(flatten)]
        parallel: Parallel,
    },
    // Catalog schema v2.5 `n_main_paths` / `has_final_alt`.
    /// `|Π|` and the final-move alternative of stored solution graphs, without
    /// solving.
    ///
    /// Reads JSONL with `canonicalHash` and `solution` (the solution object, or
    /// a string holding its JSON) and writes one
    /// `{"canonicalHash","nMainPaths","hasFinalAlt","error"}` line per input, in
    /// input order.  `nMainPaths` is the number of root-to-end paths of the
    /// main-line region exactly as the reducer counts them (rule D,
    /// "Reduction v5"), `null` over `--cap`; `hasFinalAlt` is 1 when an attack
    /// node of the region at distance 1 has two or more correct moves.  A line
    /// that cannot be read gets `error` (and `nMainPaths: null, hasFinalAlt: 0`).
    MainLinePaths {
        /// Path cap: over this many paths `nMainPaths` is `null`.
        #[arg(long, default_value_t = tsume_solver::exact::MAIN_LINE_PATHS_CAP)]
        cap: usize,
        #[command(flatten)]
        parallel: Parallel,
    },
    // 1.8.0: the catalog's main_line toward this build's tie-break,
    // PIPELINE_VERSION 0.17.0.
    /// The designated main line of stored solution graphs, without solving
    /// (with this build's tie-break, e.g. a promotion before its
    /// non-promoting twin).
    ///
    /// Reads JSONL with `canonicalHash` and `solution` (the solution object, or
    /// a string holding its JSON) and writes one
    /// `{"canonicalHash","mainLine","leftoverHand","complete","error"}` line per
    /// input, in input order.  `mainLine` is `exact::designated_main_line` of
    /// the stored graph -- the walk `solve --emit-main-line` writes as
    /// `extra.designatedMainLine` -- so it reads only the main-line region the
    /// stored graph holds whole.  A line that cannot be read gets `error` (and
    /// `mainLine: null`).
    StoredMainLine {
        #[command(flatten)]
        parallel: Parallel,
    },
    /// Reverse method (逆算法): enumerate 2-ply predecessors and gate every one.
    ///
    /// Reads solved-stage JSONL records (or bare SFENs) of mate length k and writes
    /// solved-stage records for every `k + 2` predecessor, accepted or rejected.
    Extend {
        /// Node budget of one candidate's publishing gate (required).
        // Required since 2026-10-22 (docs/experiments/solver-cli-audit/README.md §7.3).
        #[arg(long)]
        node_budget: u64,
        /// Ply bound used to measure k when the input record does not carry it.
        #[arg(long, default_value_t = 11)]
        source_max_ply: u32,
        /// `accepted` (default), `all`, or `candidates` (enumerate only, no
        /// search: the input of a candidate ranker).
        // The ranker: tools/reverse-ranker/score.py.
        #[arg(long, default_value = "accepted", value_parser = ["accepted", "all", "candidates"])]
        emit: String,
        /// JSONL verification order: one `{"parentSourceId", "candidateIndex",
        /// "score"}` row per scored candidate.  Candidates are gated in
        /// descending score (ties by `candidateIndex`); unscored ones follow in
        /// enumeration order.  Requires `--ranker-id`.
        #[arg(long)]
        order: Option<String>,
        /// Model id written to `provenance.extra.ranker.id`, e.g. the sha256 of
        /// the LightGBM `model.txt`.  Required with `--order`.
        #[arg(long)]
        ranker_id: Option<String>,
        /// Candidates *verified* per source; 0 verifies every one.
        #[arg(long, default_value_t = 0)]
        max_verify: usize,
        /// Stop a source after this many accepted candidates; 0 never stops.
        #[arg(long, default_value_t = 0)]
        stop_after_accepted: usize,
        /// Engine that screens each candidate before the exact publishing gate:
        /// `exact` (default) runs the gate on every candidate, `dfpn` puts the
        /// df-pn prober in front of it.  The prober can only reject; accepted
        /// records are byte-identical either way.
        #[arg(long, default_value = "exact", value_parser = ["exact", "dfpn"])]
        probe: String,
        /// df-pn node budget of one candidate probe.  Only read with `--probe dfpn`.
        #[arg(long, default_value_t = 1_000_000)]
        dfpn_node_budget: u64,
        /// Origin dataset id of **bare SFEN** input lines, e.g. `own` or
        /// `yaneuraou-2020-12-25` (`solver/README.md`, "Provenance").  Required together
        /// with `--origin-class` when any input line is a bare SFEN; JSONL input
        /// carries its own provenance and ignores both flags.
        #[arg(long)]
        origin: Option<String>,
        /// Origin class of bare SFEN input lines.  Required with `--origin`.
        #[arg(long, value_parser = tsume_solver::jsonl::ORIGIN_CLASSES)]
        origin_class: Option<String>,
        /// Write the run counters to this JSON file.
        #[arg(long)]
        stats_out: Option<String>,
        #[command(flatten)]
        budget_outs: BudgetOutsArgs,
        #[command(flatten)]
        record: RecordArgs,
        #[command(flatten)]
        parallel: Parallel,
    },
    /// Mine mating positions: random position -> AI play -> mate detection.
    Mine {
        /// Candidate-generation family.
        // Spec 9.1.1.
        #[arg(long, default_value = "random_selfplay", value_parser = ["random_direct", "random_selfplay", "standard_selfplay"])]
        family: String,
        /// Candidate records to emit.
        #[arg(long, default_value_t = 100)]
        count: usize,
        /// Base seed (required).
        // Required since 2026-10-22: the time-based default broke reproducibility
        // (spec §35).
        #[arg(long)]
        seed: u64,
        /// Self-play plies before/while mining, as MIN..MAX or a single number.
        #[arg(long, default_value = "5..40")]
        plies: String,
        /// Mate-search ply bound.
        #[arg(long, default_value_t = 7)]
        max_ply: u32,
        /// First ply eligible for mining; defaults to 0 for random_direct, 1 otherwise.
        #[arg(long)]
        check_from: Option<u32>,
        #[arg(long, default_value_t = 200_000)]
        node_budget: u64,
        #[arg(long)]
        max_games: Option<u64>,
        /// Strip far board pieces while the mate length holds, before emitting.
        #[arg(long)]
        prestrip: bool,
        /// Engine behind mate detection: `exact` (default) or `dfpn`.
        /// `strictValid` always comes from the exact solver.
        // docs/generation.md §5.5.
        #[arg(long, default_value = "exact", value_parser = ["exact", "dfpn"])]
        probe: String,
        /// Node budget of one df-pn probe.  Ignored with `--probe exact`.
        #[arg(long, default_value_t = 1_000_000)]
        dfpn_node_budget: u64,
        /// `RandomPositionGeneratorConfig` JSON.
        // Spec 9.1.2.
        #[arg(long)]
        config: Option<String>,
        /// Restrict the proposal distribution.
        #[arg(long, value_parser = ["king-zone", "slider-pressure", "mate-shell", "uniform"])]
        distribution: Option<String>,
        /// `builtin` or `random`.
        // `usi:<engine command>` went on 2026-10-27.
        #[arg(long, default_value = "builtin")]
        policy: String,
        /// Write the run counters to this JSON file.
        #[arg(long)]
        stats_out: Option<String>,
        #[command(flatten)]
        parallel: Parallel,
    },
}

// owner order 2026-10-10 22:30 JST, docs/experiments/reduce-negatives/README.md.
/// `--emit-negatives` ([`tsume_solver::negatives`]):
/// the diagrams the reducer judged and refused, written to a side file.  Off by
/// default; the main output is byte-identical with it on or off.
impl Command {
    /// The prober options of a command that takes them.
    pub(crate) fn position(&self) -> Option<PositionParallel> {
        match self {
            Command::SolveSfen { position, .. }
            | Command::Reduce { position, .. }
            | Command::Solve { position, .. }
            | Command::Probe { position, .. }
            | Command::ReduceAccepted { position, .. } => Some(*position),
            _ => None,
        }
    }
}

#[derive(Args, Clone, Debug)]
pub(crate) struct NegativesArgs {
    /// Write the negatives (one `"type":"negative"` row per picked diagram,
    /// one `"type":"source"` summary row per input) to this JSONL file, in
    /// input order.  Rows are deduplicated by canonical hash over the run.
    #[arg(long)]
    pub(crate) emit_negatives: Option<String>,
}

/// Negatives written per input at most (closest to a sound diagram first).
// Fixed since `--negatives-per-source` went on 2026-10-27 (never given).
pub(crate) const NEGATIVES_PER_SOURCE: usize = 4;

impl NegativesArgs {
    /// The finalize options, or `None` when the feature is off.
    pub(crate) fn setup(
        &self,
        command: &'static str,
        node_budget: u64,
    ) -> Option<(String, tsume_solver::negatives::FinalizeOptions)> {
        self.emit_negatives.clone().map(|path| {
            (
                path,
                tsume_solver::negatives::FinalizeOptions {
                    cap: NEGATIVES_PER_SOURCE,
                    node_budget,
                    command,
                },
            )
        })
    }
}

// owner 2026-10-17.
/// `--emit-budget-outs` ([`tsume_solver::reduce::budget_outs_begin`]):
/// every reducer check whose final answer ran out of its budget, per input,
/// written to a side file.  Off by default; the main output, the records and
/// `--emit-negatives` are byte-identical with it on or off.
#[derive(Args, Clone, Debug)]
pub(crate) struct BudgetOutsArgs {
    /// Write one JSONL line per input, in input order: its `sourceId` and
    /// `canonicalHash`, `budgetOutChecks` (the reducer checks whose final
    /// answer on the last rung carried `solver_budget_exhausted`,
    /// `incomplete_response_graph` or `minimum_length_not_proven`) and one
    /// entry per such check: stage, removal, diagram, budget, nodes, reasons,
    /// thread mode (`serial`, or `parallel` with `--prober-threads` > 1) and
    /// final outcome (always `still-out`; `rerun` is always null).
    // Always still-out since 2026-10-27, when the one-thread re-run went.
    #[arg(long)]
    pub(crate) emit_budget_outs: Option<String>,
}

// owner 2026-10-12; docs/catalog/INGEST.md
// §6, tools/catalog/record.py, tools/catalog/ingest.py.
/// `--emit-record`: one side record of every diagram the publishing gate
/// judged, written to a side file in input order.  Off by default; the main
/// output is byte-identical with it on or off ([`tsume_solver::catalog_record`]).
#[derive(Args, Clone, Debug)]
pub(crate) struct RecordArgs {
    /// Write a side record of every judged diagram (verdict, main line,
    /// solver and rules versions) to this JSONL file, in input order.
    #[arg(long)]
    pub(crate) emit_record: Option<String>,
    /// Write the records of status `unknown` (the gate ran out of budget,
    /// with or without a target length: its reasons are only
    /// `solver_budget_exhausted` / `incomplete_response_graph`) to this JSONL
    /// file instead of the `--emit-record` file, in input order.  Without it
    /// they stay in the records' file.  A gate whose prober or construction
    /// ran out of budget lands here too.
    // 2026-10-27, for the escalation queue.  Since 1.4.0 (owner 2026-11-05)
    // the prober / construction budget-outs too: the one-thread full-width
    // search no longer solves them again on the same budget.
    #[arg(long)]
    pub(crate) emit_unresolved: Option<String>,
    /// The binary's id, `S-<7-hex commit>[tag]` (e.g. `S-dd32a41`): the record's
    /// `solveVersion` is `<id>/<rules version>/<gate node budget>`.
    /// Defaults to `S-<the commit the binary was built from>` (`+dirty` when
    /// the crate's files differed from it; the record's `solverBuild`); required
    /// only for a build that does not know its commit (`solverBuild`
    /// `unknown`).  The tags `+x` and `+pdfpn` are appended either way.
    #[arg(long)]
    pub(crate) record_solver_id: Option<String>,
    // docs/catalog/CATALOG_ORIGINS.md §3.4.
    /// The record's `producedBy`: who or what made the diagrams.  Required
    /// with `--emit-record`.
    // producer.producedBy.  An input record's extra.catalogProducer object
    // overrides it (and the route, the generation, interesting, rankerId) per
    // record.
    #[arg(long)]
    pub(crate) record_produced_by: Option<String>,
    /// The record's `route`.  `extend`, `distill` and `reduce` default to their
    /// own name; `solve` needs it.
    #[arg(long, value_parser = tsume_solver::catalog_record::ROUTES)]
    pub(crate) record_route: Option<String>,
    /// The record's `generation` (0 when not given).
    #[arg(long)]
    pub(crate) record_generation: Option<u64>,
    /// `solve` only: the `reduce.version` of input records that carry a
    /// `reduction` (`D-v5/<rules version>/<reduce node budget>`).  Without it
    /// their reduce status stays `unknown`.
    /// `reduce`, `extend` and `distill` write their own.
    #[arg(long)]
    pub(crate) record_reduce_version: Option<String>,
}

impl RecordArgs {
    /// `true` when any of the options was given.
    pub(crate) fn given(&self) -> bool {
        self.emit_record.is_some()
            || self.emit_unresolved.is_some()
            || self.record_solver_id.is_some()
            || self.record_produced_by.is_some()
            || self.record_route.is_some()
            || self.record_reduce_version.is_some()
            || self.record_generation.is_some()
    }

    /// The side files and the record context, or `None` when the feature is
    /// off.  Turns the gate's fact collection on.  `other_outputs`: the
    /// command's other output files, which the side files must not be.
    /// `reduce_version`: the command's own rule D version, for a command that
    /// reduces (the records then carry the certificate and the cost of their
    /// reduction, [`RecordContext::certify`]).
    pub(crate) fn setup(
        &self,
        command: &str,
        default_route: Option<&str>,
        reduce_version: Option<String>,
        other_outputs: &[Option<&str>],
    ) -> Result<Option<(RecordFiles, RecordContext)>> {
        let Some(path) = self.emit_record.clone() else {
            if self.given() {
                bail!("{command}: the --record-* and --emit-unresolved options need --emit-record <path>");
            }
            return Ok(None);
        };
        let key = output_key(&path);
        if other_outputs
            .iter()
            .flatten()
            .any(|other| output_key(other) == key)
        {
            bail!("{command}: --emit-record {path} is also another output of the command");
        }
        if let Some(unresolved) = self.emit_unresolved.as_deref() {
            let unresolved_key = output_key(unresolved);
            if unresolved_key == key
                || other_outputs
                    .iter()
                    .flatten()
                    .any(|other| output_key(other) == unresolved_key)
            {
                bail!("{command}: --emit-unresolved {unresolved} is also another output of the command");
            }
        }
        let certify = reduce_version.is_some();
        let mut solver_id = match self.record_solver_id.clone() {
            Some(id) => id,
            None => tsume_solver::record_clock::default_solver_id().with_context(|| {
                format!(
                    "this build does not know its commit (solverBuild {}): \
                     --emit-record needs --record-solver-id S-<commit>[tag]",
                    tsume_solver::record_clock::SOLVER_BUILD
                )
            })?,
        };
        if !catalog_record::valid_solver_id(&solver_id) {
            bail!("--record-solver-id must be S-<7 hex digits>[A-Za-z0-9+._-]*, got {solver_id}");
        }
        if EXPERIMENTAL.load(std::sync::atomic::Ordering::Relaxed) {
            solver_id.push_str(EXPERIMENTAL_TAG);
        }
        let produced_by = self
            .record_produced_by
            .clone()
            .filter(|label| !label.is_empty())
            .context("--emit-record needs --record-produced-by <label>")?;
        let route = self
            .record_route
            .clone()
            .or_else(|| default_route.map(str::to_string))
            .with_context(|| format!("{command} --emit-record needs --record-route"))?;
        if let Some(version) = self.record_reduce_version.as_deref() {
            if !catalog_record::valid_reduce_version(version) {
                bail!("--record-reduce-version must be D-v5/<pipeline>/<budget>, got {version}");
            }
        }
        let reduce_version = match (reduce_version, self.record_reduce_version.clone()) {
            (Some(_), Some(_)) => {
                bail!("{command} writes its own reduce version; drop --record-reduce-version")
            }
            (own, given) => own.or(given),
        };
        catalog_record::set_capture(true);
        Ok(Some((
            RecordFiles {
                records: path,
                unresolved: self.emit_unresolved.clone(),
            },
            RecordContext {
                solver_id,
                produced_by,
                route,
                generation: self.record_generation.unwrap_or(0),
                reduce_version,
                certify,
            },
        )))
    }
}

/// `--rule-b-unbounded-first`'s values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum FirstArg {
    Off,
    Before,
    After,
    Only,
}

#[derive(Args, Clone, Copy)]
pub(crate) struct PositionParallel {
    /// The exact search's transposition table: `exact` (default) or
    /// `compact` (opt-in): 22 bytes per node
    // compact: owner instruction 2026-10-15.
    /// (128-bit key, id, verdict) and no search graph, the solution region
    /// rebuilt by a second pass; the output is identical.
    #[arg(long, default_value = "exact", value_parser = parse_table_mode)]
    pub(crate) table: TableMode,
    /// Threads per "mate within b?" question of the classical df-pn prober
    /// (the solver's prefilter, construction and `stats.nodesProof`): the
    /// prober asked and `P - 1` helper threads of its own run a parallel
    /// df-pn with virtual proof numbers over one lock-free shared
    /// transposition table.  `1` (default) is the one-thread prober.
    // Opt-in since 2026-10-16 (docs/experiments/par-dfpn/README.md); 1 is
    // byte-identical to before.
    /// With `P > 1` every resolved verdict (status, reasons, mate length,
    /// solution, main line) is the one-thread prober's; what may differ is
    /// the prober node counts (`stats.nodes` and `stats.nodesProof` count
    /// every thread's expansions) and whether a budget suffices; a search
    /// that runs out stays a budget-out (never re-run on one thread; the
    /// reducers climb `--reduce-budget-ladder` on the same threads).  The
    /// `--emit-record` records carry the tag `+pdfpn` after the solver id.
    /// `T / P` records run at a time (`--threads T`).
    #[arg(long, default_value_t = 1)]
    pub(crate) prober_threads: usize,
    /// Rule B's longer alternatives: a check other than the correct moves at
    /// a main-line attack node (not the final move) that forces mate within
    /// this many plies of the diagram is yozume; one whose question runs out
    /// of budget leaves the diagram unresolved (`rule_b_budget_exhausted`).
    /// Another value than the default changes verdicts, and `--emit-record`
    /// records then carry `+bd<N>` after the solver id.
    // PIPELINE_VERSION 0.18.0, owner 2026-11-26 (rule B follows the
    // convention); the cap counts from the diagram since 2026-11-27.
    #[arg(long, default_value_t = tsume_solver::rule_b_deep::RULE_B_DEEP_CAP)]
    pub(crate) rule_b_deep_cap: u32,
    /// Rule B's bounded variant, for the TypeScript parity checks and
    /// measurements only: a longer-alternative check refuted up to
    /// `--rule-b-deep-cap` clears the check.  By default such a check is asked
    /// of the unbounded prover, and one it does not prove never mate leaves
    /// the diagram unresolved.  Changes verdicts: `--emit-record` records
    /// carry `+bb`.
    // owner 2026-11-28 (Codex review r3): the bounded variant (the rule until
    // then) becomes a stamped test/diff-only mode, which the catalogue ingest
    // refuses without --allow-rule-b-variant.
    #[arg(long)]
    pub(crate) rule_b_bounded: bool,
    /// Accepted and ignored: the strict reading is the default
    /// (`--rule-b-bounded` is the other one).
    // The default since 2026-11-28.
    #[arg(long, hide = true)]
    #[allow(dead_code)]
    pub(crate) rule_b_strict: bool,
    /// Tests only: replaces the unbounded prover's ladder by one rung of plain
    /// search with hand dominance on this many nodes.  Changes verdicts: the
    /// records carry `+ub<N>`.
    // Added 2026-11-28 so a test can reach an unresolved check (the default
    // ladder settles the small diagrams); the ingest refuses `+ub<N>`.
    #[arg(long, hide = true)]
    pub(crate) rule_b_unbounded_budget: Option<u64>,
    /// Rule B's unbounded ladder: the rungs of 20M nodes and more (D20, F20,
    /// C20, C50) are asked split into independent single-thread jobs (a
    /// frontier of defender replies and every check, at least 64 jobs and 4
    /// a thread) on a work-stealing pool that the record workers join when
    /// their queue is empty (the tail of a batch), so a heavy question takes
    /// the idle cores.  Each job's answer is its own prover's; the never-mate
    /// is the union of the jobs' closed sets and the frontier, its `nm2`
    /// verified as one prover's.  The verdicts are the split's (the same at
    /// any `--threads` up to 16; a function of the position and budget), not
    /// the one-prover ladder's: records carry `+ubs` and `unbounded.split`.
    /// Off by default (the one-thread ladder, byte for byte).
    // Owner 2026-11-29 ("low rungs single-thread, high rungs multi-thread";
    // the speed-up of threads inside one prover is not linear, so the work
    // is split into independent jobs: reports/work/ubpar-1129/REPORT.md).
    #[arg(long)]
    pub(crate) rule_b_unbounded_split: bool,
    /// Rule B's unbounded ladder: the wrong checks of one diagram climb it at
    /// once, each check's ladder one single-thread task of the pool that the
    /// record workers join when their queue is empty (near-linear, and each
    /// check's answer deterministic), every prover on the one-thread
    /// ladder's table (under `--rule-b-unbounded-memory-gb`).  The record is
    /// the check-by-check ladder's byte for byte (the checks after the first
    /// certified mate dropped); records carry `+ubp`.  The bounded
    /// questions before the ladder (step 2, the deep question's probe and its
    /// 10M/50M ladder) are tasks of the same pool, one a check, applied in
    /// the record's order (the record is byte-identical to the serial one).
    /// Implied by `--rule-b-unbounded-split`.  Off by default.
    // Round 2, 2026-11-29.
    #[arg(long)]
    pub(crate) rule_b_unbounded_parallel: bool,
    /// With `--rule-b-unbounded-split`: the jobs share their closed sets (v2,
    /// round 2): a job's set that leans on no open frontier position is
    /// published when it ends (`WriteOK`, the Lean model's `ParShare`), the
    /// others at the round's barrier once what they lean on is published; the
    /// jobs read the published positions as never mate (and, under hand
    /// dominance, their weaker hands).  Every answer is still the composed,
    /// verified `nm2` / `m1`; which questions end unknown may change with the
    /// threads (timing), a certified verdict never.  Records carry `+ubsh`.
    // Owner 2026-11-29 (only the unknown set may vary with the threads).
    #[arg(long)]
    pub(crate) rule_b_unbounded_split_share: bool,
    /// Rule B's unbounded provers alive at once (one a check's ladder, each
    /// counted at its table cap or its mode's last rung, whichever is less,
    /// at 175 bytes an entry: 3.5 GB for the 20M-node modes, 4.9 GB for the
    /// combined prover, 1.2 GB for the split's pilots) stay within this many
    /// GB; a ladder waits
    /// for room before each mode.  Scheduling only: no answer depends on it.  A split
    /// question's jobs (at most one a thread, about 0.3 GB each) and the
    /// classical prober's tables come on top.  0: no bound.
    /// Default: the physical memory available when the run starts (in a
    /// Linux container, at most the cgroup's room) less 5 GB and 0.5 GB a
    /// worker thread (`--threads`: the jobs and tables outside the bound), at
    /// most 5 GB a thread (a thread holds one prover at a time), at least
    /// 4 GB (`tsume_solver::sysmem::default_memory_gb`; 16 when the OS does
    /// not say).  A value given here wins.
    // Owner 2026-11-29 (bench200 peaked at 20.2 GB; the PC keeps 5 GB free);
    // the default from the machine the same day.
    #[arg(long)]
    pub(crate) rule_b_unbounded_memory_gb: Option<u64>,
    /// Each check's unbounded ladder spends at most this many nodes (over
    /// all its modes) in this run; a check it stops is unknown here, recorded
    /// `unbounded.cut: true` and written to `--rule-b-unbounded-cache-out` as
    /// cut, and a later stage reading that cache asks it again from the start
    /// on the whole ladder.  An answer within the cap is the whole ladder's.
    /// The provers' memory permits count the capped budgets, so more run at
    /// once.  For the first stage of a two-stage run.  Records carry
    /// `+ubcap<N>`.  0 (the default): off.
    // Owner 2026-11-29, round 4 ("long problems stop at stage 1 after a
    // while and go on in stage 2"; nodes, not time).
    #[arg(long, default_value_t = 0)]
    pub(crate) rule_b_unbounded_stage_cap: u64,
    /// The superior repetition in the unbounded ladder's plain mode (D2,
    /// D20): an attack position met on the search's path with the same board
    /// as an open ancestor and a strictly larger attacker's hand is the
    /// attacker's win on that path (the formal model's `PumpCycle.lean`,
    /// `LCert.sound`); its proofs are written only once the ancestor is
    /// proved, and a `Mate` is certified by an ordinary `m1` with the cycle
    /// unrolled until the defender cannot pay (else unknown).  The rule F
    /// modes (F20, C20, C50) do not use it.  Records carry `+ubpump`.  Off by
    /// default.
    // Owner 2026-11-29, round 5.
    #[arg(long)]
    pub(crate) rule_b_unbounded_pump: bool,
    /// The lazy interposition drops in every mode of the unbounded ladder: a
    /// defence node's drops on one square are expanded one piece at a time
    /// (pawn, knight, lance, silver, bishop, rook, gold), the next once the
    /// one before it is mate; moves and the king's escapes from the start;
    /// the node mate only when every drop is expanded and mate.  The same
    /// verdicts and certificates, other nodes.  `=2` (version 2, the
    /// default): a defence node's pn also counts each drop not yet expanded
    /// as 1; records carry `+uld2`.  `=1` (or the flag alone): version 1, the
    /// pn of the expanded children only; records carry `+uld`.  `=0`: off (no
    /// tag).
    // Owner 2026-11-29 (after KomoringHeights v0.5.0's description); version
    // 2 the same day; version 2 the default the same day (「切り替えなさい」).
    #[arg(long, num_args = 0..=1, default_value_t = tsume_solver::rule_b_deep::LAZY_DROPS_DEFAULT,
          default_missing_value = "1", require_equals = true,
          value_parser = clap::value_parser!(u8).range(0..=2))]
    pub(crate) rule_b_unbounded_lazy_drops: u8,
    /// The lazy promotions in every mode of the unbounded ladder: a bishop's,
    /// rook's or pawn's move that may promote or not is expanded promoting
    /// first, the move without promotion once the promotion is decided (a
    /// delay, never a cut).  Silver, knight and lance both ways from the
    /// start.  The same verdicts and certificates, other nodes.  `=1` (the
    /// bare flag): the defender's moves (after the promotion is mate) and the
    /// attacker's checks (after the promoting check is not), records `+ulp`;
    /// `=2` (the default): the defender's moves only, `+ulpd`; `=0` or
    /// `--no-rule-b-unbounded-lazy-promo`: off (no tag).  The later of the
    /// two flags wins.
    // Owner 2026-11-29, round 6; the default the same day;
    // version 2 the default in round 8 (2026-11-30: the attacker's delay hid
    // mates).
    #[arg(long, num_args = 0..=1, default_value_t = tsume_solver::rule_b_deep::LAZY_PROMO_DEFAULT,
          default_missing_value = "1", require_equals = true,
          value_parser = clap::value_parser!(u8).range(0..=2),
          overrides_with = "no_rule_b_unbounded_lazy_promo")]
    pub(crate) rule_b_unbounded_lazy_promo: u8,
    /// Turns `--rule-b-unbounded-lazy-promo` off.
    #[arg(long, overrides_with = "rule_b_unbounded_lazy_promo")]
    pub(crate) no_rule_b_unbounded_lazy_promo: bool,
    /// With a lazy delay on, ties between children go to the eager order's
    /// first, so a deferred move expanded late is chosen as without the delay
    /// (records `+ult`).  On by default; this turns it off (round 7's lazy
    /// search: the late move loses every tie).
    // Round 8, 2026-11-30.
    #[arg(long)]
    pub(crate) no_rule_b_unbounded_lazy_ties: bool,
    /// With a lazy delay on, a group's next deferred move is expanded also
    /// once the search below its latest child, still open, has gone this many
    /// plies deep, counted from the node that defers (the deepest path depth
    /// of this prover's own descents through that child, over its visits;
    /// records `+ulfd<N>`).  10 by default; 0 off.
    // The owner's depth trigger, round 8, 2026-11-30.
    #[arg(long, default_value_t = tsume_solver::rule_b_deep::LAZY_FALLBACK_DEFAULT.depth)]
    pub(crate) rule_b_unbounded_lazy_fallback_depth: u32,
    /// With a lazy delay on, a group's next deferred move is expanded also
    /// once its latest child, still open, has a pn (at an attack node) or a
    /// dn (at a defence node) of at least this (records `+ulfp<N>`).  0 (the
    /// default): off.
    // Round 8, 2026-11-30.
    #[arg(long, default_value_t = tsume_solver::rule_b_deep::LAZY_FALLBACK_DEFAULT.pn)]
    pub(crate) rule_b_unbounded_lazy_fallback_pn: u32,
    /// The strict reading: each wrong check left for the bounded "mate
    /// within the cap" questions is first asked of the plain unbounded prover
    /// with hand dominance on 10,000 nodes, `before`
    /// the small probe or `after` it (before the 10M/50M ladder).  A certified
    /// never mate settles the check, a certified mate within the cap is the
    /// bounded mate (its line and length walked as before), anything else
    /// goes on as without it.  Verdicts are the same; which check is named
    /// the mate and the settled checks' `gateKind` / `boundedAt` may differ
    /// (records `+ubfb<N>` / `+ubfa<N>`).  `before` was the default of round 9
    /// (bench200 at 8 threads, 6 GB, the round-8 ladder otherwise:
    /// CPU 10,323 -> 7,174 s on the 105 sound and unknown rows, the same
    /// verdicts, named checks, `matePly` and lines); `off` is round 8.
    /// `only` (ubfast): the pass in place of every bounded
    /// question (no small probe, no 10M/50M ladder): a certified mate
    /// settles the check at any length (its line walked when its proof ends
    /// within the cap), the checks left open go to the unbounded ladder
    /// alone (records `+ubfo<N>`).  `only` is the default since ubfast
    /// (bench200 A-B-A at 16 threads, 24 GB: weighted CPU 7.6 ->
    /// 4.5 s a row, the same verdicts); `before` is round 9.
    // Round 9 and ubfast, 2026-11-30.
    // One flag a feature (owner 2026-11-30): the budget is
    // `UNBOUNDED_FIRST_NODES`; tests set others with
    // `set_unbounded_first_for_tests`.
    #[arg(long, value_enum, default_value_t = FirstArg::Only)]
    pub(crate) rule_b_unbounded_first: FirstArg,
    /// Rule B's unbounded ladder by mode across the checks of a diagram:
    /// every open check through one mode's rungs before any goes on to the
    /// next, the first certified mate stopping them all (the checks left are
    /// recorded `unbounded.skipped: "decided"`).  The verdict is the
    /// check-by-check ladder's; the record's entries and the cost differ:
    /// records carry `+ubr`.  Off by default.
    #[arg(long)]
    pub(crate) rule_b_unbounded_rung_major: bool,
    /// Rule B's external oracle (the KomoringHeights re-judge): the path of
    /// a KomoringHeights fork binary with
    /// `tsume-batch` (JSON lines on stdin / stdout, one process a solver
    /// thread, one thread and a cleared table a question; never linked).
    /// Under `--rule-b-unbounded-first only` (the default), every wrong check
    /// the first pass leaves open is asked of it in the record's order: a
    /// mate is re-proved by our classical prober within the oracle's length
    /// (then yozume; taken as it is when the re-proof runs out, our unbounded
    /// ladder when it refutes), a no-mate is taken as never mate without a
    /// proof (both sampled for an audit by our ladder,
    /// `--rule-b-oracle-audit`), an
    /// unknown stays unresolved (the next stage), an error or a defender with
    /// more than 100 replies goes to our ladder.  Needs
    /// `--rule-b-oracle-id`; records carry `+kh<id>n<nodes>h<MB>f<rulef>a<per mille>`
    /// and `ruleBWrongChecks` version 8.  Off by default.
    // owner 2026-11-30 (docs/experiments/rejudge-kh/README.md).
    #[arg(long, value_parser = leak_str)]
    pub(crate) rule_b_oracle: Option<&'static str>,
    /// The oracle's build id (the fork's commit, `[0-9A-Za-z]+`), written into
    /// the solver id.
    #[arg(long, value_parser = parse_oracle_id)]
    pub(crate) rule_b_oracle_id: Option<&'static str>,
    /// The oracle's node budget a question.
    #[arg(long, default_value_t = tsume_solver::rule_b_oracle::ORACLE_NODES_DEFAULT)]
    pub(crate) rule_b_oracle_nodes: u64,
    /// The oracle's hash (MB) a process (one process a solver thread).
    #[arg(long, default_value_t = tsume_solver::rule_b_oracle::ORACLE_HASH_MB_DEFAULT)]
    pub(crate) rule_b_oracle_hash: u64,
    /// The oracle's futile-interposition mode (KomoringHeights' `rulef`): 0
    /// (off, the default: fewer nodes on bench200's open checks) or 2 (the F2
    /// drops: mate lengths nearer ours).  The verdicts are the same; the nodes
    /// differ.  A certificate is always asked with 0.
    #[arg(long, default_value_t = tsume_solver::rule_b_oracle::ORACLE_RULE_F_DEFAULT,
          value_parser = parse_oracle_rulef)]
    pub(crate) rule_b_oracle_rulef: u8,
    /// Per mille of the oracle's no-mates, and of its mates taken as they
    /// are, asked again of our whole unbounded ladder (deterministic, from
    /// the position after the check); the opposite answer there is a
    /// disagreement (`oracle.audit: "disagree"`).
    #[arg(long, default_value_t = tsume_solver::rule_b_oracle::AUDIT_PER_MILLE_DEFAULT,
          value_parser = clap::value_parser!(u32).range(0..=1000))]
    pub(crate) rule_b_oracle_audit: u32,
    /// The oracle's search threads a question (KomoringHeights' `Threads`,
    /// one table shared): the third stage's large re-asks.
    /// Above 1 its node counts, and which question runs out, vary from run
    /// to run (its verdicts are sound; ours are re-proved as at 1); its
    /// certificates are asked again on a one-thread process.  Written into
    /// the solver id (`t<N>`) when not 1.
    // owner 2026-12-01.
    #[arg(long, default_value_t = 1,
          value_parser = clap::value_parser!(u32).range(1..=256))]
    pub(crate) rule_b_oracle_threads: u32,
    /// Experimental.  The oracle's m1 certificate questions: the builder's step limit
    /// (KH's `certSteps`, fork eaed3eea; its default 1M stops long proofs at
    /// "step limit").  With `--rule-b-oracle-cert-nodes`; both or neither.
    /// Written into the solver id (`s<N>c<M>`) when set.
    #[arg(long, requires = "rule_b_oracle_cert_nodes",
          value_parser = clap::value_parser!(u64).range(1..))]
    pub(crate) rule_b_oracle_cert_steps: Option<u64>,
    /// Experimental.  The oracle's m1 certificate questions: the builder's extra search
    /// nodes (KH's `certNodes`, default 10M).  With `--rule-b-oracle-cert-steps`.
    #[arg(long, requires = "rule_b_oracle_cert_steps",
          value_parser = clap::value_parser!(u64).range(1..))]
    pub(crate) rule_b_oracle_cert_nodes: Option<u64>,
    /// A wall-clock limit (seconds) on each oracle question, an operational
    /// guard only (KH once ran past its node limit with a tiny hash): past
    /// it the engine is killed and restarted and the question is
    /// `unknown` (`oracle.watchdog`), never a mate or a no-mate.  In the
    /// solver id (`w<N>`) only when not the default.
    #[arg(long, default_value_t = tsume_solver::rule_b_oracle::WATCHDOG_SECS_DEFAULT,
          value_parser = clap::value_parser!(u64).range(1..))]
    pub(crate) rule_b_oracle_watchdog_secs: u64,
    /// Phase 2 of the yozume list: a row settled as yozume goes on asking
    /// the main line's remaining checks (the first pass, then the oracle);
    /// the oracle's mates are unverified (`deep: "oracleMate"`, the list's
    /// `evidence: "kh"`) except the list's first 10, re-proved by our
    /// bounded prover.  Verdicts are unchanged.  Needs `--rule-b-oracle`;
    /// records carry `+enum`.
    // owner 2026-12-01, docs/catalog/YOZUME_LIST.md.
    #[arg(long)]
    pub(crate) rule_b_enumerate: bool,
    /// `--rule-b-enumerate`: the oracle's node budget a question of the
    /// enumeration (after the deciding yozume; `--rule-b-oracle-nodes` stays
    /// the budget of the questions that decide).  In the solver id
    /// (`+enumo<N>r<M>`).
    #[arg(long, default_value_t = tsume_solver::rule_b_deep::ENUMERATE_ORACLE_NODES,
          value_parser = clap::value_parser!(u64).range(1..))]
    pub(crate) rule_b_enumerate_oracle_nodes: u64,
    /// `--rule-b-enumerate`: the node budget of each re-proof of the list's
    /// first 10 oracle mates by our bounded prover.  In the solver id.
    #[arg(long, default_value_t = tsume_solver::rule_b_deep::ENUMERATE_REPROOF_NODES,
          value_parser = clap::value_parser!(u64).range(1..))]
    pub(crate) rule_b_enumerate_reproof_nodes: u64,
    /// Writes, beside `ruleBWrongChecks`, the proof tree (a mate) or the
    /// refutation tree (no mate within the cap) of every wrong check rule B
    /// asked about, as `extra.ruleBProofTrees` (and `--emit-record`'s
    /// `judgement.rejudge.ruleBProofTrees`).  Measurement only: verdicts and
    /// every other byte are unchanged.  Off by default.
    // Owner 2026-11-27 ("3はオプションで入れましょう").
    #[arg(long)]
    pub(crate) rule_b_emit_proof_trees: bool,
    /// Writes the uchifuzume (pawn-drop mate) routes of every solved diagram
    /// as `extra.uchifuzume` (and `--emit-record`'s
    /// `judgement.rejudge.uchifuzume`): over the solution tree, the attacker
    /// turns where a pawn drop would mate, the defender replies before them,
    /// the other checks that would mate within the plies left if a mating pawn
    /// drop were legal, and the non-promotions of the main line that avoid
    /// one, each marked when it is on the main line; and the main line's own
    /// scan (`mainLine`: its pawn-drop-mate turns and the non-promotions that
    /// avoid uchifuzume, with their gaps).  The record also gets the routes'
    /// cost, `judgement.uchifuzumeCpuMs`.  Measurement only: verdicts and
    /// every other byte are unchanged.  Off by default.
    // Owner 2026-11-28 (the full re-judge's uchifuzume flag, kinds, gap; the
    // re-judge fills the features in one pass, no separate backfill).
    #[arg(long)]
    pub(crate) emit_uchifuzume: bool,
    /// The node cap of one tree of `--rule-b-emit-proof-trees`; a tree cut
    /// there says `"truncated": true`.
    #[arg(long, default_value_t = tsume_solver::rule_b_trees::PROOF_TREE_NODES)]
    pub(crate) rule_b_proof_tree_nodes: u32,
    /// The ordered writer's window: at most N records read but not yet
    /// written (`schedule::Schedule::in_flight`).  0 (default) is
    /// 32 × the record workers.  A slow record at the head stops the reading
    /// once the window is full and the other workers idle; a larger window
    /// keeps them busy at the cost of the buffered rows (a 16-thread `solve`
    /// on light inputs used 45-78 % of its threads).  The output bytes never
    /// depend on it.
    // 2026-12-01, measured on the cloud boxes.
    #[arg(long, default_value_t = 0)]
    pub(crate) in_flight_rows: usize,
}

/// A flag's text kept for the run (`PositionParallel` is `Copy`).
fn leak_str(text: &str) -> std::result::Result<&'static str, String> {
    if text.is_empty() {
        return Err("empty".into());
    }
    Ok(Box::leak(text.to_string().into_boxed_str()))
}

/// `--rule-b-oracle-rulef`: 0 or 2.
fn parse_oracle_rulef(text: &str) -> std::result::Result<u8, String> {
    match text {
        "0" => Ok(0),
        "2" => Ok(2),
        _ => Err(format!("expected 0 or 2, got {text:?}")),
    }
}

/// `--rule-b-oracle-id`: ASCII letters and digits only (it goes into the
/// solver id, whose `+`, `/` and `-` are separators).
fn parse_oracle_id(text: &str) -> std::result::Result<&'static str, String> {
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return Err(format!("expected [0-9A-Za-z]+, got {text:?}"));
    }
    leak_str(text)
}

pub(crate) fn parse_table_mode(text: &str) -> std::result::Result<TableMode, String> {
    TableMode::parse(text).ok_or_else(|| format!("expected exact or compact, got {text}"))
}

impl PositionParallel {
    /// `--rule-b-unbounded-lazy-promo` in effect: on unless
    /// `--no-rule-b-unbounded-lazy-promo` came last.
    pub(crate) fn lazy_promo(&self) -> u8 {
        if self.no_rule_b_unbounded_lazy_promo {
            0
        } else {
            self.rule_b_unbounded_lazy_promo
        }
    }

    /// Whether a lazy delay is on (the ties' and the fallback's tags).
    fn lazy_on(&self) -> bool {
        self.rule_b_unbounded_lazy_drops > 0 || self.lazy_promo() > 0
    }

    /// `--rule-b-unbounded-lazy-fallback-*`.
    pub(crate) fn lazy_fallback(&self) -> tsume_solver::cdfpn::unbounded::LazyFallback {
        tsume_solver::cdfpn::unbounded::LazyFallback {
            pn: self.rule_b_unbounded_lazy_fallback_pn,
            nodes: 0,
            depth: self.rule_b_unbounded_lazy_fallback_depth,
        }
    }

    /// `--rule-b-unbounded-memory-gb`, else the machine's default on
    /// `threads` worker threads ([`tsume_solver::sysmem::default_memory_gb`]),
    /// derived once a process (the memory available drops as the workers
    /// build their tables; the first worker's reading is every worker's).
    pub(crate) fn unbounded_memory_gb(&self, threads: usize) -> u64 {
        static DERIVED: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        self.rule_b_unbounded_memory_gb.unwrap_or_else(|| {
            let available = *DERIVED.get_or_init(tsume_solver::sysmem::available_bytes);
            tsume_solver::sysmem::default_memory_gb(available, threads)
        })
    }

    /// `--rule-b-unbounded-first` (its budget [`UNBOUNDED_FIRST_NODES`]).
    ///
    /// [`UNBOUNDED_FIRST_NODES`]: tsume_solver::rule_b_deep::UNBOUNDED_FIRST_NODES
    pub(crate) fn unbounded_first(&self) -> (tsume_solver::rule_b_deep::FirstPass, u64) {
        use tsume_solver::rule_b_deep::FirstPass;
        let pass = match self.rule_b_unbounded_first {
            FirstArg::Off => FirstPass::Off,
            FirstArg::Before => FirstPass::Before,
            FirstArg::After => FirstPass::After,
            FirstArg::Only => FirstPass::Only,
        };
        (pass, tsume_solver::rule_b_deep::UNBOUNDED_FIRST_NODES)
    }

    /// One record at a time on one thread (`validate`, which runs no search).
    pub(crate) const SINGLE: Self = Self {
        table: TableMode::Exact,
        prober_threads: 1,
        rule_b_deep_cap: tsume_solver::rule_b_deep::RULE_B_DEEP_CAP,
        rule_b_bounded: false,
        rule_b_strict: false,
        rule_b_unbounded_budget: None,
        rule_b_unbounded_split: false,
        rule_b_unbounded_split_share: false,
        rule_b_unbounded_parallel: false,
        rule_b_unbounded_memory_gb: None,
        rule_b_unbounded_stage_cap: 0,
        rule_b_unbounded_pump: false,
        rule_b_unbounded_lazy_drops: tsume_solver::rule_b_deep::LAZY_DROPS_DEFAULT,
        rule_b_unbounded_lazy_promo: tsume_solver::rule_b_deep::LAZY_PROMO_DEFAULT,
        no_rule_b_unbounded_lazy_promo: false,
        no_rule_b_unbounded_lazy_ties: false,
        rule_b_unbounded_lazy_fallback_depth: tsume_solver::rule_b_deep::LAZY_FALLBACK_DEFAULT
            .depth,
        rule_b_unbounded_lazy_fallback_pn: tsume_solver::rule_b_deep::LAZY_FALLBACK_DEFAULT.pn,
        rule_b_unbounded_first: FirstArg::Off,
        rule_b_unbounded_rung_major: false,
        rule_b_oracle: None,
        rule_b_oracle_id: None,
        rule_b_oracle_nodes: tsume_solver::rule_b_oracle::ORACLE_NODES_DEFAULT,
        rule_b_oracle_hash: tsume_solver::rule_b_oracle::ORACLE_HASH_MB_DEFAULT,
        rule_b_oracle_rulef: tsume_solver::rule_b_oracle::ORACLE_RULE_F_DEFAULT,
        rule_b_oracle_audit: tsume_solver::rule_b_oracle::AUDIT_PER_MILLE_DEFAULT,
        rule_b_oracle_threads: 1,
        rule_b_oracle_cert_steps: None,
        rule_b_oracle_cert_nodes: None,
        rule_b_oracle_watchdog_secs: tsume_solver::rule_b_oracle::WATCHDOG_SECS_DEFAULT,
        rule_b_enumerate: false,
        rule_b_enumerate_oracle_nodes: tsume_solver::rule_b_deep::ENUMERATE_ORACLE_NODES,
        rule_b_enumerate_reproof_nodes: tsume_solver::rule_b_deep::ENUMERATE_REPROOF_NODES,
        rule_b_emit_proof_trees: false,
        emit_uchifuzume: false,
        rule_b_proof_tree_nodes: tsume_solver::rule_b_trees::PROOF_TREE_NODES,
        in_flight_rows: 0,
    };

    /// The cap rule B's deep question uses: `--rule-b-deep-cap`, or, when the
    /// flag is left at its default, [`RULE_B_TEST_CAP_ENV`] (test suites of
    /// other rules only; a run with it is tagged `+bd<N>` like the flag).
    pub(crate) fn rule_b_deep_cap(self) -> u32 {
        if self.rule_b_deep_cap != tsume_solver::rule_b_deep::RULE_B_DEEP_CAP {
            return self.rule_b_deep_cap;
        }
        rule_b_test_cap().unwrap_or(self.rule_b_deep_cap)
    }

    /// The bounded variant: `--rule-b-bounded`, or [`RULE_B_TEST_CAP_ENV`]
    /// when it is in force (the flag `--rule-b-deep-cap` left at its default):
    /// the test suites of other rules run rule B bounded at their cap.
    pub(crate) fn rule_b_bounded(self) -> bool {
        self.rule_b_bounded
            || (self.rule_b_deep_cap == tsume_solver::rule_b_deep::RULE_B_DEEP_CAP
                && rule_b_test_cap().is_some())
    }

    /// The `--emit-record` records' solver id: `+pdfpn` appended with a parallel
    /// prober (counts and budget-outs may vary with the threads, verdicts do
    /// not), so the run stays visible in every record's `solveVersion`
    /// (`S-<commit>[tag]/<pipeline>/<budget>`).
    // `+par` (the position pool, removed 2026-10-27) and `+pbu` (fcd5851) are
    // no longer written; readers still accept them.
    pub(crate) fn tag_records(
        self,
        records: Option<(RecordFiles, RecordContext)>,
    ) -> Option<(RecordFiles, RecordContext)> {
        records.map(|(path, mut ctx)| {
            if self.prober_threads > 1 {
                ctx.solver_id.push_str(PDFPN_TAG);
            }
            let cap = self.rule_b_deep_cap();
            if cap != tsume_solver::rule_b_deep::RULE_B_DEEP_CAP {
                ctx.solver_id.push_str(&format!("+bd{cap}"));
            }
            if self.rule_b_bounded() {
                ctx.solver_id.push_str(BOUNDED_TAG);
            }
            if tsume_solver::reduce::share_facts() {
                // `TSUME_PROBER_SHARE_FACTS=1`, a measurement.
                ctx.solver_id.push_str("+sf");
            }
            if self.rule_b_unbounded_split && !self.rule_b_bounded() {
                ctx.solver_id.push_str(SPLIT_TAG);
                if self.rule_b_unbounded_split_share {
                    ctx.solver_id.push_str(SHARE_TAG);
                }
            } else if self.rule_b_unbounded_parallel && !self.rule_b_bounded() {
                ctx.solver_id.push_str(PARALLEL_TAG);
            }
            if self.rule_b_unbounded_rung_major && !self.rule_b_bounded() {
                ctx.solver_id.push_str(RUNG_MAJOR_TAG);
            }
            if self.rule_b_unbounded_pump && !self.rule_b_bounded() {
                ctx.solver_id.push_str("+ubpump");
            }
            // The lazy flags keep their tags on by default too (2026-11-29):
            // the rows of the eager search (before the switch, or `=0` /
            // `--no-...`) stay told apart by the tag's absence.
            match self.rule_b_unbounded_lazy_drops {
                v @ 1.. if !self.rule_b_bounded() => {
                    ctx.solver_id.push_str("+uld");
                    if v > 1 {
                        ctx.solver_id.push_str(&v.to_string());
                    }
                }
                _ => {}
            }
            match self.lazy_promo() {
                0 => {}
                _ if self.rule_b_bounded() => {}
                1 => ctx.solver_id.push_str("+ulp"),
                _ => ctx.solver_id.push_str("+ulpd"),
            }
            // Round 8 (2026-11-30): the ties and the fallback, with a delay.
            if self.lazy_on() && !self.rule_b_bounded() {
                if !self.no_rule_b_unbounded_lazy_ties {
                    ctx.solver_id.push_str("+ult");
                }
                let f = self.lazy_fallback();
                if f.depth > 0 {
                    ctx.solver_id.push_str(&format!("+ulfd{}", f.depth));
                }
                if f.pn > 0 {
                    ctx.solver_id.push_str(&format!("+ulfp{}", f.pn));
                }
            }
            // Round 9 (2026-11-30): the unbounded-first pass.  Not
            // `+ub<digits>`.
            match self.unbounded_first() {
                _ if self.rule_b_bounded() => {}
                (tsume_solver::rule_b_deep::FirstPass::Before, n) => {
                    ctx.solver_id.push_str(&format!("+ubfb{n}"))
                }
                (tsume_solver::rule_b_deep::FirstPass::After, n) => {
                    ctx.solver_id.push_str(&format!("+ubfa{n}"))
                }
                (tsume_solver::rule_b_deep::FirstPass::Only, n) => {
                    ctx.solver_id.push_str(&format!("+ubfo{n}"))
                }
                _ => {}
            }
            if self.rule_b_unbounded_stage_cap > 0 && !self.rule_b_bounded() {
                // Not `+ub<digits>` (`RULE_B_VARIANT_RE`): the answers within
                // the cap are the whole ladder's.
                ctx.solver_id
                    .push_str(&format!("+ubcap{}", self.rule_b_unbounded_stage_cap));
            }
            if let Some(oracle) = self.oracle() {
                ctx.solver_id.push_str(&oracle.tag());
                if self.rule_b_enumerate {
                    ctx.solver_id.push_str(&format!(
                        "+enumo{}r{}",
                        self.rule_b_enumerate_oracle_nodes, self.rule_b_enumerate_reproof_nodes
                    ));
                }
            }
            if let Some(nodes) = self.rule_b_unbounded_budget {
                ctx.solver_id.push_str(&format!("+ub{nodes}"));
            } else if let Some(cap) = tsume_solver::rule_b_deep::unbounded_test_cap() {
                // The test cap of the unbounded ladder: only the strict
                // reading asks the unbounded prover.
                if !self.rule_b_bounded() {
                    ctx.solver_id.push_str(&format!("+uc{cap}"));
                }
            }
            (path, ctx)
        })
    }

    /// Refuses (exit 2) what these options cannot run: the leaf search off
    /// (`TSUME_CDFPN_LEAF=0`, the diff checks only) runs on one prober thread
    /// (1.0.0: the parallel loop always keeps its children's numbers).
    /// [`run`] calls it before a command opens any output (Codex review of
    /// 1.0.0 R1: refused later, `--emit-record` and the other side files were
    /// already truncated).
    /// `--rule-b-oracle` and its options (`None`: off, or the bounded
    /// variant, which asks no unbounded question).
    pub(crate) fn oracle(&self) -> Option<tsume_solver::rule_b_oracle::OracleConfig> {
        let path = self.rule_b_oracle?;
        if self.rule_b_bounded() {
            return None;
        }
        Some(tsume_solver::rule_b_oracle::OracleConfig {
            path: path.to_string(),
            id: self.rule_b_oracle_id.unwrap_or("unknown").to_string(),
            nodes: self.rule_b_oracle_nodes.max(1),
            hash_mb: self.rule_b_oracle_hash.max(1),
            rule_f: self.rule_b_oracle_rulef,
            audit_per_mille: self.rule_b_oracle_audit,
            threads: self.rule_b_oracle_threads.max(1),
            cert_limits: self
                .rule_b_oracle_cert_steps
                .zip(self.rule_b_oracle_cert_nodes),
            watchdog_ms: self.rule_b_oracle_watchdog_secs.saturating_mul(1000),
        })
    }

    pub(crate) fn refuse_unsupported(self) {
        if self.rule_b_enumerate && self.rule_b_oracle.is_none() {
            eprintln!("tsume-solver: --rule-b-enumerate needs --rule-b-oracle");
            std::process::exit(2);
        }
        if self.rule_b_oracle.is_some() {
            if self.rule_b_oracle_id.is_none() {
                eprintln!("tsume-solver: --rule-b-oracle needs --rule-b-oracle-id (the engine's build, for the solver id)");
                std::process::exit(2);
            }
            if self.unbounded_first().0 != tsume_solver::rule_b_deep::FirstPass::Only {
                eprintln!("tsume-solver: --rule-b-oracle runs under --rule-b-unbounded-first only (the default)");
                std::process::exit(2);
            }
        }
        if self.prober_threads > 1 && !tsume_solver::cdfpn::leaf_search() {
            eprintln!("tsume-solver: TSUME_CDFPN_LEAF=0 (tests only) runs on one prober thread; drop --prober-threads");
            std::process::exit(2);
        }
    }

    /// `reduce --jobs`: the given value (at least 1).  With
    /// `--prober-threads P > 1` it is 1 (each check's prober already runs
    /// on `P` threads; `K` workers would each hold a prober of `P` threads
    /// and its tables), and a larger `--jobs` is refused.
    pub(crate) fn reduce_jobs(self, jobs: usize) -> usize {
        if self.prober_threads > 1 {
            if jobs > 1 {
                eprintln!(
                    "tsume-solver: --jobs > 1 cannot be combined with --prober-threads > 1                      (every worker would run a prober of that many threads); use --jobs 1"
                );
                std::process::exit(2);
            }
            return 1;
        }
        jobs.max(1)
    }

    /// Threads one record holds: the prober's (`T / this` records run at a
    /// time).
    pub(crate) fn threads_per_record(self) -> usize {
        self.prober_threads.max(1)
    }

    /// Sets up `--prober-threads` for every prober built from now on
    /// ([`ClassicalProber::configured`]): called by [`PositionParallel::solver`]
    /// and by the `cdfpn` probe engine, which builds no solver.
    pub(crate) fn configure_prober(self) {
        tsume_solver::cdfpn::set_prober_threads(
            self.prober_threads,
            tsume_solver::cdfpn::PAR_TABLE_BITS,
        );
        tsume_solver::rule_b_deep::set_deep_cap(self.rule_b_deep_cap());
        tsume_solver::rule_b_deep::set_strict(!self.rule_b_bounded());
        tsume_solver::rule_b_deep::set_unbounded_budget(self.rule_b_unbounded_budget);
        tsume_solver::rule_b_deep::set_rung_major(self.rule_b_unbounded_rung_major);
        tsume_solver::cdfpn::unbounded::split::set_share(self.rule_b_unbounded_split_share);
        tsume_solver::rule_b_deep::set_unbounded_memory_gb(
            self.unbounded_memory_gb(tsume_solver::rule_b_deep::run_threads()),
        );
        tsume_solver::rule_b_deep::set_stage_cap(self.rule_b_unbounded_stage_cap);
        tsume_solver::rule_b_deep::set_pump(self.rule_b_unbounded_pump);
        tsume_solver::rule_b_deep::set_lazy_drops(self.rule_b_unbounded_lazy_drops);
        tsume_solver::rule_b_deep::set_lazy_promo(self.lazy_promo());
        tsume_solver::rule_b_deep::set_lazy_ties(!self.no_rule_b_unbounded_lazy_ties);
        tsume_solver::rule_b_deep::set_lazy_fallback(self.lazy_fallback());
        let (pass, nodes) = self.unbounded_first();
        tsume_solver::rule_b_deep::set_unbounded_first(pass, nodes);
        tsume_solver::rule_b_oracle::set_oracle(self.oracle());
        tsume_solver::rule_b_deep::set_enumerate(self.rule_b_enumerate && self.oracle().is_some());
        tsume_solver::rule_b_deep::set_enumerate_budgets(
            self.rule_b_enumerate_oracle_nodes,
            self.rule_b_enumerate_reproof_nodes,
        );
        tsume_solver::uchifuzume::set_emit(self.emit_uchifuzume);
        tsume_solver::rule_b_trees::set_trees(if self.rule_b_emit_proof_trees {
            self.rule_b_proof_tree_nodes.max(1)
        } else {
            0
        });
    }

    /// A solver with these options.
    pub(crate) fn solver(self) -> Solver {
        self.configure_prober();
        let mut solver = Solver::new();
        solver.set_table(self.table);
        solver
    }
}

/// The solver-id tag of a run with `--prober-threads` > 1: the prober node
/// counts (`stats.nodes` of a `nodesKind: "prober"` solution and
/// `stats.nodesProof`) count every thread's expansions and whether a budget
/// suffices may depend on the threads; verdicts never.
pub(crate) const PDFPN_TAG: &str = "+pdfpn";

// The solver-id tag of `--rule-b-unbounded-split` (rule B's expensive
// unbounded rungs asked split into jobs: other verdicts than the one-prover
// ladder's where a budget runs out, certified all the same).  Not one of
// the catalogue's refused rule-B variants (`tools/catalog/record.py`
// `RULE_B_VARIANT_RE` takes `+ub<digits>` only).
pub(crate) const SPLIT_TAG: &str = "+ubs";

/// The solver-id tag of `--rule-b-unbounded-split-share` (after `+ubs`):
/// `+ubsh`, which `RULE_B_VARIANT_RE` does not take either.
pub(crate) const SHARE_TAG: &str = "h";

/// The solver-id tag of `--rule-b-unbounded-parallel` (without the split).
pub(crate) const PARALLEL_TAG: &str = "+ubp";

/// The solver-id tag of `--rule-b-unbounded-rung-major`.
pub(crate) const RUNG_MAJOR_TAG: &str = "+ubr";

/// Test-only: the default of `--rule-b-deep-cap` for the test suites of other
/// rules, so that the gates they call do not pay rule B's deep question (`1`:
/// only the alternative mates within the gate's own bound count, the graph's
/// own; the cap is at least 1).  An explicit `--rule-b-deep-cap` wins.  Real
/// runs leave it unset; the records carry `+bd<N>` when it is set.
pub(crate) const RULE_B_TEST_CAP_ENV: &str = "TSUME_RULE_B_DEEP_CAP_FOR_TESTS";

/// The solver id's tag of rule B's bounded variant (`--rule-b-bounded`, or
/// [`RULE_B_TEST_CAP_ENV`]).
pub(crate) const BOUNDED_TAG: &str = "+bb";

/// The cap [`RULE_B_TEST_CAP_ENV`] sets (at least 1), if it is set to one
/// ([`parse_rule_b_test_cap`]).
pub(crate) fn rule_b_test_cap() -> Option<u32> {
    std::env::var(RULE_B_TEST_CAP_ENV)
        .ok()
        .and_then(|text| parse_rule_b_test_cap(&text))
}

/// The value of [`RULE_B_TEST_CAP_ENV`], read exactly as the TypeScript
/// solver reads it: ASCII whitespace around it is ignored; then it must be
/// ASCII digits only (no sign, no point, no exponent, no `0x`) of at most
/// `u32::MAX`, and `0` reads as 1.  Anything else -- empty, `"1.0"`, `"abc"`,
/// `"-1"`, `"+5"`, too large -- is `None`: the default cap
/// ([`tsume_solver::rule_b_deep::RULE_B_DEEP_CAP`], 45) and no `+bd<N>` tag.
pub(crate) fn parse_rule_b_test_cap(text: &str) -> Option<u32> {
    let text = text.trim_matches(|c: char| c.is_ascii_whitespace());
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    text.parse::<u32>().ok().map(|cap| cap.max(1))
}

#[cfg(test)]
mod rule_b_test_cap_tests {
    use super::parse_rule_b_test_cap;

    /// The same table as the TypeScript solver's test of this variable.
    #[test]
    fn the_test_cap_variable_parses_as_in_typescript() {
        let cases: [(&str, Option<u32>); 16] = [
            ("", None),
            ("   ", None),
            ("1.0", None),
            ("abc", None),
            ("-1", None),
            ("+5", None),
            ("1e1", None),
            ("0x10", None),
            ("4294967296", None),
            ("5abc", None),
            ("0", Some(1)),
            ("1", Some(1)),
            (" 7 ", Some(7)),
            ("\t9\n", Some(9)),
            ("045", Some(45)),
            ("4294967295", Some(4294967295)),
        ];
        for (text, want) in cases {
            assert_eq!(parse_rule_b_test_cap(text), want, "{text:?}");
        }
    }
}

/// For the commands without `--rule-b-deep-cap` (`extend`, `distill`): applies
/// [`RULE_B_TEST_CAP_ENV`] to every gate from now on, bounded, and tags the
/// records (`+bd<N>` when it differs from the default, and `+bb`), as the
/// flags do elsewhere.
pub(crate) fn apply_rule_b_test_cap(
    records: Option<(RecordFiles, RecordContext)>,
) -> Option<(RecordFiles, RecordContext)> {
    let Some(cap) = rule_b_test_cap() else {
        return records;
    };
    tsume_solver::rule_b_deep::set_deep_cap(cap);
    tsume_solver::rule_b_deep::set_strict(false);
    records.map(|(path, mut ctx)| {
        if cap != tsume_solver::rule_b_deep::RULE_B_DEEP_CAP {
            ctx.solver_id.push_str(&format!("+bd{cap}"));
        }
        ctx.solver_id.push_str(BOUNDED_TAG);
        (path, ctx)
    })
}

#[derive(Args, Clone, Copy)]
pub(crate) struct Parallel {
    /// Worker threads.  Defaults to every logical core; 0 means the same thing.
    /// Output order never depends on this.
    #[arg(long, default_value_t = default_threads())]
    pub(crate) threads: usize,
}

/// Logical cores, the default worker count for every parallel command.
///
/// `available_parallelism` already honours the cgroup/affinity limits a container
/// or `start /affinity` imposes, so it is the right default rather than the raw
/// core count.  It falls back to 1 on the platforms that cannot report it.
pub(crate) fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |value| value.get())
}

/// Parses `MIN..MAX`, `MIN..=MAX` or a single number.
pub(crate) fn parse_ply_range(text: &str) -> Result<(u32, u32)> {
    let text = text.trim();
    let (low, high) = match text.split_once("..") {
        None => (text, text),
        Some((low, high)) => (low, high.trim_start_matches('=')),
    };
    let low: u32 = low.trim().parse().context("--plies expects integers")?;
    let high: u32 = if high.trim().is_empty() {
        low
    } else {
        high.trim().parse().context("--plies expects integers")?
    };
    if low > high {
        bail!("--plies MIN must not exceed MAX");
    }
    Ok((low, high))
}

// docs/experiments/solver-cli-audit/README.md §5.
/// The CLI surface snapshot:
/// every subcommand's every option -- name, value or flag, default, possible
/// values, hidden -- as one deterministic line each, compared with
/// `tests/fixtures/cli-surface.txt`.  Adding, removing or re-defaulting an
/// option fails this test until the fixture (and the audit's tables) follow:
/// `TSUME_UPDATE_CLI_SURFACE=1 cargo test --release --bin tsume-solver cli_surface`
/// rewrites it.
/// `--keep-squares`: [`tsume_solver::reduce::KeepSquares::parse`].
fn parse_keep_squares(
    spelled: &str,
) -> std::result::Result<tsume_solver::reduce::KeepSquares, String> {
    tsume_solver::reduce::KeepSquares::parse(spelled)
        .ok_or_else(|| format!("not a list of squares 0-87: {spelled:?}"))
}

#[cfg(test)]
mod cli_surface {
    use clap::CommandFactory;

    fn surface() -> String {
        let mut out = String::new();
        let mut command = super::Cli::command();
        command.build();
        for sub in command.get_subcommands() {
            let name = sub.get_name();
            if sub.is_hide_set() {
                out.push_str(&format!("{name} (hidden)\n"));
            } else {
                out.push_str(&format!("{name}\n"));
            }
            for arg in sub.get_arguments() {
                let id = arg.get_id().as_str();
                if id == "help" || id == "version" {
                    continue;
                }
                let label = match arg.get_long() {
                    Some(long) => format!("--{long}"),
                    None => format!("<{id}>"),
                };
                let takes_value = arg.get_action().takes_values() || arg.get_long().is_none();
                let mut line = format!("  {label} {}", if takes_value { "value" } else { "flag" });
                let defaults: Vec<String> = arg
                    .get_default_values()
                    .iter()
                    .map(|value| value.to_string_lossy().into_owned())
                    .collect();
                if !defaults.is_empty() && takes_value {
                    // The worker count follows the machine.
                    let shown = if id == "threads" {
                        "<logical cores>".to_string()
                    } else {
                        defaults.join(",")
                    };
                    line.push_str(&format!(" default={shown}"));
                }
                let values: Vec<String> = arg
                    .get_possible_values()
                    .iter()
                    .map(|value| value.get_name().to_string())
                    .collect();
                if !values.is_empty() && takes_value {
                    line.push_str(&format!(" values={}", values.join("|")));
                }
                if arg.is_required_set() {
                    line.push_str(" required");
                }
                if arg.is_hide_set() {
                    line.push_str(" hidden");
                }
                // Old spellings kept as hidden aliases (stage 4, 2026-10-22).
                if let Some(aliases) = arg.get_all_aliases() {
                    for alias in aliases {
                        line.push_str(&format!(" alias=--{alias}"));
                    }
                }
                out.push_str(&line);
                out.push('\n');
            }
        }
        out
    }

    #[test]
    fn cli_surface_matches_the_fixture() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/cli-surface.txt"
        );
        let actual = surface();
        if std::env::var_os("TSUME_UPDATE_CLI_SURFACE").is_some() {
            std::fs::write(path, &actual).expect("write the fixture");
            return;
        }
        let expected = std::fs::read_to_string(path)
            .expect("tests/fixtures/cli-surface.txt (TSUME_UPDATE_CLI_SURFACE=1 writes it)")
            .replace("\r\n", "\n");
        assert!(
            actual == expected,
            "the CLI surface changed; update the CLI notes and \
             rewrite the fixture with TSUME_UPDATE_CLI_SURFACE=1:\n{actual}"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::PositionParallel;
    use clap::Parser;

    #[derive(Parser)]
    struct Probe {
        #[command(flatten)]
        p: PositionParallel,
    }

    fn parse(args: &[&str]) -> PositionParallel {
        let mut argv = vec!["probe"];
        argv.extend_from_slice(args);
        Probe::try_parse_from(argv).unwrap().p
    }

    /// `--rule-b-unbounded-memory-gb` given wins over the machine's default;
    /// without it, the default is `sysmem::default_memory_gb` of what the OS
    /// reports.
    #[test]
    fn an_explicit_memory_bound_wins_over_the_machines_default() {
        for threads in [1, 16, 128] {
            assert_eq!(
                parse(&["--rule-b-unbounded-memory-gb", "7"]).unbounded_memory_gb(threads),
                7
            );
            assert_eq!(
                parse(&["--rule-b-unbounded-memory-gb", "0"]).unbounded_memory_gb(threads),
                0
            );
            // An explicit bound above what the threads hold is kept.
            assert_eq!(
                parse(&["--rule-b-unbounded-memory-gb", "900"]).unbounded_memory_gb(threads),
                900
            );
        }
        let none = parse(&[]);
        assert_eq!(none.rule_b_unbounded_memory_gb, None);
        for threads in [1, 16, 128] {
            let gb = none.unbounded_memory_gb(threads);
            assert!(gb >= tsume_solver::sysmem::MIN_GB, "{gb}");
            let most = threads as u64 * tsume_solver::sysmem::PROVER_MAX_GB;
            assert!(
                gb <= most.max(tsume_solver::sysmem::MIN_GB),
                "{threads}: {gb}"
            );
        }
    }

    /// The lazy flags' defaults (v2 + promotions) and the ways to
    /// turn each off.
    #[test]
    fn the_lazy_flags_default_on_and_turn_off() {
        let d = parse(&[]);
        assert_eq!((d.rule_b_unbounded_lazy_drops, d.lazy_promo()), (2, 2));
        assert!(!d.no_rule_b_unbounded_lazy_ties);
        let f = d.lazy_fallback();
        assert_eq!((f.pn, f.nodes, f.depth), (0, 0, 10));
        for (args, drops) in [
            (&["--rule-b-unbounded-lazy-drops=0"][..], 0),
            (&["--rule-b-unbounded-lazy-drops"][..], 1),
            (&["--rule-b-unbounded-lazy-drops=2"][..], 2),
        ] {
            assert_eq!(parse(args).rule_b_unbounded_lazy_drops, drops, "{args:?}");
        }
        assert!(Probe::try_parse_from(["probe", "--rule-b-unbounded-lazy-drops=3"]).is_err());
        for (args, promo) in [
            (&["--no-rule-b-unbounded-lazy-promo"][..], 0),
            (&["--rule-b-unbounded-lazy-promo"][..], 1),
            (&["--rule-b-unbounded-lazy-promo=0"][..], 0),
            (&["--rule-b-unbounded-lazy-promo=2"][..], 2),
            // The later of the two flags wins.
            (
                &[
                    "--no-rule-b-unbounded-lazy-promo",
                    "--rule-b-unbounded-lazy-promo",
                ][..],
                1,
            ),
            (
                &[
                    "--rule-b-unbounded-lazy-promo=1",
                    "--no-rule-b-unbounded-lazy-promo",
                ][..],
                0,
            ),
        ] {
            assert_eq!(parse(args).lazy_promo(), promo, "{args:?}");
        }
        assert!(Probe::try_parse_from(["probe", "--rule-b-unbounded-lazy-promo=3"]).is_err());
        assert!(parse(&["--no-rule-b-unbounded-lazy-ties"]).no_rule_b_unbounded_lazy_ties);
        let f = parse(&[
            "--rule-b-unbounded-lazy-fallback-depth",
            "0",
            "--rule-b-unbounded-lazy-fallback-pn",
            "4",
        ])
        .lazy_fallback();
        assert_eq!((f.pn, f.depth), (4, 0));
    }
}
