//! Rule B's **external oracle** (owner 2026-11-30, the KomoringHeights
//! re-judge): the wrong checks the unbounded-first pass leaves open are asked
//! of an outside never-mate / mate engine, KomoringHeights' `tsume-batch`
//! (our GPLv3 fork; its protocol is in the fork's `docs/tsume/README.md`), run as
//! a **separate process** that speaks JSON lines on stdin / stdout.  No code
//! of the engine is linked or copied: this module only writes questions and
//! reads answers (the licence boundary).
//!
//! # What the oracle decides (`crate::rule_b_deep`, `--rule-b-oracle`)
//!
//! * `mate` (its `mateLen` N, plies from the position after the check): our
//!   classical prober first tries to prove "mate within N" (all defender
//!   replies, our rule F; a mate under the plain rules within N is one within
//!   N under rule F too); that proof makes the check yozume.  A re-proof that
//!   runs out of budget takes the engine's mate as it is (`reproof: "kh"`,
//!   `RECORD_VERSION` 10, owner 2026-12-01; audited by sample like a
//!   `nomate`); one that refutes it sends the check to our unbounded ladder,
//!   as a check without the oracle.  The experimental `m1` path asks the
//!   engine for a certificate instead (`--rule-b-oracle-cert-*`).
//! * `nomate`: accepted as never mate (owner 2026-11-30: certificates are not
//!   required for this output).  A deterministic sample
//!   ([`audit_sampled`], about [`AUDIT_PER_MILLE_DEFAULT`] per mille, from the
//!   position after the check) is asked of our unbounded ladder too; a
//!   certified mate there is a disagreement, the check turns yozume and the
//!   record says `audit: "disagree"` (the catalogue's ingest refuses it).
//! * `unknown` (the node budget ran out): the check is unresolved (the next
//!   stage asks it again on a larger budget).
//! * `error` (a node with more moves than the engine's array, a dead
//!   process, a malformed answer) and positions whose defender has more than
//!   [`MAX_REPLIES`] replies (never asked): our own provers, as without the
//!   oracle.
//!
//! One engine process a solver thread (thread-local, started on first use,
//! ended when the thread ends: the engine stops at the end of its input),
//! one thread inside it, its table cleared for every question (the engine's
//! batch mode), the exact node limit: an answer is a function of the
//! position, the budget and the engine's build.  The records carry the
//! engine's id, budget, hash and `rulef` in the solver id
//! (`+kh<id>n<nodes>h<MB>f<rulef>a<per mille>`).

use std::cell::RefCell;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde_json::{json, Value};

use crate::position::Position;

/// A defender with more replies than this is never asked (KomoringHeights
/// 1.1.0 generated moves into a 110-element array; the fork refuses a node
/// with more as an error, owner 2026-11-30: ask our prover instead).
pub const MAX_REPLIES: usize = 100;

/// The oracle's default node budget a question (stage 1, owner 2026-11-30).
pub const ORACLE_NODES_DEFAULT: u64 = 20_000_000;

/// The oracle's default hash (MB) a process.
pub const ORACLE_HASH_MB_DEFAULT: u64 = 256;

/// The engine's default futile-interposition mode (`rulef`).
// 0, not the F2 mode: on bench200's open checks 2 was slower (e68f 6i5i:
// no mate in 7.2M nodes with 0, unknown at 20M with 2; 5e29 4h4g: mate in
// 8.4M with 0, 14.8M with 2), and our re-proof needs only an upper bound.
pub const ORACLE_RULE_F_DEFAULT: u8 = 0;

/// `--rule-b-oracle-watchdog-secs`'s default: a question's wall-clock
/// limit (an operational guard only, 2026-12-01: KH once ran past its node
/// limit with a tiny hash).  Past it the process is killed and restarted and
/// the question is `unknown` (`oracle.watchdog`), never a mate or a no-mate.
pub const WATCHDOG_SECS_DEFAULT: u64 = 1_800;

/// The questions the watchdog cut, in this process.
static WATCHDOGS: AtomicU64 = AtomicU64::new(0);

/// The questions the watchdog cut so far in this process (said at the end
/// of `solve`).
pub fn watchdogs() -> u64 {
    WATCHDOGS.load(Ordering::Relaxed)
}

/// The audit's default rate (per mille of the oracle's `nomate` answers).
pub const AUDIT_PER_MILLE_DEFAULT: u32 = 10;

/// The oracle in force (`--rule-b-oracle` and its options).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OracleConfig {
    /// The engine's binary.
    pub path: String,
    /// The engine's build id (the fork's commit), for the solver id.
    pub id: String,
    pub nodes: u64,
    pub hash_mb: u64,
    /// The engine's futile-interposition mode (`rulef`: 0 off, 2 the F2
    /// drops; [`ORACLE_RULE_F_DEFAULT`]).  The verdicts are the same either
    /// way; with 2 a mate's length is tighter (nearer ours), and some
    /// no-mates take many more nodes.
    pub rule_f: u8,
    pub audit_per_mille: u32,
    /// The engine's search threads a question (`threads=N`, one shared
    /// table; `--rule-b-oracle-threads`, default 1).  Above 1 the engine's
    /// node counts and its budget-outs vary from run to run (its verdicts do
    /// not: they are its parallel search's, and ours are re-proved as at 1),
    /// and it builds no certificate: [`ask_certified`] asks a one-thread
    /// process of its own.
    pub threads: u32,
    /// The certificate questions' limits (`--rule-b-oracle-cert-steps` /
    /// `--rule-b-oracle-cert-nodes`, KH's per-question `certSteps` /
    /// `certNodes`, fork eaed3eea): (the m1 builder's steps, its extra search
    /// nodes); `None`: the engine's defaults (1M steps, 10M nodes), which
    /// stop the 66-ply m1 of bench200's e68f G*4h at "step limit".
    pub cert_limits: Option<(u64, u64)>,
    /// A question's wall-clock limit in milliseconds
    /// (`--rule-b-oracle-watchdog-secs`, [`WATCHDOG_SECS_DEFAULT`]).
    pub watchdog_ms: u64,
}

impl OracleConfig {
    /// Whether a mate our bounded re-proof did not reach is proved by the
    /// engine's `m1` (checked by us) before it counts: only with
    /// `--rule-b-oracle-cert-steps` / `--rule-b-oracle-cert-nodes` (owner
    /// 2026-12-01: certificates are not needed in production; the default
    /// takes the engine's mate, [`crate::rule_b_deep::Reproof::Kh`]).
    pub fn certify(&self) -> bool {
        self.cert_limits.is_some()
    }
}

impl OracleConfig {
    /// The solver id's tag: `+kh<id>n<nodes>h<MB>f<rulef>a<per mille>`, and
    /// `t<threads>` when not 1.
    pub fn tag(&self) -> String {
        let mut tag = format!(
            "+kh{}n{}h{}f{}a{}",
            self.id, self.nodes, self.hash_mb, self.rule_f, self.audit_per_mille
        );
        if self.threads != 1 {
            tag.push_str(&format!("t{}", self.threads));
        }
        if let Some((steps, nodes)) = self.cert_limits {
            tag.push_str(&format!("s{steps}c{nodes}"));
        }
        // An operational guard: named only when not the default.
        if self.watchdog_ms != WATCHDOG_SECS_DEFAULT * 1000 {
            tag.push_str(&format!("w{}", self.watchdog_ms / 1000));
        }
        tag
    }

    /// `extra.ruleBWrongChecks.oracle`.
    pub fn to_json(&self) -> Value {
        json!({
            "engine": "komoringHeights",
            "id": self.id,
            "nodes": self.nodes,
            "hashMb": self.hash_mb,
            "ruleF": self.rule_f,
            "auditPerMille": self.audit_per_mille,
            "threads": self.threads,
            "certSteps": self.cert_limits.map(|l| l.0),
            "certNodes": self.cert_limits.map(|l| l.1),
        })
    }
}

/// What the oracle said of one position.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// A mate from the asked position: `len` plies (`mateLen`, only when the
    /// engine's PV reaches the mate: fork bcc59596) and its `pv` (USI, maybe
    /// cut short: [`Answer::pv_complete`]).
    Mate {
        len: Option<u32>,
        pv: Vec<String>,
    },
    NoMate,
    Unknown,
    /// No answer: the reason.
    Error(String),
}

impl Verdict {
    pub fn as_str(&self) -> &'static str {
        match self {
            Verdict::Mate { .. } => "mate",
            Verdict::NoMate => "nomate",
            Verdict::Unknown => "unknown",
            Verdict::Error(_) => "error",
        }
    }
}

/// One answer: the verdict and the engine's search nodes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Answer {
    pub verdict: Verdict,
    pub nodes: u64,
    /// Asked with a certificate ([`ask_certified`]): the engine's `m1` / `nm2`
    /// in TSUME's format (`crate::cdfpn::unbounded::verify_certificate`
    /// checks it), when it built one.
    pub certificate: Option<String>,
    /// The engine's `pvComplete` (fork bcc59596): whether its PV reaches the
    /// mate (`None`: not said, builds before it).
    pub pv_complete: Option<bool>,
    /// The engine's `depthCutoff` (fork bcc59596): its search cut some line
    /// at its depth limit.  A no-mate with it is no proof: read as `unknown`
    /// ([`parse_answer`]; the engine itself already answers so).
    pub depth_cutoff: bool,
    /// The question ran past the watchdog ([`OracleConfig::watchdog_ms`]):
    /// the process was killed, the verdict is [`Verdict::Unknown`].
    pub watchdog: bool,
    /// The engine's `ttFull` (fork 2f310445): entries it evicted because its
    /// table was full (`None`: none, the field omitted).  Measurement.
    pub tt_full: Option<u64>,
}

/// A stand-in oracle (tests): (the SFEN of the position, defender to move;
/// whether a certificate is asked) to the answer.
pub type FakeOracle = Arc<dyn Fn(&str, bool) -> Answer + Send + Sync>;

static CONFIG: Mutex<Option<OracleConfig>> = Mutex::new(None);

/// The engines' CPU over the run (milliseconds; measurement, [`oracle_cpu_ms`]).
static ORACLE_CPU_MS: AtomicU64 = AtomicU64::new(0);

/// The oracle engines' CPU so far in this process (milliseconds): it is also
/// charged to each record's `cpuMs`.
pub fn oracle_cpu_ms() -> u64 {
    ORACLE_CPU_MS.load(Ordering::Relaxed)
}

thread_local! {
    static PROCESS: RefCell<Option<Engine>> = const { RefCell::new(None) };
    /// With [`OracleConfig::threads`] > 1: the one-thread process that builds
    /// the certificates (started on the first [`ask_certified`]).
    static CERT_PROCESS: RefCell<Option<Engine>> = const { RefCell::new(None) };
    /// Tests: (the config, the fake) in place of the process-wide oracle.
    static FAKE: RefCell<Option<(OracleConfig, FakeOracle)>> = const { RefCell::new(None) };
}

/// Sets the oracle of every gate from now on (`None`: off).
pub fn set_oracle(config: Option<OracleConfig>) {
    *CONFIG.lock().unwrap() = config;
}

/// Tests only: a fake oracle on this thread (`None`: the process-wide one).
#[doc(hidden)]
pub fn set_fake_oracle_for_tests(fake: Option<(OracleConfig, FakeOracle)>) {
    FAKE.with(|cell| *cell.borrow_mut() = fake);
}

/// The oracle in force on this thread.
pub fn config() -> Option<OracleConfig> {
    FAKE.with(|cell| cell.borrow().as_ref().map(|(c, _)| c.clone()))
        .or_else(|| CONFIG.lock().unwrap().clone())
}

/// Whether the audit asks our prover about the oracle's `nomate` at
/// `sfen` (the position after the check): FNV-1a 64 of the SFEN, its value
/// mod 1000 below `per_mille`.  A function of the position alone.
pub fn audit_sampled(sfen: &str, per_mille: u32) -> bool {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in sfen.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    (h % 1000) < u64::from(per_mille)
}

/// Asks the oracle about `position` (the defender to move, in check).  Never
/// panics: a failure is [`Verdict::Error`].
pub fn ask(position: &Position) -> Answer {
    ask_with(position, false, None)
}

/// [`ask`] on `nodes` nodes in place of the configured budget (the
/// enumeration's, `--rule-b-enumerate-oracle-nodes`).
pub fn ask_nodes(position: &Position, nodes: u64) -> Answer {
    ask_with(position, false, Some(nodes))
}

thread_local! {
    /// Tests: the node budget of this thread's last question.
    static LAST_NODES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Tests only: the node budget this thread's last question was asked on
/// (the fake oracle's included).
#[doc(hidden)]
pub fn last_asked_nodes_for_tests() -> u64 {
    LAST_NODES.with(std::cell::Cell::get)
}

/// [`ask`] with a certificate: the engine searches again (its table cleared)
/// and builds the `m1` of its mate (or `nm2` of its no-mate), in TSUME's
/// format; we verify it ourselves (the KH-guided proof: the engine's checks,
/// every defender reply ours).  Always with `rulef` 0: the F2 mode's proof
/// skips futile drops, so its `m1` cannot be built (bench200's 5e29 4h4g:
/// "no proof" with 2, a 582 KB `m1` our checker accepts with 0).
pub fn ask_certified(position: &Position) -> Answer {
    ask_with(position, true, None)
}

fn error(reason: String) -> Answer {
    Answer {
        verdict: Verdict::Error(reason),
        nodes: 0,
        certificate: None,
        pv_complete: None,
        depth_cutoff: false,
        watchdog: false,
        tt_full: None,
    }
}

/// The answer of a question the watchdog cut.
fn watchdog_answer() -> Answer {
    Answer {
        verdict: Verdict::Unknown,
        watchdog: true,
        ..error(String::new())
    }
}

/// Says (loudly) and counts a question the watchdog cut.
fn watchdog_fired(sfen: &str, ms: u64) {
    WATCHDOGS.fetch_add(1, Ordering::Relaxed);
    eprintln!(
        "tsume-solver: RULE B ORACLE WATCHDOG: no answer in {} s at {sfen}; the engine was killed and restarted, the question is unknown",
        ms / 1000
    );
}

fn ask_with(position: &Position, cert: bool, nodes: Option<u64>) -> Answer {
    let sfen = crate::sfen::to_sfen(position);
    if let Some((config, watchdog_ms, fake)) = FAKE.with(|cell| {
        cell.borrow()
            .as_ref()
            .map(|(c, f)| (c.nodes, c.watchdog_ms, Arc::clone(f)))
    }) {
        LAST_NODES.with(|cell| cell.set(nodes.unwrap_or(config)));
        // The watchdog as for the engine (a fake that hangs is left to end).
        let (tx, rx) = std::sync::mpsc::channel();
        let question = sfen.clone();
        std::thread::spawn(move || {
            let _ = tx.send(fake(&question, cert));
        });
        return match rx.recv_timeout(std::time::Duration::from_millis(watchdog_ms.max(1))) {
            Ok(answer) => answer,
            Err(_) => {
                watchdog_fired(&sfen, watchdog_ms);
                watchdog_answer()
            }
        };
    }
    let Some(config) = CONFIG.lock().unwrap().clone() else {
        return error("no oracle".into());
    };
    let budget = nodes.unwrap_or(config.nodes).max(1);
    LAST_NODES.with(|cell| cell.set(budget));
    // The engine builds certificates on one thread only.
    let threads = if cert { 1 } else { config.threads };
    let process = if threads != config.threads {
        &CERT_PROCESS
    } else {
        &PROCESS
    };
    process.with(|cell| {
        let mut slot = cell.borrow_mut();
        // One retry on a fresh process (a crashed engine is restarted).
        for attempt in 0..2 {
            if slot.is_none() {
                match Engine::start(&config, threads) {
                    Ok(engine) => *slot = Some(engine),
                    Err(e) => return error(format!("start: {e}")),
                }
            }
            let engine = slot.as_mut().expect("started");
            let before = crate::cpu::child_cpu_seconds(&engine.child.lock().unwrap());
            let rule_f = if cert { 0 } else { config.rule_f };
            let limits = if cert { config.cert_limits } else { None };
            let got = engine.ask(&sfen, budget, rule_f, cert, limits, config.watchdog_ms);
            // The engine's CPU is this record's (`cpuMs`, `record_clock`).
            let after = crate::cpu::child_cpu_seconds(&engine.child.lock().unwrap());
            if let (Some(a), Some(b)) = (before, after) {
                crate::record_clock::charge(b - a);
                ORACLE_CPU_MS.fetch_add(((b - a) * 1000.0) as u64, Ordering::Relaxed);
            }
            match got {
                Ok(answer) if answer.watchdog => {
                    // The killed process is replaced on the next question.
                    *slot = None;
                    watchdog_fired(&sfen, config.watchdog_ms);
                    return answer;
                }
                Ok(answer) => return answer,
                Err(e) => {
                    *slot = None;
                    if attempt == 1 {
                        return error(format!("io: {e}"));
                    }
                }
            }
        }
        unreachable!()
    })
}

/// Parses one answer line of `tsume-batch`.
pub fn parse_answer(line: &str) -> Option<(u64, Answer)> {
    let v: Value = serde_json::from_str(line).ok()?;
    let id = v.get("id")?.as_u64()?;
    let nodes = v.get("nodes").and_then(Value::as_u64).unwrap_or(0);
    let depth_cutoff = v.get("depthCutoff").and_then(Value::as_bool) == Some(true);
    let pv_complete = v.get("pvComplete").and_then(Value::as_bool);
    let tt_full = v.get("ttFull").and_then(Value::as_u64).filter(|&n| n > 0);
    let verdict = match v.get("verdict")?.as_str()? {
        "mate" => {
            // Absent when the PV does not reach the mate (bcc59596).
            let len = match v.get("mateLen") {
                None | Some(Value::Null) => None,
                Some(n) => Some(u32::try_from(n.as_u64()?).ok()?),
            };
            let pv = v
                .get("pv")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|m| m.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            Verdict::Mate { len, pv }
        }
        // A no-mate cut at the engine's depth limit is no proof (the engine
        // answers `unknown` itself; said if it ever does not).
        "nomate" if depth_cutoff => {
            eprintln!(
                "tsume-solver: rule B oracle: a nomate with depthCutoff, read as unknown: {line}"
            );
            Verdict::Unknown
        }
        "nomate" => Verdict::NoMate,
        "unknown" => Verdict::Unknown,
        other => Verdict::Error(
            v.get("error")
                .and_then(Value::as_str)
                .unwrap_or(other)
                .to_string(),
        ),
    };
    let certificate = v
        .get("cert")
        .filter(|c| c.get("built").and_then(Value::as_bool) == Some(true))
        .and_then(|c| c.get("certificate"))
        .and_then(Value::as_str)
        .map(str::to_string);
    Some((
        id,
        Answer {
            verdict,
            nodes,
            certificate,
            pv_complete,
            depth_cutoff,
            watchdog: false,
            tt_full,
        },
    ))
}

/// Every engine process started, for [`shutdown`]: (the process, its input).
type Registered = (Arc<Mutex<Child>>, Arc<Mutex<Option<ChildStdin>>>);
static ENGINES: Mutex<Vec<Registered>> = Mutex::new(Vec::new());

/// How long an engine may take to end after its input closes, before it is
/// killed ([`close`]).
const EXIT_WAIT: std::time::Duration = std::time::Duration::from_secs(2);

/// Ends one engine: `end` and its input closed (the batch ends at the end of
/// its input), up to [`EXIT_WAIT`] for it to exit, then killed; reaped either
/// way (our own child only, never by name).
fn close(child: &Mutex<Child>, stdin: &Mutex<Option<ChildStdin>>) {
    if let Some(mut input) = stdin.lock().unwrap_or_else(|e| e.into_inner()).take() {
        let _ = writeln!(input, "end");
        let _ = input.flush();
    }
    let mut child = child.lock().unwrap_or_else(|e| e.into_inner());
    let start = std::time::Instant::now();
    while child.try_wait().ok().flatten().is_none() {
        if start.elapsed() >= EXIT_WAIT {
            let _ = child.kill();
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let _ = child.wait();
}

/// Ends every engine this process started (on every thread: the engines of
/// threads still alive, or of the main thread, whose thread-locals are not
/// dropped at exit).  The binary calls it when a command ends, on success and
/// on error ([`ShutdownGuard`] also on a panic).  Idempotent.
pub fn shutdown() {
    let engines: Vec<Registered> =
        std::mem::take(&mut *ENGINES.lock().unwrap_or_else(|e| e.into_inner()));
    for (child, stdin) in engines {
        close(&child, &stdin);
    }
}

/// Calls [`shutdown`] when dropped (a panic unwinding out of a command).
pub struct ShutdownGuard;

impl Drop for ShutdownGuard {
    fn drop(&mut self) {
        shutdown();
    }
}

/// Tests only: the engine processes started and not yet exited.
#[doc(hidden)]
pub fn live_engines_for_tests() -> usize {
    ENGINES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter(|(child, _)| {
            child
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .try_wait()
                .ok()
                .flatten()
                .is_none()
        })
        .count()
}

/// One engine process: its pipes and the next question's id.
struct Engine {
    /// Shared with the question's watchdog thread, which may kill it.
    child: Arc<Mutex<Child>>,
    /// Shared with [`shutdown`], which closes it at the process's end.
    stdin: Arc<Mutex<Option<ChildStdin>>>,
    stdout: BufReader<ChildStdout>,
    next: u64,
}

impl Engine {
    fn start(config: &OracleConfig, threads: u32) -> std::io::Result<Self> {
        let mut cmd = Command::new(&config.path);
        // `threads=` only above 1: at 1 the command is the one-thread
        // builds' (builds before c7ab453d take no such argument).
        let threads = if threads > 1 {
            format!("threads={threads} ")
        } else {
            String::new()
        };
        cmd.arg(format!(
            "tsume-batch {threads}hash={} nodes={} rulef={}",
            config.hash_mb, config.nodes, config.rule_f
        ))
        .arg(",")
        .arg("quit")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            // CREATE_NO_WINDOW; the priority class is the solver's.
            cmd.creation_flags(0x0800_0000);
        }
        let mut child = cmd.spawn()?;
        let stdin = Arc::new(Mutex::new(Some(child.stdin.take().expect("piped"))));
        let stdout = BufReader::new(child.stdout.take().expect("piped"));
        let child = Arc::new(Mutex::new(child));
        ENGINES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((Arc::clone(&child), Arc::clone(&stdin)));
        Ok(Self {
            child,
            stdin,
            stdout,
            next: 1,
        })
    }

    fn ask(
        &mut self,
        sfen: &str,
        nodes: u64,
        rule_f: u8,
        cert: bool,
        limits: Option<(u64, u64)>,
        watchdog_ms: u64,
    ) -> std::io::Result<Answer> {
        // The watchdog: past `watchdog_ms` without an answer, the process is
        // killed (its output ends, the read below returns) and the question
        // is `unknown`.
        let (cancel, wait) = std::sync::mpsc::channel::<()>();
        let fired = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let guard = {
            let child = Arc::clone(&self.child);
            let fired = Arc::clone(&fired);
            std::thread::spawn(move || {
                let limit = std::time::Duration::from_millis(watchdog_ms.max(1));
                if let Err(std::sync::mpsc::RecvTimeoutError::Timeout) = wait.recv_timeout(limit) {
                    fired.store(true, Ordering::Relaxed);
                    let _ = child.lock().unwrap().kill();
                }
            })
        };
        let got = self.ask_unguarded(sfen, nodes, rule_f, cert, limits);
        drop(cancel);
        let _ = guard.join();
        if fired.load(Ordering::Relaxed) {
            return Ok(watchdog_answer());
        }
        got
    }

    fn ask_unguarded(
        &mut self,
        sfen: &str,
        nodes: u64,
        rule_f: u8,
        cert: bool,
        limits: Option<(u64, u64)>,
    ) -> std::io::Result<Answer> {
        let id = self.next;
        self.next += 1;
        let mut question = json!({"id": id, "sfen": sfen, "nodes": nodes, "rulef": rule_f, "cert": u8::from(cert)});
        if let Some((steps, cert_nodes)) = limits {
            question["certSteps"] = json!(steps);
            question["certNodes"] = json!(cert_nodes);
        }
        {
            let mut stdin = self.stdin.lock().unwrap_or_else(|e| e.into_inner());
            let Some(stdin) = stdin.as_mut() else {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "the engine was shut down",
                ));
            };
            writeln!(stdin, "{question}")?;
            stdin.flush()?;
        }
        let mut line = String::new();
        loop {
            line.clear();
            if self.stdout.read_line(&mut line)? == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "the engine closed its output",
                ));
            }
            // Diagnostic lines (`info string ...`) are not answers.
            if !line.trim_start().starts_with('{') {
                continue;
            }
            match parse_answer(line.trim()) {
                Some((got, answer)) if got == id => return Ok(answer),
                Some(_) => continue,
                None => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("malformed answer: {}", line.trim()),
                    ))
                }
            }
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        // End of input ends the batch; the process is reaped (our own child
        // only, never by name).
        close(&self.child, &self.stdin);
    }
}
