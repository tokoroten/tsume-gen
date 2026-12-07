//! The split unbounded prover (owner 2026-11-29): one expensive "never
//! mate?" question cut into independent single-thread jobs, run on the
//! work-stealing pool ([`super::pool`]), and its answer certified as one
//! thread's is.
//!
//! # Why a split, not a shared table
//!
//! A never-mate answer must refute **every** check at every attack node of
//! its closed set: the attack nodes' children are mandatory work.  So the
//! question is cut along a **frontier**: from the root (the defence node
//! after the wrong check) one defender reply per defence node -- the one the
//! pilot (the mode's single-thread prover after its cheap rungs) finds most
//! promising -- and every check at every attack node, breadth first, until
//! the frontier holds [`target_jobs`] open attack positions.  Each is a
//! **job**: "is this attack position never mate?" for a fresh single-thread
//! prover of the mode, on a small table ([`JOB_TABLE_CAP`]).  Nothing is
//! shared between jobs, so they scale as independent work does.
//!
//! * A job's `NeverMate` comes with its own `nm2` closed set.
//! * A job's `Mate` is a failed speculation (the formal model's
//!   `Frontier.replan`): the defence node above it takes its next reply, a
//!   new job.  A defence node out of replies is mate, and so is the attack
//!   node above it (re-planned in turn); the root out of replies is mate.
//! * A job out of budget is asked again on a budget [`JOB_GROWTH`] times
//!   larger, fresh, in the next round, while the question's budget lasts;
//!   when few jobs are left open, the open ones are split further.
//!
//! Rounds are barriers: every job of a round is asked, then the answers are
//! taken **in the jobs' order**, so the frontier, every job's budget and the
//! verdict are a function of the position, the budget and [`target_jobs`],
//! never of which thread ran what or when (`Frontier.perm`).
//!
//! # The certificate
//!
//! `NeverMate`: the frontier's choices (each live defence node's reply) and
//! every live job's `nm2` choices, read back from the certificates, make one
//! choice per defence position; the union of the jobs' closed sets and the
//! frontier's attack nodes is closed (`Frontier.closed`, `Frontier.noMate`),
//! and the certificate walked from the root over those choices is handed out
//! only if [`super::verify_certificate`] accepts it.  `Mate`: the check of
//! each mated frontier attack node and the jobs' `m1` choices, walked depth
//! first from the root into an `m1`, verified the same way.  A walk or a
//! verification that fails is `Unknown`.

use std::cell::Cell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use super::pool::{self, Latch, Task};
use super::{
    certificate_choices, certificate_string, full_key, key, mate_certificate_plies,
    verify_certificate, FullKey, Key, Kind, NoMate, NoMateProver, Rules, CERTIFICATE_VERSION, INF,
    MATE_CERTIFICATE_VERSION, MAX_DEPTH, TABLE_CAP,
};
use crate::position::Position;

/// A job's table cap in entries: a sixteenth of one prover's
/// ([`TABLE_CAP`]), about 0.15 GB of buckets at the cap, so the memory of
/// the jobs in flight is that times the threads running them.
pub const JOB_TABLE_CAP: usize = TABLE_CAP / 16;

/// The table cap of the split's pilots (the mode's prover before the split
/// rungs, `--rule-b-unbounded-split`; the combined mode keeps [`TABLE_CAP`]):
/// a quarter of one prover's (about 1.2 GB at the cap).
pub const PILOT_TABLE_CAP: usize = TABLE_CAP / 4;

/// A job's first budget (nodes).
pub const JOB_FIRST_BUDGET: u64 = 100_000;

/// A job out of budget is asked again on this many times its budget.
pub const JOB_GROWTH: u64 = 4;

/// The least number of jobs a frontier aims at ([`target_jobs`]).
pub const MIN_JOBS: usize = 64;

/// The deepest attack node of the frontier (plies below the root).
const FRONTIER_PLIES: u32 = 24;

/// A round whose jobs would get fewer nodes than this is not run.
const MIN_ROUND_BUDGET: u64 = 10_000;

/// The jobs a frontier aims at for `threads` threads: at least four a thread
/// and at least [`MIN_JOBS`], so up to 16 threads the frontier (and the
/// verdict) is the same at any thread count; above it the frontier grows with
/// the threads.
pub fn target_jobs(threads: usize) -> usize {
    MIN_JOBS.max(4 * threads)
}

/// What one split question did (measurement).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SplitStats {
    /// Jobs made (re-plans and splits included).
    pub jobs: u64,
    /// Rounds run.
    pub rounds: u32,
    /// Job nodes in all (every attempt).
    pub nodes: u64,
    /// Job nodes that are not in the answer: attempts asked again, jobs
    /// whose speculation failed (a mate) or whose subtree was re-planned or
    /// split.
    pub wasted: u64,
    /// The largest attempt of one job (nodes).
    pub max_job_nodes: u64,
    /// Attack positions of the frontier when it was first cut.
    pub frontier: u64,
    /// Failed speculations (a job's or a frontier node's mate).
    pub replans: u64,
    /// v2: the split shared its jobs' closed sets.
    pub shared: bool,
    /// v2: closed sets published to the shared table, and their attack
    /// positions.
    pub published_sets: u64,
    pub published_positions: u64,
    /// v2: attack nodes the jobs settled by a shared fact.
    pub shared_hits: u64,
}

/// The most attack positions the shared table of one split question holds
/// (v2): 4M, about 0.4 GB of keys and choices.  A set beyond it is not
/// published (it stays private to its job, as in v1).
pub const SHARED_CAP: usize = 4 << 20;

/// v2's shared facts (owner 2026-11-29, round 2; `ParShare.lean`): attack
/// positions every one of which lies in a closed set published under
/// `WriteOK` -- each check from the set has a reply into the table as it was
/// when the set was written, or into the set itself -- so every member is
/// never mate (`NTable.neverMate`) and the union of the published sets is
/// closed.  Jobs read it as never-mate facts (`NoMateProver::mid` and the
/// checker); a job writes its set when it ends, if the set leans on no open
/// frontier position (else at the round's barrier, once every position it
/// leaned on is a member: `promote_write`).  Which facts a job sees depends on
/// timing, so only which questions end unknown may change with the threads;
/// every answer is still certified by the composed `nm2`, whose choices
/// include every published set's.
pub struct Shared {
    keys: RwLock<HashSet<FullKey>>,
    /// The published sets' (defence position, reply), in publishing order.
    pairs: Mutex<Vec<(FullKey, u32)>>,
    sets: AtomicU64,
}

impl Shared {
    fn new() -> Self {
        Self {
            keys: RwLock::new(HashSet::new()),
            pairs: Mutex::new(Vec::new()),
            sets: AtomicU64::new(0),
        }
    }

    /// Whether `key` is a member of a published set.
    pub fn contains(&self, key: &FullKey) -> bool {
        self.keys.read().unwrap().contains(key)
    }

    fn len(&self) -> usize {
        self.keys.read().unwrap().len()
    }

    /// Writes one closed set: its attack positions and its choices.  The
    /// caller has checked `WriteOK` (the set leans only on members and on
    /// itself).  `false` when the table is full.
    fn publish(&self, attacks: &[FullKey], pairs: &[(FullKey, u32)]) -> bool {
        let mut keys = self.keys.write().unwrap();
        if keys.len() + attacks.len() > SHARED_CAP {
            return false;
        }
        // The choices first: a reader that sees a key finds its set's
        // choices at the composition (which runs after every job).
        self.pairs.lock().unwrap().extend_from_slice(pairs);
        keys.extend(attacks.iter().copied());
        self.sets.fetch_add(1, Ordering::Relaxed);
        true
    }
}

static SHARE: AtomicBool = AtomicBool::new(false);

thread_local! {
    static SHARE_FOR_TESTS: Cell<Option<bool>> = const { Cell::new(None) };
}

/// `--rule-b-unbounded-split-share`: the split shares its jobs' closed sets
/// (v2).
pub fn set_share(on: bool) {
    SHARE.store(on, Ordering::Relaxed);
}

/// Tests: v2 on this thread (`None`: [`set_share`]'s).
#[doc(hidden)]
pub fn set_share_for_tests(on: Option<bool>) {
    SHARE_FOR_TESTS.with(|c| c.set(on));
}

/// Whether the splits asked from this thread share facts (v2).
pub fn share_on() -> bool {
    SHARE_FOR_TESTS
        .with(Cell::get)
        .unwrap_or_else(|| SHARE.load(Ordering::Relaxed))
}

/// The split question's answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitAnswer {
    pub verdict: NoMate,
    pub certificate: Option<String>,
    /// Attack positions of the certificate (closed set or proof).
    pub positions: u64,
    pub certificate_bytes: u64,
    /// A certified mate: the most plies along its strategy.
    pub mate_proof_plies: u32,
    pub stats: SplitStats,
}

/// `TSUME_SPLIT_TRACE=1`: one stderr line a round (measurement).
fn trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TSUME_SPLIT_TRACE").is_some())
}

/// Makes the fresh prover of one job (the mode's).
pub type MakeProver = Arc<dyn Fn() -> NoMateProver + Send + Sync>;

struct Def {
    pos: Position,
    key: FullKey,
    /// The legal replies' indices (USI order) in the order tried.
    order: Vec<u32>,
    at: usize,
    child: usize,
    /// The attack node above and the index of its check (none: the root).
    parent: Option<(usize, u32)>,
    alive: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum State {
    Leaf(usize),
    Interior(Vec<usize>),
    /// No check: never mate (a closed set of itself).
    NoCheck,
    /// The same position as a live attack node elsewhere.
    Repeat,
    Dead,
}

struct Att {
    pos: Position,
    key: FullKey,
    parent: usize,
    depth: u32,
    state: State,
}

#[derive(Clone)]
struct JobResult {
    verdict: NoMate,
    /// A mate's `m1`.
    cert: Option<String>,
    /// A never mate's closed set relative to the frontier: (defence
    /// position, reply), and the frontier positions it reached.
    pairs: Option<Vec<(FullKey, u32)>>,
    used: Vec<FullKey>,
    /// The set's walked attack positions (v2: what it publishes).
    attacks: Vec<FullKey>,
    /// v2: the set is in the shared table.
    published: bool,
    /// v2: attack nodes settled by a shared fact.
    hits: u64,
    nodes: u64,
}

struct Job {
    att: usize,
    alive: bool,
    /// The budget of its next attempt, and of its last (0: none yet).
    next: u64,
    last: u64,
    result: Option<JobResult>,
    /// Nodes of every attempt.
    spent: u64,
}

struct Split<'a> {
    attacker: u8,
    pilot: &'a mut NoMateProver,
    rules: Rules,
    defs: Vec<Def>,
    atts: Vec<Att>,
    jobs: Vec<Job>,
    /// Live attack nodes (leaf, interior, no check) by position.
    live: HashMap<FullKey, usize>,
    repeats: HashMap<FullKey, Vec<usize>>,
    /// Mated frontier attack nodes and their mating check, in order found.
    mates: Vec<(FullKey, u32)>,
    /// Mated jobs' positions and certificates, in order found.
    mate_certs: Vec<(Position, String)>,
    root_mated: bool,
    queue: VecDeque<usize>,
    stats: SplitStats,
    /// v2: the shared facts (`None`: v1, nothing shared).
    shared: Option<Arc<Shared>>,
}

impl NoMateProver {
    /// A split job's assumption: the attack positions `positions` (the
    /// frontier's live ones, but `root`) are never mate.  The search takes
    /// them as disproved and the checker as members it does not walk; the
    /// job's `NeverMate` is then a closed set relative to them
    /// (`relative`), no certificate alone.  Sound because the union of every
    /// job's set and the frontier is checked closed as a whole
    /// ([`super::verify_certificate`] of the composed certificate).
    fn assume_never_mate(&mut self, positions: &[Position], root: &Position) {
        let own = full_key(root);
        let mut set = HashSet::new();
        for p in positions {
            let k = full_key(p);
            if k == own || !key::fits(p) || !set.insert(k) {
                continue;
            }
            self.write(Key::of(Kind::Attack, p), INF, 0);
        }
        self.assumed = Some(set);
    }

    /// The legal replies of the defence position `d` (indices in USI order),
    /// the most promising refutation first: the reply whose attack position
    /// this prover (the pilot) disproved or hinted, then by its disproof
    /// number, unexplored ones after, proved ones last; ties in USI order.
    fn rank_replies(&mut self, d: &mut Position) -> Vec<u32> {
        let replies = self.rules.legal_replies(d);
        let mut ranked: Vec<(u64, u32)> = Vec::with_capacity(replies.len());
        for (i, &m) in replies.iter().enumerate() {
            let undo = d.make(m);
            let score = self.attack_score(d);
            d.unmake(m, undo);
            ranked.push((score, i as u32));
        }
        ranked.sort_unstable();
        ranked.into_iter().map(|(_, i)| i).collect()
    }

    fn attack_score(&self, pos: &Position) -> u64 {
        if !key::fits(pos) {
            return u64::MAX / 2;
        }
        let k = Key::of(Kind::Attack, pos);
        if self.hints.contains(&k) {
            return 0;
        }
        if self.dominance {
            if let Some(f) = self
                .dom
                .lookup(k.board(), &super::hand_of(pos, self.rules.attacker))
            {
                return if f.proof { u64::MAX } else { 0 };
            }
        }
        match self.tt.get(&k) {
            Some(e) if e.dn == 0 => 0,
            Some(e) if e.pn == 0 => u64::MAX,
            Some(e) => 1 + u64::from(e.dn),
            None => 1 << 32,
        }
    }
}

impl Split<'_> {
    fn new_job(&mut self, att: usize, first: u64) -> usize {
        self.jobs.push(Job {
            att,
            alive: true,
            next: first,
            last: 0,
            result: None,
            spent: 0,
        });
        self.stats.jobs += 1;
        self.jobs.len() - 1
    }

    /// Plays the defence node's current reply: a new attack node.
    fn place(&mut self, d: usize) {
        let mut pos = self.defs[d].pos.clone();
        let reply =
            self.rules.legal_replies(&mut pos)[self.defs[d].order[self.defs[d].at] as usize];
        pos.make(reply);
        let key = full_key(&pos);
        let depth = self.defs[d]
            .parent
            .map_or(1, |(p, _)| self.atts[p].depth + 2);
        let a = self.atts.len();
        let state = if self.live.get(&key).copied().unwrap_or(0) > 0 {
            self.repeats.entry(key).or_default().push(a);
            State::Repeat
        } else {
            *self.live.entry(key).or_insert(0) += 1;
            State::Leaf(usize::MAX)
        };
        let leaf = state != State::Repeat;
        self.atts.push(Att {
            pos,
            key,
            parent: d,
            depth,
            state,
        });
        if leaf {
            let j = self.new_job(a, JOB_FIRST_BUDGET);
            self.atts[a].state = State::Leaf(j);
            self.queue.push_back(a);
        }
        self.defs[d].child = a;
    }

    fn new_def(&mut self, mut pos: Position, parent: Option<(usize, u32)>) -> usize {
        let order = self.pilot.rank_replies(&mut pos);
        let key = full_key(&pos);
        self.defs.push(Def {
            pos,
            key,
            order,
            at: 0,
            child: usize::MAX,
            parent,
            alive: true,
        });
        let d = self.defs.len() - 1;
        self.place(d);
        d
    }

    /// Marks the subtree of `a` (itself included) dead; a position no live
    /// node holds any more makes its first live repeat a leaf.
    fn kill(&mut self, a: usize) {
        let mut stack = vec![a];
        let mut freed: Vec<FullKey> = Vec::new();
        while let Some(x) = stack.pop() {
            let state = std::mem::replace(&mut self.atts[x].state, State::Dead);
            match state {
                State::Dead => continue,
                State::Repeat => continue,
                State::Leaf(j) => {
                    self.jobs[j].alive = false;
                }
                State::Interior(defs) => {
                    for d in defs {
                        self.defs[d].alive = false;
                        if self.defs[d].child != usize::MAX {
                            stack.push(self.defs[d].child);
                        }
                    }
                }
                State::NoCheck => {}
            }
            let key = self.atts[x].key;
            let n = self.live.get_mut(&key).expect("a live node is counted");
            *n -= 1;
            if *n == 0 {
                freed.push(key);
            }
        }
        for key in freed {
            if self.live.get(&key).copied().unwrap_or(0) > 0 {
                continue;
            }
            // A job's closed set that leaned on the position is void.
            for job in &mut self.jobs {
                let leaned = job.alive
                    && job
                        .result
                        .as_ref()
                        .is_some_and(|r| r.verdict == NoMate::NeverMate && r.used.contains(&key));
                if leaned {
                    job.result = None;
                    job.last = 0;
                }
            }
            let Some(list) = self.repeats.get_mut(&key) else {
                continue;
            };
            if let Some(i) = list
                .iter()
                .position(|&r| self.atts[r].state == State::Repeat)
            {
                let r = list.remove(i);
                *self.live.entry(key).or_insert(0) += 1;
                let j = self.new_job(r, JOB_FIRST_BUDGET);
                self.atts[r].state = State::Leaf(j);
                self.queue.push_back(r);
            }
        }
    }

    /// The attack node `a` mates (through its check `via`, a frontier mate,
    /// or a job's: `None`): the defence node above takes its next reply.
    fn fail(&mut self, a: usize, via: Option<u32>) {
        self.stats.replans += 1;
        if let Some(c) = via {
            self.mates.push((self.atts[a].key, c));
        }
        let d = self.atts[a].parent;
        self.kill(a);
        if !self.defs[d].alive {
            return;
        }
        self.defs[d].at += 1;
        if self.defs[d].at < self.defs[d].order.len() {
            self.place(d);
            return;
        }
        self.defs[d].alive = false;
        match self.defs[d].parent {
            None => self.root_mated = true,
            Some((p, c)) => self.fail(p, Some(c)),
        }
    }

    /// Cuts the leaf `a` (its job dropped) into its checks' defence nodes.
    fn expand(&mut self, a: usize) {
        let State::Leaf(j) = self.atts[a].state else {
            return;
        };
        let mut pos = self.atts[a].pos.clone();
        let checks = self.rules.checks(&mut pos);
        let next = self.jobs[j].last.max(JOB_FIRST_BUDGET);
        self.jobs[j].alive = false;
        if checks.is_empty() {
            self.atts[a].state = State::NoCheck;
            return;
        }
        // Every check's defence node must have a reply, else `a` mates.
        let mut defences = Vec::with_capacity(checks.len());
        for (i, &m) in checks.iter().enumerate() {
            let mut d = pos.clone();
            d.make(m);
            if self.rules.legal_replies(&mut d).is_empty() {
                self.atts[a].state = State::Interior(Vec::new());
                self.fail(a, Some(i as u32));
                return;
            }
            defences.push(d);
        }
        self.atts[a].state = State::Interior(Vec::new());
        for (i, d) in defences.into_iter().enumerate() {
            if self.atts[a].state == State::Dead {
                return;
            }
            let before = self.jobs.len();
            let def = self.new_def(d, Some((a, i as u32)));
            if let State::Interior(list) = &mut self.atts[a].state {
                list.push(def);
            }
            // A split of an open job: its parts start where it stopped.
            for job in &mut self.jobs[before..] {
                job.next = job.next.max(next / JOB_GROWTH);
            }
        }
    }

    fn open_jobs(&self) -> Vec<usize> {
        (0..self.jobs.len())
            .filter(|&j| self.jobs[j].alive && self.jobs[j].result.is_none())
            .collect()
    }

    /// Cuts leaves (breadth first) until `target` jobs are open.
    fn grow(&mut self, target: usize) {
        while !self.root_mated && self.open_jobs().len() < target {
            let Some(a) = self.queue.pop_front() else {
                return;
            };
            let State::Leaf(j) = self.atts[a].state else {
                continue;
            };
            if self.jobs[j].result.is_some() || self.atts[a].depth >= FRONTIER_PLIES {
                continue;
            }
            self.expand(a);
        }
    }

    /// One round: every open job on its next budget (at most an equal share
    /// of `left`), on the pool; the answers taken in the jobs' order.
    /// `false` when no round can run.
    fn round(&mut self, make: &MakeProver, left: u64) -> bool {
        let open = self.open_jobs();
        if open.is_empty() {
            return false;
        }
        let share = left / open.len() as u64;
        let budgets: Vec<u64> = open.iter().map(|&j| self.jobs[j].next.min(share)).collect();
        if share < MIN_ROUND_BUDGET
            || open
                .iter()
                .zip(&budgets)
                .all(|(&j, &b)| b <= self.jobs[j].last)
        {
            return false;
        }
        self.stats.rounds += 1;
        let results: Arc<Mutex<Vec<Option<JobResult>>>> =
            Arc::new(Mutex::new(vec![None; open.len()]));
        let latch = Latch::new(open.len());
        // The frontier's live attack positions: every job assumes the others.
        let frontier: Arc<Vec<Position>> = Arc::new(
            self.atts
                .iter()
                .filter(|a| {
                    matches!(
                        a.state,
                        State::Leaf(_) | State::Interior(_) | State::NoCheck
                    )
                })
                .map(|a| a.pos.clone())
                .collect(),
        );
        let mut tasks: Vec<Task> = Vec::with_capacity(open.len());
        for (k, (&j, &budget)) in open.iter().zip(&budgets).enumerate() {
            let pos = self.atts[self.jobs[j].att].pos.clone();
            let make = Arc::clone(make);
            let results = Arc::clone(&results);
            let latch = Arc::clone(&latch);
            let frontier = Arc::clone(&frontier);
            let shared = self.shared.clone();
            tasks.push(Box::new(move || {
                let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    if shared.as_ref().is_some_and(|s| s.contains(&full_key(&pos))) {
                        // v2: already a member of a published set.
                        return JobResult {
                            verdict: NoMate::NeverMate,
                            cert: None,
                            pairs: Some(Vec::new()),
                            used: Vec::new(),
                            attacks: Vec::new(),
                            published: true,
                            hits: 1,
                            nodes: 0,
                        };
                    }
                    let mut p = make();
                    p.set_table_cap(JOB_TABLE_CAP);
                    p.assume_never_mate(&frontier, &pos);
                    p.external = shared.clone();
                    let verdict = p.prove(&pos, budget);
                    let (pairs, used, attacks) = match p.relative.take() {
                        Some((pairs, used, attacks)) if verdict == NoMate::NeverMate => {
                            (Some(pairs), used, attacks)
                        }
                        _ => (None, Vec::new(), Vec::new()),
                    };
                    // v2: a set that leans on no open frontier position is
                    // `WriteOK` now (its other members are the table's).
                    let published = match (&shared, &pairs) {
                        (Some(s), Some(pairs)) if used.is_empty() => s.publish(&attacks, pairs),
                        _ => false,
                    };
                    JobResult {
                        verdict,
                        cert: p.certificate().map(str::to_string),
                        pairs,
                        used,
                        attacks,
                        published,
                        hits: p.stats().shared_hits,
                        nodes: p.stats().nodes,
                    }
                }))
                .unwrap_or(JobResult {
                    verdict: NoMate::Unknown,
                    cert: None,
                    pairs: None,
                    used: Vec::new(),
                    attacks: Vec::new(),
                    published: false,
                    hits: 0,
                    nodes: 0,
                });
                results.lock().unwrap()[k] = Some(out);
                latch.count_down();
            }));
        }
        pool::submit(pool::Kind::Job, tasks);
        latch.wait_helping();
        let results = std::mem::take(&mut *results.lock().unwrap());
        if trace() {
            let count = |v: NoMate| results.iter().flatten().filter(|r| r.verdict == v).count();
            eprintln!(
                "split round {}: jobs {} budget {:?} never {} mate {} unknown {} frontier {}",
                self.stats.rounds,
                open.len(),
                budgets.iter().max(),
                count(NoMate::NeverMate),
                count(NoMate::Mate),
                count(NoMate::Unknown),
                frontier.len()
            );
        }
        for ((&j, &budget), r) in open.iter().zip(&budgets).zip(results) {
            let r = r.expect("every job of the round answered");
            self.stats.nodes += r.nodes;
            self.stats.shared_hits += r.hits;
            self.stats.max_job_nodes = self.stats.max_job_nodes.max(r.nodes);
            self.jobs[j].spent += r.nodes;
            if !self.jobs[j].alive {
                continue;
            }
            match r.verdict {
                NoMate::NeverMate if r.pairs.is_some() => {
                    self.jobs[j].last = budget;
                    self.jobs[j].next = budget;
                    self.jobs[j].result = Some(r);
                }
                NoMate::Mate => {
                    let a = self.jobs[j].att;
                    if let Some(cert) = r.cert.clone() {
                        self.mate_certs.push((self.atts[a].pos.clone(), cert));
                    }
                    self.jobs[j].result = Some(r);
                    self.fail(a, None);
                }
                _ => {
                    self.jobs[j].last = budget;
                    self.jobs[j].next = budget.saturating_mul(JOB_GROWTH);
                }
            }
        }
        self.promote();
        true
    }

    /// v2, at the barrier (`promote_write`): the live jobs' unpublished sets
    /// whose leaned-on frontier positions are all members of the table or of
    /// the other sets written with them, written together (the greatest such
    /// group, found by dropping the sets that lean outside it).  In the jobs'
    /// order.
    fn promote(&mut self) {
        let Some(shared) = self.shared.clone() else {
            return;
        };
        let mut group: Vec<usize> = (0..self.jobs.len())
            .filter(|&j| {
                self.jobs[j].alive
                    && self.jobs[j].result.as_ref().is_some_and(|r| {
                        r.verdict == NoMate::NeverMate && r.pairs.is_some() && !r.published
                    })
            })
            .collect();
        loop {
            let members: HashSet<FullKey> = group
                .iter()
                .flat_map(|&j| {
                    self.jobs[j]
                        .result
                        .as_ref()
                        .unwrap()
                        .attacks
                        .iter()
                        .copied()
                })
                .collect();
            let before = group.len();
            group.retain(|&j| {
                self.jobs[j]
                    .result
                    .as_ref()
                    .unwrap()
                    .used
                    .iter()
                    .all(|k| members.contains(k) || shared.contains(k))
            });
            if group.len() == before {
                break;
            }
        }
        for j in group {
            let r = self.jobs[j].result.as_mut().unwrap();
            if let Some(pairs) = r.pairs.as_ref() {
                r.published = shared.publish(&r.attacks, pairs);
            }
        }
    }

    /// The `nm2` of the live frontier and the live jobs' closed sets.
    fn no_mate_certificate(&mut self, root: &Position) -> Option<(String, u64, u64)> {
        let mut map: HashMap<FullKey, u32> = HashMap::new();
        for d in &self.defs {
            if d.alive {
                map.entry(d.key).or_insert(d.order[d.at]);
            }
        }
        // v2: every published set (closed against the table, so the union
        // is closed whatever became of the job that wrote it).
        if let Some(shared) = &self.shared {
            for &(k, c) in shared.pairs.lock().unwrap().iter() {
                map.entry(k).or_insert(c);
            }
        }
        for job in &self.jobs {
            let Some(r) = job.result.as_ref().filter(|_| job.alive) else {
                continue;
            };
            for &(k, c) in r.pairs.as_ref()? {
                map.entry(k).or_insert(c);
            }
        }
        let mut choices = Vec::new();
        let mut seen: HashSet<FullKey> = HashSet::new();
        let mut queue = VecDeque::new();
        let reply = |rules: &mut Rules, d: &mut Position, choices: &mut Vec<u32>| {
            let c = *map.get(&full_key(d))?;
            let m = *rules.legal_replies(d).get(c as usize)?;
            choices.push(c);
            let mut a = d.clone();
            a.make(m);
            Some(a)
        };
        let first = reply(&mut self.rules, &mut root.clone(), &mut choices)?;
        seen.insert(full_key(&first));
        queue.push_back(first);
        while let Some(mut a) = queue.pop_front() {
            for m in self.rules.checks(&mut a) {
                let mut d = a.clone();
                d.make(m);
                let next = reply(&mut self.rules, &mut d, &mut choices)?;
                if seen.insert(full_key(&next)) {
                    queue.push_back(next);
                }
            }
        }
        let (cert, bytes) = certificate_string(CERTIFICATE_VERSION, &choices);
        (verify_certificate(root, self.attacker, &cert) == Some(NoMate::NeverMate)).then_some((
            cert,
            bytes,
            seen.len() as u64,
        ))
    }

    /// The `m1` of the mated frontier and the jobs' mates.
    fn mate_certificate(&mut self, root: &Position) -> Option<(String, u64, u64, u32)> {
        let mut map: HashMap<FullKey, u32> = HashMap::new();
        for &(k, c) in &self.mates {
            map.entry(k).or_insert(c);
        }
        for (pos, cert) in &self.mate_certs {
            for (k, c) in decode_mate(pos, self.attacker, cert)? {
                map.entry(k).or_insert(c);
            }
        }
        let mut walk = MateCompose {
            rules: Rules::new(self.attacker, true),
            map: &map,
            closed: HashSet::new(),
            open: HashSet::new(),
            choices: Vec::new(),
        };
        let mut pos = root.clone();
        if !(pos.is_in_check(pos.side) && walk.defense(&mut pos, 0)) {
            return None;
        }
        let positions = walk.closed.len() as u64;
        let (cert, bytes) = certificate_string(MATE_CERTIFICATE_VERSION, &walk.choices);
        if verify_certificate(root, self.attacker, &cert) != Some(NoMate::Mate) {
            return None;
        }
        let plies = mate_certificate_plies(root, self.attacker, &cert)?;
        Some((cert, bytes, positions, plies))
    }
}

struct MateCompose<'a> {
    rules: Rules,
    map: &'a HashMap<FullKey, u32>,
    closed: HashSet<FullKey>,
    open: HashSet<FullKey>,
    choices: Vec<u32>,
}

impl MateCompose<'_> {
    fn attack(&mut self, pos: &mut Position, depth: u32) -> bool {
        let full = full_key(pos);
        if self.closed.contains(&full) {
            return true;
        }
        if depth >= MAX_DEPTH || self.open.contains(&full) {
            return false;
        }
        let Some(&c) = self.map.get(&full) else {
            return false;
        };
        let checks = self.rules.checks(pos);
        let Some(&m) = checks.get(c as usize) else {
            return false;
        };
        self.open.insert(full);
        self.choices.push(c);
        let undo = pos.make(m);
        let ok = self.defense(pos, depth + 1);
        pos.unmake(m, undo);
        self.open.remove(&full);
        if ok {
            self.closed.insert(full);
        }
        ok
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

/// The choices of an `m1` of `root`: (attack position, the index of its
/// check), as [`verify_certificate`] walks them.
fn decode_mate(root: &Position, attacker: u8, cert: &str) -> Option<Vec<(FullKey, u32)>> {
    struct Walk {
        rules: Rules,
        choices: Vec<u32>,
        next: usize,
        closed: HashSet<FullKey>,
        open: HashSet<FullKey>,
        out: Vec<(FullKey, u32)>,
    }
    impl Walk {
        fn attack(&mut self, pos: &mut Position, depth: u32) -> bool {
            let full = full_key(pos);
            if self.closed.contains(&full) {
                return true;
            }
            if depth >= MAX_DEPTH || !self.open.insert(full) {
                return false;
            }
            let Some(&c) = self.choices.get(self.next) else {
                return false;
            };
            self.next += 1;
            let Some(&m) = self.rules.checks(pos).get(c as usize) else {
                return false;
            };
            self.out.push((full, c));
            let undo = pos.make(m);
            let ok = self.defense(pos, depth + 1);
            pos.unmake(m, undo);
            self.open.remove(&full);
            if ok {
                self.closed.insert(full);
            }
            ok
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
    let (tag, body) = cert.split_once('.')?;
    if tag != MATE_CERTIFICATE_VERSION {
        return None;
    }
    let mut walk = Walk {
        rules: Rules::new(attacker, true),
        choices: certificate_choices(body)?,
        next: 0,
        closed: HashSet::new(),
        open: HashSet::new(),
        out: Vec::new(),
    };
    let mut pos = root.clone();
    let ok = if root.side == attacker {
        walk.attack(&mut pos, 0)
    } else {
        pos.is_in_check(pos.side) && walk.defense(&mut pos, 0)
    };
    (ok && walk.next == walk.choices.len()).then_some(walk.out)
}

/// "Is the defence position `root` never mate?" split into jobs (module
/// docs): `pilot` (the mode's prover after its cheap rungs; its tables order
/// the defender's replies) cuts the frontier, `make` builds each job's
/// prover, `budget` nodes over every job, `target` jobs in the frontier
/// ([`target_jobs`]), `share`: v2 ([`Shared`]; the CLI's [`share_on`]).  A
/// root that is not a defence node in check is `Unknown` (nothing asked).
pub fn prove_split(
    pilot: &mut NoMateProver,
    make: &MakeProver,
    root: &Position,
    budget: u64,
    target: usize,
    share: bool,
) -> SplitAnswer {
    let attacker = pilot.rules.attacker;
    let mut answer = SplitAnswer {
        verdict: NoMate::Unknown,
        certificate: None,
        positions: 0,
        certificate_bytes: 0,
        mate_proof_plies: 0,
        stats: SplitStats::default(),
    };
    if root.side == attacker || !root.is_in_check(root.side) || !key::fits(root) {
        return answer;
    }
    let mut split = Split {
        attacker,
        pilot,
        rules: Rules::new(attacker, true),
        defs: Vec::new(),
        atts: Vec::new(),
        jobs: Vec::new(),
        live: HashMap::new(),
        repeats: HashMap::new(),
        mates: Vec::new(),
        mate_certs: Vec::new(),
        root_mated: false,
        queue: VecDeque::new(),
        stats: SplitStats::default(),
        shared: share.then(|| Arc::new(Shared::new())),
    };
    split.stats.shared = split.shared.is_some();
    let mut probe = root.clone();
    if split.rules.legal_replies(&mut probe).is_empty() {
        return answer;
    }
    split.new_def(root.clone(), None);
    split.grow(target);
    split.stats.frontier = split
        .atts
        .iter()
        .filter(|a| matches!(a.state, State::Leaf(_)))
        .count() as u64;
    let outcome = loop {
        if split.root_mated {
            break split
                .mate_certificate(root)
                .map(|(c, b, p, plies)| (NoMate::Mate, c, b, p, plies));
        }
        let open = split.open_jobs();
        if open.is_empty() {
            break split
                .no_mate_certificate(root)
                .map(|(c, b, p)| (NoMate::NeverMate, c, b, p, 0));
        }
        if open.len() * 4 < target {
            // Few jobs left open: cut them further (a hard line split).
            for &j in &open {
                let a = split.jobs[j].att;
                if split.jobs[j].last > 0 && split.atts[a].depth < FRONTIER_PLIES {
                    split.expand(a);
                }
            }
            if split.root_mated {
                continue;
            }
        }
        let left = budget.saturating_sub(split.stats.nodes);
        if !split.round(make, left) {
            break None;
        }
    };
    let useful: u64 = split
        .jobs
        .iter()
        .filter(|j| j.alive && j.result.is_some())
        .map(|j| j.result.as_ref().map_or(0, |r| r.nodes))
        .sum();
    split.stats.wasted = split.stats.nodes.saturating_sub(useful);
    if let Some(shared) = &split.shared {
        split.stats.published_sets = shared.sets.load(Ordering::Relaxed);
        split.stats.published_positions = shared.len() as u64;
    }
    answer.stats = split.stats;
    if let Some((verdict, cert, bytes, positions, plies)) = outcome {
        answer.verdict = verdict;
        answer.certificate = Some(cert);
        answer.certificate_bytes = bytes;
        answer.positions = positions;
        answer.mate_proof_plies = plies;
    }
    answer
}
