//! The work-stealing pool of rule B's split unbounded questions
//! ([`super::split`], owner 2026-11-29): independent single-thread work run
//! by whichever threads are idle.
//!
//! Two kinds of task: a **job** (one single-thread prover of a split
//! question, small table) and a **ladder** (one wrong check's whole unbounded
//! ladder, `crate::rule_b_deep`).  Every thread that submits or helps has a
//! deque of each kind of its own (a slot, taken the first time it touches the
//! pool); a submitter pushes onto its own deques and pops from the back, an
//! idle thread steals from the front of the others'.  No lock is shared by
//! every task: one lock a deque, taken once a task (tasks are of 10^4 nodes
//! and more); only a counter of waiting tasks is global, touched once a task.
//! A thread waiting inside a ladder helps with jobs only, so the ladders
//! alive (each holding a pilot prover) are at most the threads.  The record
//! workers of the JSONL driver ([`crate::schedule::run_ordered`]) help when
//! their queue of records is empty (the tail of a batch), so a heavy diagram
//! gets the cores that would otherwise sit idle; independent records come
//! first.  The pool decides nothing: a task's answer is its own
//! single-thread prover's, whoever runs it.

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// A task: runs once, on any thread.
pub type Task = Box<dyn FnOnce() + Send>;

/// What a task is ([`help_one`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// One prover of a split question.
    Job,
    /// One check's ladder (it waits for its jobs, helping with jobs only).
    Ladder,
}

/// The most slots (threads that ever touched the pool) kept apart; beyond it
/// threads share slots (still correct, a little more contention).
const SLOTS: usize = 1024;

struct Slot {
    jobs: Mutex<VecDeque<Task>>,
    ladders: Mutex<VecDeque<Task>>,
}

impl Slot {
    fn of(&self, kind: Kind) -> &Mutex<VecDeque<Task>> {
        match kind {
            Kind::Job => &self.jobs,
            Kind::Ladder => &self.ladders,
        }
    }
}

struct Pool {
    slots: Vec<Slot>,
    /// Slots handed out so far.
    used: AtomicUsize,
    /// Tasks waiting in all deques (a hint for the idle threads).
    queued: AtomicUsize,
}

fn pool() -> &'static Pool {
    static POOL: std::sync::OnceLock<Pool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| Pool {
        slots: (0..SLOTS)
            .map(|_| Slot {
                jobs: Mutex::new(VecDeque::new()),
                ladders: Mutex::new(VecDeque::new()),
            })
            .collect(),
        used: AtomicUsize::new(0),
        queued: AtomicUsize::new(0),
    })
}

thread_local! {
    static SLOT: Cell<Option<usize>> = const { Cell::new(None) };
    /// Inside a ladder task: help with jobs only.
    static IN_LADDER: Cell<bool> = const { Cell::new(false) };
}

fn my_slot() -> usize {
    SLOT.with(|cell| match cell.get() {
        Some(s) => s,
        None => {
            let s = pool().used.fetch_add(1, Ordering::Relaxed) % SLOTS;
            cell.set(Some(s));
            s
        }
    })
}

/// Pushes tasks onto this thread's deque of `kind` (the first of `tasks`
/// is run first by this thread).
pub fn submit(kind: Kind, mut tasks: Vec<Task>) {
    let p = pool();
    let n = tasks.len();
    tasks.reverse();
    let mut deque = p.slots[my_slot()].of(kind).lock().unwrap();
    deque.extend(tasks);
    drop(deque);
    p.queued.fetch_add(n, Ordering::Release);
}

fn take(kind: Kind) -> Option<Task> {
    let p = pool();
    let own = my_slot();
    if let Some(t) = p.slots[own].of(kind).lock().unwrap().pop_back() {
        return Some(t);
    }
    let n = p.used.load(Ordering::Relaxed).clamp(1, SLOTS).max(own + 1);
    for i in 1..n {
        let other = (own + i) % n;
        if let Some(t) = p.slots[other].of(kind).lock().unwrap().pop_front() {
            return Some(t);
        }
    }
    None
}

/// Runs one waiting task, if there is one: a job first, else (outside a
/// ladder) a ladder; this thread's newest first, else the oldest of
/// another's.  `true` when it ran one.
pub fn help_one() -> bool {
    let p = pool();
    if p.queued.load(Ordering::Acquire) == 0 {
        return false;
    }
    let in_ladder = IN_LADDER.with(Cell::get);
    let (task, kind) = match take(Kind::Job) {
        Some(t) => (t, Kind::Job),
        None if !in_ladder => match take(Kind::Ladder) {
            Some(t) => (t, Kind::Ladder),
            None => return false,
        },
        None => return false,
    };
    p.queued.fetch_sub(1, Ordering::AcqRel);
    if kind == Kind::Ladder {
        IN_LADDER.with(|c| c.set(true));
        task();
        IN_LADDER.with(|c| c.set(false));
    } else {
        task();
    }
    true
}

/// What a thread waiting for its own tasks runs (round 2, 2026-11-29): its
/// own deque's newest task (a job first; a ladder outside a ladder), else
/// another thread's job, never another thread's ladder.  A ladder or a deep
/// question of another diagram may take minutes; a waiter that took one
/// returned its own record that much later (bench200: a 3-minute diagram
/// took 14).  Its tasks that others stole run there; the idle record
/// workers ([`help_one`]) take every kind.
pub fn help_waiting() -> bool {
    let p = pool();
    if p.queued.load(Ordering::Acquire) == 0 {
        return false;
    }
    let in_ladder = IN_LADDER.with(Cell::get);
    let own = my_slot();
    let mine = |kind: Kind| p.slots[own].of(kind).lock().unwrap().pop_back();
    let (task, kind) = if let Some(t) = mine(Kind::Job) {
        (t, Kind::Job)
    } else if let Some(t) = (!in_ladder).then(|| mine(Kind::Ladder)).flatten() {
        (t, Kind::Ladder)
    } else if let Some(t) = take(Kind::Job) {
        (t, Kind::Job)
    } else {
        return false;
    };
    p.queued.fetch_sub(1, Ordering::AcqRel);
    if kind == Kind::Ladder {
        IN_LADDER.with(|c| c.set(true));
        task();
        IN_LADDER.with(|c| c.set(false));
    } else {
        task();
    }
    true
}

/// Runs `f` as a ladder: while it waits it helps with jobs only (it may hold
/// a prover and a memory permit, so it must not start another ladder).
pub fn as_ladder<R>(f: impl FnOnce() -> R) -> R {
    let before = IN_LADDER.with(|c| c.replace(true));
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            IN_LADDER.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(before);
    f()
}

/// Whether tasks are waiting (the record driver's idle workers look before
/// they sleep).
pub fn has_work() -> bool {
    pool().queued.load(Ordering::Acquire) > 0
}

/// Counts down the tasks of one batch; the submitter waits on it.
pub struct Latch {
    left: Mutex<usize>,
    done: Condvar,
}

impl Latch {
    pub fn new(n: usize) -> Arc<Self> {
        Arc::new(Self {
            left: Mutex::new(n),
            done: Condvar::new(),
        })
    }

    pub fn count_down(&self) {
        let mut left = self.left.lock().unwrap();
        *left -= 1;
        if *left == 0 {
            self.done.notify_all();
        }
    }

    /// Helps until every task of the latch is done ([`help_waiting`]: its
    /// own tasks, and other threads' jobs).
    pub fn wait_helping(&self) {
        loop {
            if *self.left.lock().unwrap() == 0 {
                return;
            }
            if help_waiting() {
                continue;
            }
            let left = self.left.lock().unwrap();
            if *left == 0 {
                return;
            }
            // Its tasks run elsewhere: sleep until one ends (or a moment, to
            // help a task submitted meanwhile).  Scheduling only.
            let _ = self
                .done
                .wait_timeout(left, std::time::Duration::from_millis(2))
                .unwrap();
        }
    }
}

/// Runs `f` with `helpers` extra threads helping the pool until it returns
/// (measurements and tests: a lone question on several threads).
pub fn with_helpers<R>(helpers: usize, f: impl FnOnce() -> R) -> R {
    let stop = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        for _ in 0..helpers {
            scope.spawn(|| {
                while !stop.load(Ordering::Acquire) {
                    if !help_one() {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                }
            });
        }
        struct Stop<'a>(&'a std::sync::atomic::AtomicBool);
        impl Drop for Stop<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        let _stop = Stop(&stop);
        f()
    })
}
