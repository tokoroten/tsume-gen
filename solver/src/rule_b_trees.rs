//! The proof and refutation trees of rule B's wrong checks
//! (`--rule-b-emit-proof-trees`, owner 2026-11-27 "3はオプションで入れましょう"):
//! for every wrong check `w` that [`crate::rule_b_deep`] asked about, the tree
//! behind its answer, within the effective cap.
//!
//! * a **proof tree** (`w` mates within the cap): at an attack node one check
//!   (the first in USI order that keeps the shortest mate from that node), at a
//!   defence node every reply the classical AND node counts (an F2-futile drop
//!   left out), down to the mate;
//! * a **refutation tree** (`w` does not mate within the cap): at an attack
//!   node every check, at a defence node one reply (the first in USI order
//!   after which the attacker does not mate within the plies left), down to
//!   an attack node without a check or with no plies left.
//!
//! Every choice is a verdict of the classical prober ("mate within `b`?"),
//! asked on a fresh single-thread prober of the trees' own (never the gate's,
//! which `--prober-threads` may make parallel; Codex review r2, 2026-11-27),
//! so the tree, and where its budget cuts it, is a function of the position
//! and the cap at any `--prober-threads`.  Which checks get a tree follows
//! their answers in `ruleBWrongChecks` (a check left `unknown` gets none).
//! A question that runs out marks its node `"unknown": true`.  Each tree has
//! at most `--rule-b-proof-tree-nodes` nodes (default
//! [`PROOF_TREE_NODES`]) and [`TREE_BUDGET`] prober nodes; past either it is
//! cut (`"truncated": true`).  Measurement only: nothing reads it to decide,
//! and with the option off nothing is written.
//!
//! # The record (`extra.ruleBProofTrees`)
//!
//! `{"version":1,"nodeCap":N,"trees":[{"ply":1,"usi":"1g1f","kind":"proof",
//! "bound":44,"nodes":12,"truncated":false,"tree":[...]}]}`: `ply` and `usi`
//! name the wrong check as `ruleBWrongChecks` does, `bound` the plies left
//! after it (the effective cap minus `ply`), `nodes` the tree's node count.
//! The tree is flat -- an array of nodes, the root (the defence node after
//! `w`) first, depth first -- so a 45-ply tree does not nest 135 levels of
//! JSON (serde_json's reader stops at 128).  A node is
//! `{"side":"defense"|"attack","moves":[["usi",child],...]}`, `child` the
//! index of the node after the move, or `null` where the node cap stopped the
//! expansion; `"mate": true` on the defence node of a mate (no counted
//! reply), `"futileOnly": true` when every reply is an F2-futile drop,
//! `"noCheck": true` on an attack node without a check, `"horizon": true` on
//! one with no plies left, `"unknown": true` where a question ran out.

use std::sync::atomic::{AtomicU32, Ordering};

use serde_json::{json, Value};

use crate::cdfpn::ClassicalProber;
use crate::position::{Position, Usi};
use crate::solver::Outcome;

/// The default node cap of one tree (`--rule-b-proof-tree-nodes`).
pub const PROOF_TREE_NODES: u32 = 2_000;
/// Prober nodes one tree may spend on its questions.
pub const TREE_BUDGET: u64 = 4_000_000;
/// The record's shape (`extra.ruleBProofTrees.version`).
pub const TREES_VERSION: u32 = 1;

/// 0: off (the default); otherwise the node cap of every tree.
static TREES: AtomicU32 = AtomicU32::new(0);

/// Turns the trees on with node cap `nodes` (0: off) for every gate from now
/// on (`--rule-b-emit-proof-trees`, `--rule-b-proof-tree-nodes`).
pub fn set_trees(nodes: u32) {
    TREES.store(nodes, Ordering::Relaxed);
}

/// The node cap in force, if the trees are on.
pub fn trees() -> Option<u32> {
    match TREES.load(Ordering::Relaxed) {
        0 => None,
        n => Some(n),
    }
}

/// One wrong check's tree.
#[derive(Clone, Debug, PartialEq)]
pub struct Tree {
    pub ply: u32,
    pub usi: Usi,
    /// `true`: a proof tree; `false`: a refutation tree.
    pub proof: bool,
    pub bound: u32,
    pub nodes: u32,
    pub truncated: bool,
    /// The nodes, flat (module docs): an array, the root first.
    pub tree: Value,
}

struct Builder<'a> {
    prober: &'a mut ClassicalProber,
    cap: u32,
    truncated: bool,
    limit: u64,
    /// The tree, flat: node `i` is `nodes[i]`, the root is node 0.
    nodes: Vec<Value>,
}

impl Builder<'_> {
    /// "Mate within `bound`?" of `pos` on what is left of the budget.
    fn ask(&mut self, pos: &Position, bound: u32) -> Option<bool> {
        let left = self.limit.saturating_sub(self.prober.stats().nodes);
        if left == 0 {
            self.truncated = true;
            return None;
        }
        let mut work = pos.clone();
        match self.prober.mate_within(&mut work, bound, left) {
            Outcome::Mate => Some(true),
            Outcome::Refuted => Some(false),
            Outcome::Unknown => {
                self.truncated = true;
                None
            }
        }
    }

    /// A new node of `side`; `None` (and the tree truncated) past the cap.
    fn open(&mut self, side: &str) -> Option<usize> {
        if self.nodes.len() as u32 >= self.cap {
            self.truncated = true;
            return None;
        }
        self.nodes.push(json!({ "side": side }));
        Some(self.nodes.len() - 1)
    }

    fn flag(&mut self, id: usize, flag: &str) -> usize {
        self.nodes[id][flag] = json!(true);
        id
    }

    fn add_move(&mut self, id: usize, usi: Usi, next: Option<usize>) {
        let entry = match next {
            Some(next) => json!([usi.as_str(), next]),
            // The cap stopped the expansion below this move.
            None => json!([usi.as_str(), null]),
        };
        let node = &mut self.nodes[id];
        match node.get_mut("moves").and_then(Value::as_array_mut) {
            Some(moves) => moves.push(entry),
            None => node["moves"] = json!([entry]),
        }
    }

    /// The proof tree of the defence node `pos`, known to mate within `bound`.
    fn proof_defense(&mut self, pos: &Position, bound: u32) -> Option<usize> {
        let id = self.open("defense")?;
        let Some(replies) = self.prober.tree_replies(pos) else {
            return Some(self.flag(id, "futileOnly"));
        };
        if replies.is_empty() {
            return Some(self.flag(id, "mate"));
        }
        for m in replies {
            let mut after = pos.clone();
            after.make(m);
            let next = self.proof_attack(&after, bound.saturating_sub(1));
            self.add_move(id, m.to_usi(), next);
        }
        Some(id)
    }

    /// The proof tree of the attack node `pos`, mating within `bound`.
    fn proof_attack(&mut self, pos: &Position, bound: u32) -> Option<usize> {
        let id = self.open("attack")?;
        if bound == 0 {
            return Some(self.flag(id, "unknown"));
        }
        // The shortest mate from here: a proof tree follows it, so it stays
        // as small as the mate (a check that only mates within the full bound
        // would wander through long, wide lines).
        let mut shortest = 1;
        while shortest < bound {
            match self.ask(pos, shortest) {
                Some(true) => break,
                Some(false) => shortest += 2,
                None => return Some(self.flag(id, "unknown")),
            }
        }
        let bound = shortest.min(bound);
        for m in self.prober.tree_checks(pos) {
            let mut after = pos.clone();
            after.make(m);
            match self.ask(&after, bound - 1) {
                Some(true) => {
                    let next = self.proof_defense(&after, bound - 1);
                    self.add_move(id, m.to_usi(), next);
                    return Some(id);
                }
                Some(false) => {}
                None => return Some(self.flag(id, "unknown")),
            }
        }
        // Not proven mate here (cannot happen below a proven node).
        Some(self.flag(id, "unknown"))
    }

    /// The refutation tree of the defence node `pos`, refuted within `bound`.
    fn refute_defense(&mut self, pos: &Position, bound: u32) -> Option<usize> {
        let id = self.open("defense")?;
        let Some(replies) = self.prober.tree_replies(pos) else {
            return Some(self.flag(id, "unknown"));
        };
        for m in replies {
            let mut after = pos.clone();
            after.make(m);
            let child = bound.saturating_sub(1);
            let mates = if child == 0 {
                Some(false)
            } else {
                self.ask(&after, child)
            };
            match mates {
                Some(false) => {
                    let next = self.refute_attack(&after, child);
                    self.add_move(id, m.to_usi(), next);
                    return Some(id);
                }
                Some(true) => {}
                None => return Some(self.flag(id, "unknown")),
            }
        }
        Some(self.flag(id, "unknown"))
    }

    /// The refutation tree of the attack node `pos`, not mating within `bound`.
    fn refute_attack(&mut self, pos: &Position, bound: u32) -> Option<usize> {
        let id = self.open("attack")?;
        let checks = self.prober.tree_checks(pos);
        if checks.is_empty() {
            return Some(self.flag(id, "noCheck"));
        }
        if bound == 0 {
            return Some(self.flag(id, "horizon"));
        }
        for m in checks {
            let mut after = pos.clone();
            after.make(m);
            let next = self.refute_defense(&after, bound - 1);
            self.add_move(id, m.to_usi(), next);
        }
        Some(id)
    }
}

/// The tree of the wrong check `usi` (move number `ply`), `child` the defence
/// node after it, `bound` the plies left (the effective cap minus `ply`):
/// a proof tree when `mates`, else a refutation tree.  The prober is reset
/// first (its tables are rebuilt by the tree's own questions).
#[allow(clippy::too_many_arguments)]
pub fn build(
    prober: &mut ClassicalProber,
    attacker: u8,
    child: &Position,
    ply: u32,
    usi: Usi,
    bound: u32,
    mates: bool,
    cap: u32,
    nodes: &mut u64,
) -> Tree {
    crate::reduce::reset_gate_prober(prober, attacker);
    let start = prober.stats().nodes;
    let mut b = Builder {
        prober,
        cap,
        truncated: false,
        limit: start.saturating_add(TREE_BUDGET),
        nodes: Vec::new(),
    };
    if mates {
        b.proof_defense(child, bound);
    } else {
        b.refute_defense(child, bound);
    }
    let (tree, truncated) = (b.nodes, b.truncated);
    *nodes += prober.stats().nodes.saturating_sub(start);
    Tree {
        ply,
        usi,
        proof: mates,
        bound,
        nodes: tree.len() as u32,
        truncated,
        tree: Value::Array(tree),
    }
}

/// `extra.ruleBProofTrees` (module docs).
pub fn to_json(trees: &[Tree], cap: u32) -> Value {
    let trees: Vec<Value> = trees
        .iter()
        .map(|t| {
            json!({
                "ply": t.ply,
                "usi": t.usi.as_str(),
                "kind": if t.proof { "proof" } else { "refutation" },
                "bound": t.bound,
                "nodes": t.nodes,
                "truncated": t.truncated,
                "tree": t.tree,
            })
        })
        .collect();
    json!({ "version": TREES_VERSION, "nodeCap": cap, "trees": trees })
}
