//! The per-row **yozume list** (`defects.yozume.list`, v1; design
//! `docs/catalog/YOZUME_LIST.md`, owner 2026-11-30 / 12-01).
//!
//! A **measurement**, never a verdict: rule B (`docs/rules.md`) still decides
//! `yozume_in_main_line` / `first_move_not_unique` and the status, and nothing
//! here reads back into them.  The list is built from what the gate already
//! has -- the solution graph of the gate, the designated main line and rule B's
//! longer alternatives ([`crate::rule_b_deep::RuleBDeep`], the record's
//! `ruleBWrongChecks`) -- so it costs no search (phase 1; the enumeration of the
//! checks after the first yozume, `--rule-b-enumerate`, is phase 2).
//!
//! # The items (`kind`)
//!
//! At every attack node `n` of the **displayed main line** (ply `p`, the
//! diagram's move number, odd):
//!
//! * `sameLength`: another correct move of `n` (distance >= 3; the root
//!   included), unless the two correct moves are a merged promotion twin;
//! * `mergedTwin`: the other move of a merged promotion twin
//!   ([`crate::exact::is_merged_promotion_twin`], not yozume under rule B);
//! * `distantDrop`: another drop of a distant drop that need not be limited
//!   ([`crate::exact::distant_drop_merge`], rule B 0.19.0, not yozume; grade
//!   `allowed`; `total.distantDrop` only when there is one);
//! * `longer`: a wrong check of `n` rule B found mating (`deep: "mate"`).
//!
//! The final move's other mates are counted only (`total.final`, design §8 Q1).
//! Variations (attack nodes of the main-line region `R` off the displayed line)
//! are counted only: `offMainLine` (nodes with several correct moves, as the
//! profile's) and `offMainLineLonger` (their wrong checks that mate).  Which
//! node of `R` a wrong check belongs to is read by enumerating `R`'s attack
//! nodes in [`crate::rule_b_deep::check_with`]'s own order (ply, then the
//! smallest USI path, then the move's USI) and matching the record's checks to
//! it in order ([`region_slots`]).
//!
//! # One item
//!
//! `{"kind","ply","move","mainMove","matePly","matePlyMax","extra","line",
//! ["lineMissing"],"rejoin","equiv","tesuji","grade","evidence"}`:
//!
//! * `matePly`: plies from `n` to the mate along the alternative (rule F's
//!   count); `matePlyMax` an upper bound when only that is known (the
//!   unbounded prover's `mateProofPlies`), `matePly` then null.
//! * `extra`: `matePly` minus the main line's plies left at `n` (0 for
//!   `sameLength` / `mergedTwin`; null without `matePly`).
//! * `line`: the alternative's line (USI, from the move to the mate).  For a
//!   graph item the displayed main line's own walk from the move (`Clean`
//!   first, then [`crate::exact::main_line_key`]), so it is a function of the
//!   graph; for a `longer` item the line rule B walked (`ruleBWrongChecks`).
//!   Null past [`LINE_PLY_CAP`] plies of the diagram (`lineMissing:
//!   "tooLong"`), or when the record has none (`lineMissing` says why).
//! * `rejoin`: the first position of the line (board, both hands, side to move:
//!   [`Position::hash`]) that is a position of the main line after the branch.
//!   `ply` is the main line's move number `q` after which the main line stands
//!   on that position (so the main line goes on with move `q + 1`); `kind`
//!   `transposition` when the line took exactly the main line's plies to get
//!   there (`q - p + 1`), `detour` when it took more (a line that loops back
//!   through the branch position itself is a detour); `linePlies` the plies of
//!   the line played until it stands there.  Null when it never does.
//! * `equiv`: `diff` -- `promotion` (the same piece from the same square to the
//!   same square, promoting on one only), `dropSquare` (the same piece dropped
//!   on another square of the same line from the defender's king, the same
//!   side of it), `origin` (the same piece type to the same square, promoting
//!   alike, from another square), `other` -- and `mergesIn` (`rejoin.ply - p`
//!   for a `transposition`, null for a detour or without a rejoin).
//! * `tesuji`: null here; the ingest fills it (`tools/catalog/yozumelist.py`,
//!   the main line's TS features on `line`).
//! * `grade`, the lightest that applies ([`Grade`], design §5): `allowed`
//!   (`mergedTwin`), `equivalent` (`diff` not `other`, a `transposition`,
//!   `mergesIn <= 2`), `nearEnd` (branching with 3 plies of the main line
//!   left), `rejoin` (any rejoin), else `full`.
//! * `evidence`: `graph` (the gate's graph: a correct move, or a longer mate
//!   within the gate's bound), `bounded` (the deep question), `unbounded` (the
//!   unbounded prover's certified mate), `kh` (phase 2, `--rule-b-enumerate`:
//!   the external oracle's mate after the deciding yozume, **not verified by
//!   us**: `matePly` null, `matePlyMax` the oracle's length plus the check,
//!   `line` the check and the oracle's PV, `lineSource: "kh"`; never a
//!   verdict, the ingest refuses a record that rests on one).
//!
//! # The row
//!
//! `{"v":1,"entries":[...],"total":{"sameLength","longer","mergedTwin","final"},
//! "truncated","unresolved":{"count","checks":[[ply,usi],...]},"complete",
//! "offMainLine","offMainLineLonger","grade","firstPly","minExtra"}`: the
//! entries the heaviest first (grade, then the earliest ply, then the
//! smallest `extra`, then the USI), at most [`ENTRY_CAP`]; `total` counted
//! before the cap.  `unresolved` the main line's wrong checks rule B left
//! open (`deep: "unknown"`, and under the strict reading a refutation only up
//! to the cap), the first [`ENTRY_CAP`] listed.  `complete`: every main-line
//! check was answered (no `skipped`, nothing unresolved, no rule-B budget-out,
//! rule B's longer alternatives were asked at all); a list of a yozume row
//! from the gate is `false` as soon as rule B stopped at the first yozume.  The
//! last four are the catalogue's core columns read before the cap: `grade` the
//! row's (the heaviest item's; `allowed` for final-move alternatives alone,
//! `clean` without any), `firstPly` / `minExtra` over the yozume items
//! (`sameLength`, `longer`).

use std::collections::{HashMap, HashSet};

use serde_json::{json, Value};

use crate::cdfpn::DisproofKind;
use crate::exact::{
    correct_moves, distant_drop_merge, is_mated_leaf, is_merged_promotion_twin, main_line_key,
    SolutionFacts, ROOT_TWIN_MERGES,
};
use crate::movegen::legal_moves_sorted;
use crate::piece::{file_of, rank_of};
use crate::position::{Move, Position, Usi};
use crate::rule_b_deep::{Deep, RuleBDeep, WrongCheck, RULE_B_BUDGET_EXHAUSTED};
use crate::solver::{Graph, Outcome};

/// `defects.yozume.list.v`.
pub const VERSION: u32 = 1;
/// The items kept (owner 2026-12-01), and the
/// unresolved checks listed.
pub const ENTRY_CAP: usize = 10;
/// An item's line is kept when it ends within this many plies of the diagram.
pub const LINE_PLY_CAP: u32 = 60;
/// `lineMissing`: the line ends past [`LINE_PLY_CAP`].
pub const LINE_MISSING_TOO_LONG: &str = "tooLong";
/// `lineMissing`: the graph walk from the move did not reach the mate.
pub const LINE_MISSING_GRAPH: &str = "graph";
/// `lineMissing`: the oracle gave no PV for its mate (phase 2).
pub const LINE_MISSING_ORACLE_PV: &str = "oraclePv";

/// The weight of an item, the lightest first (design §5); the catalogue's
/// `yozume_grade` is [`Grade::level`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Grade {
    Clean,
    Allowed,
    Equivalent,
    NearEnd,
    Rejoin,
    Full,
}

impl Grade {
    pub fn as_str(self) -> &'static str {
        match self {
            Grade::Clean => "clean",
            Grade::Allowed => "allowed",
            Grade::Equivalent => "equivalent",
            Grade::NearEnd => "nearEnd",
            Grade::Rejoin => "rejoin",
            Grade::Full => "full",
        }
    }
    /// 0 (`clean`) to 5 (`full`).
    pub fn level(self) -> u8 {
        self as u8
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    SameLength,
    Longer,
    MergedTwin,
    /// Another drop of a distant drop that need not be limited
    /// ([`crate::exact::distant_drop_merge`], rule B 0.19.0, 「遠打の非限定」).
    DistantDrop,
}

impl Kind {
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::SameLength => "sameLength",
            Kind::Longer => "longer",
            Kind::MergedTwin => "mergedTwin",
            Kind::DistantDrop => "distantDrop",
        }
    }
    /// Rule B counts it as yozume.
    pub fn yozume(self) -> bool {
        !matches!(self, Kind::MergedTwin | Kind::DistantDrop)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RejoinKind {
    Transposition,
    Detour,
}

impl RejoinKind {
    pub fn as_str(self) -> &'static str {
        match self {
            RejoinKind::Transposition => "transposition",
            RejoinKind::Detour => "detour",
        }
    }
}

/// Where an alternative's line enters the main line (module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rejoin {
    /// The main line's move number after which it stands on the position.
    pub ply: u32,
    pub kind: RejoinKind,
    /// The plies of the alternative's line played until it stands there
    /// (`linePlies`; a merged twin answered by one capture: 2).
    pub line_plies: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Diff {
    Promotion,
    DropSquare,
    Origin,
    Other,
}

impl Diff {
    pub fn as_str(self) -> &'static str {
        match self {
            Diff::Promotion => "promotion",
            Diff::DropSquare => "dropSquare",
            Diff::Origin => "origin",
            Diff::Other => "other",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Evidence {
    Graph,
    Bounded,
    Unbounded,
    /// The oracle's unverified mate (`deep: "oracleMate"`, phase 2).
    Kh,
}

impl Evidence {
    pub fn as_str(self) -> &'static str {
        match self {
            Evidence::Graph => "graph",
            Evidence::Bounded => "bounded",
            Evidence::Unbounded => "unbounded",
            Evidence::Kh => "kh",
        }
    }
}

/// One item before the order and the cap.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub kind: Kind,
    /// The branching move number (1 = the first move).
    pub ply: u32,
    pub mv: String,
    pub main_move: String,
    pub mate_ply: Option<u32>,
    pub mate_ply_max: Option<u32>,
    pub line: Option<Vec<String>>,
    pub line_missing: Option<&'static str>,
    pub rejoin: Option<Rejoin>,
    pub diff: Diff,
    pub evidence: Evidence,
}

impl Entry {
    /// `extra` on a main line of `main_len` plies.
    pub fn extra(&self, main_len: u32) -> Option<i64> {
        match self.kind {
            Kind::SameLength | Kind::MergedTwin | Kind::DistantDrop => Some(0),
            Kind::Longer => self
                .mate_ply
                .map(|m| i64::from(m) - i64::from(remaining(main_len, self.ply))),
        }
    }

    /// `equiv.mergesIn`: `rejoin.ply - ply` for a `transposition`, else
    /// `None` (a detour -- a loop back through the branch position included --
    /// does not merge in a number of the main line's plies).
    pub fn merges_in(&self) -> Option<u32> {
        self.rejoin
            .filter(|r| r.kind == RejoinKind::Transposition)
            .map(|r| r.ply.saturating_sub(self.ply))
    }

    /// The item's [`Grade`] on a main line of `main_len` plies (design §5:
    /// the lightest condition that holds).
    pub fn grade(&self, main_len: u32) -> Grade {
        if matches!(self.kind, Kind::MergedTwin | Kind::DistantDrop) {
            return Grade::Allowed;
        }
        let transposition = self
            .rejoin
            .is_some_and(|r| r.kind == RejoinKind::Transposition);
        if self.diff != Diff::Other && transposition && self.merges_in().is_some_and(|n| n <= 2) {
            return Grade::Equivalent;
        }
        if main_len >= 3 && remaining(main_len, self.ply) == 3 {
            return Grade::NearEnd;
        }
        if self.rejoin.is_some() {
            return Grade::Rejoin;
        }
        Grade::Full
    }
}

/// The main line's plies left at move number `ply` (the move itself included).
fn remaining(main_len: u32, ply: u32) -> u32 {
    main_len.saturating_sub(ply.saturating_sub(1))
}

/// Everything the list is made of, before the order and the cap.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Facts {
    pub main_len: u32,
    pub entries: Vec<Entry>,
    /// The final move's other mates (`total.final`).
    pub final_alternatives: u32,
    /// The main line's wrong checks left open, in the record's order.
    pub unresolved: Vec<(u32, String)>,
    pub complete: bool,
    pub off_main_line: u32,
    pub off_main_line_longer: u32,
}

impl Facts {
    /// The row's grade: the heaviest item's, `allowed` for final-move
    /// alternatives alone, else `clean`.
    pub fn grade(&self) -> Grade {
        let items = self.entries.iter().map(|e| e.grade(self.main_len)).max();
        let finals = (self.final_alternatives > 0).then_some(Grade::Allowed);
        items.max(finals).unwrap_or(Grade::Clean)
    }

    /// The JSON of `defects.yozume.list` (module docs).
    pub fn to_json(&self) -> Value {
        let n = self.main_len;
        let mut order: Vec<&Entry> = self.entries.iter().collect();
        order.sort_by(|a, b| severity(a, b, n));
        let count = |kind: Kind| self.entries.iter().filter(|e| e.kind == kind).count();
        let yozume = || self.entries.iter().filter(|e| e.kind.yozume());
        let entries: Vec<Value> = order
            .iter()
            .take(ENTRY_CAP)
            .map(|e| entry_json(e, n))
            .collect();
        let unresolved: Vec<Value> = self
            .unresolved
            .iter()
            .take(ENTRY_CAP)
            .map(|(ply, usi)| json!([ply, usi]))
            .collect();
        let mut total = json!({
            "sameLength": count(Kind::SameLength),
            "longer": count(Kind::Longer),
            "mergedTwin": count(Kind::MergedTwin),
            "final": self.final_alternatives,
        });
        // Rule B 0.19.0: written only when there is one, so a row without
        // the flag keeps its bytes.
        if count(Kind::DistantDrop) > 0 {
            total["distantDrop"] = json!(count(Kind::DistantDrop));
        }
        json!({
            "v": VERSION,
            "entries": entries,
            "total": total,
            "truncated": self.entries.len() > ENTRY_CAP,
            "unresolved": {"count": self.unresolved.len(), "checks": unresolved},
            "complete": self.complete,
            "offMainLine": self.off_main_line,
            "offMainLineLonger": self.off_main_line_longer,
            "grade": self.grade().as_str(),
            "firstPly": yozume().map(|e| e.ply).min(),
            "minExtra": yozume().filter_map(|e| e.extra(n)).min(),
        })
    }
}

/// The list's order (design §5): the heaviest grade first, then the
/// earliest ply, then the smallest `extra` (null last), then the USI.
fn severity(a: &Entry, b: &Entry, n: u32) -> std::cmp::Ordering {
    b.grade(n)
        .cmp(&a.grade(n))
        .then(a.ply.cmp(&b.ply))
        .then(
            a.extra(n)
                .unwrap_or(i64::MAX)
                .cmp(&b.extra(n).unwrap_or(i64::MAX)),
        )
        .then(a.mv.cmp(&b.mv))
}

fn entry_json(e: &Entry, main_len: u32) -> Value {
    let mut out = json!({
        "kind": e.kind.as_str(),
        "ply": e.ply,
        "move": e.mv,
        "mainMove": e.main_move,
        "matePly": e.mate_ply,
        "matePlyMax": e.mate_ply_max,
        "extra": e.extra(main_len),
        "line": e.line,
    });
    if e.line.is_none() {
        out["lineMissing"] = json!(e.line_missing.unwrap_or(LINE_MISSING_GRAPH));
    }
    out["rejoin"] = match e.rejoin {
        Some(r) => json!({"ply": r.ply, "kind": r.kind.as_str(), "linePlies": r.line_plies}),
        None => Value::Null,
    };
    out["equiv"] = json!({"diff": e.diff.as_str(), "mergesIn": e.merges_in()});
    out["tesuji"] = Value::Null;
    out["grade"] = json!(e.grade(main_len).as_str());
    out["evidence"] = json!(e.evidence.as_str());
    if e.evidence == Evidence::Kh && e.line.is_some() {
        // The line is the oracle's PV, not one of our walks.
        out["lineSource"] = json!("kh");
    }
    out
}

/// The first position of an alternative's line that is a position of the
/// main line after the branch (module docs).  `main_keys[i]`: the main line's
/// position after `i` moves (`main_keys[0]` the diagram); `line_keys[j - 1]`:
/// the alternative's position after its `j`-th move; `ply` the branching move
/// number.
pub fn rejoin_of(ply: u32, main_keys: &[u128], line_keys: &[u128]) -> Option<Rejoin> {
    let from = ply as usize;
    let later: HashMap<u128, usize> = main_keys
        .iter()
        .enumerate()
        .skip(from)
        .rev()
        .map(|(q, &key)| (key, q))
        .collect();
    line_keys.iter().enumerate().find_map(|(j, key)| {
        let q = *later.get(key)?;
        let took = j + 1;
        let main_took = q + 1 - from;
        Some(Rejoin {
            ply: q as u32,
            kind: if took > main_took {
                RejoinKind::Detour
            } else {
                RejoinKind::Transposition
            },
            line_plies: took as u32,
        })
    })
}

/// A move's shape for [`diff_of`]: squares as `(file, rank)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoveShape {
    pub drop: bool,
    pub from: (i32, i32),
    pub to: (i32, i32),
    /// The piece type moved or dropped (`PT_*`).
    pub piece: u8,
    pub promote: bool,
}

impl MoveShape {
    pub fn of(m: Move) -> Self {
        let at = |sq: u8| (file_of(sq as usize) as i32, rank_of(sq as usize) as i32);
        MoveShape {
            drop: m.is_drop(),
            from: if m.is_drop() { (-1, -1) } else { at(m.from) },
            to: at(m.to),
            piece: m.piece,
            promote: m.promote,
        }
    }
}

/// `equiv.diff` of the alternative `alt` against the main move `main` (module
/// docs), `king` the defender's king.
pub fn diff_of(main: MoveShape, alt: MoveShape, king: Option<(i32, i32)>) -> Diff {
    if main.drop != alt.drop || main.piece != alt.piece {
        return Diff::Other;
    }
    if main.drop {
        let on_one_ray = |a: (i32, i32), b: (i32, i32), k: (i32, i32)| {
            let (ax, ay, bx, by) = (a.0 - k.0, a.1 - k.1, b.0 - k.0, b.1 - k.1);
            let line =
                |x: i32, y: i32| (x, y) != (0, 0) && (x == 0 || y == 0 || x.abs() == y.abs());
            line(ax, ay) && line(bx, by) && ax.signum() == bx.signum() && ay.signum() == by.signum()
        };
        return match king {
            Some(k) if main.to != alt.to && on_one_ray(main.to, alt.to, k) => Diff::DropSquare,
            _ => Diff::Other,
        };
    }
    if main.from == alt.from && main.to == alt.to && main.promote != alt.promote {
        return Diff::Promotion;
    }
    if main.to == alt.to && main.from != alt.from && main.promote == alt.promote {
        return Diff::Origin;
    }
    Diff::Other
}

/// `position` after the USI move `usi`, if it is legal there.
fn after(position: &Position, usi: &str) -> Option<(Move, Position)> {
    let m = legal_moves_sorted(position)
        .into_iter()
        .find(|m| m.to_usi().as_str() == usi)?;
    let mut next = position.clone();
    next.make(m);
    Some((m, next))
}

/// The keys of the positions after each move of `line` from `start`; `None`
/// when a move is not legal.
fn line_keys(start: &Position, line: &[String]) -> Option<Vec<u128>> {
    let mut position = start.clone();
    let mut out = Vec::with_capacity(line.len());
    for usi in line {
        position = after(&position, usi)?.1;
        out.push(position.hash());
    }
    Some(out)
}

/// The attack nodes of `R` with distance >= 3 in
/// [`crate::rule_b_deep::check_with`]'s order -- by ply, then by the smallest
/// USI path from the root -- each as `(ply - 1, node id)`.  Kept in step with
/// that function by hand (it is not exported, and the record does not name
/// the node of a check); [`region_slots`] says when they part.
fn region_attack_nodes<'g>(graph: &'g Graph, facts: &mut SolutionFacts<'g>) -> Vec<(u32, u32)> {
    let Some(root_distance) = graph.node(graph.root).and_then(|root| root.distance()) else {
        return Vec::new();
    };
    let mut paths: HashMap<u32, Vec<String>> = HashMap::new();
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
    nodes.into_iter().map(|(ply, _, id)| (ply, id)).collect()
}

/// The node of each of `deep`'s checks: `R`'s wrong-check slots
/// (`(move number, USI, node)`, in [`region_attack_nodes`]' order, the moves
/// of a node in USI order) matched to the checks in order, a slot the record
/// left out (a walk's `checksExhausted` under the bounded reading) skipped.
/// `None` when the checks do not all match: the record and this enumeration
/// parted, and the caller cannot tell the main line's checks apart.
fn region_slots(graph: &Graph, nodes: &[(u32, u32)], checks: &[WrongCheck]) -> Option<Vec<u32>> {
    let mut out = Vec::with_capacity(checks.len());
    let mut next = checks.iter().peekable();
    for &(ply0, id) in nodes {
        let Some(node) = graph.node(id) else {
            continue;
        };
        let correct: Vec<Usi> = correct_moves(node).iter().map(|m| m.usi()).collect();
        let mut moves: Vec<Usi> = node.moves().iter().map(|m| m.usi()).collect();
        moves.sort_by(|a, b| a.as_str().cmp(b.as_str()));
        for usi in moves {
            if correct.contains(&usi) {
                continue;
            }
            if next
                .next_if(|c| c.ply == ply0 + 1 && c.usi == usi)
                .is_some()
            {
                out.push(id);
            }
        }
    }
    next.peek().is_none().then_some(out)
}

/// The displayed main line's walk from `start` ([`crate::exact::designated_main_line`]
/// step 2: the child whose `Clean` is the node's own, then
/// [`main_line_key`]), to the mate; `None` when it does not reach one.
fn designated_walk<'g>(
    facts: &mut SolutionFacts<'g>,
    graph: &'g Graph,
    start: u32,
) -> Option<Vec<String>> {
    let mut out = Vec::new();
    let mut walked = HashSet::new();
    let mut current = start;
    loop {
        if !walked.insert(current) {
            return None;
        }
        let node = graph.node(current)?;
        if is_mated_leaf(node) {
            return Some(out);
        }
        let want = facts.clean(current);
        let edges = facts.region_moves(node);
        let chosen = edges
            .iter()
            .copied()
            .filter(|m| m.next().is_none_or(|next| facts.clean(next) == want))
            .min_by_key(|m| main_line_key(m.usi()))?;
        out.push(chosen.usi().as_str().to_string());
        match chosen.next() {
            Some(next) => current = next,
            None => {
                let mates = node.attack()
                    && chosen.outcome() == Outcome::Mate
                    && chosen.distance() == Some(1);
                return mates.then_some(out);
            }
        }
    }
}

/// An item's line (cut past [`LINE_PLY_CAP`]), `rejoin` and `diff` from its
/// branch position (`positions[i]`: the main line's position after `i` moves,
/// `keys` their hashes).
fn finish_entry(entry: &mut Entry, positions: &[Position], keys: &[u128], attacker: u8) {
    let defender = 1 - attacker;
    let king_at = |position: &Position| {
        let sq = position.king_square(defender) as usize;
        (sq < 81).then(|| (file_of(sq) as i32, rank_of(sq) as i32))
    };
    let Some(branch) = positions.get((entry.ply.max(1) - 1) as usize) else {
        return;
    };
    if let Some(line) = &entry.line {
        if entry.ply - 1 + line.len() as u32 > LINE_PLY_CAP {
            entry.line = None;
            entry.line_missing = Some(LINE_MISSING_TOO_LONG);
        }
    }
    if let Some(line) = &entry.line {
        entry.rejoin = line_keys(branch, line).and_then(|k| rejoin_of(entry.ply, keys, &k));
    }
    entry.diff = match (after(branch, &entry.main_move), after(branch, &entry.mv)) {
        (Some((a, _)), Some((b, _))) => {
            diff_of(MoveShape::of(a), MoveShape::of(b), king_at(branch))
        }
        _ => Diff::Other,
    };
}

/// Phase 2 (`--rule-b-enumerate`): the main line's mating checks `checks`
/// (from the diagram `root`, the attacker `attacker` to move, the designated
/// main line `main_line`) in the list's severity order ([`Facts::to_json`]'s),
/// as indices into `checks`, so that rule B re-proves the oracle's mates the
/// list shows first.  Each check is graded as its `longer` item would be
/// ([`longer_entry`]: an oracle mate on the oracle's line).
pub fn severity_order(
    root: &Position,
    attacker: u8,
    main_line: &[Usi],
    checks: &[&WrongCheck],
) -> Vec<usize> {
    let main: Vec<String> = main_line.iter().map(|u| u.as_str().to_string()).collect();
    let mut positions = vec![root.clone()];
    for usi in &main {
        match positions.last().and_then(|p| after(p, usi)) {
            Some((_, next)) => positions.push(next),
            None => break,
        }
    }
    let keys: Vec<u128> = positions.iter().map(Position::hash).collect();
    let n = main.len() as u32;
    let entries: Vec<Entry> = checks
        .iter()
        .map(|c| {
            let main_move = main
                .get((c.ply.max(1) - 1) as usize)
                .cloned()
                .unwrap_or_default();
            let mut e = longer_entry(c, &main_move);
            finish_entry(&mut e, &positions, &keys, attacker);
            e
        })
        .collect();
    let mut order: Vec<usize> = (0..entries.len()).collect();
    order.sort_by(|&a, &b| severity(&entries[a], &entries[b], n));
    order
}

/// Builds the list's [`Facts`] of a gate's solved `graph` (the attacker
/// `attacker` to move at the root), its designated main line `main_line`,
/// rule B's longer alternatives `deep` (`None`: not asked) and the gate's
/// `reasons`.  `None` without a main line or when the main line does not
/// replay on the graph's root.
pub fn collect(
    graph: &Graph,
    attacker: u8,
    main_line: &[Usi],
    deep: Option<&RuleBDeep>,
    reasons: &[String],
) -> Option<Facts> {
    if main_line.is_empty() {
        return None;
    }
    let main: Vec<String> = main_line.iter().map(|u| u.as_str().to_string()).collect();
    let main_len = main.len() as u32;
    // The main line's positions (0: the diagram) and nodes.
    let mut positions = vec![graph.node(graph.root)?.position()];
    for usi in &main {
        let next = after(positions.last()?, usi)?.1;
        positions.push(next);
    }
    let keys: Vec<u128> = positions.iter().map(Position::hash).collect();
    let mut main_ids: Vec<Option<u32>> = vec![Some(graph.root)];
    for usi in &main {
        let next = main_ids
            .last()
            .copied()
            .flatten()
            .and_then(|id| graph.node(id))
            .and_then(|node| {
                node.moves()
                    .iter()
                    .find(|m| m.usi().as_str() == usi)
                    .and_then(|m| m.next())
            });
        main_ids.push(next);
    }
    let on_main: HashSet<u32> = main_ids.iter().flatten().copied().collect();
    let finish = |entry: &mut Entry| finish_entry(entry, &positions, &keys, attacker);

    let mut facts = SolutionFacts::new(graph, attacker);
    let mut out = Facts {
        main_len,
        ..Facts::default()
    };
    // Graph items: the main line's attack nodes.
    for (i, usi) in main.iter().enumerate().step_by(2) {
        let Some(node) = main_ids[i].and_then(|id| graph.node(id)) else {
            continue;
        };
        if !node.attack() {
            continue;
        }
        let correct = correct_moves(node);
        let mut others: Vec<&crate::solver::GraphMove> = correct
            .iter()
            .copied()
            .filter(|m| m.usi().as_str() != usi)
            .collect();
        others.sort_by(|a, b| a.usi().as_str().cmp(b.usi().as_str()));
        let d = node.distance().unwrap_or(0);
        if d == 1 {
            out.final_alternatives += others.len() as u32;
            continue;
        }
        if d < 3 || correct.len() < 2 {
            continue;
        }
        let merged = is_merged_promotion_twin(&mut facts, node)
            && (node.id() != graph.root || ROOT_TWIN_MERGES);
        let distant = !merged && distant_drop_merge(&mut facts, node, main_len).is_some();
        for m in others {
            let walk = m
                .next()
                .and_then(|next| designated_walk(&mut facts, graph, next));
            let line = walk.map(|rest| {
                std::iter::once(m.usi().as_str().to_string())
                    .chain(rest)
                    .collect::<Vec<_>>()
            });
            let line = line.filter(|l| l.len() as u32 == d);
            let mut entry = Entry {
                kind: if merged {
                    Kind::MergedTwin
                } else if distant {
                    Kind::DistantDrop
                } else {
                    Kind::SameLength
                },
                ply: i as u32 + 1,
                mv: m.usi().as_str().to_string(),
                main_move: usi.clone(),
                mate_ply: Some(d),
                mate_ply_max: None,
                line_missing: line.is_none().then_some(LINE_MISSING_GRAPH),
                line,
                rejoin: None,
                diff: Diff::Other,
                evidence: Evidence::Graph,
            };
            finish(&mut entry);
            out.entries.push(entry);
        }
    }
    // Off the displayed line: `R`'s attack nodes with several correct moves.
    let nodes = region_attack_nodes(graph, &mut facts);
    for &(_, id) in &nodes {
        let Some(node) = graph.node(id) else {
            continue;
        };
        if on_main.contains(&id) || correct_moves(node).len() < 2 {
            continue;
        }
        let merged =
            is_merged_promotion_twin(&mut facts, node) && (id != graph.root || ROOT_TWIN_MERGES);
        if !merged && distant_drop_merge(&mut facts, node, main_len).is_none() {
            out.off_main_line += 1;
        }
    }
    // Rule B's longer alternatives.
    let budget_out = reasons.iter().any(|r| r == RULE_B_BUDGET_EXHAUSTED);
    let mut complete = deep.is_some() && !budget_out;
    if let Some(deep) = deep {
        let slots = region_slots(graph, &nodes, &deep.checks);
        if slots.is_none() {
            complete = false;
        }
        for (k, c) in deep.checks.iter().enumerate() {
            let main_node = main_ids.get((c.ply - 1) as usize).copied().flatten();
            let here = match &slots {
                Some(ids) => Some(ids[k]) == main_node,
                // Parted from the record: the main line's node when the move
                // is one of its wrong checks (never a check of two nodes).
                None => main_node.and_then(|id| graph.node(id)).is_some_and(|node| {
                    node.moves().iter().any(|m| m.usi() == c.usi)
                        && !correct_moves(node).iter().any(|m| m.usi() == c.usi)
                }),
            };
            let open = c.deep == Deep::Unknown
                || (deep.strict && c.deep == Deep::NoMate(DisproofKind::Horizon));
            if !here {
                if matches!(c.deep, Deep::Mate | Deep::OracleMate) {
                    out.off_main_line_longer += 1;
                }
                continue;
            }
            if c.deep == Deep::Skipped || open {
                complete = false;
            }
            if open {
                out.unresolved.push((c.ply, c.usi.as_str().to_string()));
            }
            if !matches!(c.deep, Deep::Mate | Deep::OracleMate) {
                continue;
            }
            let mut entry = longer_entry(c, &main[(c.ply - 1) as usize]);
            finish(&mut entry);
            out.entries.push(entry);
        }
    }
    out.complete = complete;
    Some(out)
}

/// The `longer` item of a wrong check rule B found mating (before its
/// `rejoin` and `diff`); an oracle's unverified mate (`oracleMate`, phase 2)
/// on the oracle's length and PV, `evidence: "kh"`.
pub fn longer_entry(c: &WrongCheck, main_move: &str) -> Entry {
    if c.deep == Deep::OracleMate {
        let oracle = c.oracle.as_ref();
        let line = oracle.and_then(|o| o.pv.as_ref()).map(|pv| {
            std::iter::once(c.usi.as_str().to_string())
                .chain(pv.iter().cloned())
                .collect::<Vec<_>>()
        });
        return Entry {
            kind: Kind::Longer,
            ply: c.ply,
            mv: c.usi.as_str().to_string(),
            main_move: main_move.to_string(),
            mate_ply: None,
            // The oracle's length from the position after the check, plus
            // the check itself (as `matePly` counts).
            mate_ply_max: oracle.and_then(|o| o.mate_len).map(|n| n + 1),
            line_missing: line.is_none().then_some(LINE_MISSING_ORACLE_PV),
            line,
            rejoin: None,
            diff: Diff::Other,
            evidence: Evidence::Kh,
        };
    }
    let unbounded = c.unbounded.as_ref().filter(|u| u.certified_mate());
    let first = c
        .first
        .filter(|f| f.verdict == crate::cdfpn::unbounded::NoMate::Mate && f.settled);
    // The oracle's mate taken on its word (the production default, owner
    // 2026-12-01): its length, `evidence: "kh"` (an audit's certified mate
    // makes it ours).
    let kh = c
        .oracle
        .as_ref()
        .filter(|o| matches!(o.reproof, Some((crate::rule_b_deep::Reproof::Kh, _))));
    let mate_ply_max = if c.mate_ply.is_some() {
        None
    } else {
        unbounded
            .map(|u| u.mate_proof_plies)
            .or(first.map(|f| f.mate_proof_plies))
            .filter(|&n| n > 0)
            .or(kh.and_then(|o| o.mate_len).map(|n| n + 1))
    };
    let evidence = if c.gate_kind.is_none() {
        Evidence::Graph
    } else if unbounded.is_some() || first.is_some() {
        Evidence::Unbounded
    } else if kh.is_some() {
        Evidence::Kh
    } else {
        Evidence::Bounded
    };
    let line = c.line.as_ref().map(|line| {
        line.iter()
            .map(|u| u.as_str().to_string())
            .collect::<Vec<_>>()
    });
    Entry {
        kind: Kind::Longer,
        ply: c.ply,
        mv: c.usi.as_str().to_string(),
        main_move: main_move.to_string(),
        mate_ply: c.mate_ply,
        mate_ply_max,
        line_missing: if line.is_none() {
            Some(
                c.line_missing
                    .unwrap_or(crate::rule_b_deep::LINE_MISSING_BUDGET),
            )
        } else {
            None
        },
        line,
        rejoin: None,
        diff: Diff::Other,
        evidence,
    }
}

/// Whether `deep`'s checks all match `R`'s wrong-check slots in order
/// ([`region_slots`]): the enumeration here is in step with
/// [`crate::rule_b_deep::check_with`]'s.  For the tests.
#[doc(hidden)]
pub fn checks_aligned(graph: &Graph, attacker: u8, deep: &RuleBDeep) -> bool {
    let mut facts = SolutionFacts::new(graph, attacker);
    let nodes = region_attack_nodes(graph, &mut facts);
    region_slots(graph, &nodes, &deep.checks).is_some()
}

/// `defects.yozume.list` of a gate's solve ([`collect`], then
/// [`Facts::to_json`]).
pub fn build(
    graph: &Graph,
    attacker: u8,
    main_line: &[Usi],
    deep: Option<&RuleBDeep>,
    reasons: &[String],
) -> Option<Value> {
    collect(graph, attacker, main_line, deep, reasons).map(|facts| facts.to_json())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rule_b_deep::{CheckNodes, LINE_MISSING_NOT_WALKED};

    fn entry(kind: Kind, ply: u32, mv: &str) -> Entry {
        Entry {
            kind,
            ply,
            mv: mv.to_string(),
            main_move: "2b2a".to_string(),
            mate_ply: Some(5),
            mate_ply_max: None,
            line: Some(vec![mv.to_string()]),
            line_missing: None,
            rejoin: None,
            diff: Diff::Other,
            evidence: Evidence::Graph,
        }
    }

    fn shape(drop: bool, from: (i32, i32), to: (i32, i32), piece: u8, promote: bool) -> MoveShape {
        MoveShape {
            drop,
            from,
            to,
            piece,
            promote,
        }
    }

    #[test]
    fn rejoin_is_the_first_main_position_after_the_branch() {
        // main: 0 -> 1 -> 2 -> 3 -> 4 -> 5 (keys 10..15), branch at move 1
        let main = [10u128, 11, 12, 13, 14, 15];
        // two plies to the main line's position after move 2: a transposition
        assert_eq!(
            rejoin_of(1, &main, &[90, 12, 13]),
            Some(Rejoin {
                ply: 2,
                kind: RejoinKind::Transposition,
                line_plies: 2,
            })
        );
        // four plies to the position after move 2: a detour
        assert_eq!(
            rejoin_of(1, &main, &[90, 91, 92, 12]),
            Some(Rejoin {
                ply: 2,
                kind: RejoinKind::Detour,
                line_plies: 4,
            })
        );
        // the diagram (before the branch) is no rejoin; nothing else matches
        assert_eq!(rejoin_of(1, &main, &[10, 91, 92]), None);
        // branching at move 3: the position after move 2 is before the branch
        assert_eq!(rejoin_of(3, &main, &[12, 93]), None);
        assert_eq!(
            rejoin_of(3, &main, &[90, 91, 92, 15]),
            Some(Rejoin {
                ply: 5,
                kind: RejoinKind::Detour,
                line_plies: 4,
            })
        );
        // a loop back through the branch position (after move 2), then the
        // main move: a detour of five plies, entering after move 3
        assert_eq!(
            rejoin_of(3, &main, &[90, 91, 92, 12, 13]),
            Some(Rejoin {
                ply: 3,
                kind: RejoinKind::Detour,
                line_plies: 5,
            })
        );
    }

    #[test]
    fn diff_classes() {
        let king = Some((4, 0));
        // promotion: same piece, same squares, one promotes
        let a = shape(false, (4, 3), (4, 2), 6, true);
        let b = shape(false, (4, 3), (4, 2), 6, false);
        assert_eq!(diff_of(a, b, king), Diff::Promotion);
        // origin: same piece type and destination, another square
        let c = shape(false, (3, 3), (4, 2), 6, true);
        assert_eq!(diff_of(a, c, king), Diff::Origin);
        // ... promoting differently is not an origin difference
        assert_eq!(diff_of(b, c, king), Diff::Other);
        // dropSquare: a rook dropped on the king's file, nearer or farther
        let far = shape(true, (-1, -1), (4, 8), 7, false);
        let near = shape(true, (-1, -1), (4, 3), 7, false);
        assert_eq!(diff_of(far, near, king), Diff::DropSquare);
        // ... on the diagonal too, the same side of the king
        let d1 = shape(true, (-1, -1), (6, 2), 5, false);
        let d2 = shape(true, (-1, -1), (8, 4), 5, false);
        assert_eq!(diff_of(d1, d2, king), Diff::DropSquare);
        // the other side of the king, another line, another piece: other
        let other_side = shape(true, (-1, -1), (2, 2), 5, false);
        assert_eq!(diff_of(d1, other_side, king), Diff::Other);
        let off_line = shape(true, (-1, -1), (5, 8), 7, false);
        assert_eq!(diff_of(far, off_line, king), Diff::Other);
        let gold = shape(true, (-1, -1), (4, 3), 4, false);
        assert_eq!(diff_of(far, gold, king), Diff::Other);
        assert_eq!(diff_of(far, near, None), Diff::Other);
        // a drop against a board move
        assert_eq!(diff_of(far, a, king), Diff::Other);
    }

    #[test]
    fn grades_take_the_lightest_condition() {
        let n = 9;
        let mut e = entry(Kind::MergedTwin, 1, "3c2b");
        assert_eq!(e.grade(n), Grade::Allowed);
        e.kind = Kind::SameLength;
        assert_eq!(e.grade(n), Grade::Full);
        e.rejoin = Some(Rejoin {
            ply: 3,
            kind: RejoinKind::Transposition,
            line_plies: 2,
        });
        // a rejoin of another kind of move
        assert_eq!(e.grade(n), Grade::Rejoin);
        e.diff = Diff::DropSquare;
        assert_eq!(e.merges_in(), Some(2));
        assert_eq!(e.grade(n), Grade::Equivalent);
        // three plies to merge is not equivalent
        e.rejoin = Some(Rejoin {
            ply: 4,
            kind: RejoinKind::Transposition,
            line_plies: 2,
        });
        assert_eq!(e.grade(n), Grade::Rejoin);
        // a detour never is, and has no mergesIn
        e.rejoin = Some(Rejoin {
            ply: 2,
            kind: RejoinKind::Detour,
            line_plies: 4,
        });
        assert_eq!(e.merges_in(), None);
        assert_eq!(e.grade(n), Grade::Rejoin);
        // branching three plies from the end: nearEnd, lighter than rejoin
        e.ply = 7;
        assert_eq!(e.grade(n), Grade::NearEnd);
        e.rejoin = None;
        assert_eq!(e.grade(n), Grade::NearEnd);
        assert!(Grade::Clean < Grade::Allowed && Grade::Allowed < Grade::Equivalent);
        assert!(Grade::Equivalent < Grade::NearEnd && Grade::NearEnd < Grade::Rejoin);
        assert!(Grade::Rejoin < Grade::Full);
        assert_eq!(Grade::Full.level(), 5);
    }

    #[test]
    fn the_order_and_the_cap() {
        let mut facts = Facts {
            main_len: 9,
            complete: true,
            ..Facts::default()
        };
        // twelve longer items at moves 1 and 3 with lengths 11..; a light one
        for k in 0..12u32 {
            let mut e = entry(Kind::Longer, 1 + 2 * (k % 2), &format!("{}a1b", k % 9 + 1));
            e.mv = format!("{}{}", e.mv, k);
            e.mate_ply = Some(11 + 2 * (k / 2));
            out_push(&mut facts, e);
        }
        let mut light = entry(Kind::MergedTwin, 1, "1a1b+");
        light.mate_ply = Some(9);
        out_push(&mut facts, light);
        let json = facts.to_json();
        assert_eq!(json["truncated"], json!(true));
        assert_eq!(json["entries"].as_array().unwrap().len(), ENTRY_CAP);
        assert_eq!(
            json["total"],
            json!({"sameLength": 0, "longer": 12, "mergedTwin": 1, "final": 0})
        );
        let entries = json["entries"].as_array().unwrap();
        // all full; ply 1 first, then the smaller extra
        assert!(entries.iter().all(|e| e["grade"] == json!("full")));
        let keys: Vec<(u64, i64)> = entries
            .iter()
            .map(|e| (e["ply"].as_u64().unwrap(), e["extra"].as_i64().unwrap()))
            .collect();
        let mut sorted = keys.clone();
        sorted.sort();
        assert_eq!(keys, sorted);
        assert_eq!(keys[0], (1, 2));
        // the light item is cut, the row's grade is the heaviest
        assert!(!entries.iter().any(|e| e["kind"] == json!("mergedTwin")));
        assert_eq!(json["grade"], json!("full"));
        assert_eq!(json["firstPly"], json!(1));
        assert_eq!(json["minExtra"], json!(2));
    }

    fn out_push(facts: &mut Facts, e: Entry) {
        facts.entries.push(e);
    }

    #[test]
    fn a_row_without_items() {
        let mut facts = Facts {
            main_len: 5,
            complete: true,
            ..Facts::default()
        };
        let json = facts.to_json();
        assert_eq!(json["grade"], json!("clean"));
        assert_eq!(json["firstPly"], Value::Null);
        assert_eq!(json["minExtra"], Value::Null);
        assert_eq!(json["truncated"], json!(false));
        facts.final_alternatives = 2;
        let json = facts.to_json();
        assert_eq!(json["grade"], json!("allowed"));
        assert_eq!(json["total"]["final"], json!(2));
        assert_eq!(json["entries"], json!([]));
    }

    fn check(ply: u32, usi: &str, deep: Deep) -> WrongCheck {
        WrongCheck {
            ply,
            usi: crate::position::Move::from_usi(usi).unwrap().to_usi(),
            gate_kind: Some(DisproofKind::Horizon),
            deep,
            mate_ply: None,
            detour: false,
            line: None,
            line_missing: None,
            repetitions: None,
            unbounded: None,
            nodes: CheckNodes::default(),
            first: None,
            oracle: None,
        }
    }

    #[test]
    fn a_longer_item_reads_the_record() {
        // bounded: its length and line
        let mut c = check(3, "4e4g", Deep::Mate);
        c.mate_ply = Some(17);
        c.line = Some(vec![crate::position::Move::from_usi("4e4g")
            .unwrap()
            .to_usi()]);
        let e = longer_entry(&c, "5d4d");
        assert_eq!(e.evidence, Evidence::Bounded);
        assert_eq!(e.mate_ply, Some(17));
        assert_eq!(e.mate_ply_max, None);
        assert_eq!(e.line, Some(vec!["4e4g".to_string()]));
        assert_eq!(e.extra(15), Some(17 - 13));
        // a longer mate in the graph: evidence graph, a line not walked
        let mut g = check(1, "3a3b", Deep::Mate);
        g.gate_kind = None;
        g.mate_ply = Some(19);
        g.line_missing = Some(LINE_MISSING_NOT_WALKED);
        let e = longer_entry(&g, "2b2a");
        assert_eq!(e.evidence, Evidence::Graph);
        assert_eq!(e.line, None);
        assert_eq!(e.line_missing, Some(LINE_MISSING_NOT_WALKED));
        // the unbounded prover's mate: only an upper bound
        let mut u = check(5, "5c4d", Deep::Mate);
        u.line_missing = Some(crate::rule_b_deep::LINE_MISSING_UNBOUNDED);
        u.first = Some(crate::rule_b_deep::FirstAnswer {
            verdict: crate::cdfpn::unbounded::NoMate::Mate,
            nodes: 10,
            mate_proof_plies: 23,
            settled: true,
            only: true,
        });
        let e = longer_entry(&u, "6c5c");
        assert_eq!(e.evidence, Evidence::Unbounded);
        assert_eq!((e.mate_ply, e.mate_ply_max), (None, Some(23)));
        assert_eq!(e.extra(9), None);
        let mut facts = Facts {
            main_len: 9,
            ..Facts::default()
        };
        facts.entries.push(e);
        let json = facts.to_json();
        assert_eq!(json["entries"][0]["matePlyMax"], json!(23));
        assert_eq!(json["entries"][0]["lineMissing"], json!("unbounded"));
        assert_eq!(json["minExtra"], Value::Null);
        assert_eq!(json["firstPly"], json!(5));
    }

    #[test]
    fn the_json_shape() {
        let mut e = entry(Kind::SameLength, 3, "G*1c");
        e.main_move = "G*1b".to_string();
        e.rejoin = Some(Rejoin {
            ply: 4,
            kind: RejoinKind::Transposition,
            line_plies: 2,
        });
        e.diff = Diff::DropSquare;
        let facts = Facts {
            main_len: 7,
            entries: vec![e],
            final_alternatives: 1,
            unresolved: vec![(1, "R*2a".to_string())],
            complete: false,
            off_main_line: 2,
            off_main_line_longer: 1,
        };
        assert_eq!(
            facts.to_json(),
            json!({
                "v": 1,
                "entries": [{
                    "kind": "sameLength", "ply": 3, "move": "G*1c", "mainMove": "G*1b",
                    "matePly": 5, "matePlyMax": null, "extra": 0, "line": ["G*1c"],
                    "rejoin": {"ply": 4, "kind": "transposition", "linePlies": 2},
                    "equiv": {"diff": "dropSquare", "mergesIn": 1},
                    "tesuji": null, "grade": "equivalent", "evidence": "graph"
                }],
                "total": {"sameLength": 1, "longer": 0, "mergedTwin": 0, "final": 1},
                "truncated": false,
                "unresolved": {"count": 1, "checks": [[1, "R*2a"]]},
                "complete": false,
                "offMainLine": 2,
                "offMainLineLonger": 1,
                "grade": "equivalent",
                "firstPly": 3,
                "minExtra": 0
            })
        );
    }
}
