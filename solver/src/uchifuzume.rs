//! Uchifuzume (打歩詰) on a main line: the Rust match of the TypeScript
//! `lineUchifuzume` (`tools/puzzle-pipeline/src/tesuji-line.ts`), whose
//! definitions are the canonical ones (a replay, no search).
//!
//! - `ufz`: at each attacker turn, the pawn drops legal when a mating pawn drop
//!   is allowed and illegal otherwise (each mates: a pawn-drop-mate position the
//!   line steps past), in the TypeScript generation order.
//! - `non_promo_ufz`: at each attacker board move that does not promote where
//!   the promotion is legal, the line replayed from there with the promotion,
//!   up to the first later attacker pawn drop of the line; that drop is listed
//!   when it is illegal there and legal but for uchifuzume (the 不成 avoids
//!   uchifuzume, 打歩詰回避の不成).  The replay stops at a main-line move that
//!   is not legal after the promotion.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::{json, Value};

use crate::cdfpn::ClassicalProber;
use crate::exact::{correct_moves, SolutionFacts};
use crate::movegen::MoveBuf;
use crate::position::{Move, Position, Usi};
use crate::solver::{Graph, Outcome};

/// An attacker turn where a pawn drop would mate but is illegal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UchifuzumePoint {
    /// 1-based ply of the attacker turn.
    pub ply: u32,
    pub drops: Vec<Usi>,
}

/// A 不成 that avoids uchifuzume.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NonPromoUchifuzume {
    /// 1-based ply of the non-promotion.
    pub non_promo_ply: u32,
    pub mv: Usi,
    /// 1-based ply of the later pawn drop the promotion would make uchifuzume.
    pub pawn_drop_ply: u32,
    pub drop: Usi,
}

/// Both scans of [`line_uchifuzume`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LineUchifuzume {
    pub ufz: Vec<UchifuzumePoint>,
    pub non_promo_ufz: Vec<NonPromoUchifuzume>,
}

impl LineUchifuzume {
    /// The tesuji column `n_non_promo_ufz` (tesuji-5, TS `lineTesuji`'s
    /// `nonPromoUfz`): the number of 打歩詰回避の不成.
    pub fn non_promo_count(&self) -> usize {
        self.non_promo_ufz.len()
    }

    /// The tesuji column `non_promo_ufz_gap` (TS `nonPromoUfzGap`): the
    /// largest `mate_ply - pawn_drop_ply` (the mate's length less the route's,
    /// which ends at the pawn drop the 不成 keeps legal), `None` without a 不成.
    pub fn non_promo_gap(&self, mate_ply: u32) -> Option<u32> {
        self.non_promo_ufz
            .iter()
            .map(|n| mate_ply.saturating_sub(n.pawn_drop_ply))
            .max()
    }

    /// The main line's pawn-drop-mate turns: `mate_ply` - the first such
    /// ply, `None` without one.
    pub fn ufz_gap(&self, mate_ply: u32) -> Option<u32> {
        self.ufz.first().map(|p| mate_ply.saturating_sub(p.ply))
    }

    /// `extra.uchifuzume.mainLine` (the record's main-line block):
    /// `{"ufz":[{"ply","drops"}],"ufzGap","nonPromoUfz":[{"nonPromoPly",
    /// "move","pawnDropPly","drop"}],"nNonPromoUfz","nonPromoUfzGap"}`.
    pub fn to_json(&self, mate_ply: u32) -> Value {
        let ufz: Vec<Value> = self
            .ufz
            .iter()
            .map(|p| {
                json!({
                    "ply": p.ply,
                    "drops": p.drops.iter().map(|u| u.as_str()).collect::<Vec<_>>(),
                })
            })
            .collect();
        let non_promo: Vec<Value> = self
            .non_promo_ufz
            .iter()
            .map(|n| {
                json!({
                    "nonPromoPly": n.non_promo_ply,
                    "move": n.mv.as_str(),
                    "pawnDropPly": n.pawn_drop_ply,
                    "drop": n.drop.as_str(),
                })
            })
            .collect();
        json!({
            "ufz": ufz,
            "ufzGap": self.ufz_gap(mate_ply),
            "nonPromoUfz": non_promo,
            "nNonPromoUfz": self.non_promo_count(),
            "nonPromoUfzGap": self.non_promo_gap(mate_ply),
        })
    }
}

/// The moves of `pos` in generation order, with or without the uchifuzume rule.
fn moves(buf: &mut MoveBuf, pos: &Position, enforce: bool) -> Vec<Move> {
    let mut work = pos.clone();
    let range = buf.gen_legal(&mut work, enforce);
    let out = buf.buf[range.clone()].to_vec();
    buf.buf.truncate(range.start);
    out
}

fn find(moves: &[Move], usi: &str) -> Option<Move> {
    moves.iter().copied().find(|m| m.to_usi().as_str() == usi)
}

/// The uchifuzume scans of the main line `line` from `start` (module docs).
/// Errs on a main-line move that is not legal.
pub fn line_uchifuzume(start: &Position, line: &[&str]) -> Result<LineUchifuzume, String> {
    let mut buf = MoveBuf::new();
    let mut out = LineUchifuzume::default();
    let mut pos = start.clone();
    for (i, &usi) in line.iter().enumerate() {
        let legal = moves(&mut buf, &pos, true);
        if i % 2 == 0 {
            let drops: Vec<Usi> = moves(&mut buf, &pos, false)
                .into_iter()
                .filter(|m| !legal.contains(m))
                .map(|m| m.to_usi())
                .collect();
            if !drops.is_empty() {
                out.ufz.push(UchifuzumePoint {
                    ply: i as u32 + 1,
                    drops,
                });
            }
            let promo = format!("{usi}+");
            if !usi.contains('*') && !usi.ends_with('+') {
                if let Some(p) = find(&legal, &promo) {
                    let mut q = pos.clone();
                    q.make(p);
                    for (j, &next) in line.iter().enumerate().skip(i + 1) {
                        let lg = moves(&mut buf, &q, true);
                        let found = find(&lg, next);
                        if j % 2 == 0 && next.starts_with("P*") && found.is_none() {
                            if find(&moves(&mut buf, &q, false), next).is_some() {
                                out.non_promo_ufz.push(NonPromoUchifuzume {
                                    non_promo_ply: i as u32 + 1,
                                    mv: Move::from_usi(usi)?.to_usi(),
                                    pawn_drop_ply: j as u32 + 1,
                                    drop: Move::from_usi(next)?.to_usi(),
                                });
                            }
                            break;
                        }
                        let Some(m) = found else {
                            break;
                        };
                        q.make(m);
                    }
                }
            }
        }
        let m = find(&legal, usi).ok_or_else(|| format!("illegal move at ply {}: {usi}", i + 1))?;
        pos.make(m);
    }
    Ok(out)
}

// ---------------------------------------------------------------- routes

/// Whether `solve` writes the uchifuzume routes (`--emit-uchifuzume`):
/// measurement only, verdicts and every other byte unchanged.
static EMIT: AtomicBool = AtomicBool::new(false);

/// Sets `--emit-uchifuzume` for every gate from now on.
pub fn set_emit(on: bool) {
    EMIT.store(on, Ordering::Relaxed);
}

/// Whether `--emit-uchifuzume` is in force.
pub fn emit() -> bool {
    EMIT.load(Ordering::Relaxed)
}

/// The record's shape (`extra.uchifuzume.version`).
/// 2: adds `mainLine` (the main-line scan, the tesuji-5 columns' values) and
/// each point's `mainLine` mark.  3: a 回避 whose shortest length was not
/// settled has `length: null` with `lengthAtLeast` and `lengthAtMost`, and
/// `lengthUnresolved` counts them; a kind's `minPly` is null when such a point
/// could be shorter than its settled ones; 誘致 is every defender reply into
/// an attack node with a mating pawn drop; a 回避 is a route only when the
/// real game does not mate within the same plies, and `unconfirmed` counts
/// the relaxed mates it does mate in (or does not settle).
// 3: Codex review r5 (2026-11-29), items 2 and 3; tools/lean-tsume/MAPPING.md
// (branch wip/lean-tsume-1128) section 2, item 5 (2026-11-29): the confirmation.
pub const ROUTES_VERSION: u32 = 3;

/// The relaxed question's budget ladder (cumulative nodes, a fresh prober a
/// question): the first rung, then the last.
pub const ROUTE_BUDGETS: [u64; 2] = [200_000, 2_000_000];

/// At most this many points in the record (the counts are whole).
pub const MAX_POINTS: usize = 64;

thread_local! {
    /// Tests: the budget of each bound of the 回避 length search in place of
    /// `ROUTE_BUDGETS[1]` on this thread.
    static MINIMISE_BUDGET_FOR_TESTS: std::cell::Cell<Option<u64>> =
        const { std::cell::Cell::new(None) };
}

thread_local! {
    /// Tests: the 回避 confirmation asks a relaxed prober too, so that no
    /// relaxed mate is confirmed.
    static CONFIRM_RELAXED_FOR_TESTS: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// Tests only: the 回避 confirmation on this thread asks the relaxed game
/// instead of the real one (`true`), so every relaxed mate is unconfirmed.
#[doc(hidden)]
pub fn set_confirm_relaxed_for_tests(on: bool) {
    CONFIRM_RELAXED_FOR_TESTS.with(|b| b.set(on));
}

/// Tests only: the 回避 length search's budget on this thread (`None`: the
/// last rung of [`ROUTE_BUDGETS`]).
#[doc(hidden)]
pub fn set_minimise_budget_for_tests(budget: Option<u64>) {
    MINIMISE_BUDGET_FOR_TESTS.with(|b| b.set(budget));
}

/// The kind of an uchifuzume route (the tsume-springs glossary's terms).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RouteKind {
    /// 打開: an attacker turn of the solution tree where a pawn drop would
    /// mate (the solution plays another move).
    Dakai,
    /// 誘致: a defender reply of the solution tree after which the attacker
    /// could mate by a pawn drop.
    Yuuchi,
    /// 回避: a check of the solution tree's attacker turns other than the
    /// correct moves that would mate within the plies left if uchifuzume were
    /// legal (and does not as the game is: the gate refuted it).
    Kaihi,
    /// 打歩詰回避の不成: a non-promotion of the main line whose promotion
    /// would make a later pawn drop of the line uchifuzume ([`line_uchifuzume`]).
    NonPromo,
}

impl RouteKind {
    pub fn as_str(self) -> &'static str {
        match self {
            RouteKind::Dakai => "dakai",
            RouteKind::Yuuchi => "yuuchi",
            RouteKind::Kaihi => "kaihi",
            RouteKind::NonPromo => "nonPromo",
        }
    }
    const ALL: [RouteKind; 4] = [
        RouteKind::Dakai,
        RouteKind::Yuuchi,
        RouteKind::Kaihi,
        RouteKind::NonPromo,
    ];
}

/// One route.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoutePoint {
    pub kind: RouteKind,
    /// 1-based ply of the move the route turns on: the attacker turn (打開),
    /// the defender reply (誘致), the other check (回避), the non-promotion.
    pub ply: u32,
    /// That move (USI); for 打開 the first mating pawn drop.
    pub usi: Usi,
    /// The route's length in plies of the diagram, the pawn drop included
    /// (for 回避 the shortest relaxed mate found, rule F counting); when the
    /// length search ran out of budget, the most it can be.
    pub length: u32,
    /// The least the length can be: `length` when it is settled; for a 回避
    /// whose length search ran out of budget at a bound, the plies up to that
    /// bound (every shorter bound refuted).
    pub length_at_least: u32,
    /// What decided it: `"scan"` (the legal moves with and without the
    /// uchifuzume rule at a node of the solution tree, or the main line
    /// replayed with the promotion) or `"relaxedProber"` (a prober on which a
    /// mating pawn drop is legal,
    /// [`crate::cdfpn::ClassicalProber::with_pawn_drop_mate_legal`]).
    pub by: &'static str,
    /// 回避 only: the check is the promotion of a correct move (the 不成 of
    /// the solution avoids uchifuzume).
    pub promotion_of_correct: bool,
    /// The route turns at a node of the designated main line (always for
    /// 不成); the others are off it, elsewhere in the solution tree.
    pub on_main_line: bool,
}

/// The uchifuzume routes of a solved diagram ([`routes`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Routes {
    pub mate_ply: u32,
    /// Every route found, by length, then ply, then kind, then USI.
    pub points: Vec<RoutePoint>,
    /// Other checks whose relaxed question ran out of its last rung, or whose
    /// relaxed mate is unconfirmed.
    pub unresolved: u32,
    /// Relaxed mates the real game also mates within the same plies, or does
    /// not settle: no route (the relaxed mate need not use a mating pawn
    /// drop), counted in `unresolved` too.
    pub unconfirmed: u32,
    /// Relaxed questions asked and their nodes.
    pub questions: u32,
    pub nodes: u64,
    /// The main line's scan ([`line_uchifuzume`]); `None` when the line does
    /// not replay.
    pub line: Option<LineUchifuzume>,
}

impl RoutePoint {
    /// The length is settled (not only bounded).
    pub fn length_settled(&self) -> bool {
        self.length_at_least == self.length
    }
}

impl Routes {
    /// The shortest route of `kind` (any kind: `None`), when it is settled:
    /// `None` without a route, or when a point whose length is only bounded
    /// could be shorter than the settled ones.
    pub fn min_ply(&self, kind: Option<RouteKind>) -> Option<u32> {
        let of = || {
            self.points
                .iter()
                .filter(|p| kind.is_none_or(|k| p.kind == k))
        };
        let settled = of()
            .filter(|p| p.length_settled())
            .map(|p| p.length)
            .min()?;
        let open = of()
            .filter(|p| !p.length_settled())
            .map(|p| p.length_at_least)
            .min();
        open.is_none_or(|least| settled <= least).then_some(settled)
    }

    /// Points whose length is only bounded.
    pub fn length_unresolved(&self) -> usize {
        self.points.iter().filter(|p| !p.length_settled()).count()
    }

    /// `extra.uchifuzume`:
    /// `{"version":1,"matePly":N,"has":bool,"minPly":L,"gap":N-L,
    /// "kinds":{"dakai":{"count","minPly","gap"},...},"points":[...],
    /// "pointsTruncated":bool,"unresolved":U,"unconfirmed":C,"questions":Q,"nodes":n}`
    /// (`minPly` and `gap` null without a route).
    pub fn to_json(&self) -> Value {
        let gap = |l: Option<u32>| l.map(|l| i64::from(self.mate_ply) - i64::from(l));
        let mut kinds = serde_json::Map::new();
        for kind in RouteKind::ALL {
            let min = self.min_ply(Some(kind));
            kinds.insert(
                kind.as_str().to_string(),
                json!({
                    "count": self.points.iter().filter(|p| p.kind == kind).count(),
                    "minPly": min,
                    "gap": gap(min),
                }),
            );
        }
        let points: Vec<Value> = self
            .points
            .iter()
            .take(MAX_POINTS)
            .map(|p| {
                let mut v = json!({
                    "kind": p.kind.as_str(),
                    "ply": p.ply,
                    "usi": p.usi.as_str(),
                    "length": p.length_settled().then_some(p.length),
                    "by": p.by,
                });
                if !p.length_settled() {
                    v["lengthAtLeast"] = json!(p.length_at_least);
                    v["lengthAtMost"] = json!(p.length);
                }
                if p.promotion_of_correct {
                    v["promotionOfCorrect"] = json!(true);
                }
                if p.on_main_line {
                    v["mainLine"] = json!(true);
                }
                v
            })
            .collect();
        let min = self.min_ply(None);
        json!({
            "version": ROUTES_VERSION,
            "matePly": self.mate_ply,
            "has": !self.points.is_empty(),
            "minPly": min,
            "gap": gap(min),
            "kinds": kinds,
            "mainLine": self.line.as_ref().map(|l| l.to_json(self.mate_ply)),
            "points": points,
            "pointsTruncated": self.points.len() > MAX_POINTS,
            "unresolved": self.unresolved,
            "unconfirmed": self.unconfirmed,
            "lengthUnresolved": self.length_unresolved(),
            "questions": self.questions,
            "nodes": self.nodes,
        })
    }
}

/// The uchifuzume routes of the solved `graph` (the gate's at its bound
/// `max_ply`, the attacker `attacker` to move at the root; mate in
/// `mate_ply`) with its designated main line `main_line` (owner 2026-11-28: the
/// tree is built as the game is, and the routes are judged over it).  A route
/// is a line of at most `mate_ply` plies (rule F counting) whose last move is
/// a mating pawn drop, were it legal.  Over the solution tree (the attack
/// nodes reached by correct moves and the defence nodes' candidate replies,
/// as rule B walks it, every distance included):
/// - 打開 at an attack node with a mating pawn drop (`ufz` there), 誘致 at
///   the defender reply before it (none at the root);
/// - 回避 at every other check the gate refuted there, asked on a prober
///   with mating pawn drops legal "mate within the plies left?" (a mate there
///   uses a pawn-drop mate, since the game's rules refute it within them),
///   then its shortest length;
/// - 不成 from the main line ([`line_uchifuzume`]).
///
/// Reads the graph and asks questions on a prober of its own: no verdict and
/// no other byte of the record changes.
pub fn routes(
    graph: &Graph,
    attacker: u8,
    max_ply: u32,
    mate_ply: u32,
    main_line: &[Usi],
) -> Routes {
    let mut out = Routes {
        mate_ply,
        ..Routes::default()
    };
    let Some(root) = graph.node(graph.root) else {
        return out;
    };
    let Some(root_distance) = root.distance() else {
        return out;
    };
    // The attack nodes of the solution tree with the smallest USI path that
    // reaches each (the order is a function of the position, as rule B's).
    let mut facts = SolutionFacts::new(graph, attacker);
    let mut paths: HashMap<u32, Vec<Usi>> = HashMap::new();
    paths.insert(graph.root, Vec::new());
    let mut level = vec![graph.root];
    let mut attack_nodes: Vec<(u32, Vec<Usi>, u32)> = Vec::new();
    // Every defender reply of the solution tree into each attack node, as the
    // path to the reply (its defence node's smallest path, then the reply):
    // the attack node is searched once, but each reply into it is a 誘致.
    let mut incoming: HashMap<u32, Vec<Vec<Usi>>> = HashMap::new();
    while !level.is_empty() {
        level.sort_unstable_by(|a, b| {
            let (pa, pb) = (&paths[a], &paths[b]);
            pa.iter().map(Usi::as_str).cmp(pb.iter().map(Usi::as_str))
        });
        let mut next_level = Vec::new();
        for &id in &level {
            let Some(node) = graph.node(id) else {
                continue;
            };
            let path = paths[&id].clone();
            if node.attack() {
                let d = node.distance().unwrap_or(0);
                attack_nodes.push((root_distance.saturating_sub(d), path.clone(), id));
            }
            for m in facts.region_moves(node) {
                let Some(next) = m.next() else {
                    continue;
                };
                let mut longer = path.clone();
                longer.push(m.usi());
                if !node.attack() {
                    incoming.entry(next).or_default().push(longer.clone());
                }
                let shorter = |known: &Vec<Usi>| {
                    known
                        .iter()
                        .map(Usi::as_str)
                        .le(longer.iter().map(Usi::as_str))
                };
                match paths.get(&next) {
                    Some(known) if shorter(known) => {}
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
    let mut buf = MoveBuf::new();
    let mut relaxed: Option<ClassicalProber> = None;
    let mut real: Option<ClassicalProber> = None;
    for (ply, path, id) in &attack_nodes {
        let (ply, id) = (*ply, *id);
        let Some(node) = graph.node(id) else {
            continue;
        };
        let pos = node.position();
        let on_main_line = path.len() <= main_line.len() && path[..] == main_line[..path.len()];
        // 打開 / 誘致: the mating pawn drops of the node.
        let legal = moves(&mut buf, &pos, true);
        let drops: Vec<Move> = moves(&mut buf, &pos, false)
            .into_iter()
            .filter(|m| !legal.contains(m))
            .collect();
        if let Some(first) = drops
            .iter()
            .map(Move::to_usi)
            .min_by(|a, b| a.as_str().cmp(b.as_str()))
        {
            out.points.push(RoutePoint {
                kind: RouteKind::Dakai,
                ply: ply + 1,
                usi: first,
                length: ply + 1,
                length_at_least: ply + 1,
                by: "scan",
                promotion_of_correct: false,
                on_main_line,
            });
            let mut replies = incoming.get(&id).cloned().unwrap_or_default();
            replies.sort_by(|a, b| a.iter().map(Usi::as_str).cmp(b.iter().map(Usi::as_str)));
            // One point per reply: two defence nodes that reach this node
            // by the same reply (USI) are one 誘致 (review r6, 8), on the
            // main line when either path is.
            let mut points: Vec<(Usi, bool)> = Vec::new();
            for reply_path in replies {
                let Some(&reply) = reply_path.last() else {
                    continue;
                };
                let on = reply_path.len() <= main_line.len()
                    && reply_path[..] == main_line[..reply_path.len()];
                match points.iter_mut().find(|(usi, _)| *usi == reply) {
                    Some(point) => point.1 |= on,
                    None => points.push((reply, on)),
                }
            }
            for (reply, on_main_line) in points {
                out.points.push(RoutePoint {
                    kind: RouteKind::Yuuchi,
                    ply,
                    usi: reply,
                    length: ply + 1,
                    length_at_least: ply + 1,
                    by: "scan",
                    promotion_of_correct: false,
                    on_main_line,
                });
            }
        }
        // 回避: every other check the gate refuted, within the plies left.
        let left = mate_ply.saturating_sub(ply + 1);
        if left == 0 {
            continue;
        }
        let correct: Vec<Usi> = correct_moves(node).iter().map(|m| m.usi()).collect();
        let mut others: Vec<_> = node
            .moves()
            .iter()
            .filter(|m| !correct.contains(&m.usi()))
            .collect();
        others.sort_by(|a, b| a.usi().as_str().cmp(b.usi().as_str()));
        for m in others {
            if m.outcome() != Outcome::Refuted {
                // Unknown in the gate (a budget-out): not asked.
                out.unresolved += 1;
                continue;
            }
            let mut child = pos.clone();
            child.make(m.mv());
            let prober = relaxed.get_or_insert_with(ClassicalProber::with_pawn_drop_mate_legal);
            out.questions += 1;
            let mut answer = Outcome::Unknown;
            prober.reset(attacker);
            for &rung in &ROUTE_BUDGETS {
                let mut work = child.clone();
                answer = prober.mate_within(&mut work, left, rung);
                if answer != Outcome::Unknown {
                    break;
                }
            }
            out.nodes += prober.stats().nodes;
            if answer == Outcome::Mate {
                // The two games differ only in the attacker's mating pawn
                // drops (the defender's moves and rule F's futility are the
                // real game's), so a relaxed mate within `left` that the real
                // game refutes within `left` uses one.  The gate refuted the
                // check at its own bound, which does not carry over to `left`
                // under rule F's counting: asked again here.
                let confirm = real.get_or_insert_with(|| {
                    if CONFIRM_RELAXED_FOR_TESTS.with(std::cell::Cell::get) {
                        ClassicalProber::with_pawn_drop_mate_legal()
                    } else {
                        ClassicalProber::new()
                    }
                });
                confirm.reset(attacker);
                let mut answered = Outcome::Unknown;
                for &rung in &ROUTE_BUDGETS {
                    let mut work = child.clone();
                    answered = confirm.mate_within(&mut work, left, rung);
                    if answered != Outcome::Unknown {
                        break;
                    }
                }
                out.nodes += confirm.stats().nodes;
                if answered != Outcome::Refuted {
                    out.unconfirmed += 1;
                    out.unresolved += 1;
                    continue;
                }
            }
            match answer {
                Outcome::Mate => {
                    // The shortest: the first even bound that mates.  A bound
                    // that runs out of budget settles nothing (Codex review
                    // r5, 3): the length is then only bounded, from below by
                    // that bound and from above by `left`.
                    let budget = MINIMISE_BUDGET_FOR_TESTS
                        .with(std::cell::Cell::get)
                        .unwrap_or(ROUTE_BUDGETS[1]);
                    let mut length = left;
                    let mut at_least = left;
                    let mut b = 2;
                    while b < left {
                        prober.reset(attacker);
                        let mut work = child.clone();
                        let at = prober.mate_within(&mut work, b, budget);
                        out.nodes += prober.stats().nodes;
                        match at {
                            Outcome::Mate => {
                                length = b;
                                at_least = b;
                                break;
                            }
                            Outcome::Unknown => {
                                at_least = b;
                                break;
                            }
                            Outcome::Refuted => b += 2,
                        }
                    }
                    let usi = m.usi();
                    let promotion_of_correct = usi.as_str().ends_with('+')
                        && correct
                            .iter()
                            .any(|c| usi.as_str().strip_suffix('+') == Some(c.as_str()));
                    out.points.push(RoutePoint {
                        kind: RouteKind::Kaihi,
                        ply: ply + 1,
                        usi,
                        length: ply + 1 + length,
                        length_at_least: ply + 1 + at_least,
                        by: "relaxedProber",
                        promotion_of_correct,
                        on_main_line,
                    });
                }
                Outcome::Unknown => out.unresolved += 1,
                Outcome::Refuted => {}
            }
        }
    }
    // 不成 on the main line.
    if let Some(start) = graph.node(graph.root).map(|n| n.position()) {
        let line: Vec<&str> = main_line.iter().map(Usi::as_str).collect();
        if let Ok(scan) = line_uchifuzume(&start, &line) {
            for n in &scan.non_promo_ufz {
                out.points.push(RoutePoint {
                    kind: RouteKind::NonPromo,
                    ply: n.non_promo_ply,
                    usi: n.mv,
                    length: n.pawn_drop_ply,
                    length_at_least: n.pawn_drop_ply,
                    by: "scan",
                    promotion_of_correct: false,
                    on_main_line: true,
                });
            }
            out.line = Some(scan);
        }
    }
    let _ = max_ply;
    out.points.sort_by(|a, b| {
        (a.length, a.ply, a.kind, a.usi.as_str()).cmp(&(b.length, b.ply, b.kind, b.usi.as_str()))
    });
    out
}
