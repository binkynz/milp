//! Bounded depth-first search over binary cliques and set-partitioning/covering constraints.
//!
//! Operates directly on global [`structure::graph::CliqueTable`] entries and unit-coefficient
//! binary equality/covering rows with iterative minimum-remaining-values (MRV) branching and
//! reversible [`propagation::activity::ActivityPropagator`] domain propagation.
//!
//! # References
//!
//! - Egon Balas, Maria C. Carrera (1996). A dynamic subgradient-based branch-and-bound procedure
//!   for set covering. Operations Research 44(6):875-890.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.

use std::sync::atomic::AtomicBool;

use num_traits::ToPrimitive as _;

use milp_core::model::{column, level, problem};
use milp_core::space::{point, validity};
use milp_core::{clock, domain};
use milp_lp::{propagation, structure};

use crate::node::candidate;
use crate::primal::{self, interval_sweep, sprint};

const STANDARD_DFS_OP_LIMIT: u64 = 500_000;
const FAST_DFS_OP_LIMIT: u64 = 2_000;
const MAX_COVER_CONSTRAINTS: usize = 2_048;
const MAX_CLIQUE_LEN: usize = 256;
const MAX_BRANCH_DEPTH: usize = 128;
const PROP_STEP_CAP: u64 = 256;
const INIT_PROP_CAP: u64 = 4_096;

/// Execution budget mode for [`RapidCliqueDfs`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RapidCliqueMode {
    /// Full constructive root/tree DFS capped at `500_000` operations.
    Standard,
    /// Low-budget fast constructive DFS capped at `2_000` operations.
    Fast,
}

impl RapidCliqueMode {
    const fn op_limit(self) -> u64 {
        match self {
            Self::Standard => STANDARD_DFS_OP_LIMIT,
            Self::Fast => FAST_DFS_OP_LIMIT,
        }
    }
}

/// Request bundle for [`RapidCliqueDfs::run`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct RapidCliqueRequest<'a> {
    /// Working MIP problem.
    pub problem: &'a problem::MipProblem,
    /// Level-filtered structural store carrying global binary cliques and implications.
    pub structure: &'a structure::Structure,
    /// Active lexicographic objective level.
    pub active_level: level::Id,
    /// Active variable bounds.
    pub bounds: &'a [domain::Bounds],
    /// Optional LP relaxation primals guiding literal selection order.
    pub relaxed: Option<&'a [f64]>,
    /// Execution op cap mode (`Standard` vs `Fast`).
    pub mode: RapidCliqueMode,
    /// Optional cooperative cancellation token.
    pub cancel: Option<&'a AtomicBool>,
}

impl<'a> RapidCliqueRequest<'a> {
    /// Creates a [`RapidCliqueRequest`] using [`RapidCliqueMode::Standard`].
    #[must_use]
    pub const fn new(
        problem: &'a problem::MipProblem,
        structure: &'a structure::Structure,
        active_level: level::Id,
        bounds: &'a [domain::Bounds],
    ) -> Self {
        Self {
            problem,
            structure,
            active_level,
            bounds,
            relaxed: None,
            mode: RapidCliqueMode::Standard,
            cancel: None,
        }
    }

    /// Configures DFS op mode, optional LP relaxation hints, and cancellation token.
    #[must_use]
    pub const fn with_options(
        mut self,
        mode: RapidCliqueMode,
        relaxed: Option<&'a [f64]>,
        cancel: Option<&'a AtomicBool>,
    ) -> Self {
        self.mode = mode;
        self.relaxed = relaxed;
        self.cancel = cancel;
        self
    }
}

/// Bounded iterative clique and set-partitioning depth-first constructive heuristic.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RapidCliqueDfs;

impl RapidCliqueDfs {
    /// Creates a [`RapidCliqueDfs`] driver.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Runs bounded MRV clique/set-partitioning DFS with exact constraint propagation and
    /// completion of non-clique integer variables.
    pub fn run(
        &self,
        req: &RapidCliqueRequest<'_>,
        frame: &mut clock::ClockFrame<'_>,
    ) -> primal::LpFreeOutcome {
        if frame.is_expired() {
            return primal::LpFreeOutcome::NoPoint;
        }
        if clock::CancelToken::flag_cancelled(req.cancel) {
            return primal::LpFreeOutcome::Cancelled;
        }

        let base_boxes = primal::active_bounds_vec(req.problem, req.bounds);
        let is_free_bin: Vec<bool> = req
            .problem
            .columns()
            .iter()
            .enumerate()
            .map(|(slot, (_, def))| {
                def.integrality() == column::Integrality::Integer
                    && base_boxes
                        .get(slot)
                        .is_some_and(|b| !b.is_fixed() && b.lower() >= 0 && b.upper() <= 1)
            })
            .collect();
        let clauses = collect_clauses(req, &is_free_bin);
        if clauses.is_empty() {
            return primal::LpFreeOutcome::NoPoint;
        }

        let mut prop =
            propagation::activity::ActivityPropagator::with_bounds(req.problem, &base_boxes)
                .with_structure(req.structure);
        if prop.propagate(INIT_PROP_CAP, frame.clock_mut())
            == propagation::activity::PropagationVerdict::Empty
        {
            return primal::LpFreeOutcome::NoPoint;
        }

        let costs = primal::level_costs(req.problem, req.active_level);
        let op_limit = req.mode.op_limit();
        let mut ops = 0_u64;
        let mut best_inc: Option<(i128, Vec<i64>)> = None;
        let mut best_partial: Option<(usize, Vec<domain::Bounds>)> = None;

        let dfs_ctx = DfsContext {
            req,
            clauses: &clauses,
            base_boxes: &base_boxes,
            costs: &costs,
            op_limit,
        };
        let mut dfs_state = DfsState {
            prop: &mut prop,
            ops: &mut ops,
            best_inc: &mut best_inc,
            best_partial: &mut best_partial,
        };
        run_iterative_dfs(&dfs_ctx, &mut dfs_state, frame);

        // If exact DFS exhausted op limit without a full leaf point on Standard mode, try
        // interval coordinate sweep completion starting from the deepest consistent partial box.
        if best_inc.is_none()
            && req.mode == RapidCliqueMode::Standard
            && !frame.is_expired()
            && !clock::CancelToken::flag_cancelled(req.cancel)
            && let Some((fixed_count, partial_boxes)) = best_partial
            && fixed_count >= 2
            && let Some(vals) = complete_partial_box(req, &partial_boxes, &costs, frame)
        {
            let obj = eval_level_cost(&costs, &vals);
            best_inc = Some((obj, vals));
        }

        if let Some((_, vals)) = best_inc {
            primal::LpFreeOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(
                point::Point::new(vals),
            ))
        } else if clock::CancelToken::flag_cancelled(req.cancel) {
            primal::LpFreeOutcome::Cancelled
        } else {
            primal::LpFreeOutcome::NoPoint
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ClauseKind {
    Partition,
    Cover,
    Packing,
}

#[derive(Clone)]
struct BinaryClause {
    kind: ClauseKind,
    members: Vec<(column::Id, bool)>,
}

fn collect_clauses(req: &RapidCliqueRequest<'_>, is_free_bin: &[bool]) -> Vec<BinaryClause> {
    let mut out = Vec::new();
    let mut seen_exact_rows: Vec<usize> = Vec::new();

    for rec in req.structure.cliques.records() {
        if out.len() >= MAX_COVER_CONSTRAINTS {
            break;
        }
        if rec.validity.region() != validity::Region::Global
            || rec.members.len() < 2
            || rec.members.len() > MAX_CLIQUE_LEN
        {
            continue;
        }
        let members: Vec<(column::Id, bool)> = rec
            .members
            .iter()
            .filter_map(|m| {
                is_free_bin
                    .get(m.column.slot())
                    .copied()
                    .filter(|&ok| ok)
                    .map(|_| {
                        (
                            m.column,
                            m.polarity == structure::graph::LiteralPolarity::Positive,
                        )
                    })
            })
            .collect();
        if members.len() < 2 {
            continue;
        }
        if let Some(sr) = rec.support_row {
            seen_exact_rows.push(sr.slot());
        }
        let kind = match rec.sense {
            structure::graph::CliqueSense::ExactlyOne => ClauseKind::Partition,
            structure::graph::CliqueSense::AtMostOne | _ => ClauseKind::Packing,
        };
        out.push(BinaryClause { kind, members });
    }
    seen_exact_rows.sort_unstable();

    for (r_id, r_def) in req.problem.rows().iter() {
        if out.len() >= MAX_COVER_CONSTRAINTS {
            break;
        }
        if seen_exact_rows.binary_search(&r_id.slot()).is_ok() {
            continue;
        }
        let terms = r_def.terms();
        if terms.len() < 2 || terms.len() > MAX_CLIQUE_LEN {
            continue;
        }
        let (lo, hi) = r_def.bounds();
        let kind = match (lo, hi) {
            (Some(1), Some(1)) => ClauseKind::Partition,
            (Some(1), None) => ClauseKind::Cover,
            (None, Some(1)) => ClauseKind::Packing,
            _ => continue,
        };
        let mut all_unit_bin = true;
        let mut members = Vec::with_capacity(terms.len());
        for &(col, coeff) in terms {
            if coeff != 1 || !is_free_bin.get(col.slot()).copied().unwrap_or(false) {
                all_unit_bin = false;
                break;
            }
            members.push((col, true));
        }
        if all_unit_bin && members.len() >= 2 {
            out.push(BinaryClause { kind, members });
        }
    }

    out
}

#[derive(Clone)]
struct DfsFrame {
    mark: propagation::activity::ActivityMark,
    col: column::Id,
    second_val: Option<i64>,
}

struct DfsContext<'a> {
    req: &'a RapidCliqueRequest<'a>,
    clauses: &'a [BinaryClause],
    base_boxes: &'a [domain::Bounds],
    costs: &'a [i64],
    op_limit: u64,
}

struct DfsState<'a> {
    prop: &'a mut propagation::activity::ActivityPropagator<'a>,
    ops: &'a mut u64,
    best_inc: &'a mut Option<(i128, Vec<i64>)>,
    best_partial: &'a mut Option<(usize, Vec<domain::Bounds>)>,
}

fn run_iterative_dfs(
    ctx: &DfsContext<'_>,
    state: &mut DfsState<'_>,
    frame: &mut clock::ClockFrame<'_>,
) {
    let req = ctx.req;
    let mut stack: Vec<DfsFrame> = Vec::new();
    let max_solutions = match req.mode {
        RapidCliqueMode::Fast => 1_usize,
        RapidCliqueMode::Standard => 4_usize,
    };
    let mut found_count = 0_usize;

    loop {
        if *state.ops >= ctx.op_limit
            || found_count >= max_solutions
            || frame.is_expired()
            || clock::CancelToken::flag_cancelled(req.cancel)
        {
            break;
        }
        *state.ops = state.ops.saturating_add(1);
        frame.record(clock::CounterFamily::Scan, 1);

        match pick_branch_decision(ctx.clauses, state.prop, ctx.costs, req.relaxed) {
            BranchDecision::Conflict => {
                if !backtrack_to_alt(&mut stack, state.prop, state.ops, frame) {
                    break;
                }
            }
            BranchDecision::AllClausesSatisfied => {
                let boxes = snapshot_prop_boxes(req.problem, state.prop, ctx.base_boxes);
                if let Some(vals) = complete_partial_box(req, &boxes, ctx.costs, frame) {
                    let obj = eval_level_cost(ctx.costs, &vals);
                    if state
                        .best_inc
                        .as_ref()
                        .is_none_or(|(best_obj, _)| obj < *best_obj)
                    {
                        *state.best_inc = Some((obj, vals));
                        found_count = found_count.saturating_add(1);
                    }
                }
                if !backtrack_to_alt(&mut stack, state.prop, state.ops, frame) {
                    break;
                }
            }
            BranchDecision::Branch {
                col,
                first_val,
                second_val,
                fixed_here,
            } => {
                if state
                    .best_partial
                    .as_ref()
                    .is_none_or(|(cnt, _)| fixed_here > *cnt)
                {
                    let boxes = snapshot_prop_boxes(req.problem, state.prop, ctx.base_boxes);
                    *state.best_partial = Some((fixed_here, boxes));
                }
                if stack.len() >= MAX_BRANCH_DEPTH {
                    if !backtrack_to_alt(&mut stack, state.prop, state.ops, frame) {
                        break;
                    }
                    continue;
                }
                let mark = state.prop.mark();
                if try_fix_and_prop(state.prop, col, first_val, frame) {
                    stack.push(DfsFrame {
                        mark,
                        col,
                        second_val: Some(second_val),
                    });
                } else {
                    state.prop.undo(mark);
                    let alt_mark = state.prop.mark();
                    if try_fix_and_prop(state.prop, col, second_val, frame) {
                        stack.push(DfsFrame {
                            mark: alt_mark,
                            col,
                            second_val: None,
                        });
                    } else {
                        state.prop.undo(alt_mark);
                        if !backtrack_to_alt(&mut stack, state.prop, state.ops, frame) {
                            break;
                        }
                    }
                }
            }
        }
    }
}

fn backtrack_to_alt(
    stack: &mut Vec<DfsFrame>,
    prop: &mut propagation::activity::ActivityPropagator<'_>,
    ops: &mut u64,
    frame: &mut clock::ClockFrame<'_>,
) -> bool {
    while let Some(top) = stack.pop() {
        prop.undo(top.mark);
        if let Some(alt_val) = top.second_val {
            *ops = ops.saturating_add(1);
            let next_mark = prop.mark();
            if try_fix_and_prop(prop, top.col, alt_val, frame) {
                stack.push(DfsFrame {
                    mark: next_mark,
                    col: top.col,
                    second_val: None,
                });
                return true;
            }
            prop.undo(next_mark);
        }
    }

    false
}

enum BranchDecision {
    Conflict,
    AllClausesSatisfied,
    Branch {
        col: column::Id,
        first_val: i64,
        second_val: i64,
        fixed_here: usize,
    },
}

fn pick_branch_decision(
    clauses: &[BinaryClause],
    prop: &propagation::activity::ActivityPropagator<'_>,
    costs: &[i64],
    relaxed: Option<&[f64]>,
) -> BranchDecision {
    let mut best_clause_key: Option<(u8, usize)> = None;
    let mut best_var: Option<(column::Id, bool, f64)> = None;
    let mut total_fixed = 0_usize;

    for clause in clauses {
        let mut ones = 0_usize;
        let mut free_lits: Vec<(column::Id, bool)> = Vec::new();
        for &(col, is_pos) in &clause.members {
            let Some((lo_ep, hi_ep)) = prop.bounds(col) else {
                continue;
            };
            let lo = lo_ep.finite().unwrap_or(0);
            let hi = hi_ep.finite().unwrap_or(1);
            if lo > hi {
                return BranchDecision::Conflict;
            }
            if lo == hi {
                total_fixed = total_fixed.saturating_add(1);
                let lit_is_one = (lo >= 1) == is_pos;
                if lit_is_one {
                    ones = ones.saturating_add(1);
                }
            } else {
                free_lits.push((col, is_pos));
            }
        }
        let violated = match clause.kind {
            ClauseKind::Partition => ones > 1 || (ones == 0 && free_lits.is_empty()),
            ClauseKind::Cover => ones == 0 && free_lits.is_empty(),
            ClauseKind::Packing => ones > 1,
        };
        if violated {
            return BranchDecision::Conflict;
        }
        if free_lits.is_empty() || ones > 0 {
            continue;
        }
        let tier = match clause.kind {
            ClauseKind::Partition => 0_u8,
            ClauseKind::Cover => 1_u8,
            ClauseKind::Packing => 2_u8,
        };
        let clause_key = (tier, free_lits.len());
        if best_clause_key.is_none_or(|k| clause_key < k) {
            best_clause_key = Some(clause_key);
            best_var = pick_best_literal_in_clause(&free_lits, clause.kind, costs, relaxed);
        }
    }

    match best_var {
        Some((col, prefer_one, _)) => {
            let (first_val, second_val) = if prefer_one { (1, 0) } else { (0, 1) };
            BranchDecision::Branch {
                col,
                first_val,
                second_val,
                fixed_here: total_fixed,
            }
        }
        None => BranchDecision::AllClausesSatisfied,
    }
}

fn pick_best_literal_in_clause(
    free_lits: &[(column::Id, bool)],
    kind: ClauseKind,
    costs: &[i64],
    relaxed: Option<&[f64]>,
) -> Option<(column::Id, bool, f64)> {
    let mut best: Option<(column::Id, bool, f64)> = None;
    for &(col, is_pos) in free_lits {
        let lp_v = relaxed
            .and_then(|rp| rp.get(col.slot()).copied())
            .filter(|v| v.is_finite());
        let lit_lp = lp_v.map(|v| if is_pos { v } else { 1.0 - v });
        let signed_cost = costs
            .get(col.slot())
            .copied()
            .unwrap_or(0)
            .to_f64()
            .unwrap_or(0.0)
            * if is_pos { 1.0 } else { -1.0 };
        // Smaller score is tried first: prefer high LP literal value or favorable objective cost.
        let score = match lit_lp {
            Some(lv) => -lv + 1e-6 * signed_cost,
            None => signed_cost,
        };
        let prefer_one = match kind {
            ClauseKind::Partition | ClauseKind::Cover => is_pos,
            ClauseKind::Packing => {
                if lit_lp.is_some_and(|lv| lv >= 0.5) {
                    is_pos
                } else {
                    signed_cost < 0.0
                }
            }
        };
        if best
            .as_ref()
            .is_none_or(|(_, _, b_score)| score.total_cmp(b_score).is_lt())
        {
            best = Some((col, prefer_one, score));
        }
    }

    best
}

fn try_fix_and_prop(
    prop: &mut propagation::activity::ActivityPropagator<'_>,
    col: column::Id,
    val: i64,
    frame: &mut clock::ClockFrame<'_>,
) -> bool {
    if prop.tighten(col, domain::Side::Lower, val)
        == propagation::activity::PropagationVerdict::Empty
        || prop.tighten(col, domain::Side::Upper, val)
            == propagation::activity::PropagationVerdict::Empty
    {
        return false;
    }

    prop.propagate(PROP_STEP_CAP, frame.clock_mut())
        != propagation::activity::PropagationVerdict::Empty
}

fn snapshot_prop_boxes(
    problem: &problem::MipProblem,
    prop: &propagation::activity::ActivityPropagator<'_>,
    base_boxes: &[domain::Bounds],
) -> Vec<domain::Bounds> {
    problem
        .columns()
        .iter()
        .enumerate()
        .map(|(slot, (col, _))| {
            let base = base_boxes
                .get(slot)
                .copied()
                .unwrap_or(domain::Bounds::ZERO);
            let Some((lo_ep, hi_ep)) = prop.bounds(col) else {
                return base;
            };
            let lo = lo_ep.finite().unwrap_or(base.lower()).max(base.lower());
            let hi = hi_ep.finite().unwrap_or(base.upper()).min(base.upper());
            if lo <= hi {
                domain::Bounds::steered(domain::Endpoint::Finite(lo), domain::Endpoint::Finite(hi))
                    .unwrap_or(base)
            } else {
                base
            }
        })
        .collect()
}

fn complete_partial_box(
    req: &RapidCliqueRequest<'_>,
    boxes: &[domain::Bounds],
    costs: &[i64],
    frame: &mut clock::ClockFrame<'_>,
) -> Option<Vec<i64>> {
    let lp_ref: Vec<f64> = match req.relaxed {
        Some(rp) if rp.len() == req.problem.columns().len() => rp.to_vec(),
        _ => boxes
            .iter()
            .enumerate()
            .map(|(slot, b)| {
                let c = costs.get(slot).copied().unwrap_or(0);
                if c > 0 {
                    b.lower().to_f64().unwrap_or(0.0)
                } else if c < 0 {
                    b.upper().to_f64().unwrap_or(0.0)
                } else {
                    0_i64.clamp(b.lower(), b.upper()).to_f64().unwrap_or(0.0)
                }
            })
            .collect(),
    };
    let mut vals =
        sprint::round_with_propagation(req.problem, req.structure, boxes, &lp_ref, frame);
    if primal::count_pure_int_violations(req.problem, &vals) == 0 {
        return Some(vals);
    }
    if interval_sweep::exact_interval_sweep(req.problem, boxes, &mut vals, frame, req.cancel)
        && primal::count_pure_int_violations(req.problem, &vals) == 0
    {
        return Some(vals);
    }

    None
}

fn eval_level_cost(costs: &[i64], vals: &[i64]) -> i128 {
    costs.iter().zip(vals.iter()).fold(0_i128, |acc, (&c, &v)| {
        acc.saturating_add(i128::from(c).saturating_mul(i128::from(v)))
    })
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::model::{builder, column, level, row};
    use milp_lp::structure::{self, graph};

    use crate::primal::{self, rapid_clique};

    #[test]
    fn rapid_clique_dfs_finds_partition_cover_point() {
        let mut b = builder::Builder::new();
        let x0 = b
            .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
            .unwrap();
        let x1 = b
            .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
            .unwrap();
        let x2 = b
            .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
            .unwrap();
        let x3 = b
            .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
            .unwrap();
        b.add_row(row::Row::equal(
            vec![(x0, 1), (x1, 1)],
            1,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        b.add_row(row::Row::equal(
            vec![(x2, 1), (x3, 1)],
            1,
            row::Origin::Model(row::Tag::new(1)),
        ))
        .unwrap();
        // Conflicting side constraint forbids picking both x0 and x2.
        b.add_row(row::Row::at_most(
            vec![(x0, 1), (x2, 1)],
            1,
            row::Origin::Model(row::Tag::new(2)),
        ))
        .unwrap();
        let obj = b
            .objective(vec![(x0, 1), (x1, 4), (x2, 1), (x3, 2)])
            .unwrap();
        b.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let prob = b.build();

        let mut st = structure::Structure::new();
        st.cliques.insert(graph::CliqueRecord::new(
            vec![
                graph::BinaryLiteral::new(x0, graph::LiteralPolarity::Positive),
                graph::BinaryLiteral::new(x2, graph::LiteralPolarity::Positive),
            ],
            graph::CliqueSense::AtMostOne,
            None,
            prob.validity(),
        ));

        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut frame = clk.push_frame(100_000);
        let req = rapid_clique::RapidCliqueRequest::new(&prob, &st, level::Id::new(0), &[]);
        let out = rapid_clique::RapidCliqueDfs::new().run(&req, &mut frame);
        assert!(
            matches!(out, primal::LpFreeOutcome::Candidate(_)),
            "expected rapid_clique DFS to satisfy conflicting partition+clique instance"
        );
    }
}
