//! LP-free binary implication dependency-graph constructive primal heuristic.
//!
//! Builds a deduplicated compressed sparse row (CSR) graph over binary literals
//! (`x = 0` and `x = 1`) from global [`structure::graph::ImplicationGraph`], edge-budget-guarded
//! small cliques, and two-variable binary clauses, then drives multi-start minimum-in-degree
//! topological fixing with incremental [`propagation::activity::ActivityPropagator`] tightening.
//!
//! # References
//!
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer
//!   programming problems. ORSA Journal on Computing 6(4):445-454.
//! - Alper Atamtürk, George L. Nemhauser, Martin W. P. Savelsbergh (2000). Conflict graphs in
//!   solving integer programming problems. European Journal of Operational Research 121(1):40-55.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.

use std::sync::atomic::AtomicBool;

use num_traits::ToPrimitive as _;

use milp_core::model::{column, level, problem};
use milp_core::space::{point, validity};
use milp_core::{clock, domain};
use milp_lp::{propagation, structure};

use crate::node::candidate;
use crate::primal::{self, sprint};

const DEFAULT_EDGE_BUDGET: usize = 8_192;
const DEFAULT_RESTARTS: usize = 5;
const MAX_INDEGREE_BUCKET: usize = 32;
const PROP_STEP_SCAN_CAP: u64 = 512;
const INIT_PROP_SCAN_CAP: u64 = 4_096;

/// Request bundle for [`DepGraphSearch::run`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct DepGraphRequest<'a> {
    /// Working MIP problem.
    pub problem: &'a problem::MipProblem,
    /// Level-filtered structural store carrying binary cliques and implications.
    pub structure: &'a structure::Structure,
    /// Active lexicographic objective level.
    pub active_level: level::Id,
    /// Active column bounds.
    pub bounds: &'a [domain::Bounds],
    /// Optional LP relaxation point used only to tie-break restarts.
    pub relaxed: Option<&'a [f64]>,
    /// Base edge budget guiding clique expansion (`sum k*(k-1) <= 8 * edge_budget`).
    pub edge_budget: usize,
    /// Number of deterministic randomized restarts over in-degree buckets.
    pub restarts: usize,
    /// Optional cooperative cancellation token.
    pub cancel: Option<&'a AtomicBool>,
}

impl<'a> DepGraphRequest<'a> {
    /// Creates a [`DepGraphRequest`] with standard edge budget (`8_192`) and `5` restarts.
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
            edge_budget: DEFAULT_EDGE_BUDGET,
            restarts: DEFAULT_RESTARTS,
            cancel: None,
        }
    }

    /// Attaches optional LP relaxation primals and cooperative cancellation.
    #[must_use]
    pub const fn with_hints_and_cancel(
        mut self,
        relaxed: Option<&'a [f64]>,
        cancel: Option<&'a AtomicBool>,
    ) -> Self {
        self.relaxed = relaxed;
        self.cancel = cancel;
        self
    }

    /// Overrides the edge-budget ceiling controlling pairwise clique expansion.
    #[must_use]
    pub const fn with_edge_budget(mut self, edge_budget: usize) -> Self {
        self.edge_budget = edge_budget;
        self
    }
}

/// LP-free implication dependency-graph constructive heuristic driver.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DepGraphSearch;

impl DepGraphSearch {
    /// Creates a [`DepGraphSearch`] driver.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Builds a deduplicated binary implication CSR and runs multi-start minimum-in-degree
    /// fixing backed by [`propagation::activity::ActivityPropagator`].
    pub fn run(
        &self,
        req: &DepGraphRequest<'_>,
        rng: &mut clock::DeterministicRng,
        frame: &mut clock::ClockFrame<'_>,
    ) -> primal::LpFreeOutcome {
        if frame.is_expired() || req.edge_budget == 0 || req.restarts == 0 {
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
        let free_bin_cols: Vec<column::Id> = req
            .problem
            .columns()
            .iter()
            .filter_map(|(id, _)| {
                is_free_bin
                    .get(id.slot())
                    .copied()
                    .filter(|&ok| ok)
                    .map(|_| id)
            })
            .collect();
        if free_bin_cols.len() < 2 {
            return primal::LpFreeOutcome::NoPoint;
        }

        let Some(csr) = build_implication_csr(req, &is_free_bin, &base_boxes, frame) else {
            return primal::LpFreeOutcome::NoPoint;
        };
        if frame.is_expired() {
            return primal::LpFreeOutcome::NoPoint;
        }
        if clock::CancelToken::flag_cancelled(req.cancel) {
            return primal::LpFreeOutcome::Cancelled;
        }

        let costs = primal::level_costs(req.problem, req.active_level);
        let mut base_prop =
            propagation::activity::ActivityPropagator::with_bounds(req.problem, &base_boxes)
                .with_structure(req.structure);
        if base_prop.propagate(INIT_PROP_SCAN_CAP, frame.clock_mut())
            == propagation::activity::PropagationVerdict::Empty
        {
            return primal::LpFreeOutcome::NoPoint;
        }
        let root_mark = base_prop.mark();

        let mut best_cand: Option<(i128, Vec<i64>)> = None;
        let restarts = req.restarts.min(16);
        let mut active_in = csr.in_degree.clone();
        let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); MAX_INDEGREE_BUCKET + 1];

        let restart_ctx = RestartContext {
            req,
            base_prop: &base_prop,
            root_mark,
            csr: &csr,
            free_bin_cols: &free_bin_cols,
            base_boxes: &base_boxes,
            costs: &costs,
        };
        let mut restart_scratch = RestartScratch {
            active_in: &mut active_in,
            buckets: &mut buckets,
            rng,
        };

        for start_idx in 0..restarts {
            if frame.is_expired() || clock::CancelToken::flag_cancelled(req.cancel) {
                break;
            }
            restart_scratch.active_in.copy_from_slice(&csr.in_degree);

            let cand_opt =
                run_single_restart(&restart_ctx, &mut restart_scratch, (start_idx, frame));
            if let Some(vals) = cand_opt {
                let obj = eval_level_cost(&costs, &vals);
                if best_cand
                    .as_ref()
                    .is_none_or(|(best_obj, _)| obj < *best_obj)
                {
                    best_cand = Some((obj, vals));
                }
            }
        }

        if let Some((_, vals)) = best_cand {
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

struct ImplicationCsr {
    starts: Vec<usize>,
    targets: Vec<usize>,
    in_degree: Vec<u32>,
}

fn lit_idx(col: column::Id, val_is_one: bool) -> usize {
    col.slot()
        .saturating_mul(2)
        .saturating_add(usize::from(val_is_one))
}

fn push_edge_pair(edges: &mut Vec<(usize, usize)>, u: usize, v: usize, max_edges: usize) -> bool {
    if u == v || edges.len().saturating_add(2) > max_edges {
        return false;
    }
    edges.push((u, v));
    edges.push((v ^ 1, u ^ 1));
    true
}

fn build_implication_csr(
    req: &DepGraphRequest<'_>,
    is_free_bin: &[bool],
    base_boxes: &[domain::Bounds],
    frame: &mut clock::ClockFrame<'_>,
) -> Option<ImplicationCsr> {
    let ncols = req.problem.columns().len();
    let nlits = ncols.saturating_mul(2);
    let max_clique_edges = req.edge_budget.saturating_mul(8);
    let max_total_edges = max_clique_edges.saturating_mul(2).max(1_024);
    let mut edges: Vec<(usize, usize)> = Vec::new();

    // 1. Direct binary-to-binary implications from global ImplicationGraph.
    for rec in req.structure.implications.records() {
        if rec.validity.region() != validity::Region::Global
            || !is_free_bin
                .get(rec.antecedent.slot())
                .copied()
                .unwrap_or(false)
        {
            continue;
        }
        for (ant_one, imp_opt) in [(false, rec.when_zero), (true, rec.when_one)] {
            let Some(imp) = imp_opt else {
                continue;
            };
            if !is_free_bin.get(imp.column.slot()).copied().unwrap_or(false) {
                continue;
            }
            let target_val_one = match imp.side {
                domain::Side::Upper if imp.value <= 0 => Some(false),
                domain::Side::Lower if imp.value >= 1 => Some(true),
                _ => None,
            };
            if let Some(t_one) = target_val_one
                && !push_edge_pair(
                    &mut edges,
                    lit_idx(rec.antecedent, ant_one),
                    lit_idx(imp.column, t_one),
                    max_total_edges,
                )
            {
                break;
            }
        }
    }

    // 2. Pairwise clique implications sorted smallest-first under sum k*(k-1) <= 8 * edge_budget.
    let mut clique_indices: Vec<(usize, usize)> = req
        .structure
        .cliques
        .records()
        .iter()
        .enumerate()
        .filter_map(|(idx, rec)| {
            if rec.validity.region() != validity::Region::Global || rec.members.len() < 2 {
                return None;
            }
            Some((rec.members.len(), idx))
        })
        .collect();
    clique_indices.sort_unstable();

    let mut used_clique_edges = 0_usize;
    for (_, c_idx) in clique_indices {
        let Some(rec) = req.structure.cliques.records().get(c_idx) else {
            continue;
        };
        let active: Vec<usize> = rec
            .members
            .iter()
            .filter_map(|m| {
                if !is_free_bin.get(m.column.slot()).copied().unwrap_or(false) {
                    return None;
                }
                let is_pos = m.polarity == structure::graph::LiteralPolarity::Positive;
                Some(lit_idx(m.column, is_pos))
            })
            .collect();
        let k = active.len();
        if k < 2 {
            continue;
        }
        let pair_cost = k.saturating_mul(k.saturating_sub(1));
        if used_clique_edges.saturating_add(pair_cost) > max_clique_edges {
            continue;
        }
        used_clique_edges = used_clique_edges.saturating_add(pair_cost);
        for (i, &li) in active.iter().enumerate() {
            for &lj in active.iter().skip(i + 1) {
                if !push_edge_pair(&mut edges, li, lj ^ 1, max_total_edges) {
                    break;
                }
            }
        }
        if active.len() == 2
            && rec.sense == structure::graph::CliqueSense::ExactlyOne
            && let (Some(&l0), Some(&l1)) = (active.first(), active.get(1))
        {
            let _ = push_edge_pair(&mut edges, l0 ^ 1, l1, max_total_edges);
        }
    }

    // 3. Lightweight 2-variable binary linear clauses if room remains in the edge budget.
    if edges.len() < max_clique_edges {
        for (_, r_def) in req.problem.rows().iter() {
            let terms = r_def.terms();
            if terms.len() != 2 {
                continue;
            }
            let (Some(&(c0, a0)), Some(&(c1, a1))) = (terms.first(), terms.get(1)) else {
                continue;
            };
            if a0 == 0
                || a1 == 0
                || !is_free_bin.get(c0.slot()).copied().unwrap_or(false)
                || !is_free_bin.get(c1.slot()).copied().unwrap_or(false)
            {
                continue;
            }
            let range = r_def.domain_range();
            for v0 in [false, true] {
                for v1 in [false, true] {
                    let act = (if v0 { i128::from(a0) } else { 0 }).saturating_add(if v1 {
                        i128::from(a1)
                    } else {
                        0
                    });
                    if !range.contains(act) {
                        let _ = push_edge_pair(
                            &mut edges,
                            lit_idx(c0, v0),
                            lit_idx(c1, !v1),
                            max_total_edges,
                        );
                    }
                }
            }
        }
    }

    if edges.is_empty() {
        return None;
    }

    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(edges.len()).unwrap_or(1).max(1),
    );
    edges.sort_unstable();
    edges.dedup();
    if edges.is_empty() || base_boxes.is_empty() {
        return None;
    }

    let mut out_deg = vec![0_usize; nlits];
    let mut in_degree = vec![0_u32; nlits];
    for &(u, v) in &edges {
        if let Some(d) = out_deg.get_mut(u) {
            *d = d.saturating_add(1);
        }
        if let Some(ind) = in_degree.get_mut(v) {
            *ind = ind.saturating_add(1);
        }
    }

    let mut starts = Vec::with_capacity(nlits.saturating_add(1));
    starts.push(0);
    let mut sum = 0_usize;
    for &d in &out_deg {
        sum = sum.saturating_add(d);
        starts.push(sum);
    }
    let mut next = starts.clone();
    let mut targets = vec![0_usize; sum];
    for &(u, v) in &edges {
        if let Some(pos) = next.get_mut(u) {
            if let Some(dst) = targets.get_mut(*pos) {
                *dst = v;
            }
            *pos = pos.saturating_add(1);
        }
    }

    Some(ImplicationCsr {
        starts,
        targets,
        in_degree,
    })
}

struct RestartContext<'a> {
    req: &'a DepGraphRequest<'a>,
    base_prop: &'a propagation::activity::ActivityPropagator<'a>,
    root_mark: propagation::activity::ActivityMark,
    csr: &'a ImplicationCsr,
    free_bin_cols: &'a [column::Id],
    base_boxes: &'a [domain::Bounds],
    costs: &'a [i64],
}

struct RestartScratch<'a> {
    active_in: &'a mut [u32],
    buckets: &'a mut [Vec<usize>],
    rng: &'a mut clock::DeterministicRng,
}

fn run_single_restart(
    ctx: &RestartContext<'_>,
    scratch: &mut RestartScratch<'_>,
    (start_idx, frame): (usize, &mut clock::ClockFrame<'_>),
) -> Option<Vec<i64>> {
    let req = ctx.req;
    let mut prop = ctx.base_prop.clone();
    prop.undo(ctx.root_mark);

    for _step in 0..ctx.free_bin_cols.len() {
        if frame.is_expired() || clock::CancelToken::flag_cancelled(req.cancel) {
            return None;
        }
        for b in scratch.buckets.iter_mut() {
            b.clear();
        }
        for &col in ctx.free_bin_cols {
            let Some((lo, hi)) = prop.bounds(col) else {
                continue;
            };
            let lo_v = lo.finite().unwrap_or(0);
            let hi_v = hi.finite().unwrap_or(1);
            if lo_v >= hi_v {
                continue;
            }
            let d0 = scratch
                .active_in
                .get(lit_idx(col, false))
                .copied()
                .unwrap_or(0);
            let d1 = scratch
                .active_in
                .get(lit_idx(col, true))
                .copied()
                .unwrap_or(0);
            let min_d = d0.min(d1);
            let b_idx = usize::try_from(min_d)
                .unwrap_or(MAX_INDEGREE_BUCKET)
                .min(MAX_INDEGREE_BUCKET);
            if let Some(b) = scratch.buckets.get_mut(b_idx) {
                b.push(col.slot());
            }
        }
        let Some(first_non_empty) = scratch.buckets.iter().find(|b| !b.is_empty()) else {
            break;
        };
        let pick_idx = if start_idx == 0 {
            pick_best_slot_in_bucket(first_non_empty, scratch.active_in, ctx.costs, req.relaxed)
        } else {
            let upper = u64::try_from(first_non_empty.len()).unwrap_or(u64::MAX);
            let r = usize::try_from(scratch.rng.next_bounded(upper)).unwrap_or(0);
            first_non_empty.get(r).copied().unwrap_or(0)
        };
        let Some(col_slot_u32) = u32::try_from(pick_idx).ok() else {
            break;
        };
        let col = column::Id::new(col_slot_u32);
        let pref_one = choose_literal_polarity(
            col,
            start_idx,
            scratch.active_in,
            ctx.costs,
            req.relaxed,
            scratch.rng,
        );

        let before_events = prop.propagated_bounds().len();
        let mark = prop.mark();
        let mut fixed_ok = fix_and_propagate(&mut prop, col, pref_one, frame);
        if !fixed_ok {
            prop.undo(mark);
            let alt_mark = prop.mark();
            fixed_ok = fix_and_propagate(&mut prop, col, !pref_one, frame);
            if !fixed_ok {
                prop.undo(alt_mark);
                return None;
            }
        }
        update_in_degrees_from_trail(&prop, before_events, ctx.csr, scratch.active_in);
    }

    // Complete all remaining free integer variables respecting tightened propagator bounds.
    let after_boxes: Vec<domain::Bounds> = req
        .problem
        .columns()
        .iter()
        .enumerate()
        .map(|(slot, (col, _))| {
            let base = ctx
                .base_boxes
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
        .collect();
    let lp_ref: Vec<f64> = match req.relaxed {
        Some(rp) if rp.len() == req.problem.columns().len() => rp.to_vec(),
        _ => after_boxes
            .iter()
            .enumerate()
            .map(|(slot, b)| {
                let c = ctx.costs.get(slot).copied().unwrap_or(0);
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
    let vals =
        sprint::round_with_propagation(req.problem, req.structure, &after_boxes, &lp_ref, frame);
    if primal::count_pure_int_violations(req.problem, &vals) == 0 {
        Some(vals)
    } else {
        None
    }
}

fn pick_best_slot_in_bucket(
    bucket: &[usize],
    active_in: &[u32],
    costs: &[i64],
    relaxed: Option<&[f64]>,
) -> usize {
    let mut best_slot = bucket.first().copied().unwrap_or(0);
    let mut best_key = (u32::MAX, 0_i64);
    let mut init = false;
    for &slot in bucket {
        let Some(col_u32) = u32::try_from(slot).ok() else {
            continue;
        };
        let col = column::Id::new(col_u32);
        let d_min = active_in
            .get(lit_idx(col, false))
            .copied()
            .unwrap_or(0)
            .min(active_in.get(lit_idx(col, true)).copied().unwrap_or(0));
        let bias = if let Some(rp) = relaxed
            && let Some(&v) = rp.get(slot)
        {
            -((v - v.round()).abs() * -1_000.0).to_i64().unwrap_or(0)
        } else {
            -costs.get(slot).copied().unwrap_or(0).abs()
        };
        let key = (d_min, bias);
        if !init || key < best_key {
            best_key = key;
            best_slot = slot;
            init = true;
        }
    }

    best_slot
}

fn choose_literal_polarity(
    col: column::Id,
    start_idx: usize,
    active_in: &[u32],
    costs: &[i64],
    relaxed: Option<&[f64]>,
    rng: &mut clock::DeterministicRng,
) -> bool {
    let d0 = active_in.get(lit_idx(col, false)).copied().unwrap_or(0);
    let d1 = active_in.get(lit_idx(col, true)).copied().unwrap_or(0);
    if start_idx > 0 && rng.next_u64().is_multiple_of(4) {
        return (rng.next_u64() & 1) == 1;
    }
    if d1 != d0 {
        return d1 < d0;
    }
    if let Some(rp) = relaxed
        && let Some(&v) = rp.get(col.slot())
        && v.is_finite()
    {
        return v >= 0.5;
    }

    costs.get(col.slot()).copied().unwrap_or(0) < 0
}

fn fix_and_propagate(
    prop: &mut propagation::activity::ActivityPropagator<'_>,
    col: column::Id,
    val_one: bool,
    frame: &mut clock::ClockFrame<'_>,
) -> bool {
    let v = i64::from(val_one);
    if prop.tighten(col, domain::Side::Lower, v) == propagation::activity::PropagationVerdict::Empty
        || prop.tighten(col, domain::Side::Upper, v)
            == propagation::activity::PropagationVerdict::Empty
    {
        return false;
    }

    prop.propagate(PROP_STEP_SCAN_CAP, frame.clock_mut())
        != propagation::activity::PropagationVerdict::Empty
}

fn update_in_degrees_from_trail(
    prop: &propagation::activity::ActivityPropagator<'_>,
    before_len: usize,
    csr: &ImplicationCsr,
    active_in: &mut [u32],
) {
    let events = prop.propagated_bounds();
    for ev in events.iter().skip(before_len) {
        let Some((lo, hi)) = prop.bounds(ev.column) else {
            continue;
        };
        let fixed_zero = hi.finite().is_some_and(|h| h <= 0);
        let fixed_one = lo.finite().is_some_and(|l| l >= 1);
        let lit = if fixed_zero {
            lit_idx(ev.column, false)
        } else if fixed_one {
            lit_idx(ev.column, true)
        } else {
            continue;
        };
        let Some(&s) = csr.starts.get(lit) else {
            continue;
        };
        let Some(&e) = csr.starts.get(lit.saturating_add(1)) else {
            continue;
        };
        for &target in csr.targets.get(s..e).unwrap_or(&[]) {
            if let Some(ind) = active_in.get_mut(target) {
                *ind = ind.saturating_sub(1);
            }
        }
    }
}

fn eval_level_cost(costs: &[i64], vals: &[i64]) -> i128 {
    costs.iter().zip(vals.iter()).fold(0_i128, |acc, (&c, &v)| {
        acc.saturating_add(i128::from(c).saturating_mul(i128::from(v)))
    })
}

#[cfg(test)]
mod tests {
    use milp_core::model::{builder, column, level, row};
    use milp_core::{clock, domain};
    use milp_lp::structure::{self, graph};

    use crate::primal::{self, dep_graph};

    #[test]
    fn dep_graph_solves_chained_binary_implications_and_respects_edge_guard() {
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
        // Force x0 + x1 >= 1 and x2 + x3 == 1.
        b.add_row(row::Row::at_least(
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
        let obj = b
            .objective(vec![(x0, 1), (x1, 2), (x2, 3), (x3, 1)])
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
        st.implications.insert(graph::ImplicationRecord::new(
            x0,
            None,
            Some(graph::BoundImplication::new(x2, domain::Side::Upper, 0)),
            None,
            prob.validity(),
        ));
        st.cliques.insert(graph::CliqueRecord::new(
            vec![
                graph::BinaryLiteral::new(x2, graph::LiteralPolarity::Positive),
                graph::BinaryLiteral::new(x3, graph::LiteralPolarity::Positive),
            ],
            graph::CliqueSense::ExactlyOne,
            None,
            prob.validity(),
        ));

        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut frame = clk.push_frame(100_000);
        let mut rng = clock::DeterministicRng::new(42, 0, 0, clock::WorkerId::MAIN);
        let req = dep_graph::DepGraphRequest::new(&prob, &st, level::Id::new(0), &[]);
        let out = dep_graph::DepGraphSearch::new().run(&req, &mut rng, &mut frame);
        assert!(
            matches!(out, primal::LpFreeOutcome::Candidate(_)),
            "expected dep_graph to find feasible point on implication+clique instance"
        );
    }
}
