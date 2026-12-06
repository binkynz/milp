//! Deterministic primal heuristics subsystem for `milp-mip`: LP-free rounding and
//! constructives ([`rounding`]), weighted-violation walk repair ([`jump`]), LP-guided diving and
//! root sprints ([`dive`]), two-stage projection feasibility pump ([`pump`]), and chunked inline
//! large-neighborhood search sub-MIPs ([`submip`]).
//!
//! All heuristic loops meter deterministic effort strictly via [`clock::ClockFrame`], respect
//! cooperative [`std::sync::atomic::AtomicBool`] cancellation, and verify every produced point
//! through [`crate::node::candidate::CandidateEvaluator`] before updating [`crate::node::state::SharedState`].
//!
//! # References
//!
//! - Timo Berthold (2006). Primal heuristics for mixed integer programs. Diploma thesis,
//!   Technische Universität Berlin.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.

pub mod dive;
pub mod jump;
pub mod pump;
pub mod rounding;
pub mod submip;

use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use num_traits::ToPrimitive as _;

use milp_core::model::{column, level, problem, row};
use milp_core::{clock, domain};

use crate::node::{candidate, state};

/// Largest single-row integer violation accounted into [`IncrementalRows`] penalties (`1 << 96`).
pub(crate) const JUMP_LARGEST_VIOL: i128 = 1_i128 << 96;
/// Default row-weight halving ceiling for violation walks (`1 << 20`).
pub(crate) const JUMP_DEFAULT_WEIGHT_CAP: u64 = 1_u64 << 20;
/// Propagation sweep work cap for constructive propagation dives (`65_536`).
pub(crate) const PROP_DIVE_SWEEP_WORK: u64 = 65_536;
/// Minimum work cap allocated to detailed lock-fixing propagation (`32_768`).
pub(crate) const LOCK_FIXING_WORK_FLOOR: u64 = 32_768;
/// Maximum coordinate-sweep work cap awarded to detailed lock fixing (`786_432`).
pub(crate) const LOCK_FIXING_SWEEP_CAP: u64 = 786_432;
/// Maximum work cap allocated to detailed lock-fixing propagation (`2_097_152`).
pub(crate) const LOCK_FIXING_WORK_CAP: u64 = 2_097_152;
/// Minimum work budget slice granted to one `RootSprint` stage (`16_384`).
pub(crate) const ROOT_SPRINT_STAGE_MIN: u64 = 16_384;
/// Maximum total deterministic budget granted to `RootSprint` (`2_097_152`).
pub(crate) const ROOT_SPRINT_MAX_WORK: u64 = 2_097_152;
/// Local-search polish budget awarded at the end of a `FeasibilityPump` stall (`131_072`).
pub(crate) const PUMP_JUMP_WORK_CAP: u64 = 131_072;
/// Root pseudo-objective estimate assigned to heuristic sub-MIP root nodes to avoid artificial
/// steering cutoff before lower bounds tighten (`-1e12`).
pub(crate) const SUBMIP_ROOT_ESTIMATE: f64 = -1e12;
/// Minimum presolve budget floor awarded to lightweight sub-MIP preprocessing (`32_768`).
pub(crate) const SUBMIP_PRESOLVE_MIN_BUDGET: u64 = 32_768;
/// Maximum presolve budget cap awarded to lightweight sub-MIP preprocessing (`524_288`).
pub(crate) const SUBMIP_PRESOLVE_MAX_BUDGET: u64 = 524_288;
/// Minimum sub-MIP column count worth running lightweight presolve on (`32`).
pub(crate) const SUBMIP_MIN_PRESOLVE_COLS: usize = 32;
/// Column limit above which `Fixing`/`Rens`/`Rins` sub-MIPs skip presolve (`65_536`).
pub(crate) const SUBMIP_PRESOLVE_COL_CAP: usize = 65_536;
/// Column limit above which `LocalBranching`/`Proximity` sub-MIPs skip presolve (`20_000`).
pub(crate) const SUBMIP_HAMMING_PRESOLVE_COL_CAP: usize = 20_000;

/// Result emitted by an LP-free primal heuristic.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LpFreeOutcome {
    /// Produced a pure-integer-feasible point ready for [`candidate::CandidateEvaluator`].
    Candidate(candidate::CandidatePoint),
    /// Stopped early because cooperative cancellation was signaled.
    Cancelled,
    /// Exhausted work frame or local minimum without a valid candidate.
    NoPoint,
}

/// Row projection mode for violation walks and `FeasibilityJump` / `CutoffJump`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum JumpRowMode {
    /// Widen mixed constraints by continuous variable bounds and optimize integer columns only.
    #[default]
    WidenedContinuous,
    /// Evaluate exact un-widened rows over all bounded columns (integer and continuous steps).
    UnwidenedAllColumns,
    /// Evaluate only pure-integer rows while moving integer columns, delegating continuous columns
    /// to completion.
    PureIntegerRows,
}

/// Evaluates a heuristic [`candidate::CandidatePoint`] through [`candidate::CandidateEvaluator`]
/// against `ctx` and offers any verified improvement to `shared`.
pub fn submit_candidate(
    ctx: &state::LevelContext,
    shared: &mut state::SharedState,
    cand: candidate::CandidatePoint,
    worker_clock: &mut clock::WorkClock,
) -> Option<state::IncumbentState> {
    let mut eval_ctx = candidate::EvaluationContext::new(
        &ctx.problems.original_problem,
        &ctx.problems.postsolve,
        ctx.objective.active_level,
    )
    .with_held(&ctx.objective.held_limits);
    if let (Some(rm), Some(rs)) = (&ctx.raw.raw_model, &ctx.raw.rescale) {
        eval_ctx = eval_ctx.with_raw(rm, rs);
    }

    let evaluator = candidate::CandidateEvaluator::new();
    match evaluator.evaluate(&eval_ctx, cand, worker_clock) {
        candidate::EvaluationOutcome::Accepted { candidate: acc, .. } => {
            let inc = state::IncumbentState::from_accepted(&ctx.problems.original_problem, acc);
            if shared.offer_incumbent(inc.clone()) {
                Some(inc)
            } else {
                None
            }
        }
        candidate::EvaluationOutcome::Rejected { .. } => None,
    }
}

pub(crate) fn is_cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|flag| flag.load(AtomicOrdering::Acquire))
}

pub(crate) fn active_bounds_vec(
    problem: &problem::MipProblem,
    bounds: &[domain::Bounds],
) -> Vec<domain::Bounds> {
    if bounds.len() == problem.columns().len() {
        return bounds.to_vec();
    }
    problem
        .columns()
        .iter()
        .map(|(_, col)| {
            let lo = match col.lower() {
                column::Side::Finite(v) => domain::Endpoint::Finite(v),
                column::Side::Free => domain::Endpoint::Free,
            };
            let hi = match col.upper() {
                column::Side::Finite(v) => domain::Endpoint::Finite(v),
                column::Side::Free => domain::Endpoint::Free,
            };
            domain::Bounds::steered(lo, hi).unwrap_or(domain::Bounds::ZERO)
        })
        .collect()
}

pub(crate) fn level_costs(problem: &problem::MipProblem, active_level: level::Id) -> Vec<i64> {
    let mut costs = vec![0_i64; problem.columns().len()];
    if let Some(lvl) = problem.objectives().level(active_level)
        && let Some(obj) = problem.objectives().objective(lvl.objective())
    {
        for &(col, coeff) in obj.terms() {
            if let Some(slot) = costs.get_mut(col.slot()) {
                *slot = coeff;
            }
        }
    }

    costs
}

pub(crate) fn column_degrees(problem: &problem::MipProblem) -> Vec<u32> {
    let mut degrees = vec![0_u32; problem.columns().len()];
    for (_, r) in problem.rows().iter() {
        for &(col, coeff) in r.terms() {
            if coeff != 0
                && let Some(slot) = degrees.get_mut(col.slot())
            {
                *slot = slot.saturating_add(1);
            }
        }
    }

    degrees
}

pub(crate) fn round_f64_clamped(val: f64, lo: i64, hi: i64) -> i64 {
    if !val.is_finite() {
        return 0_i64.clamp(lo, hi);
    }
    val.round().to_i64().map_or_else(
        || if val.is_sign_negative() { lo } else { hi },
        |r| r.clamp(lo, hi),
    )
}

pub(crate) fn floor_f64_clamped(val: f64, lo: i64, hi: i64) -> i64 {
    if !val.is_finite() {
        return 0_i64.clamp(lo, hi);
    }
    val.floor().to_i64().map_or_else(
        || if val.is_sign_negative() { lo } else { hi },
        |r| r.clamp(lo, hi),
    )
}

pub(crate) fn ceil_f64_clamped(val: f64, lo: i64, hi: i64) -> i64 {
    if !val.is_finite() {
        return 0_i64.clamp(lo, hi);
    }
    val.ceil().to_i64().map_or_else(
        || if val.is_sign_negative() { lo } else { hi },
        |r| r.clamp(lo, hi),
    )
}

pub(crate) fn exact_interval_floor(numerator: i128, denominator: i128) -> i128 {
    let quotient = numerator.div_euclid(denominator);
    if denominator < 0 && numerator.rem_euclid(denominator) != 0 {
        quotient.saturating_add(1)
    } else {
        quotient
    }
}

pub(crate) fn exact_interval_ceil(numerator: i128, denominator: i128) -> i128 {
    let neg_num = numerator.checked_neg().unwrap_or(i128::MAX);
    exact_interval_floor(neg_num, denominator)
        .checked_neg()
        .unwrap_or(i128::MIN)
}

pub(crate) fn continuous_term_range(
    coeff: i128,
    lo_side: column::Side,
    hi_side: column::Side,
) -> (Option<i128>, Option<i128>) {
    let lo_ep = lo_side.finite().map(i128::from);
    let hi_ep = hi_side.finite().map(i128::from);
    if coeff >= 0 {
        (
            lo_ep.and_then(|v| coeff.checked_mul(v)),
            hi_ep.and_then(|v| coeff.checked_mul(v)),
        )
    } else {
        (
            hi_ep.and_then(|v| coeff.checked_mul(v)),
            lo_ep.and_then(|v| coeff.checked_mul(v)),
        )
    }
}

pub(crate) fn row_activity(r: &row::Row, values: &[i64]) -> i128 {
    terms_activity(r.terms(), values)
}

pub(crate) fn terms_activity(terms: &[(column::Id, i64)], values: &[i64]) -> i128 {
    let mut act = 0_i128;
    for &(col, coeff) in terms {
        let v = values.get(col.slot()).copied().unwrap_or(0);
        act = act.saturating_add(i128::from(coeff).saturating_mul(i128::from(v)));
    }

    act
}

pub(crate) fn row_violation(r: &row::Row, values: &[i64]) -> i128 {
    let act = row_activity(r, values);
    let (lo, hi) = r.bounds();
    let mut viol = 0_i128;
    if let Some(l) = lo
        && act < i128::from(l)
    {
        viol = viol.saturating_add(i128::from(l) - act);
    }
    if let Some(h) = hi
        && act > i128::from(h)
    {
        viol = viol.saturating_add(act - i128::from(h));
    }

    viol
}

pub(crate) fn count_violated_rows(problem: &problem::MipProblem, values: &[i64]) -> usize {
    problem
        .rows()
        .iter()
        .filter(|(_, r)| row_violation(r, values) > 0)
        .count()
}

pub(crate) fn count_pure_int_violations(problem: &problem::MipProblem, values: &[i64]) -> usize {
    problem
        .rows()
        .iter()
        .filter(|(_, r)| {
            let pure_int = r.terms().iter().all(|(col, _)| {
                problem
                    .columns()
                    .get(*col)
                    .is_some_and(|d| d.integrality() == column::Integrality::Integer)
            });
            if !pure_int {
                return false;
            }
            let mut act = 0_i128;
            for &(col, coeff) in r.terms() {
                let v = values.get(col.slot()).copied().unwrap_or(0);
                act = act.saturating_add(i128::from(coeff).saturating_mul(i128::from(v)));
            }
            !r.domain_range().contains(act)
        })
        .count()
}

pub(crate) fn round_nearest_direct(
    problem: &problem::MipProblem,
    boxes: &[domain::Bounds],
    lp_vals: &[f64],
) -> Vec<i64> {
    problem
        .columns()
        .iter()
        .map(|(col, col_def)| {
            let Some(b) = boxes.get(col.slot()).copied() else {
                return 0;
            };
            if col_def.integrality() != column::Integrality::Integer || b.is_fixed() {
                return 0_i64.clamp(b.lower(), b.upper());
            }
            let v = lp_vals.get(col.slot()).copied().unwrap_or(0.0);
            if v.is_finite() {
                v.round().to_i64().unwrap_or(0).clamp(b.lower(), b.upper())
            } else {
                0_i64.clamp(b.lower(), b.upper())
            }
        })
        .collect()
}

pub(crate) fn projected_violation_score(
    problem: &problem::MipProblem,
    values: &[i64],
) -> (usize, u128) {
    let inc = IncrementalRows::new(problem, values, None);
    (inc.viol_count(), inc.penalty())
}

pub(crate) fn collect_jump_trials(
    inc_rows: &IncrementalRows,
    slot: usize,
    cur: i64,
    bounds: domain::Bounds,
    limit: usize,
    out: &mut Vec<i64>,
) {
    out.clear();
    for cand in [
        cur.saturating_sub(1).clamp(bounds.lower(), bounds.upper()),
        cur.saturating_add(1).clamp(bounds.lower(), bounds.upper()),
        bounds.lower(),
        bounds.upper(),
    ] {
        if cand != cur && !out.contains(&cand) {
            out.push(cand);
        }
    }
    if bounds.upper() > bounds.lower().saturating_add(1) {
        inc_rows.push_critical_trials(slot, cur, bounds, out, limit);
    }
}

struct RowMatrixTables {
    bounds: Vec<(Option<i128>, Option<i128>)>,
    col_rows: Vec<Vec<(usize, i64)>>,
    row_cols: Vec<Vec<(usize, i64)>>,
}

struct RowViolationState {
    activities: Vec<i128>,
    weights: Vec<u64>,
    viol_count: usize,
    penalty: u128,
}

struct BrokenRowTracker {
    rows: Vec<usize>,
    pos: Vec<Option<usize>>,
}

/// Incremental `i128` row-activity and weighted-penalty evaluator shared across LP-free rounding
/// and local-search walks.
pub(crate) struct IncrementalRows {
    matrix: RowMatrixTables,
    state: RowViolationState,
    broken: BrokenRowTracker,
    setup_nnz: u64,
}

impl IncrementalRows {
    pub(crate) fn new(
        problem: &problem::MipProblem,
        values: &[i64],
        cutoff_row: Option<(&[(column::Id, i64)], i128)>,
    ) -> Self {
        Self::with_mode(problem, values, cutoff_row, JumpRowMode::WidenedContinuous)
    }

    pub(crate) fn with_mode(
        problem: &problem::MipProblem,
        values: &[i64],
        cutoff_row: Option<(&[(column::Id, i64)], i128)>,
        row_mode: JumpRowMode,
    ) -> Self {
        let num_cols = problem.columns().len();
        let num_model_rows = problem.rows().len();
        let total_rows = num_model_rows.saturating_add(usize::from(cutoff_row.is_some()));
        let mut activities = Vec::with_capacity(total_rows);
        let mut bounds = Vec::with_capacity(total_rows);
        let mut col_rows: Vec<Vec<(usize, i64)>> = vec![Vec::new(); num_cols];
        let mut row_cols: Vec<Vec<(usize, i64)>> = Vec::with_capacity(total_rows);
        let mut setup_nnz = 0_u64;

        for (r_idx, (_, r_def)) in problem.rows().iter().enumerate() {
            if row_mode == JumpRowMode::PureIntegerRows
                && r_def.terms().iter().any(|(col, coeff)| {
                    *coeff != 0
                        && problem
                            .columns()
                            .get(*col)
                            .is_some_and(|c| c.integrality() != column::Integrality::Integer)
                })
            {
                activities.push(0);
                bounds.push((None, None));
                row_cols.push(Vec::new());
                continue;
            }
            let mut act = 0_i128;
            let mut cont_min: Option<i128> = Some(0);
            let mut cont_max: Option<i128> = Some(0);
            let mut r_terms = Vec::new();
            for &(col, coeff) in r_def.terms() {
                if coeff == 0 {
                    continue;
                }
                let track_col = row_mode == JumpRowMode::UnwidenedAllColumns
                    || problem
                        .columns()
                        .get(col)
                        .is_some_and(|c| c.integrality() == column::Integrality::Integer);
                if track_col {
                    let v = values.get(col.slot()).copied().unwrap_or(0);
                    act = act.saturating_add(i128::from(coeff).saturating_mul(i128::from(v)));
                    if let Some(adj) = col_rows.get_mut(col.slot()) {
                        adj.push((r_idx, coeff));
                    }
                    r_terms.push((col.slot(), coeff));
                } else if let Some(col_def) = problem.columns().get(col) {
                    let (term_lo, term_hi) =
                        continuous_term_range(i128::from(coeff), col_def.lower(), col_def.upper());
                    cont_min = match (cont_min, term_lo) {
                        (Some(a), Some(b)) => a.checked_add(b),
                        _ => None,
                    };
                    cont_max = match (cont_max, term_hi) {
                        (Some(a), Some(b)) => a.checked_add(b),
                        _ => None,
                    };
                }
                setup_nnz = setup_nnz.saturating_add(1);
            }
            let (lo, hi) = r_def.bounds();
            let (eff_lo, eff_hi) = match row_mode {
                JumpRowMode::WidenedContinuous => {
                    let e_lo = match (lo, cont_max) {
                        (Some(l), Some(cm)) => Some(i128::from(l).saturating_sub(cm)),
                        _ => None,
                    };
                    let e_hi = match (hi, cont_min) {
                        (Some(h), Some(cm)) => Some(i128::from(h).saturating_sub(cm)),
                        _ => None,
                    };
                    (e_lo, e_hi)
                }
                JumpRowMode::UnwidenedAllColumns | JumpRowMode::PureIntegerRows => {
                    (lo.map(i128::from), hi.map(i128::from))
                }
            };
            activities.push(act);
            bounds.push((eff_lo, eff_hi));
            row_cols.push(r_terms);
        }

        if let Some((terms, rhs)) = cutoff_row {
            let r_idx = num_model_rows;
            let mut act = 0_i128;
            let mut cont_min: Option<i128> = Some(0);
            let mut r_terms = Vec::new();
            for &(col, coeff) in terms {
                if coeff == 0 {
                    continue;
                }
                let track_col = row_mode == JumpRowMode::UnwidenedAllColumns
                    || problem
                        .columns()
                        .get(col)
                        .is_some_and(|c| c.integrality() == column::Integrality::Integer);
                if track_col {
                    let v = values.get(col.slot()).copied().unwrap_or(0);
                    act = act.saturating_add(i128::from(coeff).saturating_mul(i128::from(v)));
                    if let Some(adj) = col_rows.get_mut(col.slot()) {
                        adj.push((r_idx, coeff));
                    }
                    r_terms.push((col.slot(), coeff));
                } else if let Some(col_def) = problem.columns().get(col) {
                    let (term_lo, _) =
                        continuous_term_range(i128::from(coeff), col_def.lower(), col_def.upper());
                    cont_min = match (cont_min, term_lo) {
                        (Some(a), Some(b)) => a.checked_add(b),
                        _ => None,
                    };
                }
                setup_nnz = setup_nnz.saturating_add(1);
            }
            let eff_hi = match row_mode {
                JumpRowMode::WidenedContinuous => cont_min.map(|cm| rhs.saturating_sub(cm)),
                JumpRowMode::UnwidenedAllColumns | JumpRowMode::PureIntegerRows => Some(rhs),
            };
            activities.push(act);
            bounds.push((None, eff_hi));
            row_cols.push(r_terms);
        }

        let weights = vec![1_u64; total_rows];
        let mut viol_count = 0_usize;
        let mut penalty = 0_u128;
        let mut broken_rows = Vec::new();
        let mut broken_pos = vec![None; total_rows];
        for (idx, (&act, &b)) in activities.iter().zip(bounds.iter()).enumerate() {
            let v = Self::viol_for(act, b);
            if v > 0 {
                if let Some(bp) = broken_pos.get_mut(idx) {
                    *bp = Some(broken_rows.len());
                }
                broken_rows.push(idx);
                viol_count = viol_count.saturating_add(1);
                let w = weights.get(idx).copied().unwrap_or(1);
                let capped = v.min(JUMP_LARGEST_VIOL);
                penalty = penalty.saturating_add(
                    u128::try_from(capped)
                        .unwrap_or(0)
                        .saturating_mul(u128::from(w)),
                );
            }
        }

        Self {
            matrix: RowMatrixTables {
                bounds,
                col_rows,
                row_cols,
            },
            state: RowViolationState {
                activities,
                weights,
                viol_count,
                penalty,
            },
            broken: BrokenRowTracker {
                rows: broken_rows,
                pos: broken_pos,
            },
            setup_nnz,
        }
    }

    pub(crate) fn viol_for(act: i128, b: (Option<i128>, Option<i128>)) -> i128 {
        let mut viol = 0_i128;
        if let Some(lo) = b.0
            && act < lo
        {
            viol = viol.saturating_add(lo - act);
        }
        if let Some(hi) = b.1
            && act > hi
        {
            viol = viol.saturating_add(act - hi);
        }

        viol
    }

    pub(crate) const fn setup_nnz(&self) -> u64 {
        self.setup_nnz
    }

    pub(crate) const fn viol_count(&self) -> usize {
        self.state.viol_count
    }

    pub(crate) const fn penalty(&self) -> u128 {
        self.state.penalty
    }

    pub(crate) fn broken_rows(&self) -> &[usize] {
        &self.broken.rows
    }

    pub(crate) fn col_rows(&self, col_slot: usize) -> Option<&[(usize, i64)]> {
        self.matrix.col_rows.get(col_slot).map(Vec::as_slice)
    }

    pub(crate) fn row_cols(&self, row_idx: usize) -> Option<&[(usize, i64)]> {
        self.matrix.row_cols.get(row_idx).map(Vec::as_slice)
    }

    pub(crate) fn bounds_at(&self, row_idx: usize) -> (Option<i128>, Option<i128>) {
        self.matrix
            .bounds
            .get(row_idx)
            .copied()
            .unwrap_or((None, None))
    }

    pub(crate) fn weight_at(&self, row_idx: usize) -> u64 {
        self.state.weights.get(row_idx).copied().unwrap_or(1)
    }

    pub(crate) fn activity_at(&self, idx: usize) -> i128 {
        self.state.activities.get(idx).copied().unwrap_or(0)
    }

    pub(crate) fn lower_at(&self, idx: usize) -> Option<i128> {
        self.matrix.bounds.get(idx).and_then(|b| b.0)
    }

    pub(crate) fn row_violation_at(&self, idx: usize) -> i128 {
        let act = self.state.activities.get(idx).copied().unwrap_or(0);
        let b = self.matrix.bounds.get(idx).copied().unwrap_or((None, None));
        Self::viol_for(act, b)
    }

    pub(crate) fn eval_move(&self, col_slot: usize, cur: i64, cand: i64) -> (usize, u128, u64) {
        let Some(adj) = self.matrix.col_rows.get(col_slot) else {
            return (self.state.viol_count, self.state.penalty, 0);
        };
        let delta_x = i128::from(cand).saturating_sub(i128::from(cur));
        let mut next_viols = self.state.viol_count;
        let mut removed_p = 0_u128;
        let mut added_p = 0_u128;

        for &(r_idx, coeff) in adj {
            let old_act = self.state.activities.get(r_idx).copied().unwrap_or(0);
            let b = self
                .matrix
                .bounds
                .get(r_idx)
                .copied()
                .unwrap_or((None, None));
            let w = u128::from(self.state.weights.get(r_idx).copied().unwrap_or(1));
            let old_v = Self::viol_for(old_act, b);
            let new_act = old_act.saturating_add(i128::from(coeff).saturating_mul(delta_x));
            let new_v = Self::viol_for(new_act, b);
            if old_v > 0 && new_v == 0 {
                next_viols = next_viols.saturating_sub(1);
            } else if old_v == 0 && new_v > 0 {
                next_viols = next_viols.saturating_add(1);
            }
            if old_v > 0 {
                removed_p = removed_p.saturating_add(
                    u128::try_from(old_v.min(JUMP_LARGEST_VIOL))
                        .unwrap_or(0)
                        .saturating_mul(w),
                );
            }
            if new_v > 0 {
                added_p = added_p.saturating_add(
                    u128::try_from(new_v.min(JUMP_LARGEST_VIOL))
                        .unwrap_or(0)
                        .saturating_mul(w),
                );
            }
        }
        let next_p = self
            .state
            .penalty
            .saturating_sub(removed_p)
            .saturating_add(added_p);
        let deg = u64::try_from(adj.len()).unwrap_or(1);

        (next_viols, next_p, deg)
    }

    pub(crate) fn apply_move(&mut self, values: &mut [i64], col_slot: usize, cand: i64) {
        let cur = values.get(col_slot).copied().unwrap_or(0);
        if cur == cand {
            return;
        }
        if let Some(slot) = values.get_mut(col_slot) {
            *slot = cand;
        }
        let Some(adj) = self.matrix.col_rows.get(col_slot) else {
            return;
        };
        let delta_x = i128::from(cand).saturating_sub(i128::from(cur));
        let mut removed_p = 0_u128;
        let mut added_p = 0_u128;

        for &(r_idx, coeff) in adj {
            let Some(act_slot) = self.state.activities.get_mut(r_idx) else {
                continue;
            };
            let old_act = *act_slot;
            let b = self
                .matrix
                .bounds
                .get(r_idx)
                .copied()
                .unwrap_or((None, None));
            let w = u128::from(self.state.weights.get(r_idx).copied().unwrap_or(1));
            let old_v = Self::viol_for(old_act, b);
            let new_act = old_act.saturating_add(i128::from(coeff).saturating_mul(delta_x));
            *act_slot = new_act;
            let new_v = Self::viol_for(new_act, b);
            if old_v > 0 && new_v == 0 {
                self.state.viol_count = self.state.viol_count.saturating_sub(1);
                if let Some(pos) = self.broken.pos.get_mut(r_idx).and_then(Option::take) {
                    let last_idx = self.broken.rows.len().saturating_sub(1);
                    let swapped = self.broken.rows.get(last_idx).copied();
                    self.broken.rows.swap_remove(pos);
                    if pos != last_idx
                        && let Some(moved_r) = swapped
                        && let Some(mp) = self.broken.pos.get_mut(moved_r)
                    {
                        *mp = Some(pos);
                    }
                }
            } else if old_v == 0 && new_v > 0 {
                self.state.viol_count = self.state.viol_count.saturating_add(1);
                if self.broken.pos.get(r_idx).copied().flatten().is_none() {
                    if let Some(bp) = self.broken.pos.get_mut(r_idx) {
                        *bp = Some(self.broken.rows.len());
                    }
                    self.broken.rows.push(r_idx);
                }
            }
            if old_v > 0 {
                removed_p = removed_p.saturating_add(
                    u128::try_from(old_v.min(JUMP_LARGEST_VIOL))
                        .unwrap_or(0)
                        .saturating_mul(w),
                );
            }
            if new_v > 0 {
                added_p = added_p.saturating_add(
                    u128::try_from(new_v.min(JUMP_LARGEST_VIOL))
                        .unwrap_or(0)
                        .saturating_mul(w),
                );
            }
        }
        self.state.penalty = self
            .state
            .penalty
            .saturating_sub(removed_p)
            .saturating_add(added_p);
    }

    pub(crate) fn bump_broken_weights(&mut self, weight_cap: u64) -> (bool, u64) {
        let mut hit_cap = false;
        let mut reads = 0_u64;
        for &r_idx in &self.broken.rows {
            let act = self.state.activities.get(r_idx).copied().unwrap_or(0);
            let b = self
                .matrix
                .bounds
                .get(r_idx)
                .copied()
                .unwrap_or((None, None));
            let v = Self::viol_for(act, b);
            if v == 0 || v > JUMP_LARGEST_VIOL {
                continue;
            }
            if let Some(w) = self.state.weights.get_mut(r_idx) {
                *w = w.saturating_add(1);
                if *w >= weight_cap {
                    hit_cap = true;
                }
            }
            self.state.penalty = self
                .state
                .penalty
                .saturating_add(u128::try_from(v).unwrap_or(0));
            reads = reads.saturating_add(
                u64::try_from(self.matrix.row_cols.get(r_idx).map_or(0, Vec::len)).unwrap_or(1),
            );
        }
        if hit_cap {
            for w in &mut self.state.weights {
                *w = w.div_ceil(2).max(1);
            }
            let mut penalty = 0_u128;
            for &r_idx in &self.broken.rows {
                let act = self.state.activities.get(r_idx).copied().unwrap_or(0);
                let b = self
                    .matrix
                    .bounds
                    .get(r_idx)
                    .copied()
                    .unwrap_or((None, None));
                let v = Self::viol_for(act, b);
                if v > 0 {
                    let w = u128::from(self.state.weights.get(r_idx).copied().unwrap_or(1));
                    let capped = v.min(JUMP_LARGEST_VIOL);
                    penalty = penalty
                        .saturating_add(u128::try_from(capped).unwrap_or(0).saturating_mul(w));
                }
            }
            self.state.penalty = penalty;
            reads = reads.saturating_add(u64::try_from(self.state.activities.len()).unwrap_or(1));
        }

        (hit_cap, reads.max(1))
    }

    pub(crate) fn bump_violated_weights(&mut self, weight_cap: u64) -> u64 {
        let mut hit_cap = false;
        for (r_idx, (&act, &b)) in self
            .state
            .activities
            .iter()
            .zip(self.matrix.bounds.iter())
            .enumerate()
        {
            if Self::viol_for(act, b) > 0
                && let Some(w) = self.state.weights.get_mut(r_idx)
            {
                *w = w.saturating_add(1);
                if *w >= weight_cap {
                    hit_cap = true;
                }
            }
        }
        if hit_cap {
            for w in &mut self.state.weights {
                *w = w.div_ceil(2).max(1);
            }
        }
        let mut penalty = 0_u128;
        for (r_idx, (&act, &b)) in self
            .state
            .activities
            .iter()
            .zip(self.matrix.bounds.iter())
            .enumerate()
        {
            let v = Self::viol_for(act, b);
            if v > 0 {
                let w = u128::from(self.state.weights.get(r_idx).copied().unwrap_or(1));
                penalty = penalty.saturating_add(
                    u128::try_from(v.min(JUMP_LARGEST_VIOL))
                        .unwrap_or(0)
                        .saturating_mul(w),
                );
            }
        }
        self.state.penalty = penalty;

        u64::try_from(self.state.activities.len()).unwrap_or(1)
    }

    pub(crate) fn push_critical_trials(
        &self,
        col_slot: usize,
        cur: i64,
        box_b: domain::Bounds,
        trials: &mut Vec<i64>,
        max_trials: usize,
    ) {
        let Some(adj) = self.matrix.col_rows.get(col_slot) else {
            return;
        };
        for &(r_idx, coeff) in adj {
            if trials.len() >= max_trials {
                break;
            }
            if coeff == 0 {
                continue;
            }
            let act = self.state.activities.get(r_idx).copied().unwrap_or(0);
            let (lo, hi) = self
                .matrix
                .bounds
                .get(r_idx)
                .copied()
                .unwrap_or((None, None));
            let c128 = i128::from(coeff);
            let abs_c = c128.abs();
            let mut delta_opt: Option<i128> = None;
            if let Some(l) = lo
                && act < l
            {
                let step = (l - act).saturating_add(abs_c - 1) / abs_c;
                delta_opt = Some(if c128 > 0 { step } else { -step });
            } else if let Some(h) = hi
                && act > h
            {
                let step = (act - h).saturating_add(abs_c - 1) / abs_c;
                delta_opt = Some(if c128 > 0 { -step } else { step });
            }
            if let Some(delta) = delta_opt
                && let Some(raw) = i128::from(cur).checked_add(delta)
            {
                let clamped = raw.clamp(i128::from(box_b.lower()), i128::from(box_b.upper()));
                if let Ok(cand) = i64::try_from(clamped)
                    && cand != cur
                    && !trials.contains(&cand)
                {
                    trials.push(cand);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::clock;
    use milp_core::model::{builder, column, level, row};
    use milp_core::space::point;
    use milp_exact::number;
    use milp_lp::structure;
    use milp_presolve::postsolve;

    use crate::config;
    use crate::node::{candidate, state};
    use crate::primal;

    #[test]
    fn submit_candidate_verifies_and_updates_shared_incumbent() {
        let mut b = builder::Builder::new();
        let x = b.add_column(column::Column::binary().unwrap()).unwrap();
        let y = b.add_column(column::Column::binary().unwrap()).unwrap();
        b.add_row(row::Row::at_least(
            vec![(x, 1), (y, 1)],
            1,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        let obj = b.objective(vec![(x, 2), (y, 5)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = Arc::new(b.build());

        let ctx = state::LevelContext::new(
            Arc::clone(&problem),
            Arc::clone(&problem),
            Arc::new(postsolve::Postsolve::identity()),
            &structure::Structure::new(),
            level::Id::new(0),
            Vec::new(),
        );
        let cfg = config::EngineConfig::default();
        let mut shared = state::SharedState::new(2, &cfg);
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

        let first = primal::submit_candidate(
            &ctx,
            &mut shared,
            candidate::CandidatePoint::OriginalIntegral(point::Point::new(vec![0, 1])),
            &mut clk,
        );
        assert!(first.is_some());
        assert_eq!(
            shared.incumbent_objective(),
            Some(&number::Rational::from(5))
        );

        let second = primal::submit_candidate(
            &ctx,
            &mut shared,
            candidate::CandidatePoint::OriginalIntegral(point::Point::new(vec![1, 0])),
            &mut clk,
        );
        assert!(second.is_some());
        assert_eq!(
            shared.incumbent_objective(),
            Some(&number::Rational::from(2))
        );
    }
}
