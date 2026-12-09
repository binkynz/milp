//! Deterministic primal heuristics subsystem for `milp-mip`: LP-free rounding,
//! Balas-Carrera Lagrangian set-covering ([`set_cover`]), and constructives ([`rounding`]),
//! weighted-violation walk repair ([`jump`]), LP-guided diving and root sprints ([`dive`]),
//! two-stage projection feasibility pump ([`pump`]), and chunked inline large-neighborhood search
//! sub-MIPs ([`submip`]).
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

pub mod dep_graph;
pub mod dive;
#[cfg(test)]
mod dive_tests;
pub mod interval_sweep;
pub mod jump;
#[cfg(test)]
mod jump_tests;
pub mod jump_walk;
pub mod lock_fixing;
pub mod neighborhood;
pub mod pump;
mod pump_lp;
pub mod rapid_clique;
pub mod rounding;
#[cfg(test)]
mod rounding_tests;
pub mod row_eval;
pub mod set_cover;
pub mod shift;
pub mod sprint;
pub mod submip;
mod submip_build;
#[cfg(test)]
mod submip_tests;
#[cfg(test)]
mod tests;

use num_traits::ToPrimitive as _;

use milp_core::model::{column, level, problem, row};
use milp_core::{clock, domain};
use milp_lp::{propagation, structure};

use crate::node::{candidate, state};

/// Largest single-row integer violation accounted into [`row_eval::IncrementalRows`] penalties (`1 << 96`).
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
    .with_held(&ctx.objective.held_limits)
    .with_exact_held(&ctx.objective.exact_held_limits);
    if let (Some(rm), Some(rs)) = (&ctx.raw.raw_model, &ctx.raw.rescale) {
        eval_ctx = eval_ctx.with_raw(rm, rs);
    }

    let evaluator = candidate::CandidateEvaluator::new();
    match evaluator.evaluate(&eval_ctx, cand, worker_clock) {
        candidate::EvaluationOutcome::Accepted { candidate: acc, .. } => {
            let inc = state::IncumbentState::from_accepted(&ctx.problems.original_problem, acc);
            if shared.offer_incumbent_for_level(ctx.objective.active_level, inc.clone()) {
                Some(inc)
            } else {
                None
            }
        }
        candidate::EvaluationOutcome::Rejected { .. } => None,
    }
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
    if denominator == 0 {
        return 0;
    }
    let Some(quotient) = numerator.checked_div_euclid(denominator) else {
        return i128::MAX;
    };
    let remainder = numerator.checked_rem_euclid(denominator).unwrap_or(0);
    if denominator < 0 && remainder != 0 {
        quotient.saturating_sub(1)
    } else {
        quotient
    }
}

pub(crate) fn exact_interval_ceil(numerator: i128, denominator: i128) -> i128 {
    if denominator == 0 {
        return 0;
    }
    let Some(quotient) = numerator.checked_div_euclid(denominator) else {
        return i128::MAX;
    };
    let remainder = numerator.checked_rem_euclid(denominator).unwrap_or(0);
    if denominator > 0 && remainder != 0 {
        quotient.saturating_add(1)
    } else {
        quotient
    }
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
    let inc = row_eval::IncrementalRows::new(problem, values, None);
    (inc.viol_count(), inc.penalty())
}

pub(crate) fn collect_jump_trials(
    inc_rows: &row_eval::IncrementalRows,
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

pub(crate) fn propagator_with_structure<'p>(
    problem: &'p problem::MipProblem,
    structure_store: &structure::Structure,
    boxes: &[domain::Bounds],
) -> propagation::activity::ActivityPropagator<'p> {
    let prop = propagation::activity::ActivityPropagator::with_bounds(problem, boxes);
    if problem.columns().len() < 20_000 {
        prop.with_cliques(structure_store.cliques.records())
            .with_implications(structure_store.implications.records())
    } else {
        prop
    }
}
