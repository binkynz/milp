//! Projection objective construction, simplex policy helpers, and primal extraction
//! for [`super::ProjectionLp`].

use milp_core::{clock, domain, problem};
use milp_model::kernel::{model, structure};
use milp_model::lp_bridge::direct;
use milp_model::policy;
use milp_simplex::{
    bound, model as simplex_model, policy as simplex_policy, session as simplex_session, solve,
};

use super::{dispatch, interior};
use crate as heur;
use crate::verify;

pub(super) struct ProjectionWeights {
    pub(super) alpha: f64,
    pub(super) dist_w: f64,
    pub(super) safe_norm: f64,
    pub(super) obj_lo: domain::Endpoint,
    pub(super) obj_hi: domain::Endpoint,
}

pub(super) struct ProjectionRunParams {
    pub(super) max_pivots: u32,
    pub(super) lp_policy: policy::LpBridgePolicy,
    pub(super) work_cap: Option<clock::QuantizedCap>,
}

/// The base session a direct projection solves on, with what moved on it since its last optimum.
pub(super) struct DirectSession<'a> {
    pub(super) simplex: &'a mut simplex_session::Session,
    pub(super) col_map: &'a [simplex_model::column::Id],
    pub(super) dispatch: &'a mut dispatch::ProjectionDispatch,
}

pub(super) fn solve_interior_projection(
    interior_slot: &mut Option<Box<interior::InteriorSession>>,
    base: interior::BaseSimplexView<'_>,
    proj: &super::ProjectionObjective<'_>,
    weights: &ProjectionWeights,
    run: &ProjectionRunParams,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<super::ProjectionSolve, heur::HeurError> {
    let out = interior::run_with_interior_mark(interior_slot, |interior| {
        let mut terms: Vec<(simplex_model::column::Id, i64)> =
            Vec::with_capacity(interior.orig_col_map.len().saturating_mul(2));

        for (col_slot, spec) in proj.km.columns().iter().enumerate() {
            let Some(&sid) = interior.orig_col_map.get(col_slot) else {
                continue;
            };
            let (live_lo, live_hi) = live_col_bounds(base.simplex, base.col_map, col_slot, spec);
            let orig_c = proj.obj_coeffs.get(col_slot).copied().unwrap_or(0.0);
            let mut coeff_f =
                weights.alpha * (orig_c / weights.safe_norm) * super::PROJ_WEIGHT_SCALE;
            let active = proj.active_mask.get(col_slot).copied().unwrap_or(false);
            let is_active_int = is_l1_active_int(spec, active, proj.locks, weights.dist_w);
            let t_v = verify::clamp_i64_to_box(
                live_lo,
                live_hi,
                proj.target.get(col_slot).copied().unwrap_or(0),
            );

            if let Some(pair) = interior.pairs.get(col_slot).copied().flatten() {
                if interior
                    .simplex
                    .tighten(pair.target_col, domain::Side::Lower, t_v)
                    .is_err()
                    || interior
                        .simplex
                        .tighten(pair.target_col, domain::Side::Upper, t_v)
                        .is_err()
                {
                    return Ok(super::ProjectionSolve::stopped_none());
                }
                if is_active_int {
                    match (live_lo.finite(), live_hi.finite()) {
                        (Some(lo), Some(hi)) if lo >= hi => {}
                        (Some(lo), _) if t_v <= lo => {
                            coeff_f += weights.dist_w * super::PROJ_WEIGHT_SCALE;
                        }
                        (_, Some(hi)) if t_v >= hi => {
                            coeff_f -= weights.dist_w * super::PROJ_WEIGHT_SCALE;
                        }
                        _ => {
                            let d_coeff = verify::round_f64_in_box(
                                weights.obj_lo,
                                weights.obj_hi,
                                weights.dist_w * super::PROJ_WEIGHT_SCALE,
                            );
                            if d_coeff != 0 {
                                terms.push((pair.dist_col, d_coeff));
                            }
                        }
                    }
                }
            } else if is_active_int {
                coeff_f += weights.dist_w
                    * linear_orientation(
                        live_lo,
                        live_hi,
                        t_v,
                        proj.prev_lp.get(col_slot).copied(),
                    )
                    * super::PROJ_WEIGHT_SCALE;
            }

            let clamped = verify::round_f64_in_box(weights.obj_lo, weights.obj_hi, coeff_f);
            if clamped != 0 {
                terms.push((sid, clamped));
            }
        }

        let simplex_terms = simplex_model::term::Terms::from_values(terms)?;
        let class = {
            let mut simplex = interior.dispatch.engage(&mut interior.simplex)?;
            if simplex.replace_objective(simplex_terms).is_err() {
                return Ok(super::ProjectionSolve::stopped_none());
            }

            let req = projection_solve_request(run.max_pivots, run.lp_policy, run.work_cap);
            let out = simplex.solve_with_clock(req, cancel, clock)?;
            classify_outcome(&interior.orig_col_map, out)
        };
        Ok(finish_projection_solve(
            &interior.orig_col_map,
            &interior.simplex,
            class,
        ))
    })?;
    Ok(out.unwrap_or_else(super::ProjectionSolve::stopped_none))
}

pub(super) fn solve_direct_projection(
    session: DirectSession<'_>,
    proj: &super::ProjectionObjective<'_>,
    weights: &ProjectionWeights,
    run: &ProjectionRunParams,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<super::ProjectionSolve, heur::HeurError> {
    let DirectSession {
        simplex,
        col_map,
        dispatch,
    } = session;
    let mut terms: Vec<(simplex_model::column::Id, i64)> = Vec::with_capacity(col_map.len());

    for (col_slot, spec) in proj.km.columns().iter().enumerate() {
        let Some(&sid) = col_map.get(col_slot) else {
            continue;
        };
        let orig_c = proj.obj_coeffs.get(col_slot).copied().unwrap_or(0.0);
        let mut coeff_f = weights.alpha * (orig_c / weights.safe_norm) * super::PROJ_WEIGHT_SCALE;

        let active = proj.active_mask.get(col_slot).copied().unwrap_or(false);
        let is_active_int = is_l1_active_int(spec, active, proj.locks, weights.dist_w);
        if is_active_int {
            let (live_lo, live_hi) = live_col_bounds(simplex, col_map, col_slot, spec);
            let t_v = proj.target.get(col_slot).copied().unwrap_or(0);
            coeff_f += weights.dist_w
                * linear_orientation(live_lo, live_hi, t_v, proj.prev_lp.get(col_slot).copied())
                * super::PROJ_WEIGHT_SCALE;
        }

        let clamped = verify::round_f64_in_box(weights.obj_lo, weights.obj_hi, coeff_f);
        if clamped != 0 {
            terms.push((sid, clamped));
        }
    }

    let simplex_terms =
        simplex_model::term::Terms::from_values(terms).map_err(direct::DirectError::from)?;
    let class = {
        let mut simplex = dispatch.engage(simplex)?;
        if simplex.replace_objective(simplex_terms).is_err() {
            return Ok(super::ProjectionSolve::stopped_none());
        }

        let req = projection_solve_request(run.max_pivots, run.lp_policy, run.work_cap);
        let out = simplex
            .solve_with_clock(req, cancel, clock)
            .map_err(direct::DirectError::from)?;
        if matches!(out, solve::Outcome::Optimal(_)) {
            *dispatch = dispatch::ProjectionDispatch::Configured;
        }
        classify_outcome(col_map, out)
    };

    Ok(finish_projection_solve(col_map, simplex, class))
}

pub(super) fn projection_simplex_policy(
    lp_policy: policy::LpBridgePolicy,
    objective_only: bool,
) -> simplex_policy::SimplexPolicy {
    let mut simplex = lp_policy.to_simplex_policy();
    simplex.dispatch.warm_method = simplex_policy::WarmMethod::Strict;
    if objective_only {
        simplex.dispatch.method = simplex_policy::Method::Primal;
    }
    simplex
}

fn is_l1_active_int(
    spec: &model::ColumnSpec,
    active: bool,
    locks: Option<&structure::LockTable>,
    dist_w: f64,
) -> bool {
    spec.integrality == problem::column::Integrality::Integer
        && active
        && dist_w > 0.0
        && (spec.binary || !is_one_sided_lock(locks, spec.id))
}

pub(super) fn is_one_sided_lock(
    locks: Option<&structure::LockTable>,
    id: problem::column::Id,
) -> bool {
    locks.is_some_and(|table| {
        let lc = table.get(id);
        (lc.down == 0) != (lc.up == 0)
    })
}

fn projection_solve_request(
    max_pivots: u32,
    lp_policy: policy::LpBridgePolicy,
    work_cap: Option<clock::QuantizedCap>,
) -> solve::Request {
    let default_cap =
        clock::QuantizedCap::from_sub_ticks(clock::DetClock::work_units_to_sub_ticks(262_144))
            .min(lp_policy.node_work_cap.as_cap());
    let cap = work_cap
        .unwrap_or(default_cap)
        .min(lp_policy.node_work_cap.as_cap());

    solve::Request::new(solve::Budget::new(solve::Pivots::new(max_pivots.max(1))).with_work(cap))
        .with_bound(solve::Bound::SteeringOnly)
}

/// Whether an interior target of `spec` needs an auxiliary distance column: a general integer
/// with a box wider than one, open sides included.
pub(super) fn is_wide_int(spec: &model::ColumnSpec) -> bool {
    if spec.integrality != problem::column::Integrality::Integer || spec.binary {
        return false;
    }
    match (spec.lower.finite(), spec.upper.finite()) {
        (Some(lo), Some(hi)) => hi
            .checked_sub(lo)
            .is_some_and(|span| span > 1 && span <= domain::BOUND_LIMIT / 2),
        _ => true,
    }
}

pub(super) fn live_endpoint_bounds(
    spec: &model::ColumnSpec,
    base_bounds: Option<domain::Bounds>,
) -> (domain::Endpoint, domain::Endpoint) {
    let Some(b) = base_bounds else {
        return (spec.lower, spec.upper);
    };
    let lo = match spec.lower {
        domain::Endpoint::Free if b.lower() == -domain::BOUND_LIMIT => domain::Endpoint::Free,
        _ => domain::Endpoint::Finite(b.lower()),
    };
    let hi = match spec.upper {
        domain::Endpoint::Free if b.upper() == domain::BOUND_LIMIT => domain::Endpoint::Free,
        _ => domain::Endpoint::Finite(b.upper()),
    };
    (lo, hi)
}

pub(super) fn live_col_bounds(
    simplex: &simplex_session::Session,
    col_map: &[simplex_model::column::Id],
    col_slot: usize,
    spec: &model::ColumnSpec,
) -> (domain::Endpoint, domain::Endpoint) {
    let base_bounds = col_map
        .get(col_slot)
        .copied()
        .and_then(|sid| simplex.bounds(bound::Target::Column(sid)));
    live_endpoint_bounds(spec, base_bounds)
}

fn linear_orientation(
    lo_ep: domain::Endpoint,
    hi_ep: domain::Endpoint,
    t_v: i64,
    prev_lp: Option<f64>,
) -> f64 {
    match (lo_ep.finite(), hi_ep.finite()) {
        (Some(lo), Some(hi)) if lo >= hi => 0.0,
        (Some(lo), _) if t_v <= lo => 1.0,
        (_, Some(hi)) if t_v >= hi => -1.0,
        _ => {
            let lp_v = prev_lp.unwrap_or(t_v as f64);
            if lp_v > (t_v as f64) + 1e-6 {
                1.0
            } else if lp_v < (t_v as f64) - 1e-6 {
                -1.0
            } else {
                0.0
            }
        }
    }
}

pub(super) enum SolveClass {
    Optimal(Vec<f64>),
    Truncated,
    StoppedTryIterate,
    StoppedNone,
}

pub(super) fn classify_outcome(
    col_map: &[simplex_model::column::Id],
    out: solve::Outcome<'_>,
) -> SolveClass {
    match out {
        solve::Outcome::Optimal(view) => SolveClass::Optimal(
            col_map
                .iter()
                .map(|&sid| view.value(sid).unwrap_or(0.0))
                .collect(),
        ),
        solve::Outcome::Unsolved(u) if matches!(u.cause, solve::Cause::Budget) => {
            SolveClass::Truncated
        }
        solve::Outcome::Unsolved(u) if !matches!(u.cause, solve::Cause::Cancelled) => {
            SolveClass::StoppedTryIterate
        }
        solve::Outcome::Infeasible(_)
        | solve::Outcome::Cutoff(_)
        | solve::Outcome::Unsolved(_)
        | _ => SolveClass::StoppedNone,
    }
}

fn extract_iterate(
    col_map: &[simplex_model::column::Id],
    simplex: &simplex_session::Session,
) -> Option<Vec<f64>> {
    let iter = simplex.iterate()?;
    let mut vals = Vec::with_capacity(col_map.len());
    for &sid in col_map {
        let v = iter.value(sid)?;
        if !v.is_finite() {
            return None;
        }
        vals.push(v);
    }

    Some(vals)
}

pub(super) fn finish_primal_extract(
    col_map: &[simplex_model::column::Id],
    simplex: &simplex_session::Session,
    class: SolveClass,
) -> Option<Vec<f64>> {
    match class {
        SolveClass::Optimal(vals) => Some(vals),
        SolveClass::Truncated | SolveClass::StoppedTryIterate => extract_iterate(col_map, simplex),
        SolveClass::StoppedNone => None,
    }
}

pub(super) fn finish_projection_solve(
    col_map: &[simplex_model::column::Id],
    simplex: &simplex_session::Session,
    class: SolveClass,
) -> super::ProjectionSolve {
    match class {
        SolveClass::Optimal(vals) => super::ProjectionSolve {
            point: Some(vals),
            status: super::ProjectionStatus::Optimal,
        },
        SolveClass::Truncated => super::ProjectionSolve {
            point: extract_iterate(col_map, simplex),
            status: super::ProjectionStatus::Truncated,
        },
        SolveClass::StoppedTryIterate => super::ProjectionSolve {
            point: extract_iterate(col_map, simplex),
            status: super::ProjectionStatus::Stopped,
        },
        SolveClass::StoppedNone => super::ProjectionSolve::stopped_none(),
    }
}
