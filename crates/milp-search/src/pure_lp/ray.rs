//! Simplex recession-ray extraction and original-space ray verification for pure-LP solves.

use std::sync::Arc;

use milp_core::{clock, invariant, problem, proof};
use milp_exact::number;
use milp_model::lp_bridge::direct;
use milp_model::policy;
use milp_simplex::model::objective as simplex_objective;
use milp_simplex::{session as simplex_session, solve as simplex_solve};

use crate as search;

/// Checks steered boundary candidates via simplex view to build and validate an exact recession ray.
pub(crate) fn detect_unbounded_ray_with_held_levels(
    problem: &problem::Problem,
    active_level: problem::objective::LevelId,
    held_levels: proof::HeldLevels<'_>,
    lowered: &direct::LoweredModel,
    mip_policy: &policy::MipPolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<proof::Ray>, search::SearchError> {
    Ok(detect_unbounded_ray_with_confirmation(
        problem,
        active_level,
        held_levels,
        lowered,
        mip_policy,
        cancel,
        clock,
    )?
    .map(|(ray, _)| ray))
}

pub(super) fn detect_unbounded_ray_with_confirmation(
    problem: &problem::Problem,
    active_level: problem::objective::LevelId,
    held_levels: proof::HeldLevels<'_>,
    lowered: &direct::LoweredModel,
    mip_policy: &policy::MipPolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<(proof::Ray, simplex_solve::solution::VertexConfirmation)>, search::SearchError>
{
    if problem.boxed() || search::recession::has_unfixed_indicators_or_families(problem) {
        return Ok(None);
    }
    let mut sess = simplex_session::Session::new(
        Arc::clone(&lowered.simplex_model),
        mip_policy.lp_bridge.to_simplex_policy(),
    );
    if let Some(&oid) = lowered.objective_ids.get(active_level.slot()) {
        // Never solve under the wrong objective if activation fails.
        sess.activate(oid).map_err(|err| match err {
            simplex_objective::Error::Invariant(fault) => {
                search::SearchError::from(invariant::Error::from(fault))
            }
            refused => search::SearchError::Lp {
                detail: format!("failed to activate objective for ray detection: {refused}"),
            },
        })?;
    }
    let req = simplex_solve::Request::new(
        simplex_solve::Budget::new(simplex_solve::Pivots::new(
            mip_policy.lp_bridge.max_node_pivots.get(),
        ))
        .with_work(mip_policy.lp_bridge.node_work_cap.as_cap()),
    )
    .with_bound(direct::map_bound_eval_mode(policy::BoundEvalMode::Direct));
    let solved = sess
        .solve_with_clock(req, cancel, clock)
        .map_err(direct::DirectError::from);
    let Some(simplex_solve::Outcome::Optimal(view)) = search::SearchError::recoverable(solved)?
    else {
        return Ok(None);
    };
    let vc = view.vertex_confirmation();

    // Invert lowered.col_map to translate simplex column IDs back to problem columns.
    let mut s_to_p: Vec<(milp_simplex::model::column::Id, problem::column::Id)> =
        Vec::with_capacity(lowered.col_map.len());
    let mut sorted = true;
    let mut prev: Option<milp_simplex::model::column::Id> = None;
    for (slot, &scol) in lowered.col_map.iter().enumerate() {
        if let Ok(idx) = u32::try_from(slot) {
            if let Some(p) = prev
                && scol < p
            {
                sorted = false;
            }
            prev = Some(scol);
            s_to_p.push((scol, problem::column::Id::new(idx)));
        }
    }
    if !sorted {
        s_to_p.sort_unstable_by_key(|&(scol, _)| scol);
    }

    let mut steered = false;
    for (scol, _) in view.ray_candidates() {
        steered = true;
        if let Some(s_ray) = view
            .ray(scol)
            .map_err(|_| search::SearchError::from(invariant::Error::engine(&"pure_lp::ray")))?
            && let Some(ray) =
                map_and_check_ray(&s_ray, &s_to_p, problem, active_level, held_levels)
        {
            return Ok(Some((ray, vc)));
        }
    }
    for (srow, _) in view.row_ray_candidates() {
        steered = true;
        if let Some(s_ray) = view
            .row_ray(srow)
            .map_err(|_| search::SearchError::from(invariant::Error::engine(&"pure_lp::row_ray")))?
            && let Some(ray) =
                map_and_check_ray(&s_ray, &s_to_p, problem, active_level, held_levels)
        {
            return Ok(Some((ray, vc)));
        }
    }
    if !steered {
        return Ok(None);
    }

    Ok(search::recession::ray_with_held_levels(
        problem,
        active_level,
        held_levels,
        mip_policy,
        cancel,
        clock,
    )?
    .map(|r| (r, vc)))
}

fn map_and_check_ray(
    s_ray: &milp_simplex::cert::Ray,
    s_to_p: &[(milp_simplex::model::column::Id, problem::column::Id)],
    problem: &problem::Problem,
    active_level: problem::objective::LevelId,
    held_levels: proof::HeldLevels<'_>,
) -> Option<proof::Ray> {
    let mut mapped: Vec<(problem::column::Id, i128)> = Vec::new();
    for &(rc_col, step) in s_ray.entries() {
        if step != 0
            && let Ok(pos) = s_to_p.binary_search_by_key(&rc_col, |&(k, _)| k)
            && let Some(&(_, pcol)) = s_to_p.get(pos)
        {
            mapped.push((pcol, step));
        }
    }
    mapped.sort_by_key(|(c, _)| *c);
    let candidate_ray = proof::Ray::new(mapped);
    let families = problem.families().listed();
    candidate_ray
        .check_with_held_levels(problem, active_level, &[], &families, held_levels)
        .ok()
        .map(|()| candidate_ray)
}

/// Validates a candidate recession ray in `original` column space or derives one directly at
/// `base_point`, restricting earlier-level objective holds to `held_levels`.
pub(crate) fn original_ray_at_with_held_levels(
    ray: Option<proof::Ray>,
    original: &problem::Problem,
    active_level: problem::objective::LevelId,
    held_levels: proof::HeldLevels<'_>,
    base_point: Option<&[number::Rational]>,
    opts: (&policy::MipPolicy, Option<&clock::CancelToken>),
    clock: &mut clock::DetClock,
) -> Result<Result<proof::Ray, clock::StopReason>, search::SearchError> {
    let (mip_policy, cancel) = opts;
    let families = original.families().listed();
    if let Some(ray) = ray {
        let verified = match base_point {
            Some(pt) => ray
                .check_at_rationals_with_held_levels(
                    original,
                    pt,
                    proof::RayCheck {
                        level: active_level,
                        effects: &[],
                        families: &families,
                        held_levels,
                    },
                )
                .is_ok(),
            None => {
                !search::recession::has_unfixed_indicators_or_families(original)
                    && ray
                        .check_with_held_levels(original, active_level, &[], &families, held_levels)
                        .is_ok()
            }
        };
        if verified {
            return Ok(Ok(ray));
        }
    }
    match search::recession::settle_at_with_held_levels(
        original,
        active_level,
        base_point,
        held_levels,
        mip_policy,
        cancel,
        clock,
    )? {
        search::recession::Recession::Ray(ray) => Ok(Ok(ray)),
        // The presolved relaxation recedes where the original provably does not.
        search::recession::Recession::Bounded => Ok(Err(clock::StopReason::Fault)),
        search::recession::Recession::Undecided { reason } => Ok(Err(reason)),
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem, proof};
    use milp_model::policy;

    use crate as search;

    #[test]
    fn original_ray_at_with_held_levels_propagates_invariant_error() {
        let mut b = problem::builder::Builder::new();
        let x = b.add_continuous(0, 10).expect("x");
        b.add_level(
            problem::objective::Sense::Minimize,
            vec![(x, 1)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("level");
        let prob = b.build().expect("problem");
        let mip = policy::MipPolicy::default();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, mip.execution.family_weights());

        let err = super::original_ray_at_with_held_levels(
            None,
            &prob,
            problem::objective::LevelId::new(99),
            proof::HeldLevels::Only(&[]),
            None,
            (&mip, None),
            &mut clk,
        );
        assert!(matches!(err, Err(search::SearchError::Invariant { .. })));
    }
}
