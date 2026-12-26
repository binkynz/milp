//! What a root LP outcome settles: its certified bound, a shortcut to the cuts, or a ray.

use std::sync::Arc;

use milp_core::{clock, problem, proof, space};
use milp_exact::number;
use milp_model::kernel::metrics;
use milp_model::lp_bridge::{direct, session};
use milp_model::policy;

use crate::branch::state;
use crate::{self as search, clock_merge, pure_lp};

pub(super) const fn is_settled(out: &session::LpOutcome) -> bool {
    matches!(
        out,
        session::LpOutcome::Optimal { .. }
            | session::LpOutcome::Infeasible { verified: true, .. }
            | session::LpOutcome::Cutoff { .. }
    )
}

pub(super) const fn safe_bound(out: &session::LpOutcome) -> Option<milp_simplex::bound::Safe> {
    match out {
        session::LpOutcome::Optimal { safe_bound, .. } => *safe_bound,
        session::LpOutcome::Cutoff { safe_bound } => Some(*safe_bound),
        session::LpOutcome::Unsolved { bound, .. } => *bound,
        session::LpOutcome::Infeasible { .. } => None,
    }
}

/// Whether the certified bound already meets the incumbent, so no more root LP work can help.
pub(super) fn bound_meets_incumbent(
    prob: &problem::Problem,
    safe_bound: Option<&number::Rational>,
    incumbent_objective: Option<&number::Rational>,
) -> bool {
    !separates_fractional(prob)
        && matches!((safe_bound, incumbent_objective), (Some(lb), Some(ub)) if lb >= ub)
}

/// Cutoff past which the bound of the root LP proves the incumbent, so the LP may stop there.
pub(super) fn cutoff(
    ctx: &state::LevelContext,
    incumbent_objective: Option<&number::Rational>,
) -> Option<i64> {
    let prob = &ctx.problems.problem;
    if separates_fractional(&ctx.problems.original_problem) {
        return None;
    }
    ctx.objective.safe_lp_cutoff(prob, incumbent_objective?)
}

fn separates_fractional(prob: &problem::Problem) -> bool {
    prob.families()
        .iter()
        .any(|f| f.capabilities() == space::lazy::Capabilities::Fractional)
}

/// Looks for a recession ray within the remaining work and charges the search to the root LP.
pub(super) fn detect_ray_budgeted(
    ctx: &state::LevelContext,
    held_levels: proof::HeldLevels<'_>,
    lowered: &Arc<direct::LoweredModel>,
    mip_policy: &policy::MipPolicy,
    cancel: Option<&clock::CancelToken>,
    acct: (
        &mut clock::GlobalClock,
        &mut clock::DetClock,
        &mut metrics::MetricsDelta,
    ),
) -> Result<Option<proof::Ray>, search::SearchError> {
    let (global_clock, det_clock, delta) = acct;
    let ray_rem = search::remaining_work_sub_ticks(mip_policy, global_clock);
    if ray_rem == Some(0) {
        return Ok(None);
    }
    let res = det_clock
        .run_with_stop(ray_rem, clock::ZeroStop::FloorToOne, |active_clk| {
            pure_lp::ray::detect_unbounded_ray_with_held_levels(
                &ctx.problems.problem,
                ctx.objective.active_level,
                held_levels,
                lowered,
                mip_policy,
                cancel,
                active_clk,
            )
        })
        .value;
    clock_merge::charge_phase(det_clock, global_clock, delta, metrics::Phase::RootLp);
    res
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::problem::{builder, column};
    use milp_core::{clock, domain, proof};
    use milp_model::kernel::metrics;
    use milp_model::lp_bridge::direct;
    use milp_model::policy;

    use crate::par_root::tests::fixtures;

    #[test]
    fn detect_ray_budgeted_respects_stop_frame_and_records_root_lp_ticks() {
        let mut mb = builder::Builder::new();
        let x = mb
            .sided(
                column::Column::sided(
                    column::Side::Finite(0),
                    column::Side::Free,
                    column::Integrality::Continuous,
                )
                .expect("col"),
            )
            .expect("x");
        fixtures::add_row(&mut mb, vec![(x, 1)], domain::Range::AtLeast(0));
        let ctx = fixtures::context(fixtures::minimize(mb, vec![(x, -1)]));
        let lowered = Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("lo"));

        // Zero remaining budget skips ray detection completely without advancing clocks.
        let mut zero_pol = policy::MipPolicy::default();
        zero_pol.execution.work_limit = Some(policy::DetBudget::from_sub_ticks(1));
        let mut exhausted_global = clock::GlobalClock::new(zero_pol.execution.family_weights());
        let mut clk0 =
            clock::DetClock::new(clock::WorkerId::MAIN, zero_pol.execution.family_weights());
        clk0.record(clock::CounterFamily::Scan, 1);
        exhausted_global.absorb(&mut clk0);
        let mut det0 =
            clock::DetClock::new(clock::WorkerId::MAIN, zero_pol.execution.family_weights());
        let mut delta0 = metrics::MetricsDelta::new();
        let ray0 = super::detect_ray_budgeted(
            &ctx,
            proof::HeldLevels::AllEarlier,
            &lowered,
            &zero_pol,
            None,
            (&mut exhausted_global, &mut det0, &mut delta0),
        )
        .expect("ray0");
        assert!(ray0.is_none());
        assert_eq!(
            delta0
                .phase_sub_ticks
                .get(metrics::Phase::RootLp.index())
                .copied(),
            Some(0)
        );

        // With available budget, ray ticks are recorded in RootLp and merged into GlobalClock.
        let pol = policy::MipPolicy::default();
        let mut global = clock::GlobalClock::new(pol.execution.family_weights());
        let mut det = clock::DetClock::new(clock::WorkerId::MAIN, pol.execution.family_weights());
        let mut delta = metrics::MetricsDelta::new();
        let ray = super::detect_ray_budgeted(
            &ctx,
            proof::HeldLevels::AllEarlier,
            &lowered,
            &pol,
            None,
            (&mut global, &mut det, &mut delta),
        )
        .expect("ray");
        assert!(ray.is_some());
        let root_lp_ticks = delta
            .phase_sub_ticks
            .get(metrics::Phase::RootLp.index())
            .copied()
            .unwrap_or(0);
        assert_eq!(root_lp_ticks, global.cumulative_sub_ticks());
        assert!(root_lp_ticks > 0);
    }
}
