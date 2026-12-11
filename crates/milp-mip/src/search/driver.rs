//! Top-level search driver implementation bridging validated policies to multi-level execution.

use milp_core::problem;
use milp_exact::number;

use crate::search;
use crate::search::levels;

/// Executes [`search::SolveDriver::solve`] for [`search::KernelSearchDriver`].
pub(crate) fn run_solve_driver(
    request: search::SearchRequest<'_>,
    observer: &mut dyn search::SearchObserver,
) -> Result<search::SolveOutcome, search::SearchError> {
    request.policy.validate()?;
    for (_, level_pol) in &request.level_overrides {
        level_pol.validate()?;
    }

    let sanitized_starts: Vec<Vec<number::Rational>> = request
        .initial_starts
        .iter()
        .map(|s| {
            if request.policy.search.epoch.binary_bound_clamp.is_on() {
                clamp_binary_start(request.problem, s)
            } else {
                s.clone()
            }
        })
        .collect();

    levels::solve_all_levels_with_overrides(
        request.problem,
        request.policy,
        &request.level_overrides,
        &request.execution,
        &sanitized_starts,
        request.cancel,
        observer,
    )
}

fn clamp_binary_start(
    prob: &problem::Problem,
    start: &[number::Rational],
) -> Vec<number::Rational> {
    let lo_guard =
        number::Rational::new(-1_i128, 1_000_000_i128).unwrap_or_else(|_| number::Rational::zero());
    let hi_guard = number::Rational::new(1_000_001_i128, 1_000_000_i128)
        .unwrap_or_else(|_| number::Rational::one());

    prob.columns()
        .iter()
        .zip(start)
        .map(|((_, col), val)| {
            if col.integrality() == problem::column::Integrality::Integer
                && col.is_binary()
                && *val >= lo_guard
                && *val <= hi_guard
            {
                let zero = number::Rational::zero();
                let one = number::Rational::one();
                if *val < zero {
                    zero
                } else if *val > one {
                    one
                } else {
                    val.clone()
                }
            } else {
                val.clone()
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, exec, problem};
    use milp_exact::number;

    use crate::policy;
    use crate::search;
    use crate::search::SolveDriver as _;

    fn tiny_binary_problem() -> problem::Problem {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        b.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(1),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("row");
        b.add_level(
            problem::objective::Sense::Minimize,
            vec![(x0, 5), (x1, 2)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        b.build().expect("prob")
    }

    #[test]
    fn binary_start_clamp_sanitizes_tiny_boundary_noise() {
        let prob = tiny_binary_problem();
        let tiny_neg = number::Rational::new(-1, 2_000_000).expect("rat");
        let tiny_over = number::Rational::new(2_000_001, 2_000_000).expect("rat");
        let clamped = super::clamp_binary_start(&prob, &[tiny_neg, tiny_over]);
        assert_eq!(clamped.first(), Some(&number::Rational::zero()));
        assert_eq!(clamped.get(1), Some(&number::Rational::one()));

        let far = number::Rational::new(3, 2).expect("rat");
        let preserved = super::clamp_binary_start(&prob, &[number::Rational::one(), far.clone()]);
        assert_eq!(preserved.get(1), Some(&far));
    }

    #[test]
    fn kernel_driver_rejects_invalid_policy_and_solves_binary_mip() {
        let prob = tiny_binary_problem();
        let mut bad_pol = policy::MipPolicy::default();
        bad_pol.search.before_lp_gate.scale_min = policy::ScalePerMille::DOUBLE;
        bad_pol.search.before_lp_gate.scale_max = policy::ScalePerMille::HALF;

        let mut driver = search::KernelSearchDriver::new();
        let mut obs = search::NullObserver;
        let err = driver.solve(
            search::SearchRequest::new(&prob, &bad_pol, exec::Execution::Inline),
            &mut obs,
        );
        assert!(err.is_err());

        let pol = policy::MipPolicy::default();
        let near_start = vec![
            number::Rational::zero(),
            number::Rational::new(2_000_001, 2_000_000).expect("rat"),
        ];
        let starts = vec![near_start];
        let out = driver
            .solve(
                search::SearchRequest::new(&prob, &pol, exec::Execution::Inline)
                    .with_initial_starts(&starts),
                &mut obs,
            )
            .expect("solve ok");
        assert_eq!(out.status, search::SolveStatus::Optimal);
        let inc = out.incumbent.expect("incumbent");
        assert_eq!(inc.point.objective, number::Rational::from(2_i64));
    }

    #[test]
    fn pre_cancelled_token_performs_zero_heuristics_or_lp_work() {
        let prob = tiny_binary_problem();
        let pol = policy::MipPolicy::default();
        let cancel = clock::CancelToken::new();
        cancel.cancel();

        let mut driver = search::KernelSearchDriver::new();
        let mut obs = search::NullObserver;
        let out = driver
            .solve(
                search::SearchRequest::new(&prob, &pol, exec::Execution::Inline)
                    .with_cancel(Some(&cancel)),
                &mut obs,
            )
            .expect("cancelled solve returns Outcome");

        assert_eq!(
            out.status,
            search::SolveStatus::UnsettledStopped {
                reason: clock::StopReason::Cancelled,
            }
        );
        assert!(out.incumbent.is_none());
        assert_eq!(out.metrics.nodes_processed(), 0);
        assert_eq!(out.metrics.lp_solves(), 0);
        assert_eq!(out.levels.len(), 1);
        assert_eq!(out.levels.first().map(|l| l.work_spent_sub_ticks), Some(0));
    }
}
