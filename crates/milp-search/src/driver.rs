//! Top-level search driver implementation bridging validated policies to multi-level execution.

use std::collections::BTreeMap;

use milp_core::problem;
use milp_exact::number;

use crate as search;
use crate::levels;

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

    levels::solve_all_levels_with_ablation(
        levels::LevelsSolveRequest {
            problem: request.problem,
            mip_policy: request.policy,
            level_overrides: &request.level_overrides,
            ablation: &request.ablation,
            execution: &request.execution,
            warm_starts: &sanitized_starts,
            cancel: request.cancel,
        },
        &mut MonotoneDualBounds::new(observer),
    )
}

/// Observer adapter forwarding every event except a [`search::SearchEvent::DualBoundImproved`]
/// that does not strictly raise the best bound reported for its level, by either that event or a
/// [`search::SearchEvent::EpochCommitted`] of that level. Restarted roots and later levels
/// re-solve weaker relaxations, so raw root bounds are not monotone on their own.
struct MonotoneDualBounds<'a> {
    inner: &'a mut dyn search::SearchObserver,
    best: BTreeMap<problem::objective::LevelId, number::Rational>,
}

impl<'a> MonotoneDualBounds<'a> {
    fn new(inner: &'a mut dyn search::SearchObserver) -> Self {
        Self {
            inner,
            best: BTreeMap::new(),
        }
    }

    /// Records `bound` for `level`; `false` when it does not improve the best one.
    fn raise(&mut self, level: problem::objective::LevelId, bound: &number::Rational) -> bool {
        if self.best.get(&level).is_some_and(|best| bound <= best) {
            return false;
        }
        let _ = self.best.insert(level, bound.clone());

        true
    }
}

impl search::SearchObserver for MonotoneDualBounds<'_> {
    fn on_event(&mut self, event: &search::SearchEvent) {
        match event {
            search::SearchEvent::DualBoundImproved { level, bound, .. } => {
                if !self.raise(*level, bound) {
                    return;
                }
            }
            search::SearchEvent::EpochCommitted {
                level,
                best_dual_bound: Some(bound),
                ..
            } => {
                let _ = self.raise(*level, bound);
            }
            _ => {}
        }
        self.inner.on_event(event);
    }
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
    use milp_core::{clock, domain, exec, problem, space};
    use milp_exact::number;
    use milp_heur as heur;
    use milp_model::kernel::metrics;
    use milp_model::policy;

    use crate as search;
    use crate::SolveDriver as _;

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
        bad_pol.search.before_lp_gate.box_repair = policy::PreLpStageLimit::new(0, 0, 0);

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

    const STAGE_LABELS: [&str; 6] = [
        "pre_lp",
        "root_lp",
        "root_cuts",
        "root_heuristics",
        "tree",
        "sub_mip",
    ];

    /// Two-level covering ladder: `n` binaries, `sum x >= n / 2`, then a conflicting second level.
    fn two_level_cover(n: usize) -> problem::Problem {
        let mut b = problem::builder::Builder::new();
        let xs: Vec<_> = (0..n).map(|_| b.add_binary().expect("x")).collect();
        let half = i64::try_from(n / 2).expect("half");
        b.add_linear_domain(
            xs.iter().map(|&x| (x, 1_i64)).collect(),
            domain::Range::AtLeast(half),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("row");
        let costs = |k: usize, i: usize| i64::try_from(3 + ((i * k) % 7)).expect("cost");
        b.add_level(
            problem::objective::Sense::Minimize,
            xs.iter().enumerate().map(|(i, &x)| (x, costs(5, i))),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("level 0");
        b.add_level(
            problem::objective::Sense::Minimize,
            xs.iter().enumerate().map(|(i, &x)| (x, costs(3, i + 1))),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("level 1");
        b.build().expect("prob")
    }

    fn solve(prob: &problem::Problem, starts: &[Vec<number::Rational>]) -> search::SolveOutcome {
        let pol = policy::MipPolicy::default();
        let mut driver = search::KernelSearchDriver::new();
        let mut obs = search::NullObserver;
        driver
            .solve(
                search::SearchRequest::new(prob, &pol, exec::Execution::Inline)
                    .with_initial_starts(starts),
                &mut obs,
            )
            .expect("solve ok")
    }

    #[test]
    fn incumbent_trail_is_filled_per_level_and_path_neutral_across_ladder() {
        for n in [4_usize, 8, 16, 32] {
            let prob = two_level_cover(n);
            let quiet = solve(&prob, &[]);
            let read = solve(&prob, &[]);
            assert_eq!(read.status, search::SolveStatus::Optimal, "n={n}");

            // Reading attribution is side-effect free: identical work, nodes, and objectives.
            let trail = read.incumbent_trail();
            assert_eq!(
                quiet.metrics.total_phase_sub_ticks(),
                read.metrics.total_phase_sub_ticks(),
                "n={n}"
            );
            assert_eq!(
                quiet.metrics.nodes_processed(),
                read.metrics.nodes_processed()
            );
            assert_eq!(
                quiet.incumbent.as_ref().map(|r| &r.rank_objectives),
                read.incumbent.as_ref().map(|r| &r.rank_objectives)
            );
            assert_eq!(quiet.incumbent_trail(), trail, "n={n}");

            let first = trail.first.expect("first incumbent attributed");
            let last = trail.last.expect("final incumbent attributed");
            assert!(first.discovery.cumulative_sub_ticks <= last.discovery.cumulative_sub_ticks);
            for att in [first, last] {
                assert!(STAGE_LABELS.contains(&att.discovery.stage_label()), "n={n}");
                assert!(!att.source_label().is_empty());
            }

            assert_eq!(read.levels.len(), 2, "n={n}");
            for lvl in &read.levels {
                let lt = lvl.incumbent_trail;
                let (lf, ll) = (lt.first.expect("level first"), lt.last.expect("level last"));
                assert!(lf.discovery.cumulative_sub_ticks <= ll.discovery.cumulative_sub_ticks);
            }
            assert_eq!(
                read.levels.first().and_then(|l| l.incumbent_trail.first),
                trail.first
            );
        }
    }

    #[test]
    fn warm_start_incumbent_is_attributed_to_start_origin_before_lp() {
        let prob = tiny_binary_problem();
        let starts = vec![vec![number::Rational::one(), number::Rational::one()]];
        let out = solve(&prob, &starts);
        let first = out.incumbent_trail().first.expect("first");
        assert_eq!(first.origin, space::lazy::Source::Start);
        assert_eq!(first.source_label(), "start");
        assert_eq!(first.discovery.stage_label(), "pre_lp");
        let last = out.incumbent_trail().last.expect("last");
        assert_eq!(out.incumbent.as_ref().map(|r| r.found()), Some(last));
    }

    #[test]
    fn lineage_keeps_earliest_first_through_merges_and_fresh_level_restarts() {
        let at = |work: u64, rule: Option<heur::RuleFamily>| {
            search::IncumbentRecord::new(
                heur::PrimalCandidate {
                    values: Vec::new(),
                    objective: number::Rational::from(i64::try_from(100 - work).expect("obj")),
                    source: heur::CandidateSource::Rounding,
                    rule,
                },
                0,
                0,
                Vec::new(),
                space::lazy::Source::Heuristic,
                search::Discovery::new(
                    heur::ExecutionStage::Root,
                    metrics::Phase::RootHeuristics,
                    work,
                ),
            )
        };
        let mut best = None;
        search::adopt_incumbent(&mut best, at(10, Some(heur::RuleFamily::FeasibilityJump)));
        search::adopt_incumbent(&mut best, at(20, Some(heur::RuleFamily::Rins)));
        search::adopt_incumbent(
            &mut best,
            at(
                30,
                Some(heur::RuleFamily::Dive(
                    milp_model::kernel::dive::DiveArm::Fractional,
                )),
            ),
        );
        let rec = best.expect("best");
        assert_eq!(rec.first_found().discovery.cumulative_sub_ticks, 10);
        assert_eq!(rec.first_found().source_label(), "feasibility_jump");
        assert_eq!(rec.found().source_label(), "dive_fractional");
        // LNS rules are re-attributed to the sub-MIP stage.
        let lns = search::Discovery::new(
            heur::ExecutionStage::Root,
            metrics::Phase::RootHeuristics,
            0,
        )
        .refined_for_rule(Some(heur::RuleFamily::Rins));
        assert_eq!(lns.stage_label(), "sub_mip");

        let fresh = rec.with_fresh_lineage();
        assert_eq!(fresh.first_found(), fresh.found());
        let merged = search::IncumbentRecord::new(
            heur::PrimalCandidate {
                values: Vec::new(),
                objective: number::Rational::from(1_i64),
                source: heur::CandidateSource::Rounding,
                rule: None,
            },
            7,
            0,
            Vec::new(),
            space::lazy::Source::Node,
            search::Discovery::new(heur::ExecutionStage::Tree, metrics::Phase::NodeLp, 50),
        )
        .succeeding(Some(&at(5, Some(heur::RuleFamily::Rounding))));
        assert_eq!(merged.first_found().discovery.cumulative_sub_ticks, 5);
        assert_eq!(merged.found().source_label(), "node_lp");
        assert_eq!(merged.found().discovery.stage_label(), "tree");
    }

    /// Four-row knapsack over `n` binaries with spread coefficients, so the search branches.
    fn knapsack_ladder(n: usize) -> problem::Problem {
        let mut b = problem::builder::Builder::new();
        let xs: Vec<_> = (0..n).map(|_| b.add_binary().expect("x")).collect();
        let coeff = |r: usize, i: usize| i64::try_from(3 + (i * (7 + 2 * r) + r) % 41).expect("c");
        for r in 0..4 {
            let cap: i64 = (0..n).map(|i| coeff(r, i)).sum::<i64>() / 3;
            b.add_linear_domain(
                xs.iter()
                    .enumerate()
                    .map(|(i, &x)| (x, coeff(r, i)))
                    .collect(),
                domain::Range::AtMost(cap),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("row");
        }
        b.add_level(
            problem::objective::Sense::Maximize,
            xs.iter()
                .enumerate()
                .map(|(i, &x)| (x, i64::try_from(5 + (i * 13) % 37).expect("v"))),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("level");
        b.build().expect("prob")
    }

    // Worker clock work no phase window covers lands in `NodeOverhead`, so the phases sum to the
    // solve clock up to the pre-tree work at every worker count and model size, and the
    // attribution is repeatable.
    #[test]
    fn node_overhead_closes_phase_attribution_across_sizes_and_workers() {
        for n in [32_usize, 256, 2048] {
            let prob = knapsack_ladder(n);
            let mut pre_tree = None;
            for workers in [1_u16, 2, 4] {
                let mut pol = policy::MipPolicy::default();
                let count = policy::WorkerCount::new(workers).expect("workers");
                pol.execution.workers = count;
                let ticks = u64::try_from(n / 2).expect("ticks");
                pol.execution.work_limit = Some(policy::DetBudget::from_ticks(ticks));
                let execution = if workers == 1 {
                    exec::Execution::Inline
                } else {
                    exec::Execution::Dedicated(exec::WorkerCount::new(workers).expect("w"))
                };
                let run = || {
                    let mut driver = search::KernelSearchDriver::new();
                    driver
                        .solve(
                            search::SearchRequest::new(&prob, &pol, execution.clone()),
                            &mut search::NullObserver,
                        )
                        .expect("solve ok")
                };
                let (first, second) = (run(), run());
                assert_eq!(first.metrics, second.metrics, "n={n} workers={workers}");
                if first.metrics.nodes_processed() > 1 {
                    assert!(
                        first.metrics.phase_sub_ticks(metrics::Phase::NodeOverhead) > 0,
                        "n={n} workers={workers}"
                    );
                }
                // Against the solve clock: only the pre-tree work is unattributed, and it does
                // not grow with the tree the worker count produces.
                let clock_sub = first.levels.first().map_or(0, |l| l.work_spent_sub_ticks);
                let gap = clock_sub
                    .checked_sub(first.metrics.total_phase_sub_ticks())
                    .expect("phases within the clock");
                assert_eq!(*pre_tree.get_or_insert(gap), gap, "n={n} workers={workers}");
            }
        }
    }

    #[derive(Default)]
    struct Bounds(Vec<(u32, i64)>);

    impl search::SearchObserver for Bounds {
        fn on_event(&mut self, event: &search::SearchEvent) {
            if let search::SearchEvent::DualBoundImproved { level, bound, .. } = event {
                let v = (-2..=40_i64)
                    .find(|v| number::Rational::from(*v) == *bound)
                    .unwrap_or(i64::MIN);
                self.0.push((level.get(), v));
            }
        }
    }

    #[test]
    fn dual_bound_reports_are_strictly_increasing_per_level_across_rounds() {
        for rounds in [1_i64, 3, 12] {
            let mut inner = Bounds::default();
            let mut filter = super::MonotoneDualBounds::new(&mut inner);
            let (l0, l1) = (
                problem::objective::LevelId::new(0),
                problem::objective::LevelId::new(1),
            );
            let report = |f: &mut super::MonotoneDualBounds<'_>, level, v: i64| {
                search::report_dual_bound(
                    f,
                    level,
                    Some(&number::Rational::from(v)),
                    Some(&number::Rational::from(40_i64)),
                    0,
                );
            };
            search::SearchObserver::on_event(
                &mut filter,
                &search::SearchEvent::StageEntered {
                    stage: search::DriverStage::ParRoot,
                    level: l0,
                },
            );
            // Cut rounds: each strictly better, then a stalled round.
            for r in 0..rounds {
                report(&mut filter, l0, r);
                report(&mut filter, l0, r);
            }
            // An epoch raises the level's bound; a weaker restarted root is then dropped.
            search::SearchObserver::on_event(
                &mut filter,
                &search::SearchEvent::EpochCommitted {
                    level: l0,
                    epoch: 1,
                    nodes_explored: 1,
                    best_dual_bound: Some(number::Rational::from(rounds + 5)),
                    cumulative_sub_ticks: 0,
                    tree_progress: milp_model::kernel::estimate::TreeProgress::default(),
                },
            );
            report(&mut filter, l0, rounds + 2);
            report(&mut filter, l0, rounds + 6);
            // Another level keeps its own sequence, and a bound above the incumbent is capped.
            report(&mut filter, l1, -2);
            report(&mut filter, l1, 41);
            let mut expected: Vec<(u32, i64)> = (0..rounds).map(|r| (0, r)).collect();
            expected.extend([(0, rounds + 6), (1, -2), (1, 40)]);
            assert_eq!(inner.0, expected, "rounds={rounds}");
        }
    }

    #[test]
    fn early_pivot_paused_root_lp_is_prefix_invariant_across_burst_threshold() {
        let mut mb = problem::builder::Builder::new();
        let bins: Vec<_> = (0..16).map(|_| mb.add_binary().expect("bin")).collect();
        let conts: Vec<_> = (0..160)
            .map(|_| mb.add_continuous(0_i64, 10_i64).expect("cont"))
            .collect();
        for r in 0..12_usize {
            let mut terms = Vec::new();
            for (i, &b) in bins.iter().enumerate() {
                if (i + r) % 3 == 0 {
                    terms.push((b, i64::try_from(2 + (i + r) % 5).unwrap_or(2)));
                }
            }
            for (j, &c) in conts.iter().enumerate() {
                if (j + r) % 5 == 0 {
                    terms.push((c, i64::try_from(1 + (j + r) % 4).unwrap_or(1)));
                }
            }
            let range = if r % 2 == 0 {
                domain::Range::AtLeast(10)
            } else {
                domain::Range::AtMost(80)
            };
            mb.add_linear_domain(
                terms,
                range,
                problem::constraint::Origin::Model(problem::constraint::Tag::new(
                    u32::try_from(r).unwrap_or(0),
                )),
            )
            .expect("row");
        }
        let mut obj = Vec::new();
        for (i, &b) in bins.iter().enumerate() {
            obj.push((b, i64::try_from(3 + i % 7).unwrap_or(3)));
        }
        for (j, &c) in conts.iter().enumerate() {
            obj.push((c, i64::try_from(1 + j % 5).unwrap_or(1)));
        }
        mb.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = mb.build().expect("prob");

        let mut base = policy::MipPolicy::default();
        base.presolve.enabled = policy::Switch::Off;
        base.cuts.enabled = policy::Switch::Off;
        base.heur.enabled = policy::Switch::Off;
        base.lp_bridge.pivot_factor = policy::PositiveCount::const_new(1);
        base.lp_bridge.pivot_floor = policy::PositiveCount::const_new(1);
        base.lp_bridge.max_node_pivots = policy::PositiveCount::const_new(1);
        base.search.budgets.node_limit = Some(policy::PositiveU64::const_new(4));

        #[derive(Default)]
        struct Log(Vec<search::SearchEvent>);
        impl search::SearchObserver for Log {
            fn on_event(&mut self, event: &search::SearchEvent) {
                if !matches!(event, search::SearchEvent::LexLevelSettled { .. }) {
                    self.0.push(event.clone());
                }
            }
        }

        let mut pol_l = base;
        pol_l.execution.work_limit = Some(policy::DetBudget::from_ticks(1_500));
        let mut pol_2l = base;
        pol_2l.execution.work_limit = Some(policy::DetBudget::from_ticks(3_000));

        let mut drv = search::KernelSearchDriver::new();
        let mut log_l = Log::default();
        let mut log_2l = Log::default();
        let _ = drv
            .solve(
                search::SearchRequest::new(&prob, &pol_l, exec::Execution::Inline),
                &mut log_l,
            )
            .expect("solve L");
        let _ = drv
            .solve(
                search::SearchRequest::new(&prob, &pol_2l, exec::Execution::Inline),
                &mut log_2l,
            )
            .expect("solve 2L");

        assert!(
            log_2l.0.starts_with(&log_l.0),
            "2*L trace diverged across burst threshold:\nL={:?}\n2L={:?}",
            log_l.0,
            log_2l.0
        );
    }

    #[test]
    fn parallel_root_sibling_stop_cap_never_leaks_truncated_timestamps_into_prefix() {
        let mut mb = problem::builder::Builder::new();
        let vars: Vec<_> = (0..120).map(|_| mb.add_binary().expect("bin")).collect();
        for r in 0..8_usize {
            let terms: Vec<_> = vars
                .iter()
                .enumerate()
                .filter(|(i, _)| (i + r) % 4 == 0)
                .map(|(_, &v)| (v, 1_i64))
                .collect();
            mb.add_linear_domain(
                terms,
                domain::Range::Equal(6),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(
                    u32::try_from(r).unwrap_or(0),
                )),
            )
            .expect("row");
        }
        let obj: Vec<_> = vars
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i64::try_from(1 + i % 7).unwrap_or(1)))
            .collect();
        mb.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = mb.build().expect("prob");

        let mut base = policy::MipPolicy::default();
        base.presolve.enabled = policy::Switch::Off;
        base.cuts.enabled = policy::Switch::Off;
        base.search.par_root.initial_lp_before_spawn = policy::Switch::Off;

        #[derive(Default)]
        struct Log(Vec<search::SearchEvent>);
        impl search::SearchObserver for Log {
            fn on_event(&mut self, event: &search::SearchEvent) {
                if !matches!(event, search::SearchEvent::LexLevelSettled { .. }) {
                    self.0.push(event.clone());
                }
            }
        }

        let exec = exec::Execution::Dedicated(exec::WorkerCount::new(3).expect("3"));
        let mut drv = search::KernelSearchDriver::new();

        let mut pol_l = base;
        pol_l.execution.work_limit = Some(policy::DetBudget::from_ticks(48));
        let mut pol_2l = base;
        pol_2l.execution.work_limit = Some(policy::DetBudget::from_ticks(96));
        let pol_u = base;

        let mut log_l = Log::default();
        let mut log_2l = Log::default();
        let mut log_u = Log::default();
        let _ = drv
            .solve(
                search::SearchRequest::new(&prob, &pol_l, exec.clone()),
                &mut log_l,
            )
            .expect("solve L");
        let _ = drv
            .solve(
                search::SearchRequest::new(&prob, &pol_2l, exec.clone()),
                &mut log_2l,
            )
            .expect("solve 2L");
        let _ = drv
            .solve(search::SearchRequest::new(&prob, &pol_u, exec), &mut log_u)
            .expect("solve Unlimited");

        assert!(
            log_2l.0.starts_with(&log_l.0),
            "2*L trace diverged on parallel root stop_cap:\nL={:?}\n2L={:?}",
            log_l.0,
            log_2l.0
        );
        assert!(
            log_u.0.starts_with(&log_2l.0),
            "Unlimited trace diverged from 2*L on parallel root:\n2L={:?}\nU={:?}",
            log_2l.0,
            log_u.0
        );
    }
}
