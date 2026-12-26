//! End-to-end convergence, outcome and determinism tests of the interior-point solver.

use std::sync::Arc;

use milp_core::{clock, exec};

use crate::barrier::{self, fixture};
use crate::model::{fixture as instances, generator, objective};
use crate::{policy, session, solve};

const POSES: [barrier::Pose; 2] = [barrier::Pose::Primal, barrier::Pose::Dual];

fn posed(pose: barrier::Pose) -> barrier::BarrierPolicy {
    barrier::BarrierPolicy {
        orientation: barrier::Orientation::Fixed(pose),
        ..barrier::BarrierPolicy::default()
    }
}

fn run(program: &fixture::Program, policy: &barrier::BarrierPolicy) -> barrier::BarrierReport {
    barrier::solve(
        &program.model,
        program.objective,
        policy,
        None,
        &mut fixture::clock(),
    )
    .unwrap()
}

// The optimal point, checked against the tolerance and the known optimum.
fn optimal(
    program: &fixture::Program,
    policy: &barrier::BarrierPolicy,
    name: &str,
) -> barrier::BarrierStats {
    let report = run(program, policy);
    let barrier::BarrierOutcome::Optimal(point) = &report.outcome else {
        panic!("{name}: {:?}", report.outcome);
    };
    let residuals = point.residuals;
    let expected = program.optimum as f64;

    assert!(
        residuals.primal <= policy.tolerance,
        "{name}: {residuals:?}"
    );
    assert!(residuals.dual <= policy.tolerance, "{name}: {residuals:?}");
    assert!(residuals.gap <= policy.tolerance, "{name}: {residuals:?}");
    assert!(
        (residuals.primal_objective - expected).abs() <= 1e-6 * (1.0 + expected.abs()),
        "{name}: {} is not {expected}",
        residuals.primal_objective,
    );
    report.stats
}

#[test]
fn planted_programs_reach_their_optimum_in_both_poses_at_every_scale() {
    for (rows, columns) in [(4, 8), (20, 45), (45, 20), (120, 300), (600, 1500)] {
        for seed in 0..4 {
            let program = fixture::Planted {
                rows,
                columns,
                dense: 0,
                seed,
            }
            .program();
            for pose in POSES {
                let name = format!("{rows} x {columns}, seed {seed}, {pose:?}");
                let stats = optimal(&program, &posed(pose), &name);

                assert!(stats.iterations <= 40, "{name}: {stats:?}");
            }
        }
    }
}

// The sizes of the planted reduced costs tell the two sides of the split apart in every column.
#[test]
fn the_trend_of_an_optimal_point_agrees_with_its_values() {
    let mut falling = 0;
    let mut priced = 0;
    for seed in 0..48 {
        let program = fixture::Planted {
            rows: 60,
            columns: 140,
            dense: 0,
            seed,
        }
        .program();
        for pose in POSES {
            let name = format!("seed {seed}, {pose:?}");
            let report = run(&program, &posed(pose));
            let barrier::BarrierOutcome::Optimal(point) = report.outcome else {
                panic!("{name}: {:?}", report.outcome);
            };

            assert_eq!(point.trend.len(), 200, "{name}");
            for (column, (trend, price)) in point.trend.iter().zip(&point.reduced_costs).enumerate()
            {
                let site = format!("{name}, column {column}: {trend} at {price}");
                match column % 5 {
                    3 => assert_eq!(*trend, 0.0, "{site}"),
                    4 => {}
                    _ if price.abs() > 1e-2 => {
                        assert!(*trend < 1.0, "{site}");
                        priced += 1;
                        falling += usize::from(*trend < -1.0);
                    }
                    _ => assert!(*trend > 1.0, "{site}"),
                }
            }
        }
    }
    // The rest were on their bound to rounding at both ends.
    assert!(4 * falling > 3 * priced, "{falling} of {priced}");
}

#[test]
fn steps_past_the_tolerance_are_taken_while_they_gain_and_cost_no_verdict() {
    const SEEDS: u64 = 24;
    let mut gained = 0;
    for seed in 0..SEEDS {
        let program = fixture::Planted {
            rows: 60,
            columns: 140,
            dense: 0,
            seed,
        }
        .program();
        for pose in POSES {
            let name = format!("seed {seed}, {pose:?}");
            let report = run(&program, &posed(pose));
            let barrier::BarrierOutcome::Optimal(point) = &report.outcome else {
                panic!("{name}: {:?}", report.outcome);
            };
            let residuals = point.residuals;
            let worst = residuals.primal.max(residuals.dual).max(residuals.gap);
            gained += usize::from(worst <= 1e-10);

            // A hundredth of this tolerance is below what rounding leaves.
            let strict = barrier::BarrierPolicy {
                tolerance: 1e-13,
                ..posed(pose)
            };
            let stats = optimal(&program, &strict, &name);
            assert!(stats.iterations <= 40, "{name}: {stats:?}");
        }
    }
    // Rounding ends a few of them early.
    let runs = SEEDS as usize * POSES.len();
    assert!(100 * gained > 85 * runs, "{gained} of {runs}");
}

#[test]
fn separated_dense_columns_agree_with_keeping_them() {
    for rows in [60, 240, 960] {
        for dense in [1, 3, 8] {
            let program = fixture::Planted {
                rows,
                columns: 2 * rows,
                dense,
                seed: 7,
            }
            .program();
            let split = posed(barrier::Pose::Primal);
            let keep = barrier::BarrierPolicy {
                dense_columns: barrier::DenseColumns::Keep,
                ..split
            };
            let name = format!("{rows} rows, {dense} dense");
            let separated = optimal(&program, &split, &name);
            let kept = optimal(&program, &keep, &name);

            assert_eq!(kept.dense_columns, 0, "{name}");
            if rows > 60 {
                assert!(separated.dense_columns > 0, "{name}: {separated:?}");
                assert!(
                    4 * separated.factor_operations < kept.factor_operations,
                    "{name}"
                );
            }
        }
    }
}

#[test]
fn committed_instances_agree_with_the_simplex_engine() {
    for instance in generator::committed() {
        let model = instances::model(&instance);
        let objective = objective::Id::new(0);
        let mut engine =
            session::Session::new(Arc::new(model.clone()), policy::SimplexPolicy::default());
        let request = solve::Request {
            budget: solve::Budget::new(solve::Pivots::new(u32::MAX)),
            cutoff: None,
            bound: solve::Bound::Asked,
        };
        let expected = match engine.solve(request).unwrap() {
            solve::Outcome::Optimal(view) => Some(view.objective().unwrap()),
            solve::Outcome::Infeasible(_) => None,
            other => panic!("{}: {other:?}", instance.name),
        };
        for pose in POSES {
            let report =
                barrier::solve(&model, objective, &posed(pose), None, &mut fixture::clock())
                    .unwrap();
            let name = format!("{}, {pose:?}", instance.name);
            match (&report.outcome, expected) {
                (barrier::BarrierOutcome::Optimal(point), Some(expected)) => {
                    let found = point.residuals.primal_objective;
                    assert!(
                        (found - expected).abs() <= 1e-6 * (1.0 + expected.abs()),
                        "{name}: {found} is not {expected}"
                    );
                }
                (barrier::BarrierOutcome::Infeasible(_), None) => {}
                (outcome, _) => panic!("{name}: {outcome:?}, expected {expected:?}"),
            }
        }
    }
}

#[test]
fn degenerate_transport_converges_at_every_scale() {
    for (plants, markets) in [(3, 4), (12, 20), (30, 60)] {
        // Demand equals supply when every market asks for as much as there are plants.
        let program = fixture::transport(plants, markets, plants as i64);
        for pose in POSES {
            optimal(
                &program,
                &posed(pose),
                &format!("{plants} x {markets}, {pose:?}"),
            );
        }
    }
}

#[test]
fn excess_demand_is_infeasible_at_every_scale() {
    for (plants, markets) in [(2, 3), (12, 20), (30, 60)] {
        let program = fixture::transport(plants, markets, plants as i64 + 1);
        for pose in POSES {
            let report = run(&program, &posed(pose));
            let barrier::BarrierOutcome::Infeasible(ray) = &report.outcome else {
                panic!("{plants} x {markets}, {pose:?}: {:?}", report.outcome);
            };
            // The multipliers weigh demand above supply, summed over a contradiction.
            let (supply, demand) = ray.split_at(plants);
            let gain = (plants as f64 + 1.0) * demand.iter().sum::<f64>()
                + markets as f64 * supply.iter().sum::<f64>();

            assert!(gain > 0.0, "{plants} x {markets}, {pose:?}");
            assert!(supply.iter().all(|&entry| entry <= 0.0));
        }
    }
}

#[test]
fn an_open_chain_is_unbounded_and_a_closed_one_is_not() {
    for length in [2, 10, 100, 1000] {
        for pose in POSES {
            let name = format!("{length} links, {pose:?}");
            let report = run(&fixture::chain(length, false), &posed(pose));
            let barrier::BarrierOutcome::Unbounded(ray) = &report.outcome else {
                panic!("{name}: {:?}", report.outcome);
            };
            assert!(ray.iter().all(|&step| step > 0.0), "{name}");

            optimal(&fixture::chain(length, true), &posed(pose), &name);
        }
    }
}

// Large costs once made a flat direction look like an improving ray, and large sides an
// infeasibility proof.
#[test]
fn neither_cost_nor_side_scale_changes_the_outcome() {
    for factor in [1, 1_000, 1_000_000] {
        let columns = vec![(Some(0), None); 6];
        let rows: Vec<(Vec<(usize, i64)>, fixture::Sides)> = (0..3)
            .map(|row| {
                let line = vec![(row, 1), (row + 3, 1), ((row + 1) % 3, 1)];
                (line, (Some(2 * factor), Some(2 * factor)))
            })
            .collect();
        let costs = [2, 2, 2, 5, 5, 5];

        // Each of the first three columns covers two rows.
        let sides = fixture::program(&columns, &rows, &costs, 6 * factor);
        let rows: Vec<_> = rows
            .into_iter()
            .map(|(line, _)| (line, (Some(2), Some(2))))
            .collect();
        let costly = fixture::program(
            &columns,
            &rows,
            &costs.map(|cost| cost * factor),
            6 * factor,
        );
        for pose in POSES {
            optimal(&sides, &posed(pose), &format!("sides x {factor}, {pose:?}"));
            optimal(
                &costly,
                &posed(pose),
                &format!("costs x {factor}, {pose:?}"),
            );
        }
    }
}

#[test]
fn repeated_equalities_count_as_dependent_rows() {
    let line = vec![(0, 1), (1, 2), (2, 1)];
    let rows: Vec<_> = (0..4).map(|_| (line.clone(), (Some(8), Some(8)))).collect();
    let program = fixture::program(&[(Some(0), None); 3], &rows, &[3, 4, 5], 16);
    let stats = optimal(&program, &posed(barrier::Pose::Primal), "repeated");

    assert_eq!(stats.equations, 4);
    assert_eq!(stats.dependent_rows, 3);
}

#[test]
fn a_program_without_rows_or_with_only_fixed_columns_is_solved() {
    let boxed = fixture::program(&[(Some(-2), Some(3)), (None, Some(4))], &[], &[1, -1], -6);
    let fixed = fixture::program(
        &[(Some(2), Some(2)), (Some(5), Some(5))],
        &[(vec![(0, 1), (1, 1)], (Some(0), Some(9)))],
        &[1, 1],
        7,
    );
    for pose in POSES {
        optimal(&boxed, &posed(pose), &format!("boxed, {pose:?}"));
        optimal(&fixed, &posed(pose), &format!("fixed, {pose:?}"));
    }
}

fn medium() -> fixture::Program {
    fixture::Planted {
        rows: 80,
        columns: 200,
        dense: 2,
        seed: 3,
    }
    .program()
}

#[test]
fn repeated_solves_are_bit_identical_and_charge_the_same_work() {
    let program = medium();
    let policy = barrier::BarrierPolicy::default();
    let solve = || {
        let mut clock = fixture::clock();
        let report =
            barrier::solve(&program.model, program.objective, &policy, None, &mut clock).unwrap();
        let barrier::BarrierOutcome::Optimal(point) = &report.outcome else {
            panic!("{:?}", report.outcome);
        };
        let bits: Vec<u64> = [&point.primal, &point.dual, &point.reduced_costs]
            .into_iter()
            .flatten()
            .map(|entry| entry.to_bits())
            .collect();
        (bits, report.stats, clock.view().spent_sub_ticks())
    };

    let first = solve();
    for _ in 0..3 {
        assert_eq!(solve(), first);
    }
}

#[test]
fn a_frame_only_decides_where_the_solve_stops() {
    let program = medium();
    let policy = barrier::BarrierPolicy::default();
    let mut clock = fixture::clock();
    let free =
        barrier::solve(&program.model, program.objective, &policy, None, &mut clock).unwrap();
    let spent = clock.view().spent_sub_ticks();
    let framed = |budget: u64| {
        let mut clock = fixture::clock();
        let mut frame = clock.push_frame_sub_ticks(budget);
        barrier::solve(
            &program.model,
            program.objective,
            &policy,
            None,
            frame.clock_mut(),
        )
        .unwrap()
    };

    assert_eq!(framed(1).outcome, barrier::BarrierOutcome::WorkLimit(None));
    assert_eq!(framed(2 * spent), free);
    let mut before = 0;
    let mut optimal = false;
    for share in 1..8 {
        let report = framed(spent * share / 8);
        let met = match &report.outcome {
            barrier::BarrierOutcome::WorkLimit(_) => false,
            // The frame ran out between the tolerance and the last step that gained.
            barrier::BarrierOutcome::Optimal(point) => {
                let residuals = point.residuals;
                let worst = residuals.primal.max(residuals.dual).max(residuals.gap);
                assert!(worst <= policy.tolerance, "{share}/8: {residuals:?}");
                true
            }
            other => panic!("{share}/8: {other:?}"),
        };
        assert!(
            met || !optimal,
            "{share}/8 lost the point of a smaller frame"
        );
        assert!(share > 4 || !met, "{share}/8");
        optimal = met;
        assert!(report.stats.iterations >= before, "{share}/8");
        before = report.stats.iterations;
    }
    assert!(before > 0);
}

#[test]
fn step_limits_and_cancellation_return_the_best_pair_so_far() {
    let program = medium();
    let limited = |max_iterations: u32| {
        run(
            &program,
            &barrier::BarrierPolicy {
                max_iterations,
                ..barrier::BarrierPolicy::default()
            },
        )
    };
    let worst = |report: &barrier::BarrierReport| match &report.outcome {
        barrier::BarrierOutcome::IterationLimit(point) => {
            let residuals = point.residuals;
            residuals.primal.max(residuals.dual).max(residuals.gap)
        }
        other => panic!("{other:?}"),
    };
    let (none, some) = (limited(0), limited(6));

    assert_eq!((none.stats.iterations, some.stats.iterations), (0, 6));
    assert!(worst(&some) < worst(&none));

    let cancel = clock::CancelToken::new();
    cancel.cancel();
    let report = barrier::solve(
        &program.model,
        program.objective,
        &barrier::BarrierPolicy::default(),
        Some(&cancel),
        &mut fixture::clock(),
    )
    .unwrap();

    assert!(matches!(
        report.outcome,
        barrier::BarrierOutcome::Cancelled(_)
    ));
    assert_eq!(report.stats.iterations, 0);
}

#[test]
fn an_unknown_objective_is_refused() {
    let program = fixture::chain(3, true);
    let unknown = objective::Id::new(9);

    assert_eq!(
        barrier::solve(
            &program.model,
            unknown,
            &barrier::BarrierPolicy::default(),
            None,
            &mut fixture::clock(),
        ),
        Err(barrier::Error::UnknownObjective(unknown))
    );
}

// Large enough for the workers to share its factorizations.
#[test]
fn any_number_of_workers_gives_the_same_report_and_work() {
    let program = fixture::Planted {
        rows: 30_000,
        columns: 60_000,
        dense: 0,
        seed: 4,
    }
    .banded(12);
    let policy = barrier::BarrierPolicy {
        max_iterations: 3,
        ..posed(barrier::Pose::Primal)
    };
    let run = |execution: &exec::Execution| {
        let mut clock = fixture::clock();
        let report = barrier::solve_with_execution(
            &program.model,
            program.objective,
            &policy,
            execution,
            None,
            &mut clock,
        );
        (report.unwrap(), clock.spent_sub_ticks())
    };
    let alone = run(&exec::Execution::Inline);
    assert_eq!(alone.0.stats.iterations, 3);

    let workers = |count| exec::WorkerCount::new(count).unwrap();
    let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(workers(2))).unwrap();
    for execution in [
        exec::Execution::Dedicated(workers(2)),
        exec::Execution::Dedicated(workers(8)),
        exec::Execution::Pool {
            pool,
            workers: workers(4),
        },
    ] {
        assert!(run(&execution) == alone, "{execution:?}");
    }
}
