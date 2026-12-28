//! End-to-end tests from an interior point to an optimal vertex basis.

use std::sync::Arc;

use milp_core::clock;
use milp_core::index::Key as _;

use crate::barrier::{self, fixture, problem};
use crate::model::{fixture as instances, generator, objective};
use crate::session::snapshot;
use crate::{policy, session, slot, solve};

const UNLIMITED: solve::Request =
    solve::Request::new(solve::Budget::new(solve::Pivots::new(u32::MAX)));

fn engine(program: &fixture::Program) -> session::Session {
    session::Session::new(
        Arc::new(program.model.clone()),
        policy::SimplexPolicy::default(),
    )
}

fn interior(program: &fixture::Program) -> barrier::Point {
    let report = barrier::solve(
        &program.model,
        program.objective,
        &barrier::BarrierPolicy::default(),
        None,
        &mut fixture::clock(),
    )
    .unwrap();
    match report.outcome {
        barrier::BarrierOutcome::Optimal(point) => point,
        other => panic!("{other:?}"),
    }
}

// The statuses of the basis the session stands on, columns first.
fn statuses(session: &session::Session) -> Vec<snapshot::Status> {
    session
        .state()
        .partition()
        .statuses()
        .map(|(_, status)| snapshot::Status::from(status))
        .collect()
}

// Recovers from `point` and checks the vertex against the known optimum.
fn recovered(
    program: &fixture::Program,
    point: &barrier::Point,
    name: &str,
) -> barrier::RecoveryStats {
    let mut session = engine(program);
    let recovery =
        barrier::recover_basis(&mut session, point, UNLIMITED, None, &mut fixture::clock())
            .unwrap();
    let solve::Outcome::Optimal(view) = recovery.outcome else {
        panic!("{name}: {:?}", recovery.outcome);
    };
    let found = view.objective().unwrap();
    let expected = program.optimum as f64;

    assert!(
        (found - expected).abs() <= 1e-9 * (1.0 + expected.abs()),
        "{name}: {found} is not {expected}"
    );
    let stats = recovery.stats;
    let basics = statuses(&session)
        .into_iter()
        .filter(|&status| status == snapshot::Status::Basic)
        .count();
    assert_eq!(basics, program.model.rows() as usize, "{name}");
    assert!(session.is_optimal(), "{name}");
    stats
}

fn cold_pivots(program: &fixture::Program) -> u64 {
    let mut session = engine(program);
    let _ = session.solve(UNLIMITED).unwrap();
    session.counters().pivots
}

#[test]
fn planted_programs_recover_their_vertex_without_a_second_solve() {
    for (rows, columns) in [(4, 8), (20, 45), (45, 20), (120, 300), (600, 1500)] {
        for seed in 0..4 {
            let program = fixture::Planted {
                rows,
                columns,
                dense: 0,
                seed,
            }
            .program();
            let name = format!("{rows} x {columns}, seed {seed}");
            let stats = recovered(&program, &interior(&program), &name);
            let cold = cold_pivots(&program);

            assert!(
                20 * stats.polish_pivots <= cold + 20,
                "{name}: {stats:?} against {cold} pivots"
            );
        }
    }
}

#[test]
fn dense_columns_recover_their_vertex() {
    for rows in [60, 240] {
        let program = fixture::Planted {
            rows,
            columns: 2 * rows,
            dense: 4,
            seed: 3,
        }
        .program();

        recovered(&program, &interior(&program), &format!("{rows} rows"));
    }
}

#[test]
fn an_interior_optimal_face_is_pushed_down_to_a_vertex() {
    for (plants, markets) in [(3, 4), (8, 12), (20, 30)] {
        let program = fixture::transport(plants, markets, 5.min(plants as i64));
        let name = format!("{plants} x {markets}");
        let stats = recovered(&program, &interior(&program), &name);

        assert!(stats.superbasic > 0, "{name}: {stats:?}");
        assert!(
            stats.primal_pushes >= stats.superbasic / 2,
            "{name}: {stats:?}"
        );
        assert!(stats.polish_pivots <= 2, "{name}: {stats:?}");
    }
}

#[test]
fn dependent_equalities_keep_a_full_basis() {
    let line = |shift: i64| vec![(0, 1 + shift), (1, 1 + shift), (2, 1 + shift)];
    let program = fixture::program(
        &[(Some(0), None), (Some(0), Some(9)), (None, None)],
        &[
            (line(0), (Some(6), Some(6))),
            (line(1), (Some(12), Some(12))),
            (line(2), (Some(18), Some(18))),
            (vec![(0, 1), (2, -1)], (Some(0), Some(0))),
        ],
        &[1, 3, 1],
        6,
    );

    recovered(&program, &interior(&program), "repeated equalities");
}

// Both columns lie well inside their bounds, and no factorization calls them dependent, but their
// values as basics would carry ten digits of error.
#[test]
fn nearly_parallel_interior_columns_do_not_share_the_first_basis() {
    let big = 100_000_i64;
    let program = fixture::program(
        &[(Some(0), Some(6)), (Some(0), Some(6)), (Some(0), None)],
        &[
            (
                vec![(0, big), (1, big + 1)],
                (Some(8 * big + 4), Some(8 * big + 4)),
            ),
            (
                vec![(0, big + 1), (1, big + 2)],
                (Some(8 * big + 12), Some(8 * big + 12)),
            ),
            (vec![(0, 1), (1, 1), (2, 1)], (Some(20), None)),
        ],
        &[1, 1, 1],
        20,
    );
    let stats = recovered(&program, &interior(&program), "parallel");

    assert!(stats.conditioning_exchanges > 0, "{stats:?}");
}

#[test]
fn programs_without_rows_or_with_only_fixed_columns_recover() {
    let bare = fixture::program(&[(Some(1), Some(4)), (None, Some(7))], &[], &[2, -1], -5);
    let fixed = fixture::program(
        &[(Some(3), Some(3)), (Some(-2), Some(-2))],
        &[(vec![(0, 1), (1, 2)], (Some(-1), Some(5)))],
        &[1, 1],
        1,
    );

    recovered(&bare, &interior(&bare), "no rows");
    recovered(&fixed, &interior(&fixed), "fixed columns");
}

#[test]
fn committed_instances_recover_the_simplex_optimum() {
    for instance in generator::committed() {
        let model = instances::model(&instance);
        let report = barrier::solve(
            &model,
            objective::Id::new(0),
            &barrier::BarrierPolicy::default(),
            None,
            &mut fixture::clock(),
        )
        .unwrap();
        let barrier::BarrierOutcome::Optimal(point) = report.outcome else {
            continue;
        };
        let settings = policy::SimplexPolicy::default();
        let mut cold = session::Session::new(Arc::new(model.clone()), settings);
        let solve::Outcome::Optimal(view) = cold.solve(UNLIMITED).unwrap() else {
            panic!("{}", instance.name);
        };
        let expected = view.objective().unwrap();
        let mut warm = session::Session::new(Arc::new(model), settings);
        let recovery =
            barrier::recover_basis(&mut warm, &point, UNLIMITED, None, &mut fixture::clock())
                .unwrap();
        let solve::Outcome::Optimal(view) = recovery.outcome else {
            panic!("{}: {:?}", instance.name, recovery.outcome);
        };
        let found = view.objective().unwrap();

        assert!(
            (found - expected).abs() <= 1e-9 * (1.0 + expected.abs()),
            "{}: {found} is not {expected}",
            instance.name
        );
    }
}

fn finisher(program: &fixture::Program, point: &barrier::Point) -> policy::Method {
    let mut stats = barrier::RecoveryStats::default();
    super::land(
        &engine(program),
        point,
        None,
        &mut fixture::clock(),
        &mut stats,
    )
    .unwrap()
    .unwrap()
    .method
}

#[test]
fn the_dual_method_finishes_unless_the_reduced_costs_are_wrong() {
    let program = medium();
    let good = interior(&program);
    let zeros = barrier::Point {
        primal: vec![0.0; good.primal.len()],
        dual: vec![0.0; good.dual.len()],
        reduced_costs: vec![0.0; good.reduced_costs.len()],
        trend: vec![0.0; good.trend.len()],
        residuals: good.residuals,
    };

    assert_eq!(finisher(&program, &good), policy::Method::Dual);
    assert_eq!(finisher(&program, &zeros), policy::Method::Primal);
}

// The pair only steers: any numbers of the right shape lead to the same optimum.
#[test]
fn a_misleading_point_still_ends_at_the_optimum() {
    let program = medium();
    let good = interior(&program);
    let zeros = barrier::Point {
        primal: vec![0.0; good.primal.len()],
        dual: vec![0.0; good.dual.len()],
        reduced_costs: vec![0.0; good.reduced_costs.len()],
        trend: vec![0.0; good.trend.len()],
        residuals: good.residuals,
    };
    let broken = barrier::Point {
        primal: vec![f64::NAN; good.primal.len()],
        dual: vec![f64::INFINITY; good.dual.len()],
        reduced_costs: vec![f64::NAN; good.reduced_costs.len()],
        trend: vec![f64::NAN; good.trend.len()],
        residuals: good.residuals,
    };
    let negated = barrier::Point {
        dual: good.dual.iter().map(|value| -value).collect(),
        reduced_costs: good.reduced_costs.iter().map(|value| -value).collect(),
        ..good.clone()
    };

    recovered(&program, &zeros, "zeros");
    recovered(&program, &broken, "not finite");
    recovered(&program, &negated, "negated multipliers");
}

#[test]
fn a_point_of_another_shape_is_refused() {
    let program = medium();
    let good = interior(&program);
    let mut session = engine(&program);
    for (columns, rows) in [(1, 0), (0, 1)] {
        let mut point = good.clone();
        point.primal.truncate(good.primal.len() - columns);
        point.dual.truncate(good.dual.len() - rows);
        let refused =
            barrier::recover_basis(&mut session, &point, UNLIMITED, None, &mut fixture::clock())
                .unwrap_err();

        assert_eq!(refused, barrier::Error::ForeignPoint);
    }
}

fn medium() -> fixture::Program {
    fixture::Planted {
        rows: 120,
        columns: 300,
        dense: 1,
        seed: 11,
    }
    .program()
}

#[test]
fn repeated_recoveries_are_identical_and_charge_the_same_work() {
    let program = medium();
    let point = interior(&program);
    let run = || {
        let mut session = engine(&program);
        let mut clock = fixture::clock();
        let stats = barrier::recover_basis(&mut session, &point, UNLIMITED, None, &mut clock)
            .unwrap()
            .stats;
        (stats, statuses(&session), clock.spent_sub_ticks())
    };
    let first = run();

    assert!(first.2 > 0);
    assert_eq!(first, run());
}

#[test]
fn a_used_session_recovers_like_a_fresh_one_and_keeps_its_method() {
    let program = medium();
    let point = interior(&program);
    for method in [
        policy::Method::Dual,
        policy::Method::Primal,
        policy::Method::Auto,
    ] {
        let mut session = engine(&program);
        let _ = session.solve(UNLIMITED).unwrap();
        session.set_method(method).unwrap();
        let recovery =
            barrier::recover_basis(&mut session, &point, UNLIMITED, None, &mut fixture::clock())
                .unwrap();

        assert!(matches!(recovery.outcome, solve::Outcome::Optimal(_)));
        assert_eq!(session.policy().dispatch.method, method);
    }
}

#[test]
fn a_work_limit_stops_the_recovery_and_the_session_can_go_on() {
    let program = medium();
    let point = interior(&program);
    let mut whole = fixture::clock();
    let _ =
        barrier::recover_basis(&mut engine(&program), &point, UNLIMITED, None, &mut whole).unwrap();
    for share in 0..4 {
        let cap = clock::QuantizedCap::from_sub_ticks(whole.spent_sub_ticks() / 8 * share);
        let request = UNLIMITED;
        let limited = solve::Request {
            budget: request.budget.with_work(cap),
            ..request
        };
        let mut session = engine(&program);
        let mut clock = fixture::clock();
        let recovery =
            barrier::recover_basis(&mut session, &point, limited, None, &mut clock).unwrap();
        let solve::Outcome::Unsolved(unsolved) = recovery.outcome else {
            panic!("{share} eighths were enough: {:?}", recovery.stats);
        };

        assert_eq!(unsolved.cause, solve::Cause::Budget, "{share}");
        assert!(clock.spent_sub_ticks() < whole.spent_sub_ticks(), "{share}");
        assert!(matches!(
            session.solve(UNLIMITED).unwrap(),
            solve::Outcome::Optimal(_)
        ));
    }
}

#[test]
fn a_cancelled_recovery_leaves_a_usable_session() {
    let program = medium();
    let point = interior(&program);
    let token = clock::CancelToken::new();
    token.cancel();
    let mut session = engine(&program);
    let recovery = barrier::recover_basis(
        &mut session,
        &point,
        UNLIMITED,
        Some(&token),
        &mut fixture::clock(),
    )
    .unwrap();
    let solve::Outcome::Unsolved(unsolved) = recovery.outcome else {
        panic!("{:?}", recovery.outcome);
    };

    assert_eq!(unsolved.cause, solve::Cause::Cancelled);
    assert!(matches!(
        session.solve(UNLIMITED).unwrap(),
        solve::Outcome::Optimal(_)
    ));
}

fn identity_program() -> fixture::Program {
    fixture::program(
        &[(Some(0), Some(10)); 2],
        &[
            (vec![(0, 1)], (Some(0), Some(10))),
            (vec![(1, 1)], (Some(0), Some(10))),
        ],
        &[1, 1],
        0,
    )
}

fn identity_frame(session: &session::Session) -> super::frame::Frame<'_> {
    let pair = super::classify::Pair {
        value: vec![0.0; 4],
        point: vec![0.0; 4],
        reduced: vec![0.0; 4],
        ratio: vec![0.0; 4],
        rest: vec![super::classify::Rest::Lower; 4],
        sides: vec![problem::Interval::of(Some(0), Some(10)); 4],
    };
    let mut frame = super::frame::Frame::new(session, pair, &[None, None]).unwrap();
    frame.factor(None).unwrap();
    frame
}

#[test]
fn a_length_that_is_not_finite_on_an_updated_factor_is_measured_again() {
    let program = identity_program();
    let session = engine(&program);
    let mut frame = identity_frame(&session);
    assert_eq!(frame.factorizations, 1);

    let entering = slot::Var::from_slot(0);
    frame
        .workspace
        .ftran_entering(&mut frame.inverse, frame.scaling, entering)
        .unwrap();
    let position = *frame.workspace.column().keys_slice().first().unwrap();
    assert_eq!(
        frame.evict(position, entering, None),
        Ok(super::frame::Factored::Yes)
    );
    assert_eq!(frame.factorizations, 1);
    assert_eq!(frame.inverse.updates(), 1);

    frame.inverse.corrupt(0.0).unwrap();
    let mut clock = fixture::clock();
    let mut stats = barrier::RecoveryStats::default();
    let mut limits = super::push::Limits {
        cancel: None,
        clock: &mut clock,
        tolerance: session.policy().numerical.feasibility,
        stats: &mut stats,
    };
    assert_eq!(
        super::condition::condition(&mut frame, &mut limits),
        Ok(super::push::Flow::Done)
    );
    assert_eq!(frame.factorizations, 2);
    assert_eq!(frame.inverse.updates(), 0);
    assert_eq!(stats.conditioning_exchanges, 0);
}

#[test]
fn a_length_that_is_not_finite_on_a_fresh_factor_ends_the_pass() {
    let program = identity_program();
    let session = engine(&program);
    let mut frame = identity_frame(&session);
    assert_eq!(frame.factorizations, 1);
    assert_eq!(frame.inverse.updates(), 0);

    frame.inverse.corrupt(0.0).unwrap();
    let mut clock = fixture::clock();
    let mut stats = barrier::RecoveryStats::default();
    let mut limits = super::push::Limits {
        cancel: None,
        clock: &mut clock,
        tolerance: session.policy().numerical.feasibility,
        stats: &mut stats,
    };
    assert_eq!(
        super::condition::condition(&mut frame, &mut limits),
        Ok(super::push::Flow::Done)
    );
    assert_eq!(frame.factorizations, 1);
    assert_eq!(frame.inverse.updates(), 0);
    assert_eq!(stats.conditioning_exchanges, 0);
}
