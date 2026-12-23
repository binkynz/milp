//! Regression tests for dual solves whose first vertices rest on stand-ins for open sides, where
//! the last unit of `±2^53` is far wider than the primal tolerance.

use std::sync::Arc;

use crate::model::{builder, column, fixture, row};
use crate::{policy, session, solve};

const LIMIT: i64 = column::Bounds::LIMIT;

type Side = Option<i64>;

// Minimises `costs` over columns and rows given as (lower, upper), `None` an open side.
fn engine<const N: usize>(
    columns: [(Side, Side); N],
    rows: &[([i64; N], Side, Side)],
    costs: [i64; N],
    mode: policy::Scaling,
) -> session::Session {
    let mut builder = builder::Builder::new();
    let ids = columns.map(|(lower, upper)| {
        let bounds = fixture::bounds(lower.unwrap_or(-LIMIT), upper.unwrap_or(LIMIT));
        let steering = column::Steering::of(
            column::SideRole::from_steering(lower.is_none()),
            column::SideRole::from_steering(upper.is_none()),
        );
        builder.steered(bounds, steering).unwrap()
    });
    let terms = |values: [i64; N]| {
        fixture::terms(ids.into_iter().zip(values).filter(|&(_, value)| value != 0))
    };
    for &(values, lower, upper) in rows {
        let range = match (lower, upper) {
            (Some(lower), None) => row::Range::AtLeast(lower),
            (None, Some(upper)) => row::Range::AtMost(upper),
            (lower, upper) => fixture::between(lower.unwrap(), upper.unwrap()),
        };
        builder.row(terms(values), range).unwrap();
    }
    let (builder, _) = builder.objective(terms(costs)).unwrap();
    let mut settings = policy::SimplexPolicy::default();
    settings.scaling.mode = mode;

    session::Session::new(Arc::new(builder.build()), settings)
}

const SCALINGS: [policy::Scaling; 2] = [policy::Scaling::BoxRow, policy::Scaling::Equilibrated];

fn assert_optimum(engine: &mut session::Session, expected: f64) {
    match engine.solve(super::request(None)).unwrap() {
        solve::Outcome::Optimal(view) => {
            let objective = view.objective().unwrap();
            assert!((objective - expected).abs() < 1e-6, "{objective}");
        }
        other => panic!("expected an optimum, got {other:?}"),
    }
}

// min −x, x ≥ −1, −5 ≤ 3x ≤ −3. Passing x's one breakpoint cancels a slope of 3·2^53 down to its
// last unit, which is no ray, and x then lands a unit of 2^53 below its bound.
#[test]
fn one_column_open_above_reaches_its_lower_bound() {
    for mode in SCALINGS {
        let row = ([3], Some(-5), Some(-3));
        let mut engine = engine([(Some(-1), None)], &[row], [-1], mode);
        assert_optimum(&mut engine, 1.0);
        assert_eq!(engine.counters().proofs.certificate_failures, 1);
    }
}

// max x over x ≤ 1, 3x ≥ 3: the same from the other side.
#[test]
fn one_column_open_below_reaches_its_upper_bound() {
    for mode in SCALINGS {
        let row = ([3], Some(3), None);
        assert_optimum(&mut engine([(None, Some(1))], &[row], [3], mode), 3.0);
    }
}

// The one row passes all three breakpoints with a few units of its slope left over.
#[test]
fn a_slope_cancelled_to_its_last_units_is_no_ray() {
    for mode in SCALINGS {
        let columns = [(Some(3), None), (Some(0), None), (None, Some(5))];
        let row = ([-7, -3, 6], Some(2), None);
        assert_optimum(&mut engine(columns, &[row], [-2, -3, 3], mode), 2.0);
    }
}

// The last row fails its certificate twice, the second time on an updated factor: only a
// refactorisation shows that it is feasible.
#[test]
fn a_ray_of_an_updated_factor_is_checked_on_a_fresh_one() {
    for mode in SCALINGS {
        let columns = [(None, Some(6)), (Some(1), None), (None, Some(4))];
        let rows = [
            ([0, 2, 6], None, Some(8)),
            ([0, -4, 4], Some(0), None),
            ([-7, 3, 0], Some(0), None),
        ];
        let mut engine = engine(columns, &rows, [0, -5, 1], mode);
        assert_optimum(&mut engine, -4.0);
        let counters = engine.counters();
        assert_eq!(counters.proofs.certificate_failures, 2);
        assert_eq!(counters.rebuilds.numerical.solve_error, 1);
    }
}

// The same rung ends in a proof when the LP has no point at all.
#[test]
fn an_empty_lp_behind_open_sides_is_proved_infeasible() {
    for mode in SCALINGS {
        let columns = [(Some(-2), None), (Some(-3), None), (Some(-6), Some(-2))];
        let rows = [
            ([-4, -7, -4], None, Some(5)),
            ([5, -5, -5], Some(11), Some(11)),
            ([-4, 7, -2], Some(-2), Some(4)),
            ([7, 6, 0], Some(1), Some(1)),
        ];
        let mut engine = engine(columns, &rows, [-2, 0, -1], mode);
        let solve::Outcome::Infeasible(farkas) = engine.solve(super::request(None)).unwrap() else {
            panic!("expected a proof of infeasibility");
        };
        assert!(engine.verify(&farkas).unwrap());
    }
}

// min x + y over 4x + 4y = 5, both free. The column left nonbasic ties at reduced cost zero, and
// from ±2^53 it leaves the other no room for the quarter it needs.
#[test]
fn a_tied_free_column_leaves_its_stand_in() {
    for mode in SCALINGS {
        let row = ([4, 4], Some(5), Some(5));
        assert_optimum(&mut engine([(None, None); 2], &[row], [1, 1], mode), 1.25);
    }
}

// min −4x − 4y over −2 <= −4x − 4y <= 0 with x <= −4 and y free: the free column takes up
// whatever the half-open one leaves.
#[test]
fn a_free_column_tied_with_a_half_open_one_reaches_the_optimum() {
    for mode in SCALINGS {
        let columns = [(None, Some(-4)), (None, None)];
        let row = ([-4, -4], Some(-2), Some(0));
        assert_optimum(&mut engine(columns, &[row], [-4, -4], mode), -2.0);
    }
}

// min 3x + 3y over 6x + 6y >= −6, x >= 6, y <= 2. The vertex y = −2^53, x = 2^53 − 1 is exact,
// but each term of its objective needs more than 53 bits.
#[test]
fn an_objective_over_stand_ins_keeps_its_units() {
    for mode in SCALINGS {
        let columns = [(Some(6), None), (None, Some(2))];
        let row = ([6, 6], Some(-6), None);
        assert_optimum(&mut engine(columns, &[row], [3, 3], mode), -3.0);
    }
}
