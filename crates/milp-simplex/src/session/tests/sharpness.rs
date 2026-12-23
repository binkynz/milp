//! Tests that no accepted optimum hides another objective, or an infeasible LP, inside a tolerance.
//!
//! Small LPs with wide coefficients, each against its exact answer: on every one of them the
//! default 1e-7 tolerances alone accept a wrong one, which is all a steering solve asks for.

use std::sync::Arc;

use crate::bound;
use crate::model::{builder, column, fixture, row};
use crate::policy;
use crate::session;
use crate::solve;

type Entries<'a> = (&'a [i64], row::Range);

// A side this far out is open, and only steers.
const OPEN: i64 = 1 << 40;

// The farthest stand-in there is.
const FAR: i64 = 1 << 53;

fn engine(
    columns: &[(i64, i64)],
    rows: &[Entries<'_>],
    costs: &[i64],
    scaling: policy::Scaling,
) -> (session::Session, Vec<column::Id>) {
    let mut settings = policy::SimplexPolicy::default();
    settings.dispatch.method = policy::Method::Dual;
    settings.scaling.mode = scaling;
    settings.sharpness = policy::Sharpness::On;
    engine_under(columns, rows, costs, settings)
}

fn engine_under(
    columns: &[(i64, i64)],
    rows: &[Entries<'_>],
    costs: &[i64],
    settings: policy::SimplexPolicy,
) -> (session::Session, Vec<column::Id>) {
    let mut builder = builder::Builder::new();
    let ids: Vec<column::Id> = columns
        .iter()
        .map(|&(lower, upper)| {
            let steering = column::Steering::of(
                column::SideRole::from_steering(lower <= -OPEN),
                column::SideRole::from_steering(upper >= OPEN),
            );
            let bounds = fixture::bounds(lower, upper);
            builder.steered(bounds, steering).unwrap()
        })
        .collect();
    let terms = |values: &[i64]| {
        let entries = ids.iter().zip(values).filter(|(_, value)| **value != 0);
        fixture::terms(entries.map(|(&id, &value)| (id, value)))
    };
    for &(values, range) in rows {
        builder.row(terms(values), range).unwrap();
    }
    let (builder, _) = builder.objective(terms(costs)).unwrap();
    let engine = session::Session::new(Arc::new(builder.build()), settings);
    (engine, ids)
}

fn assert_optimum(engine: &mut session::Session, exact: f64) {
    match engine.solve(super::request(None)).unwrap() {
        solve::Outcome::Optimal(view) => {
            let found = view.objective().unwrap();
            assert!(
                (found - exact).abs() <= 1e-6 * exact.abs(),
                "{found} against {exact}"
            );
        }
        other => panic!("{other:?}"),
    }
}

fn between(lower: i64, upper: i64) -> row::Range {
    row::Range::Between(row::Between::new(lower, upper).unwrap())
}

// 57844 x0 + x1 = −2429442 and −155 x0 = 6510 leave only x0 = −42, x1 = 6. Scaled, a vertex that
// misses the second by 1e-3 is within the tolerance, and 75 below the optimum.
#[test]
fn a_basic_just_outside_its_bound_hides_no_other_objective() {
    let (mut engine, _) = engine(
        &[(-OPEN, 57), (0, 13)],
        &[
            (&[-425, 24], between(17_987, 18_008)),
            (&[-155, 0], row::Range::Equal(6_510)),
            (&[57_844, 1], row::Range::Equal(-2_429_442)),
            (&[-1_776, 0], row::Range::AtLeast(74_472)),
            (&[-348, 1_969], row::Range::AtMost(27_224)),
        ],
        &[528, -187],
        policy::Scaling::BoxRow,
    );
    assert_optimum(&mut engine, -23_298.0);
}

// 2 x1 = 108 and −3 x0 + 1753350 x1 = 94680897 leave x1 = 54, x0 = 1, which the third row is 720
// away from.
#[test]
fn a_basic_just_outside_its_bound_hides_no_infeasible_lp() {
    let (mut engine, _) = engine(
        &[(0, 1), (0, 506)],
        &[
            (&[0, 2], row::Range::Equal(108)),
            (&[-53_453, 40], row::Range::AtLeast(-51_296)),
            (&[23_996, -1_508], between(-58_246, -58_156)),
            (&[0, -21], between(-4_586, 5_770)),
            (&[-3, 1_753_350], row::Range::Equal(94_680_897)),
        ],
        &[0, -131],
        policy::Scaling::BoxRow,
    );
    let outcome = engine.solve(super::request(None)).unwrap();
    assert!(
        matches!(outcome, solve::Outcome::Infeasible(_)),
        "{outcome:?}"
    );
}

// A reduced cost of the wrong sign inside the tolerance, on a column 1953724 wide.
#[test]
fn a_reduced_cost_of_the_wrong_sign_hides_no_other_objective() {
    let (mut engine, _) = engine(
        &[(52_170, 52_176), (0, 8_807), (0, 2_709), (0, 1_953_724)],
        &[
            (&[3, 0, 0, 0], row::Range::Equal(156_516)),
            (
                &[-1, -1_835_773_782, 1, 625],
                row::Range::AtMost(-3_432_595_198_369),
            ),
            (&[2, 3_992, 340_222, -1], row::Range::Equal(180_939_905)),
        ],
        &[0, 6, 4_948, 89_332],
        policy::Scaling::Equilibrated,
    );
    assert_optimum(&mut engine, 2_171_502.251_588_668_7);
}

// With x3 at 35087 the equality leaves x0 = 0, and what computing it leaves behind is worth
// 114631105 times as much.
#[test]
fn a_wide_optimum_is_refined_where_no_basic_leaves_its_bound() {
    let (mut engine, ids) = engine(
        &[(0, 5), (0, 6), (0, 4), (0, 54_326)],
        &[
            (&[3, -6, -65, -3_033], row::Range::AtMost(-106_418_884)),
            (&[-1, 0, 0, 889], row::Range::Equal(31_192_343)),
        ],
        &[-114_631_105, 0, -115_258, 3],
        policy::Scaling::Equilibrated,
    );
    let outcome = engine.solve(super::request(None)).unwrap();
    assert!(matches!(outcome, solve::Outcome::Optimal(_)), "{outcome:?}");
    let &last = ids.last().unwrap();
    let tightened = engine.tighten(last, bound::Side::Upper, 35_087).unwrap();
    assert_eq!(tightened, bound::Tightened::Applied);
    assert_optimum(&mut engine, -355_771.0);
}

// The primal simplex alone stops 2e-4 below the optimum of 37, inside its tolerances, where the
// dual simplex reaches it: a confirmed vertex is one within the tolerance, not an exact optimum.
#[test]
fn both_methods_reach_the_same_optimum_once_sharp() {
    let found = |method, sharpness| {
        let mut settings = policy::SimplexPolicy::default();
        settings.dispatch.method = method;
        settings.scaling.mode = policy::Scaling::BoxRow;
        settings.sharpness = sharpness;
        let (mut engine, _) = engine_under(
            &[(0, 2), (35, OPEN), (0, 1), (0, 2), (0, 12), (0, 14)],
            &[
                (&[0, 1, 0, 0, 8, 0], row::Range::Equal(83)),
                (&[2, 0, 3, -7, -10, 6], row::Range::Equal(-59)),
                (&[5_310, 4, 5, 2, 0, -47_018], row::Range::AtMost(-93_883)),
                (&[-39_955, -4, 1, 1, -2, 0], between(-149, -147)),
                (&[0, 0, 4, 0, 11, 0], row::Range::AtLeast(70)),
            ],
            &[2, -1, 0, 3, 11, 0],
            settings,
        );
        match engine.solve(super::request(None)).unwrap() {
            solve::Outcome::Optimal(view) => {
                assert_eq!(
                    view.vertex_confirmation(),
                    solve::solution::VertexConfirmation::Confirmed
                );
                view.objective().unwrap()
            }
            other => panic!("{other:?}"),
        }
    };
    for method in [policy::Method::Dual, policy::Method::Primal] {
        assert!((found(method, policy::Sharpness::On) - 37.0).abs() <= 1e-9);
    }
    let steering = found(policy::Method::Primal, policy::Sharpness::Off);
    assert!((steering - 37.0).abs() > 1e-4, "{steering}");
}

// 6 x0 = −4 and 2 x0 in [0, 1] exclude each other. On the ray of x1 the activities reach 2^53,
// where one unit is rounding, so the violation is invisible: the answer has to say so.
#[test]
fn an_infeasible_lp_on_a_ray_is_never_a_confirmed_optimum() {
    for method in [
        policy::Method::Dual,
        policy::Method::Primal,
        policy::Method::Auto,
    ] {
        let mut settings = policy::SimplexPolicy::default();
        settings.dispatch.method = method;
        let (mut engine, _) = engine_under(
            &[(-FAR, FAR), (-FAR, -3)],
            &[
                (&[6, 0], row::Range::Equal(-4)),
                (&[2, 0], between(0, 1)),
                (&[0, 2], row::Range::AtMost(-2)),
                (&[-1, -5], row::Range::AtLeast(2)),
            ],
            &[3, 3],
            settings,
        );
        match engine.solve(super::request(None)).unwrap() {
            solve::Outcome::Infeasible(_) => {}
            solve::Outcome::Optimal(view) => {
                assert_eq!(
                    view.vertex_confirmation(),
                    solve::solution::VertexConfirmation::SteeredSurrogate
                );
                assert_eq!(view.safe().unwrap(), None);
                assert_eq!(view.primal_dual().unwrap(), None);
            }
            other => panic!("{other:?}"),
        }
    }
}
