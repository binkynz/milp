//! Tests that no accepted optimum hides another objective, or an infeasible LP, inside a tolerance.
//!
//! Small LPs with wide coefficients, each against its exact answer: on every one of them the
//! default 1e-7 tolerances alone accept a wrong one, which is all a steering solve asks for.

use std::sync::Arc;

use milp_core::clock;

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
        assert_eq!(engine.bound_certificate(), Ok(None));
    }
}

// x2 = 21913 leaves x0 = 80 + 2 x1. What rounding hides of the equality is worth 4e-9 of the
// objective, and under the tolerance that would show it no pivot is stable.
fn unstable(method: policy::Method, sharpness: policy::Sharpness) -> session::Session {
    let mut settings = policy::SimplexPolicy::default();
    settings.dispatch.method = method;
    settings.scaling.mode = policy::Scaling::BoxRow;
    settings.sharpness = sharpness;
    let (engine, _) = engine_under(
        &[(0, 136), (0, 1), (21_913, 21_935)],
        &[
            (&[1, -2, 139_968_431], row::Range::Equal(3_067_128_228_581)),
            (&[0, -8, -18_821], row::Range::AtLeast(-412_424_584)),
        ],
        &[0, -6, 366],
        settings,
    );
    engine
}

const METHODS: [policy::Method; 4] = [
    policy::Method::Dual,
    policy::Method::Primal,
    policy::Method::Sifting,
    policy::Method::Auto,
];

// The prices were held at a lowered objective exponent, so the bound is only this tight once they
// are back at the model's.
#[test]
fn an_optimum_strict_pivots_fail_on_is_given_back_in_doubt() {
    for method in METHODS {
        let mut engine = unstable(method, policy::Sharpness::On);
        for _ in 0..2 {
            match engine.solve(super::request(None)).unwrap() {
                solve::Outcome::Optimal(view) => {
                    assert_eq!(
                        view.vertex_confirmation(),
                        solve::solution::VertexConfirmation::Doubted
                    );
                    assert!((view.objective().unwrap() - 8_020_152.0).abs() <= 1e-2);
                    let safe = view.safe().unwrap().unwrap().value();
                    assert!(safe.approximate() <= 8_020_152.0);
                    assert!(safe.approximate() >= 8_020_152.0 - 1e-2, "{safe:?}");
                    assert_eq!(view.primal_dual().unwrap(), None);
                }
                other => panic!("{method:?}: {other:?}"),
            }
            // The bound needs no vertex, so its certificate stands beside the doubt.
            let cert = engine.bound_certificate().unwrap().unwrap();
            assert_eq!(engine.verify_bound(&cert), Ok(true));
            assert!(engine.body.accepted.is_none());
            assert_eq!(
                engine.state().costs().exponent(),
                engine.state().costs().activated()
            );
            assert_eq!(engine.shared_basis().tolerances(), engine.spec.settings);
        }
    }
}

// Strict pivots go on for several stops on the budget before they fail: none may lose the optimum
// they set out from, and the end is that of a solve in one piece.
#[test]
fn an_optimum_is_given_back_over_stops_on_the_budget() {
    let run = |pivots| {
        let mut settings = policy::SimplexPolicy::default();
        settings.dispatch.method = policy::Method::Primal;
        settings.scaling.mode = policy::Scaling::BoxRow;
        settings.sharpness = policy::Sharpness::On;
        let (mut engine, _) = engine_under(
            &[(0, 10), (0, 5), (0, 1), (0, 7)],
            &[
                (&[651, 0, 0, 0], row::Range::AtMost(655)),
                (&[0, 0, -2, -5_127], row::Range::AtMost(-35_891)),
                (
                    &[-11, -4, 1_099_012_320, -4],
                    row::Range::Equal(1_099_012_273),
                ),
            ],
            &[2, 0, 0, 0],
            settings,
        );
        let chunk = solve::Request::new(solve::Budget::new(solve::Pivots::new(pivots)));
        let mut kept = 0;
        for _ in 0..100 {
            match engine.solve(chunk).unwrap() {
                solve::Outcome::Optimal(view) => {
                    let values: Vec<_> = view.values().collect();
                    return (kept, view.vertex_confirmation(), values);
                }
                solve::Outcome::Unsolved(solve::Unsolved {
                    cause: solve::Cause::Budget,
                    ..
                }) => kept += u32::from(engine.body.accepted.is_some()),
                other => panic!("{other:?}"),
            }
        }
        panic!("no end in 100 chunks of {pivots}");
    };
    let (_, confirmation, values) = run(1_000);
    assert_eq!(confirmation, solve::solution::VertexConfirmation::Doubted);
    for pivots in [1, 3] {
        let (kept, chunked, chunked_values) = run(pivots);
        assert!(kept > 1, "{pivots}");
        assert_eq!((chunked, &chunked_values), (confirmation, &values));
    }
}

// Every pass over the model a sharp solve makes on top of a steering one, the looks for doubt and
// the residuals of the refinement, is on the clock, and so are the solves between them.
#[test]
fn refining_an_optimum_in_doubt_is_charged_to_the_clock() {
    let spent = |sharpness| {
        let mut settings = policy::SimplexPolicy::default();
        settings.dispatch.method = policy::Method::Dual;
        settings.sharpness = sharpness;
        let (mut engine, _) = engine_under(
            &[(0, 5), (0, 6), (0, 4), (0, 35_087)],
            &[
                (&[3, -6, -65, -3_033], row::Range::AtMost(-106_418_884)),
                (&[-1, 0, 0, 889], row::Range::Equal(31_192_343)),
            ],
            &[-114_631_105, 0, -115_258, 3],
            settings,
        );
        let mut clock =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let outcome = engine.solve_with_clock(super::request(None), None, &mut clock);
        assert!(matches!(outcome, Ok(solve::Outcome::Optimal(_))));
        let counters = engine.counters();
        let touched = counters.touched;
        (
            counters.pivots,
            clock.family_count(clock::CounterFamily::Engine),
            touched.passes.recomputed + touched.linear.solves(),
        )
    };
    let (steering, sharp) = (spent(policy::Sharpness::Off), spent(policy::Sharpness::On));
    assert_eq!(sharp.0, steering.0);
    assert!(sharp.2 > steering.2);
    assert_eq!(sharp.1 - steering.1, sharp.2 - steering.2);
}
