use std::sync::Arc;

use crate::engine::{self, settings};
use crate::model::builder;
use crate::model::fixture;
use crate::row;
use crate::{column, outcome, solve};

pub(super) const BUDGET: solve::Budget = solve::Budget {
    pivots: solve::Pivots::new(1_000),
};

pub(super) fn request(cutoff: Option<i64>) -> solve::Request {
    solve::Request {
        budget: BUDGET,
        cutoff,
        bound: solve::Bound::Each,
    }
}

// x0 + x1 ≥ 2 forces both unit columns to 1, and then x0 + x1 − x2 ≤ 0 needs x2 ≥ 2 from a column
// of width 1. Each row is reachable alone, so only the LP finds the infeasibility: once the first
// row is satisfied the second is 2 above its bound with candidates of total width 1, and the
// ratio test passes every breakpoint with the slope still positive.
fn contradictory() -> engine::Engine {
    let mut builder = builder::Builder::new();
    let [first, second, third]: [column::Id; 3] =
        std::array::from_fn(|_| builder.column(fixture::bounds(0, 1)).unwrap());
    builder
        .row(
            fixture::terms([(first, 1), (second, 1)]),
            row::Range::AtLeast(2),
        )
        .unwrap();
    builder
        .row(
            fixture::terms([(first, 1), (second, 1), (third, -1)]),
            row::Range::AtMost(0),
        )
        .unwrap();
    let (builder, _) = builder
        .objective(fixture::terms([(first, 1), (second, 1), (third, 1)]))
        .unwrap();

    engine::Engine::new(Arc::new(builder.build()), settings::Settings::default())
}

// Five unit columns, at least three chosen, at costs 1 to 5: the optimum is 6.
pub(super) fn choose_three() -> engine::Engine {
    let mut builder = builder::Builder::new();
    let columns: Vec<column::Id> = (0..5)
        .map(|_| builder.column(fixture::bounds(0, 1)).unwrap())
        .collect();
    builder
        .row(
            fixture::terms(columns.iter().map(|&column| (column, 1))),
            row::Range::AtLeast(3),
        )
        .unwrap();
    let (builder, _) = builder
        .objective(fixture::terms(columns.iter().copied().zip(1..)))
        .unwrap();

    engine::Engine::new(Arc::new(builder.build()), settings::Settings::default())
}

#[test]
fn a_ray_whose_candidates_are_narrower_than_the_infeasibility_is_certified() {
    let mut engine = contradictory();

    let outcome = engine.solve(request(None)).unwrap();

    let outcome::Outcome::Infeasible(farkas) = outcome else {
        panic!("{outcome:?}");
    };
    assert_eq!(farkas.margin().sign(), std::cmp::Ordering::Greater);
    assert!(!farkas.multipliers().is_empty());
    assert_eq!(
        (engine.counters().pivots, engine.counters().proofs.rays),
        (1, 1)
    );
    assert_eq!(engine.counters().proofs.certificates, 1);
    assert_eq!(engine.counters().proofs.certificate_failures, 0);
}

#[test]
fn a_cutoff_at_or_above_the_optimum_never_prunes() {
    for cutoff in [6, 7, i64::MAX] {
        let mut engine = choose_three();

        match engine.solve(request(Some(cutoff))).unwrap() {
            outcome::Outcome::Optimal(view) => assert_eq!(view.objective(), 6.0),
            other => panic!("{cutoff}: {other:?}"),
        }
    }
}
