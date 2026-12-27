//! Unit tests for optima whose reduced costs fail in model units through rounding alone.

use std::sync::Arc;

use crate::model::{builder, column, fixture};
use crate::policy;
use crate::session::{self, snapshot};
use crate::solve;

// Bx = B(1, 1, 1) over boxes [0, 2], with `extra` more columns' worth of the last row priced at
// exactly its dual, so that x = (1, 1, 1) is optimal with every reduced cost zero. The first two
// duals are near 1e9 and the last is 1 or 2, so what solving for them leaves behind in the last
// passes the dual tolerance in model units.
fn rounded(basis: [[i64; 3]; 3], duals: [i64; 3], extra: i64) -> (session::Session, f64) {
    let mut builder = builder::Builder::new();
    let basics: [column::Id; 3] =
        std::array::from_fn(|_| builder.column(fixture::bounds(0, 2)).unwrap());
    let last = builder.column(fixture::bounds(0, 1)).unwrap();
    let [first, second, third] = basis;
    let rows = first.into_iter().zip(second).zip(third);
    for (row, ((a, b), c)) in rows.enumerate() {
        let terms = basics
            .into_iter()
            .zip([a, b, c])
            .chain([(last, if row == 2 { extra } else { 0 })])
            .filter(|&(_, value)| value != 0);
        builder
            .row(
                fixture::terms(terms),
                fixture::between(a + b + c, a + b + c),
            )
            .unwrap();
    }
    let costs = basis.map(|entry| entry.iter().zip(duals).map(|(&a, y)| a * y).sum::<i64>());
    let priced = basics.into_iter().zip(costs);
    let (builder, _) = builder
        .objective(fixture::terms(priced.chain([(last, extra * duals[2])])))
        .unwrap();
    let model = Arc::new(builder.build());

    let mut statuses = [snapshot::Status::Lower; 7];
    statuses[..3].fill(snapshot::Status::Basic);
    let start = snapshot::Snapshot::from_statuses(&model, &statuses).unwrap();
    let mut settings = policy::SimplexPolicy::default();
    settings.dispatch.method = policy::Method::Dual;
    let mut engine = session::Session::new(model, settings);
    engine.load(&start).unwrap();
    (engine, costs.iter().sum::<i64>() as f64)
}

// A lower exponent scales the rounding with the tolerance, so a retry alone ends each of these in
// `Trouble::Dual`, at a basis that is optimal.
#[test]
fn an_optimum_that_fails_in_model_units_by_rounding_alone_is_accepted() {
    for (basis, duals, extra) in [
        (
            [[5, -3, 1], [0, 5, -2], [-1, 1, 0]],
            [1_414_613_935, 327_025_926, 2],
            5,
        ),
        (
            [[-5, 0, 6], [7, 0, -6], [-4, -3, 2]],
            [1_204_858_121, 830_494_952, 2],
            6,
        ),
        (
            [[1, -4, 5], [7, 0, 4], [4, 7, -5]],
            [1_205_132_998, 440_134_771, 1],
            4,
        ),
    ] {
        let (mut engine, value) = rounded(basis, duals, extra);
        match engine.solve(super::request(None)).unwrap() {
            solve::Outcome::Optimal(view) => assert_eq!(view.objective().unwrap(), value),
            other => panic!("{basis:?}: {other:?}"),
        }
    }
}
