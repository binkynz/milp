//! Shared model builders and checks for barrier and crossover tests.

use std::collections::BTreeMap;

use milp_core::clock::{DetClock, FamilyWeights};
use milp_core::coord::WorkerId;
use milp_core::domain::{Endpoint, Interval, ObjSense};
use milp_core::index::IndexVec;
use milp_core::util::i64_to_f64;
use proptest::prelude::*;

use crate::model::Model;
use crate::slot::{LpCol, LpRow};

pub(crate) fn unlimited_clock() -> DetClock {
    DetClock::new(WorkerId::new(0), FamilyWeights::default())
}

pub(crate) type Span = (Option<i64>, Option<i64>);

pub(crate) fn span((lo, hi): Span) -> Interval<i64> {
    Interval::new(
        lo.map_or(Endpoint::Unbounded, Endpoint::Finite),
        hi.map_or(Endpoint::Unbounded, Endpoint::Finite),
    )
    .expect("interval")
}

pub(crate) fn model(sense: ObjSense, vars: &[(Span, i64)], rows: &[(Span, &[i64])]) -> Model {
    let mut builder = Model::builder().with_sense(sense);
    let handles: Vec<LpCol> = vars
        .iter()
        .map(|&(bounds, cost)| builder.add_var(span(bounds), cost).expect("var"))
        .collect();
    for &(bounds, coeffs) in rows {
        let entries: Vec<(LpCol, i64)> = handles.iter().copied().zip(coeffs.to_vec()).collect();
        builder
            .add_row_with_entries(span(bounds), &entries)
            .expect("row");
    }
    builder.build().expect("model")
}

pub(crate) const NONNEG: Span = (Some(0), None);
pub(crate) const FREE: Span = (None, None);

pub(crate) fn objective(model: &Model, primal: &IndexVec<LpCol, f64>) -> f64 {
    model
        .obj()
        .iter()
        .map(|(var, &cost)| i64_to_f64(cost) * *primal.get_checked(var).expect("primal"))
        .sum()
}

/// Size of the terms summed by [`objective`], which bounds how far they can cancel.
pub(crate) fn objective_scale(model: &Model, primal: &IndexVec<LpCol, f64>) -> f64 {
    model.obj().iter().fold(1.0, |acc, (var, &cost)| {
        acc + (i64_to_f64(cost) * *primal.get_checked(var).expect("primal")).abs()
    })
}

/// Transportation model with `size` sources and sinks and unit supplies.
pub(crate) fn transport(size: usize) -> Model {
    let mut builder = Model::builder();
    let unit = span((Some(1), Some(1)));
    let supply: Vec<LpRow> = (0..size)
        .map(|_| builder.add_row(unit).expect("supply"))
        .collect();
    let demand: Vec<LpRow> = (0..size)
        .map(|_| builder.add_row(unit).expect("demand"))
        .collect();
    for (source, &from) in supply.iter().enumerate() {
        for (sink, &to) in demand.iter().enumerate() {
            let cost = i64::try_from((source * 7 + sink * 11 + source * sink) % 13).expect("cost");
            builder
                .add_col_with_entries(span(NONNEG), cost, &[(from, 1), (to, 1)])
                .expect("lane");
        }
    }
    builder.build().expect("model")
}

prop_compose! {
    /// Arbitrary small model, often infeasible or unbounded.
    pub(crate) fn any_model()(
        (cols, rows) in (1_usize..6, 0_usize..6)
    )(
        vars in prop::collection::vec((any_span(), -6_i64..=6), cols),
        coeffs in prop::collection::vec(prop::collection::vec(-3_i64..=3, cols), rows),
        spans in prop::collection::vec(any_span(), rows),
        maximize in any::<bool>(),
    ) -> Model {
        let rows: Vec<(Span, &[i64])> = spans
            .into_iter()
            .zip(coeffs.iter().map(Vec::as_slice))
            .collect();
        let sense = if maximize { ObjSense::Maximize } else { ObjSense::Minimize };
        model(sense, &vars, &rows)
    }
}

/// One sparse column: its hidden primal value, bound margins, cost slack, and entries.
type SparseCol = (i64, (Option<i64>, Option<i64>), i64, BTreeMap<usize, i64>);

/// Feasible bounded sparse model built around a hidden primal-dual pair, with
/// coefficients up to `10^magnitude`.
pub(crate) fn sparse_model() -> impl Strategy<Value = Model> {
    (8_usize..40, 0_u32..6).prop_flat_map(|(rows, magnitude)| {
        let limit = 10_i64.pow(magnitude);
        let margin = || prop::option::weighted(0.6, 0_i64..20);
        let col = (
            -9_i64..=9,
            (margin(), margin()),
            0..=limit,
            prop::collection::btree_map(0..rows, -limit..=limit, 1..5),
        );
        let row = (-4_i64..=4, 0..=limit, any::<bool>());
        (
            prop::collection::vec(col, rows..3 * rows),
            prop::collection::vec(row, rows),
        )
            .prop_map(|(cols, rows)| hidden_pair_model(&cols, &rows))
    })
}

/// Chooses bounds and costs so that the hidden pair certifies feasibility on both sides.
fn hidden_pair_model(cols: &[SparseCol], rows: &[(i64, i64, bool)]) -> Model {
    let mut builder = Model::builder();
    let mut handles = Vec::with_capacity(rows.len());
    for (at, &(dual, slack, is_equality)) in rows.iter().enumerate() {
        let activity: i64 = cols
            .iter()
            .filter_map(|(x, _, _, entries)| entries.get(&at).map(|coeff| coeff * x))
            .sum();
        let bounds = match dual.signum() {
            _ if is_equality => (Some(activity), Some(activity)),
            1 => (Some(activity - slack), None),
            -1 => (None, Some(activity + slack)),
            _ => (Some(activity - slack), Some(activity + slack + 1)),
        };
        handles.push((builder.add_row(span(bounds)).expect("row"), dual));
    }
    for (x, (below, above), slack, entries) in cols {
        let column: Vec<(LpRow, i64)> = entries
            .iter()
            .filter_map(|(&at, &coeff)| handles.get(at).map(|&(row, _)| (row, coeff)))
            .collect();
        let priced: i64 = entries
            .iter()
            .filter_map(|(&at, &coeff)| handles.get(at).map(|&(_, dual)| coeff * dual))
            .sum();
        // The reduced cost may only push toward a bound that exists.
        let reduced = match (below, above) {
            (Some(_), _) => *slack,
            (None, Some(_)) => -slack,
            (None, None) => 0,
        };
        let bounds = (below.map(|gap| x - gap), above.map(|gap| x + gap));
        builder
            .add_col_with_entries(span(bounds), priced + reduced, &column)
            .expect("col");
    }
    builder.build().expect("model")
}

fn any_span() -> impl Strategy<Value = Span> {
    prop_oneof![
        2 => (-6_i64..=6).prop_map(|lo| (Some(lo), None)),
        2 => (-6_i64..=6).prop_map(|hi| (None, Some(hi))),
        3 => (-6_i64..=6, 0_i64..8).prop_map(|(lo, width)| (Some(lo), Some(lo + width))),
        1 => Just((None, None)),
    ]
}

prop_compose! {
    /// Bounded feasible model: rows are ranges around the activity of a hidden point.
    pub(crate) fn feasible_model()(
        (cols, rows) in (1_usize..7, 0_usize..6)
    )(
        point in prop::collection::vec(-5_i64..=5, cols),
        costs in prop::collection::vec(-9_i64..=9, cols),
        margins in prop::collection::vec((0_i64..4, 0_i64..4), cols),
        coeffs in prop::collection::vec(prop::collection::vec(-4_i64..=4, cols), rows),
        slacks in prop::collection::vec((prop::option::of(0_i64..5), prop::option::of(0_i64..5)), rows),
        maximize in any::<bool>(),
    ) -> Model {
        let vars: Vec<(Span, i64)> = point
            .iter()
            .zip(&margins)
            .zip(&costs)
            .map(|((&x, &(below, above)), &cost)| ((Some(x - below), Some(x + above)), cost))
            .collect();
        let row_spans: Vec<Span> = coeffs
            .iter()
            .zip(&slacks)
            .map(|(row, &(below, above))| {
                let activity: i64 = row.iter().zip(&point).map(|(a, x)| a * x).sum();
                (below.map(|gap| activity - gap), above.map(|gap| activity + gap))
            })
            .collect();
        let rows: Vec<(Span, &[i64])> = row_spans
            .into_iter()
            .zip(coeffs.iter().map(Vec::as_slice))
            .collect();
        let sense = if maximize { ObjSense::Maximize } else { ObjSense::Minimize };
        model(sense, &vars, &rows)
    }
}

/// Best dual bound implied by `point`, in minimization units.
pub(crate) fn dual_bound(
    model: &Model,
    dual: &IndexVec<LpRow, f64>,
    reduced_costs: &IndexVec<LpCol, f64>,
) -> f64 {
    let term = |cost: f64, interval: &Interval<i64>| {
        let side = if cost > 0.0 {
            interval.lower()
        } else {
            interval.upper()
        };
        side.as_finite()
            .map_or(0.0, |&bound| cost * i64_to_f64(bound))
    };
    let rows: f64 = model
        .row_bounds()
        .iter()
        .map(|(row, interval)| term(*dual.get_checked(row).expect("dual"), interval))
        .sum();
    let vars: f64 = model
        .bounds()
        .iter()
        .map(|(var, interval)| term(*reduced_costs.get_checked(var).expect("rc"), interval))
        .sum();
    rows + vars
}
