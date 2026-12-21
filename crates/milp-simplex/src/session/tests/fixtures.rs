//! Shared model and solved-session fixtures for session white-box unit tests.

use std::sync::Arc;

use milp_core::index::Key as _;

use crate::model::{
    row, {fixture, generator},
};
use crate::policy;
use crate::session;
use crate::solve;

pub(super) const INSTANCES: [&str; 4] = [
    "stress-15x25-p10-s1",
    "stress-50x100-p10-s1",
    "share-50x100-p20-s1-reachable",
    "scenario-50x100-distinct",
];

pub(super) fn solved(
    model: Arc<crate::model::Model>,
    settings: policy::SimplexPolicy,
) -> session::Session {
    let mut engine = session::Session::new(model, settings);
    let request = solve::Request {
        budget: solve::Budget::new(solve::Pivots::new(1_000_000)),
        cutoff: None,
        bound: solve::Bound::Each,
    };
    assert!(matches!(
        engine.solve(request).unwrap(),
        solve::Outcome::Optimal(_)
    ));
    engine
}

// Solved to half the pivots its optimum takes, at least one.
pub(super) fn stopped(
    model: Arc<crate::model::Model>,
    settings: policy::SimplexPolicy,
) -> session::Session {
    let pivots = solved(Arc::clone(&model), settings).counters().pivots;
    let mut engine = session::Session::new(model, settings);
    let request = solve::Request {
        budget: solve::Budget::new(solve::Pivots::new(
            u32::try_from(pivots / 2).unwrap().max(1),
        )),
        cutoff: None,
        bound: solve::Bound::Each,
    };
    let _ = engine.solve(request).unwrap();
    engine
}

pub(super) fn committed(name: &str) -> Arc<crate::model::Model> {
    let instance = generator::committed()
        .into_iter()
        .find(|instance| instance.name == name)
        .unwrap();
    Arc::new(fixture::model(&instance))
}

// Every `stride`-th row whose logical is basic.
pub(super) fn basic_rows(engine: &session::Session, stride: usize) -> Vec<row::Id> {
    let structurals = engine.model().columns();
    engine
        .state()
        .partition()
        .positions()
        .filter_map(|(_, var)| u32::try_from(var.slot()).ok()?.checked_sub(structurals))
        .map(row::Id::new)
        .step_by(stride)
        .collect()
}
