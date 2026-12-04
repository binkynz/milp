use milp_core::control::{tally, work};
use milp_core::model::value;
use milp_search::node::bound;
use milp_search::tree::{settings, settle};

use crate::{formed, hand};

// What the root's integral optimum costs to decide, with the acceptor reporting `entries` read at
// each check: the work deciding returned and the counts the state recorded.
fn decided(entries: u64) -> (work::Units, tally::Tally, work::Weights) {
    let mut formed = formed::Formed::new(hand::Hand::two_rows());
    formed.oracle = formed.oracle.clone().reporting(entries);
    let (vertex, domain, value) = formed.root();
    assert!(vertex.integral(formed.lp.formulation().map()));
    let basis = formed.lp.keep(milp_simplex::basis::Weights::Keep);
    let mut tree = formed.tree(bound::Bound::Unknown);
    let start = tree.take(None).unwrap().into_node();
    let mut shared = formed.state();
    let lp = &mut formed.lp;
    let objective = lp
        .formulation()
        .objective(milp_core::model::level::Id::new(0))
        .cloned()
        .unwrap();
    let optimum = settle::Optimum::new(
        bound::Bound::At(value::Value::from(9)),
        value,
        vertex,
        None,
        basis,
    );
    let constants = formed::Formed::constants(settings::Settings::default());
    let context = constants.context(&formed.oracle);
    let weights = context.weights();
    let (decided, work) = settle::Settle::new(lp, &mut tree, &mut shared, context).decide(
        start,
        optimum,
        domain,
        &objective,
        settle::Rounds::first(),
    );
    decided.unwrap();

    (work, shared.domain().ledger().tally(), weights)
}

// A node's own point is checked once, and what the caller's check reported reading is counted
// and charged once, into the work deciding the node returns, at the acceptance weight: the same
// decision with a check that reports nothing costs exactly that much less and counts none.
#[test]
fn a_node_point_s_reported_reading_is_charged_once() {
    let (plain, untold, weights) = decided(0);
    let (charged, told, _) = decided(10_000);

    assert_eq!(untold.accepted(), 0);
    assert_eq!(told.accepted(), 10_000);
    assert!(weights.accepted(10_000).get() > 0);
    assert_eq!(charged, plain.add(weights.accepted(10_000)));
    assert_eq!(told.nodes(), untold.nodes());
}
