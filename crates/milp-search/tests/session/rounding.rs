use milp_core::lp::{self, domain};
use milp_core::model::value;
use milp_search::node;
use milp_search::node::bound;
use milp_search::tree::settle;
use milp_search::tree::{diving as heuristic, settings};
use milp_simplex::outcome;

use crate::{formed, hand};

// The LP's optimum as the engine solves it again.
pub fn objective(lp: &mut lp::NodeLp) -> f64 {
    match formed::Formed::solve(lp) {
        outcome::Outcome::Optimal(view) => view.objective(),
        other => panic!("{other:?}"),
    }
}

// A dive from the root's half-open sites rounds its way to a point of two open sites, which is
// offered, and leaves the engine as it found it: the same boxes and the same optimum.
#[test]
fn a_dive_from_the_root_finds_a_point_and_restores_the_engine() {
    let mut formed = formed::Formed::new(hand::Hand::cycle());
    let (vertex, domain, _) = formed.root();
    let mut tree = formed.tree(bound::Bound::At(value::Value::from(2)));
    assert!(!vertex.integral(formed.lp.formulation().map()));
    let node = tree.take(None).unwrap().into_node();
    assert_eq!(node.place(), node::Place::Root);
    let mut shared = formed.state();
    let constants = formed::Formed::constants(settings::Settings::default());

    heuristic::Dive::new(
        &mut formed.lp,
        &mut shared,
        None,
        constants.context(&formed.oracle),
    )
    .attempt(&node, &vertex, &mut tree, Some(1), settle::Pass::First)
    .0
    .unwrap();

    assert_eq!(shared.value(), Some(value::Value::from(2)));
    assert_eq!(shared.domain().ledger().counters().dives(), 1);
    assert_eq!(shared.domain().ledger().counters().dive_incumbents(), 1);
    assert_eq!(
        domain::Domain::read(
            formed.lp.engine(),
            formed.lp.formulation().map(),
            formed.lp.trail().steering()
        )
        .unwrap(),
        domain
    );
    assert_eq!(objective(&mut formed.lp), 1.5);
}

// No dive once the incumbent is within a grid step of every open bound, on a second pass over
// the same node, or at a child between the periods.
#[test]
fn a_dive_waits_for_its_period_and_a_wide_gap() {
    let mut formed = formed::Formed::new(hand::Hand::cycle());
    let (vertex, _, _) = formed.root();
    let mut tree = formed.tree(bound::Bound::At(value::Value::from(2)));
    let node = tree.take(None).unwrap().into_node();
    let settings = settings::Settings::default();
    let mut shared = formed.state();
    let constants = formed::Formed::constants(settings);
    let mut attempt = |shared: &mut _, pass: settle::Pass| {
        heuristic::Dive::new(
            &mut formed.lp,
            shared,
            None,
            constants.context(&formed.oracle),
        )
        .attempt(&node, &vertex, &mut tree, Some(1), pass)
        .0
        .unwrap()
    };

    attempt(&mut shared, settle::Pass::Again);
    assert_eq!(shared.domain().ledger().counters().dives(), 0);
    attempt(&mut shared, settle::Pass::First);
    attempt(&mut shared, settle::Pass::First);
    assert_eq!(shared.value(), Some(value::Value::from(2)));
    assert_eq!(shared.domain().ledger().counters().dives(), 1);

    assert!(settings.dive_due(node::Place::Root, 3));
    assert!(settings.dive_due(node::Place::Child, 128));
    assert!(!settings.dive_due(node::Place::Child, 127));
}
