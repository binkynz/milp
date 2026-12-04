use milp_core::lp::domain;
use milp_core::model::value;
use milp_search::node::bound;
use milp_search::tree::settle;
use milp_search::tree::{diving as heuristic, settings};

use crate::{formed, hand, rounding};

// The weighted cycle dived under a cutoff: the dive rounds site 0 up first, which the cutoff
// leaves no point for, and the dive returns the engine as it found it whatever came of that.
fn dive_under(cutoff: i64) -> (Option<i128>, u64) {
    let mut formed = formed::Formed::new(hand::Hand::weighted());
    let (vertex, domain, _) = formed.root();
    let mut tree = formed.tree(bound::Bound::At(value::Value::from(2)));
    assert!(!vertex.integral(formed.lp.formulation().map()));
    let before = rounding::objective(&mut formed.lp);
    let node = tree.take(None).unwrap().into_node();
    let mut shared = formed.state();
    let constants = formed::Formed::constants(settings::Settings::default());

    heuristic::Dive::new(
        &mut formed.lp,
        &mut shared,
        Some(cutoff),
        constants.context(&formed.oracle),
    )
    .attempt(&node, &vertex, &mut tree, Some(1), settle::Pass::First)
    .0
    .unwrap();

    assert_eq!(
        domain::Domain::read(
            formed.lp.engine(),
            formed.lp.formulation().map(),
            formed.lp.trail().steering()
        )
        .unwrap(),
        domain
    );
    assert_eq!(rounding::objective(&mut formed.lp), before);
    (
        shared.value().and_then(value::Value::integral),
        shared.domain().ledger().counters().dives(),
    )
}

// Site 0 rounded up costs 23, above the cutoff of 21, so the dive backtracks, holds site 0 at its
// floor and finds sites 1 and 2 at 20.
#[test]
fn a_dead_rounding_backtracks_to_the_floor() {
    assert_eq!(dive_under(21), (Some(20), 1));
}

// Under a cutoff of 19 the floor is dead too, and a second dead rounding ends the dive.
#[test]
fn a_second_dead_rounding_ends_the_dive() {
    assert_eq!(dive_under(19), (None, 1));
}
