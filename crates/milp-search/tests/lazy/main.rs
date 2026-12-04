#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

// The core solve on random tiny binary programs with lazy families no row states: a charge on
// each group of binaries that a table the solver can only call gives, monotone or anyhow, with
// its owned column costed in the objective, or a veto of a drawn set of each group, exactly or
// with every superset. The acceptor knows nothing of the families, so a point they should have
// rejected or completed would be taken below its true value: the search must end at the least
// true value trying every assignment finds, prove infeasible where none is left, take the same
// path twice, and keep the refused-point rule with a family beside the refusals. A family over a
// continuous column whose rows never enter claims nothing at a fixed box (`unentered`), and one
// whose row no point of the node's boxes meets prunes the node (`unreachable`). The large
// seed counts run on a schedule only.

mod domain;
mod instance;
mod oracle;
mod run;
mod unentered;
mod unreachable;

use std::collections::BTreeSet;

use milp_core::certificate::proof;
use milp_core::testing::charge;
use milp_core::testing::rng;
use milp_core::testing::veto;

const SEEDS: u64 = 300;

const SCHEDULED: u64 = 12_000;

const KINDS: [instance::Kind; 4] = [
    instance::Kind::Charge(charge::Shape::Monotone),
    instance::Kind::Charge(charge::Shape::Adversarial),
    instance::Kind::Veto(veto::Reach::Exact),
    instance::Kind::Veto(veto::Reach::Superset),
];

// The search's value against enumeration's, and the infeasibility proof where nothing is left;
// whether the families changed the answer from the stated program's own, and how many times they
// rejected a node's own point.
fn check(instance: instance::Instance, refused: BTreeSet<Vec<i64>>, seed: u64) -> (bool, usize) {
    let oracle = oracle::Oracle::new(instance.clone(), refused);
    let best = oracle.best();
    let (found, bound, work, nodes) = run::Run::new(instance.clone(), oracle.clone()).worked();
    let (again, _, repeated, _) = run::Run::new(instance.clone(), oracle.clone()).worked();
    let stated = instance
        .assignments()
        .iter()
        .filter(|point| oracle.accepts(point))
        .map(|point| instance.value(point))
        .min();

    assert_eq!(found, best, "seed {seed}: {instance:?}");
    assert_eq!((again, repeated), (found, work), "seed {seed}");
    if best.is_none() {
        assert_eq!(bound, Some(proof::Proven::Infeasible), "seed {seed}");
    }
    (stated != best, nodes)
}

fn seeds(kind: instance::Kind, seeds: u64) {
    let checked: Vec<(bool, usize)> = (0..seeds)
        .map(|seed| check(instance::Instance::draw(seed, kind), BTreeSet::new(), seed))
        .collect();
    let moved = checked.iter().filter(|(moved, _)| *moved).count();
    let nodes: usize = checked.iter().map(|(_, nodes)| nodes).sum();
    eprintln!("{kind:?}: the families moved {moved} of {seeds} answers, {nodes} node rejections");

    // The families must decide something, and at nodes, or the check says nothing of them.
    assert!(moved as u64 * 8 > seeds, "{kind:?}: {moved} of {seeds}");
    assert!(
        nodes as u64 * 8 > seeds,
        "{kind:?}: {nodes} node rejections"
    );
}

#[test]
fn a_monotone_charge_ends_at_the_least_true_value() {
    seeds(KINDS[0], SEEDS);
}

#[test]
fn an_adversarial_charge_ends_at_the_least_true_value() {
    seeds(KINDS[1], SEEDS);
}

#[test]
fn a_veto_of_one_set_ends_at_the_least_allowed_value() {
    seeds(KINDS[2], SEEDS);
}

#[test]
fn a_veto_of_every_superset_ends_at_the_least_allowed_value() {
    seeds(KINDS[3], SEEDS);
}

// A refused point prunes nothing on its own account with a family beside the refusals: the
// acceptor refuses half the patterns, and the families reject others.
#[test]
fn the_refused_point_rule_holds_with_a_family() {
    for kind in KINDS {
        for seed in 0..SEEDS / 2 {
            let instance = instance::Instance::draw(seed, kind);
            let mut rng = rng::Rng::new(seed, 0x0BAD);
            let refused = instance
                .assignments()
                .iter()
                .filter(|_| rng.range(0, 1) == 0)
                .map(|point| instance.pattern(point))
                .collect();

            check(instance, refused, seed);
        }
    }
}

#[test]
#[ignore = "the large seed count runs on a schedule"]
fn every_family_ends_at_the_least_true_value_over_many_seeds() {
    for kind in KINDS {
        seeds(kind, SCHEDULED);
    }
}
