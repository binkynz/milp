// The core solve on random tiny integer programs whose acceptor refuses some integral points:
// a refused point never closes a node as a cutoff, so the search still ends at the best point
// the acceptor takes, as trying every point of the boxes finds it.

#[cfg(feature = "serde")]
mod bundle;
mod domain;
mod instance;
mod oracle;
mod pumped;
mod run;

use std::collections::BTreeSet;

use milp_core::certificate::proof;
use milp_core::model::priority;
use milp_core::testing::rng;

const SEEDS: u64 = 400;

fn check(instance: instance::Instance, refused: BTreeSet<Vec<i64>>, seed: u64) {
    let oracle = oracle::Oracle::new(instance.clone(), refused);
    let best = oracle.best();
    let (found, bound) = run::Run::new(instance.clone(), oracle).solve();

    assert_eq!(found, best, "seed {seed}: {instance:?}");
    if best.is_none() {
        assert_eq!(bound, Some(proof::Proven::Infeasible), "seed {seed}");
    }
}

#[test]
fn the_search_finds_the_best_accepted_point_when_some_integral_points_are_refused() {
    for seed in 0..SEEDS {
        let instance = instance::Instance::draw(seed);
        let mut rng = rng::Rng::new(seed, 0x0BAD);
        let refused = instance
            .points()
            .into_iter()
            .filter(|_| rng.range(0, 2) == 0)
            .map(|point| point.values().to_vec())
            .collect();

        check(instance, refused, seed);
    }
}

#[test]
fn the_search_goes_past_every_best_point_when_the_acceptor_refuses_them_all() {
    for seed in 0..SEEDS {
        let instance = instance::Instance::draw(seed);
        let feasible: Vec<_> = instance
            .points()
            .into_iter()
            .filter(|point| instance.meets(point))
            .collect();
        let least = feasible.iter().map(|point| instance.value(point)).min();
        let refused = feasible
            .iter()
            .filter(|point| Some(instance.value(point)) == least)
            .map(|point| point.values().to_vec())
            .collect();

        check(instance, refused, seed);
    }
}

// The refused vertex fixes every column with a class but not the one without: the node must
// still split that column rather than close with its box holding two points.
#[test]
fn a_refused_point_splits_an_integer_column_with_no_class() {
    let instance = instance::Instance::new(
        vec![(0, 1), (0, 0)],
        Vec::new(),
        vec![-1, 0],
        vec![None, Some(priority::Class::new(0))],
    );

    check(instance, BTreeSet::from([vec![1, 0]]), 0);
}

// Nonzeros the caller removed before handing the problem on are priced as setup the search
// scanned: the solve spends more on them and ends where it ended without them.
#[test]
fn the_nonzeros_a_caller_removed_are_charged_to_the_search_and_change_no_outcome() {
    for seed in 0..SEEDS / 8 {
        let instance = instance::Instance::draw(seed);
        let oracle = oracle::Oracle::new(instance.clone(), BTreeSet::new());
        let plain = run::Run::new(instance.clone(), oracle.clone());
        let (found, bound, work) = plain.clone().worked();
        let (removed_found, removed_bound, removed_work) = plain.removing(64_000).worked();

        assert_eq!(
            (removed_found, removed_bound),
            (found, bound),
            "seed {seed}"
        );
        assert!(
            removed_work > work,
            "seed {seed}: {removed_work:?} <= {work:?}"
        );
    }
}
