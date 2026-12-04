// The core solve on tiny integer programs whose points tie in value: the answer is the best point
// in the tie order, as trying every point of the boxes finds it, whatever the signs of the tie
// scales and however many entries share a coordinate.

mod domain;
mod instance;
mod oracle;
mod run;
mod unclassed;

use milp_core::cut;
use milp_core::cut::families;
use milp_core::model::priority;
use milp_simplex::row;

const SEEDS: u64 = 2000;

fn check(instance: instance::Instance, seed: u64) {
    check_under(instance, families::Families::of(families::Mode::On), seed);
}

fn check_under(instance: instance::Instance, cuts: families::Families, seed: u64) {
    let oracle = oracle::Oracle::new(instance.clone());
    let best = oracle.best();
    let (found, _) = run::Run::new(instance.clone(), oracle, cuts).solve();

    assert_eq!(found, best, "seed {seed}: {instance:?}");
}

#[test]
fn the_search_ends_at_the_best_point_in_the_tie_order() {
    for seed in 0..SEEDS {
        check(instance::Instance::draw(seed), seed);
    }
}

// The same with the tableau family's cuts beside the standard ones: every cut holds at every
// point of the boxes that meets the rows, so none loses the best point.
#[test]
fn the_tableau_family_keeps_the_best_point_in_the_tie_order() {
    let cuts = families::Families::of(families::Mode::On).with(cut::Family::Gomory);
    for seed in 0..SEEDS {
        check_under(instance::Instance::draw(seed), cuts, seed);
    }
}

// With a negative scale an unfixed column's amount reaches the incumbent's from above, not from
// below: x = 0 beats x = 1 at the first coordinate, so a node whose box still holds x = 0 cannot
// be pruned on the tie against an incumbent at x = 1.
#[test]
fn a_negative_scale_keeps_the_better_end_of_the_box_open() {
    for column in 0..2 {
        let instance = instance::Instance::new(
            vec![(0, 1), (0, 1)],
            vec![(vec![1, 1], row::Range::AtLeast(1))],
            vec![0, 0],
            vec![(0, column, -1), (1, 1 - column, -1)],
            vec![Some(priority::Class::new(0)); 2],
        );

        check(instance, column as u64);
    }
}

// Two entries share a coordinate: the point taking both columns at one beats an incumbent taking
// one of them, although neither entry alone can pass the incumbent's total there.
#[test]
fn entries_sharing_a_coordinate_are_summed_before_the_comparison() {
    let instance = instance::Instance::new(
        vec![(0, 1), (0, 1)],
        vec![(vec![1, 1], row::Range::AtLeast(1))],
        vec![0, 0],
        vec![(0, 0, 1), (0, 1, 1)],
        vec![Some(priority::Class::new(0)); 2],
    );

    check(instance, 0);
}
