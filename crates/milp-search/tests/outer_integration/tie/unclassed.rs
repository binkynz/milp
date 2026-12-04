// The core solve on tiny integer programs whose columns may have no branching class: a node
// closes without a bound only once its box fixes every integer column, so the answer is still
// the best point in the tie order, as trying every point of the boxes finds it, and with no point
// that meets the rows the level is proved infeasible; with root cuts off, on, and on with the
// tableau family.

use milp_core::certificate::proof;
use milp_core::cut;
use milp_core::cut::families;
use milp_simplex::row;

use super::{instance, oracle, run};

const SEEDS: u64 = 2000;

fn check(instance: instance::Instance, cuts: families::Families, seed: u64) -> bool {
    let oracle = oracle::Oracle::new(instance.clone());
    let best = oracle.best();
    let (found, bound) = run::Run::new(instance.clone(), oracle, cuts).solve();

    assert_eq!(found, best, "seed {seed}, cuts {cuts:?}: {instance:?}");
    if best.is_none() {
        assert_eq!(bound, Some(proof::Proven::Infeasible), "seed {seed}");
    }
    best.is_none()
}

#[test]
fn the_search_ends_at_the_best_point_when_some_columns_have_no_class() {
    let infeasible = (0..SEEDS)
        .flat_map(|seed| {
            let instance = instance::Instance::draw(seed).reclassed(seed);
            [
                families::Families::of(families::Mode::Off),
                families::Families::of(families::Mode::On),
                families::Families::of(families::Mode::On).with(cut::Family::Gomory),
            ]
            .map(|cuts| check(instance.clone(), cuts, seed))
        })
        .filter(|infeasible| *infeasible)
        .count();

    assert!(infeasible > 0, "no drawn instance was infeasible");
}

// Neither column has a class and the root vertex is fractional in both: with nothing classed to
// branch on, the node must still split a column rather than close with no bound, which would
// claim that no point meets the row although (0, 1) does.
#[test]
fn a_fractional_vertex_splits_an_integer_column_with_no_class() {
    let instance = instance::Instance::new(
        vec![(0, 1), (0, 1)],
        vec![(vec![2, 2], row::Range::AtMost(3))],
        vec![-1, -1],
        vec![(0, 0, 1)],
        vec![None, None],
    );

    check(instance, families::Families::of(families::Mode::Off), 0);
}
