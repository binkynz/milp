use milp_core::testing::{enumerator, mixed};
use milp_search::tree::propagate;

use super::{GRAINS, SEEDS, Summed, propagating, read, run};

// The store left for a level's tree is the one its begin would build, read from the same rows
// over the same boxes, only where the tree opens with a node left: every answer is the
// enumeration's under both modes and both grains, every bound shared for every level holds,
// its readings still give bounds and close nodes, and it reads no more rows than the builds at
// every level's begin, since a level that settles at its root reads none.
#[test]
fn the_store_left_for_the_tree_answers_as_enumeration_and_reads_no_more_rows() {
    let mut begun = Summed::default();
    let mut treed = Summed::default();
    for seed in 0..SEEDS {
        let mixed = mixed::Mixed::draw(seed);
        let best = enumerator::Enumerator::new(&mixed).best();
        for level in [propagate::Mode::AllLevels, propagate::Mode::Level] {
            for grain in GRAINS {
                for (built, sum) in [
                    (propagate::Build::Begin, &mut begun),
                    (propagate::Build::Tree, &mut treed),
                ] {
                    let solved = run::Run::new(
                        mixed.clone(),
                        propagate::Settings {
                            build: built,
                            ..propagating(propagate::Switch::On, propagate::Switch::On, level)
                        },
                    )
                    .grain(grain)
                    .solve();

                    assert_eq!(
                        solved.values, best,
                        "seed {seed}, {level:?}, {built:?}, grain {grain:?}: {mixed:?}"
                    );
                    read(&mixed, &solved, sum);
                }
            }
        }
    }

    assert!(
        treed.given > 0 && treed.emptied > 0 && treed.stored <= begun.stored,
        "{begun:?} {treed:?}"
    );
}
