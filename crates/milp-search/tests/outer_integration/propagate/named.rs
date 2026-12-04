use milp_core::cut::families;
use milp_core::lp::boxes;
use milp_core::lp::structure::store;
use milp_core::model::column;
use milp_core::space::shared::Shared as _;
use milp_core::space::validity;
use milp_core::testing::{enumerator, mixed};
use milp_search::conflict;
use milp_search::tree::propagate;
use milp_search::tree::settings;
use milp_simplex::{bound, row};

use super::{GRAINS, Summed, oracle, propagating, read, run, seam};

const PLUNGINGS: [settings::Plunging; 3] = [
    settings::Plunging::Rule,
    settings::Plunging::Always,
    settings::Plunging::Never,
];

// Two triangles over w1..w3 and w4..w6, each pair of a triangle covered unless b is up; y only
// with b, and y or w1 or w4. The first level, Σw + 4b, is tied at 4 between b down with two w a
// triangle and b up alone; the second, −y, is decided by the tie: only b up lets y up.
fn triangles() -> mixed::Mixed {
    let cover = |first: usize, second: usize| {
        let terms: Vec<i64> = (0..8)
            .map(|slot| i64::from(slot == first || slot == second || slot == 6))
            .collect();
        (terms, row::Range::AtLeast(1))
    };

    mixed::Mixed {
        integers: vec![(0, 1); 8],
        continuous: Vec::new(),
        rows: vec![
            cover(0, 1),
            cover(1, 2),
            cover(0, 2),
            cover(3, 4),
            cover(4, 5),
            cover(3, 5),
            (vec![0, 0, 0, 0, 0, 0, -1, 1], row::Range::AtMost(0)),
            (vec![1, 0, 0, 1, 0, 0, 0, 1], row::Range::AtLeast(1)),
        ],
        objectives: vec![vec![1, 1, 1, 1, 1, 1, 4, 0], vec![0, 0, 0, 0, 0, 0, 0, -1]],
        indicators: Vec::new(),
    }
}

// Level-one ties decide level two. From an incumbent of 4 with b down, the first level's cap in
// force, with and without b held down in the shared state where that level's cutoff holds, with
// reduced-cost fixing on, what the search learns on and off, cuts on and off, plunging by the
// rule and forced on and off, and the store read at every node, over the boxes of every level
// alone and with each level's own pass, after the row sweep and with that sweep cut off, where
// the store's readings give bounds: the answer is (4, −1) at b and y up alone, as
// enumeration says, and no bound the store shared for every level cuts a point off.
#[test]
fn a_tied_first_level_decides_the_second_with_the_store_read() {
    let mixed = triangles();
    assert_eq!(
        enumerator::Enumerator::new(&mixed).best(),
        Some(vec![4, -1])
    );
    let mut sum = Summed::default();

    for plunging in PLUNGINGS {
        for cuts in [families::Mode::On, families::Mode::Off] {
            for learnt in [conflict::Switch::On, conflict::Switch::Off] {
                for level in [propagate::Mode::AllLevels, propagate::Mode::Level] {
                    for fixed in [true, false] {
                        let run = run::Run::new(
                            mixed.clone(),
                            propagating(propagate::Switch::On, propagate::Switch::On, level),
                        )
                        .plunging(plunging)
                        .cuts(cuts)
                        .learning(learnt)
                        .started(vec![1, 1, 0, 1, 1, 0, 0, 0]);
                        for grain in GRAINS {
                            let run = run.clone().grain(grain);
                            let solved = match fixed {
                                true => run.fixing(6, 0).solve(),
                                false => run.solve(),
                            };

                            assert_eq!(
                                solved.values,
                                Some(vec![4, -1]),
                                "{plunging:?}, cuts {cuts:?}, learning {learnt:?}, {level:?}, \
                                 fixed {fixed}, grain {grain:?}"
                            );
                            read(&mixed, &solved, &mut sum);
                        }
                    }
                }
            }
        }
    }

    assert!(sum.stored > 0 && sum.given > 0, "{sum:?}");
}

// `a + a' + b = 1` with the first level `2a + 2a' + 3b` held within one of its least and the
// second `−b`: the clique of the three, a record of every level, never keeps b out, so the
// second level ends at −1, whichever propagators read it and whatever the store's pass reads.
// Each root's LP ends at a whole point, so no node is branched and the store, read, gives nothing.
#[test]
fn a_tolerant_first_level_leaves_the_second_its_tie() {
    let mixed = mixed::Mixed {
        integers: vec![(0, 1); 3],
        continuous: Vec::new(),
        rows: vec![(vec![1, 1, 1], row::Range::Equal(1))],
        objectives: vec![vec![2, 2, 3], vec![0, 0, -1]],
        indicators: Vec::new(),
    };
    let on = propagate::Switch::On;
    let off = propagate::Switch::Off;
    let mut sum = Summed::default();

    for plunging in PLUNGINGS {
        for (implications, cliques) in [(on, on), (off, on), (on, off)] {
            for level in [propagate::Mode::AllLevels, propagate::Mode::Level] {
                for started in [true, false] {
                    let run =
                        run::Run::new(mixed.clone(), propagating(implications, cliques, level))
                            .plunging(plunging)
                            .learning(conflict::Switch::On)
                            .tolerance(1);
                    for grain in GRAINS {
                        let run = run.clone().grain(grain);
                        let solved = match started {
                            true => run.started(vec![0, 0, 1]).solve(),
                            false => run.solve(),
                        };

                        assert_eq!(
                            solved.values,
                            Some(vec![3, -1]),
                            "{plunging:?}, {implications:?}, {cliques:?}, {level:?}, started \
                             {started}, grain {grain:?}"
                        );
                        read(&mixed, &solved, &mut sum);
                    }
                }
            }
        }
    }

    assert!(sum.stored > 0, "{sum:?}");
    assert_eq!(sum.given, 0, "{sum:?}");
}

// A bound the shared state already lists for the running level alone is still fixed for the rest
// of the solve when a reading proves it from a record and bounds of every level; one listed for
// every level is not listed again.
#[test]
fn a_bound_listed_for_the_level_is_still_fixed_for_every_level() {
    let wide = seam::program((0, 1));
    let wide_lp = seam::node_lp(&wide);
    let boxes = boxes::Boxes::read(&wide_lp, &[]).unwrap();
    let store = store::Pass::new(wide_lp.formulation().problem(), &boxes).run();

    let mixed = seam::program((1, 1));
    let oracle = oracle::Oracle::new(mixed.clone());
    let mut lp = seam::node_lp(&mixed);
    let mut shared = seam::shared(&mixed);
    let down = milp_core::space::change::Change::new(column::Id::new(0), bound::Side::Upper, 0);
    let at_cutoff = shared.at_cutoff();
    shared.fix(down, at_cutoff);
    let root = lp.mark();
    for _ in 0..2 {
        seam::read(
            &mut lp,
            &mut shared,
            &store,
            &oracle,
            propagate::Mode::AllLevels,
        )
        .unwrap();
        lp.undo(root).unwrap();
    }

    let listed: Vec<(milp_core::space::change::Change, validity::Reach)> = shared
        .fixings()
        .fixings()
        .iter()
        .map(|fixing| (fixing.change(), fixing.validity().reach()))
        .collect();
    assert_eq!(
        listed,
        vec![
            (down, at_cutoff.reach()),
            (down, validity::Reach::AllLevels),
            (
                milp_core::space::change::Change::new(column::Id::new(2), bound::Side::Upper, 0),
                validity::Reach::AllLevels
            ),
        ]
    );
    assert_ne!(at_cutoff.reach(), validity::Reach::AllLevels);
}
