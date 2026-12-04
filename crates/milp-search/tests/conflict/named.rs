use std::sync::Arc;

use milp_core::cut::families;
use milp_core::cut::pool;
use milp_core::lp::{formulation, objective};
use milp_core::model::level;
use milp_core::space::validity;
use milp_core::testing::{enumerator, mixed};
use milp_search::conflict;
use milp_search::tree::settings;
use milp_simplex::row;

use crate::run;

const PLUNGINGS: [settings::Plunging; 3] = [
    settings::Plunging::Rule,
    settings::Plunging::Always,
    settings::Plunging::Never,
];

fn learning(objective: conflict::Switch) -> conflict::Settings {
    conflict::Settings {
        proofs: conflict::Switch::On,
        objective,
        children: conflict::Children::Read,
        levels: conflict::Levels::Every,
        ..conflict::Settings::default()
    }
}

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
// force and b held down in the shared state where that level's cutoff holds, with reduced-cost
// fixing and what the search learns on, plunging by the rule and forced on and off: the answer
// is (4, −1) at b and y up alone, as enumeration says; no row of the first level is left after
// its hold; and no row of every level, learned or left, cuts that point off.
#[test]
fn a_tied_first_level_decides_the_second_whatever_was_learned() {
    let mixed = triangles();
    let answer = vec![0, 0, 0, 0, 0, 0, 1, 1];
    assert_eq!(
        enumerator::Enumerator::new(&mixed).best(),
        Some(vec![4, -1])
    );

    for plunging in PLUNGINGS {
        for cuts in [families::Mode::On, families::Mode::Off] {
            for objective in [conflict::Switch::On, conflict::Switch::Off] {
                for fixed in [true, false] {
                    let run = run::Run::new(mixed.clone(), plunging, cuts)
                        .learning(learning(objective))
                        .started(vec![1, 1, 0, 1, 1, 0, 0, 0]);
                    let solved = match fixed {
                        true => run.fixing(6, 0).solve(),
                        false => run.solve(),
                    };
                    let at = format!("{plunging:?}, cuts {cuts:?}, {objective:?}, fixed {fixed}");

                    assert_eq!(solved.values, Some(vec![4, -1]), "{at}");
                    assert_eq!(solved.point.as_ref(), Some(&answer), "{at}");
                    let kept = solved.holds.iter().flatten();
                    for learned in solved
                        .learnt
                        .iter()
                        .map(|learnt| &learnt.conflict)
                        .chain(kept)
                    {
                        if learned.validity().reach() != validity::Reach::AllLevels {
                            continue;
                        }
                        let activity: i64 = learned
                            .row()
                            .terms()
                            .iter()
                            .map(|(id, a)| a * answer.get(id.slot()).unwrap())
                            .sum();
                        assert!(activity >= learned.row().lower(), "{at}: {learned:?}");
                    }
                    for (place, left) in solved.holds.iter().enumerate() {
                        assert!(
                            left.iter().all(|kept| kept
                                .validity()
                                .reach()
                                .holds_at(level::Id::new(place as u32))),
                            "{at}: {left:?}"
                        );
                    }
                }
            }
        }
    }
}

// An earlier level that costs a continuous column sitting in a row with a coefficient of two:
// its grid is not certified, so nothing is learned from a cutoff there and its objective is not
// read against one, while the level after it, over integer columns, is read; and the answer is
// the one the search gives with nothing learned.
#[test]
fn a_level_with_an_uncertified_grid_learns_nothing_from_its_cutoff() {
    let mixed = mixed::Mixed {
        integers: vec![(0, 3), (0, 3), (0, 1)],
        continuous: vec![(0, 4)],
        rows: vec![
            (vec![1, 0, 0, 2], row::Range::AtLeast(3)),
            (vec![1, 1, 1, 0], row::Range::AtLeast(2)),
            (vec![0, 1, -2, 0], row::Range::AtMost(1)),
        ],
        objectives: vec![vec![0, 1, 1, 1], vec![1, 1, 0, 0]],
        indicators: Vec::new(),
    };
    let formulation = formulation::Formulation::new(Arc::new(mixed.problem().unwrap())).unwrap();
    let certified = |slot: u32| {
        formulation
            .objective(level::Id::new(slot))
            .unwrap()
            .certified()
    };
    assert_eq!(certified(0), objective::Certified::No);
    assert_eq!(certified(1), objective::Certified::Yes);

    for plunging in PLUNGINGS {
        let run =
            run::Run::new(mixed.clone(), plunging, families::Mode::On).started(vec![3, 3, 1, 4]);
        let plain = run.clone().learning(conflict::Settings::default()).solve();
        let learned = run.learning(learning(conflict::Switch::On)).solve();

        assert_eq!(learned.values, plain.values, "{plunging:?}");
        assert!(plain.values.is_some());
        assert_eq!(learned.objective.first(), Some(&0), "{plunging:?}");
        assert!(learned.objective.last() > Some(&0), "{plunging:?}");
        assert!(
            learned.learnt.iter().all(|learnt| !matches!(
                learnt.conflict.proof(),
                pool::Proof::Cutoff { level, .. } if level.slot() == 0
            )),
            "{plunging:?}: {:?}",
            learned.learnt
        );
    }
}

// A program whose rows no point meets: the root LP's certificate is learned as a row of every
// level that the program's own boxes miss, which is the proof that it has no point, and the
// solve ends with none, as enumeration does.
#[test]
fn an_infeasible_programs_certificate_is_a_row_its_boxes_miss() {
    let mixed = mixed::Mixed {
        integers: vec![(0, 2), (0, 2), (0, 1)],
        continuous: Vec::new(),
        rows: vec![
            (vec![1, 1, 0], row::Range::AtLeast(3)),
            (vec![1, 1, 1], row::Range::AtMost(2)),
            (vec![0, 1, 1], row::Range::AtLeast(1)),
        ],
        objectives: vec![vec![1, 2, 1]],
        indicators: Vec::new(),
    };
    assert_eq!(enumerator::Enumerator::new(&mixed).best(), None);

    for plunging in PLUNGINGS {
        let solved = run::Run::new(mixed.clone(), plunging, families::Mode::On).solve();

        assert_eq!(solved.values, None);
        assert!(!solved.learnt.is_empty(), "{plunging:?}");
        for learnt in &solved.learnt {
            assert_eq!(
                learnt.conflict.validity().reach(),
                validity::Reach::AllLevels
            );
            assert!(matches!(
                learnt.conflict.proof(),
                pool::Proof::Farkas { cap: None, .. }
            ));
            let most: i64 = learnt
                .conflict
                .row()
                .terms()
                .iter()
                .map(|(id, a)| {
                    let (lower, upper) = *mixed.integers.get(id.slot()).unwrap();
                    (a * lower).max(a * upper)
                })
                .sum();
            assert!(most < learnt.conflict.row().lower(), "{learnt:?}");
        }
    }
}
