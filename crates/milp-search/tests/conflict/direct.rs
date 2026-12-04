use milp_core::cut::conflict;
use milp_core::cut::{pool, record};
use milp_core::lp::objective;
use milp_core::model::level;
use milp_core::space::validity;
use milp_core::testing::rng;
use milp_search::conflict as search_conflict;
use milp_simplex::{outcome, solve};

use crate::cutoff;

fn learning(objective: search_conflict::Switch) -> search_conflict::Settings {
    search_conflict::Settings {
        proofs: search_conflict::Switch::On,
        objective,
        children: search_conflict::Children::Read,
        levels: search_conflict::Levels::Every,
        ..search_conflict::Settings::default()
    }
}

// An LP stopped at a cutoff well below its optimum, read by the analyser as the search reads a
// node's: the row it keeps is of the cutoff's level alone, whether that level is the last or an
// earlier one, and the pool drops it at the next level's hold; every point, anywhere, that
// meets the rows and costs at most the cutoff meets it, a point at the cutoff itself included;
// and some point of the rows just above the cutoff breaks it, so it is no row of every level.
#[test]
fn a_cutoff_proof_is_a_row_of_its_level_that_keeps_every_point_within_the_cutoff() {
    let (mut proofs, mut within, mut at, mut above) = (0, 0, 0, 0);
    for seed in 0..400 {
        let drawn = cutoff::Cutoff::draw(seed);
        let Some(bound) = drawn.bound() else {
            continue;
        };
        for below in [8, 5, 3, 1] {
            let cutoff = i64::try_from(bound).unwrap() - below;
            let mut lp = drawn.lp();
            let stopped = matches!(
                lp.engine_mut().solve(solve::Request {
                    budget: solve::Budget {
                        pivots: solve::Pivots::new(1_000),
                    },
                    cutoff: Some(cutoff),
                    bound: solve::Bound::Asked,
                }),
                Ok(outcome::Outcome::Cutoff(_))
            );
            if !stopped {
                continue;
            }
            let first = level::Id::new(0);
            let position = match seed % 2 {
                0 => level::Position::Earlier,
                _ => level::Position::Last,
            };
            let objective = lp.formulation().objective(first).unwrap().id();
            let listed = lp
                .engine()
                .multipliers()
                .map(|(binding, listed)| (binding, listed.to_vec()));
            let mut analyzer = search_conflict::Analyzer::new(
                learning(search_conflict::Switch::Off),
                first,
                level::View::new(first, position).at_cutoff(),
                objective::Certified::Yes,
                search_conflict::Stating::Unstated,
            );
            analyzer.proved(&lp, listed.clone(), Some((objective, cutoff)));
            assert!(analyzer.take_analysed() > 0, "seed {seed}");
            let mut unread = search_conflict::Analyzer::new(
                learning(search_conflict::Switch::Off),
                first,
                level::View::new(first, position).at_cutoff(),
                objective::Certified::No,
                search_conflict::Stating::Unstated,
            );
            unread.proved(&lp, listed, Some((objective, cutoff)));
            assert!(unread.take().is_empty(), "seed {seed}");

            let learned = analyzer.take();
            let Some(row) = learned.first().map(|learned| learned.row().clone()) else {
                continue;
            };
            proofs += 1;
            let model = lp.engine().model();
            let mut store = pool::CutPool::new();
            record::Record::start();
            let taken = store.learn(
                learned,
                &conflict::Caps::default(),
                conflict::Shape::new(1, u64::from(model.columns()), u64::from(model.columns())),
                &[],
            );
            let committed = record::Record::conflicts();
            let _ = record::Record::take();
            assert_eq!((taken, committed.len()), (1, 1), "seed {seed}");
            assert_eq!(
                committed.first().unwrap().validity().reach(),
                validity::Reach::Level(first),
                "seed {seed}"
            );
            assert!(matches!(
                committed.first().unwrap().proof(),
                pool::Proof::Cutoff { level, bound, .. } if *level == first && *bound == cutoff
            ));
            assert!(store.drop_level(first).is_empty());
            assert_eq!(store.learned(), 1);
            assert!(store.drop_level(level::Id::new(1)).is_empty());
            assert_eq!(store.learned(), 0, "seed {seed}");

            let mut rng = rng::Rng::new(seed, 0x0C07);
            for draw in 0..40_000 {
                // Half the points anywhere near the boxes, half inside them, where every point of
                // the rows costs more than the cutoff.
                let point: Vec<i64> = (0..cutoff::Cutoff::COLUMNS)
                    .map(|_| match draw % 2 {
                        0 => rng.range(0, 8) as i64 - 3,
                        _ => rng.range(0, 3) as i64,
                    })
                    .collect();
                let activity: i128 = row
                    .terms()
                    .iter()
                    .map(|(id, a)| i128::from(*a) * i128::from(*point.get(id.slot()).unwrap()))
                    .sum();
                let met = activity >= i128::from(row.lower());
                if drawn.within(&point, cutoff) {
                    within += 1;
                    at += u64::from(!drawn.within(&point, cutoff - 1));
                    assert!(met, "seed {seed}: {point:?} breaks {row:?}");
                } else if drawn.within(&point, i64::MAX)
                    && point.iter().all(|x| (0..=3).contains(x))
                {
                    // The boxes miss the row, so a point of them that meets the rows breaks it.
                    assert!(!met, "seed {seed}: {point:?} of the boxes meets {row:?}");
                    above += 1;
                }
            }
        }
    }

    assert!(proofs > 20, "{proofs} proofs");
    assert!(proofs > 100, "{proofs} proofs");
    assert!(
        within > 20 && at > 0 && above > 100,
        "{within}, {at}, {above}"
    );
}
