// The construction and the propagation it rests on, over tiny integer programs checked against
// every point of their boxes, also with the construction's ties ordered by a later level.

mod first;
mod fixing;
pub(crate) mod instance;
mod jump;
mod paced;

use milp_core::control::work;
use milp_core::lp::propagation::activity;
use milp_core::model::{column, level};
use milp_search::heur::{self, candidate, construction};

const SEEDS: u64 = 2_000;

fn cap() -> work::Units {
    work::Units::new(1 << 20)
}

fn run(
    problem: &milp_core::model::problem::MipProblem,
    cap: work::Units,
) -> (heur::Step<Vec<candidate::Candidate>>, work::Meter) {
    let mut meter = work::Meter::default();
    let built = construction::Construction::new(problem, level::Id::new(0), vec![], vec![]).run(
        work::Weights::default(),
        cap,
        &mut meter,
    );
    (built, meter)
}

// The same rows and boxes under two levels: the drawn objective with every other cost dropped,
// so its columns tie often, then a cost read from each column's place.
fn tiered(instance: &instance::Instance) -> milp_core::model::problem::MipProblem {
    let plain = instance.problem();
    let width = plain.columns().len();
    let drawn = plain
        .objectives()
        .level(level::Id::new(0))
        .and_then(|listed| plain.objectives().objective(listed.objective()))
        .map(|objective| objective.terms().to_vec())
        .unwrap();
    let first: Vec<(column::Id, i64)> = drawn
        .into_iter()
        .filter(|(column, _)| column.slot() % 2 == 0)
        .collect();
    let then: Vec<(column::Id, i64)> = (0..width)
        .map(|slot| (column::Id::new(slot as u32), (slot as i64 * 3) % 7 - 3))
        .filter(|(_, cost)| *cost != 0)
        .collect();
    let mut built = instance.built();
    for (terms, position) in [
        (first, level::Position::Earlier),
        (then, level::Position::Last),
    ] {
        let objective = built.objective(terms).unwrap();
        built
            .level(level::Level::new(
                objective,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                position,
            ))
            .unwrap();
    }

    built.build()
}

// The construction at the first of two levels, its ties ordered by the second.
fn tied(
    problem: &milp_core::model::problem::MipProblem,
    cap: work::Units,
) -> (heur::Step<Vec<candidate::Candidate>>, work::Meter) {
    let mut meter = work::Meter::default();
    let built = construction::Construction::new(problem, level::Id::new(0), vec![], vec![])
        .then(level::Id::new(1))
        .run(work::Weights::default(), cap, &mut meter);
    (built, meter)
}

// Every candidate is whole, since every column is an integer one, and meets every box, row and
// indicator record; and on most instances that have a point it finds one.
#[test]
fn every_point_the_construction_gives_meets_the_rows_and_most_instances_get_one() {
    let (mut feasible, mut found) = (0, 0);
    for seed in 0..SEEDS {
        let instance = instance::Instance::draw(seed);
        let problem = instance.problem();
        let any = instance.points().iter().any(|point| instance.meets(point));
        let (built, _) = run(&problem, cap());
        feasible += usize::from(any);
        match built {
            heur::Step::Done(candidates) => {
                found += 1;
                assert_eq!(candidates.len(), 1, "seed {seed}");
                for candidate in candidates {
                    let candidate::Candidate::Complete(point) = candidate else {
                        panic!("seed {seed}: a candidate that is not whole");
                    };
                    assert!(
                        instance.meets(&point),
                        "seed {seed}: {point:?} breaks a row"
                    );
                }
            }
            heur::Step::Failed(_) => {}
            heur::Step::Yield => panic!("seed {seed}: the construction yielded"),
        }
    }

    assert!(found <= feasible);
    assert!(
        found * 10 >= feasible * 9,
        "found {found} of {feasible} instances with a point"
    );
}

// A smaller cap takes the same steps up to where it stops: a construction that ends within the
// smaller cap gives the same candidate and is charged the same under the larger.
#[test]
fn a_smaller_cap_takes_the_same_steps_as_a_larger_one() {
    for seed in 0..SEEDS {
        let problem = instance::Instance::draw(seed).problem();
        let (whole, charged) = run(&problem, cap());
        for units in [1_u64, 2, 3, 5, 8, 13] {
            let (built, meter) = run(&problem, work::Units::new(units));
            assert!(
                meter.spent() <= charged.spent(),
                "seed {seed} under {units}"
            );
            if let heur::Step::Done(_) = built {
                assert_eq!(built, whole, "seed {seed} under {units}");
                assert_eq!(meter, charged, "seed {seed} under {units}");
            }
        }
    }
}

// With its ties ordered by a later level, every candidate still meets every box, row and
// indicator record, most instances with a point still get one, and a smaller cap takes the same
// steps as a larger one.
#[test]
fn ties_ordered_by_a_later_level_keep_every_row_and_the_steps_of_a_smaller_cap() {
    let (mut feasible, mut found) = (0, 0);
    for seed in 0..SEEDS {
        let instance = instance::Instance::draw(seed);
        let problem = tiered(&instance);
        feasible += usize::from(instance.points().iter().any(|point| instance.meets(point)));
        let (whole, charged) = tied(&problem, cap());
        if let heur::Step::Done(candidates) = &whole {
            found += 1;
            for candidate in candidates {
                let candidate::Candidate::Complete(point) = candidate else {
                    panic!("seed {seed}: a candidate that is not whole");
                };
                assert!(instance.meets(point), "seed {seed}: {point:?} breaks a row");
            }
        }
        for units in [1_u64, 3, 8] {
            let (built, meter) = tied(&problem, work::Units::new(units));
            assert!(
                meter.spent() <= charged.spent(),
                "seed {seed} under {units}"
            );
            if let heur::Step::Done(_) = built {
                assert_eq!(built, whole, "seed {seed} under {units}");
                assert_eq!(meter, charged, "seed {seed} under {units}");
            }
        }
    }

    assert!(
        found * 10 >= feasible * 9,
        "found {found} of {feasible} instances with a point"
    );
}

// Propagation never cuts off a point that meets the rows, from the start or after fixing a
// column at that point's value, and never empties while one is left; undoing back to a mark
// gives every box as it stood.
#[test]
fn propagation_keeps_every_point_that_meets_the_rows_and_undoes_back_to_a_mark() {
    for seed in 0..SEEDS {
        let instance = instance::Instance::draw(seed);
        let problem = instance.problem();
        let points: Vec<_> = instance
            .points()
            .into_iter()
            .filter(|point| instance.meets(point))
            .collect();
        let mut activities = activity::Activities::new(&problem, &[], &[]);
        let started = activities.propagate(u64::MAX);
        if points.is_empty() {
            continue;
        }
        assert_eq!(started, activity::Verdict::Holds, "seed {seed}");
        let columns: Vec<column::Id> = problem.columns().iter().map(|(id, _)| id).collect();
        let holds = |activities: &activity::Activities<'_>,
                     point: &milp_core::space::point::Point| {
            columns.iter().all(|id| {
                let (lower, upper) = activities.range(*id).unwrap();
                let value = i128::from(point.value(*id).unwrap());
                lower <= value && value <= upper
            })
        };
        let boxes = |activities: &activity::Activities<'_>| -> Vec<(i128, i128)> {
            columns
                .iter()
                .map(|id| activities.range(*id).unwrap())
                .collect()
        };
        for point in &points {
            assert!(holds(&activities, point), "seed {seed}: {point:?} cut off");
        }
        let before = boxes(&activities);
        for point in &points {
            for id in &columns {
                let mark = activities.mark();
                let value = i128::from(point.value(*id).unwrap());
                let fixed = activities.fix(*id, value, u64::MAX);
                assert_eq!(fixed, activity::Verdict::Holds, "seed {seed}: {point:?}");
                assert!(holds(&activities, point), "seed {seed}: {point:?} cut off");
                activities.undo(mark);
                assert_eq!(boxes(&activities), before, "seed {seed}: undo");
            }
        }
    }
}
