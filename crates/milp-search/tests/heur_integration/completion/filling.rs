use std::sync::Arc;

use milp_core::control::work;
use milp_core::model::{level, problem, row, value};
use milp_core::space::{self, point};
use milp_core::testing::mixed;
use milp_search::heur::completion;
use milp_search::heur::{candidate, evaluator, improvement};

use super::oracle;
use super::{READING, SEEDS};

// Every value of the continuous columns' boxes beside the integer values given.
pub fn completions(mixed: &mixed::Mixed, integers: &[i64]) -> Vec<point::Point> {
    mixed
        .continuous
        .iter()
        .fold(vec![integers.to_vec()], |points, (lower, upper)| {
            points
                .iter()
                .flat_map(|point| {
                    (*lower..=*upper).map(move |value| {
                        let mut longer = point.clone();
                        longer.push(value);
                        longer
                    })
                })
                .collect()
        })
        .into_iter()
        .map(point::Point::new)
        .collect()
}

// The limits the levels before `level` put on their rows when held at the integer values' own
// value there, in the order the levels are held.
fn held(
    mixed: &mixed::Mixed,
    problem: &problem::MipProblem,
    level: usize,
    integers: &[i64],
) -> Vec<(row::Id, i128)> {
    mixed
        .values(integers)
        .into_iter()
        .enumerate()
        .take(level)
        .filter_map(|(place, value)| {
            let listed = problem.objectives().level(level::Id::new(place as u32))?;

            Some((listed.row()?, value - listed.offset()))
        })
        .collect()
}

// Over tiny mixed programs, at each level with the levels before it held at the integer values'
// own value, from every assignment of the integer columns, with the continuous columns given at
// zero and at their upper bounds: the completion gives the same point either way; a point it
// gives keeps the integer values, and when the assignment has any completion in the boxes that
// meets the rows it gives one, the point meets every box and row and every held limit, the
// passes' start takes it, and the evaluator accepts it whole with the assignment as its witness
// and the witness's value at every level; and under a smaller reading limit it gives that point
// or none, the point with the same entries built before reading, which count at least its values
// and stay apart from the entries read.
#[test]
fn every_completed_point_meets_its_rows_and_evaluates_to_its_witness_value() {
    let (mut completed, mut continuous, mut cut) = (0, 0, 0);
    for seed in 0..SEEDS {
        let mixed = mixed::Mixed::draw(seed);
        let Some(problem) = mixed.problem().map(Arc::new) else {
            continue;
        };
        let oracle = oracle::Oracle {
            mixed: mixed.clone(),
        };
        for place in 0..mixed.objectives.len() {
            let level = level::Id::new(place as u32);
            for integers in mixed.assignments() {
                let limited = held(&mixed, &problem, place, &integers);
                let layout = Arc::new(improvement::Layout::new(
                    Arc::clone(&problem),
                    &limited,
                    &[],
                ));
                let part = completion::Part::new(&layout);
                let completion = completion::Completion::new(&layout, &part, level, &limited);
                let witness = mixed.values(&integers).get(place).copied();
                let given = |fill: fn(&(i64, i64)) -> i64| {
                    point::Point::new(
                        integers
                            .iter()
                            .copied()
                            .chain(mixed.continuous.iter().map(fill))
                            .collect(),
                    )
                };
                let ran = completion.run(&given(|_| 0), witness, READING);
                let again = completion.run(&given(|(_, upper)| *upper), witness, READING);
                assert_eq!(
                    ran, again,
                    "seed {seed}: the given continuous values were read"
                );
                let exists = completions(&mixed, &integers)
                    .iter()
                    .any(|point| mixed.meets(point));
                let Some(point) = ran.point() else {
                    assert!(!exists, "seed {seed}: {integers:?} has a completion");
                    continue;
                };
                assert_eq!(ran.ended(), completion::Ended::Filled, "seed {seed}");
                assert!(
                    ran.prepared() >= point.values().len() as u64,
                    "seed {seed}: the values were not counted as built"
                );
                assert_eq!(
                    point.values().get(..integers.len()),
                    Some(integers.as_slice()),
                    "seed {seed}: an integer value moved"
                );
                for limit in [0, ran.touched() / 2, ran.touched()] {
                    let short = completion.run(&given(|_| 0), witness, limit);
                    match short.point() {
                        Some(filled) => {
                            assert_eq!(filled, point, "seed {seed}: limit {limit}");
                            assert_eq!(short.prepared(), ran.prepared(), "seed {seed}");
                        }
                        None => {
                            assert_eq!(short.ended(), completion::Ended::Spent, "seed {seed}");
                            cut += 1;
                        }
                    }
                }
                if !exists {
                    // Only a row of integer columns alone is broken, which the start refuses.
                    assert!(!mixed.meets(point), "seed {seed}");
                    assert!(
                        improvement::Improvement::new(Arc::clone(&layout), level, point).is_none(),
                        "seed {seed}"
                    );
                    continue;
                }
                assert!(mixed.meets(point), "seed {seed}: {point:?} breaks a row");
                assert!(
                    improvement::Improvement::new(Arc::clone(&layout), level, point).is_some(),
                    "seed {seed}: {point:?} is no start under the held limits"
                );
                let solution = evaluator::Evaluator
                    .evaluate(
                        candidate::Candidate::Complete(point.clone()),
                        &problem,
                        &space::Identity,
                        &oracle,
                        None,
                        &mut work::Meter::default(),
                    )
                    .unwrap_or_else(|_| panic!("seed {seed}: {point:?} is refused"));
                assert_eq!(solution.proof().witness(), &integers, "seed {seed}");
                assert_eq!(
                    solution.rank().levels(),
                    mixed
                        .values(&integers)
                        .into_iter()
                        .map(value::Value::from)
                        .collect::<Vec<_>>()
                        .as_slice(),
                    "seed {seed}"
                );
                completed += 1;
                if !mixed.continuous.is_empty() {
                    continuous += 1;
                }
            }
        }
    }

    assert!(completed > 10_000, "only {completed} points completed");
    assert!(
        continuous > 5_000,
        "only {continuous} with continuous columns"
    );
    assert!(cut > 1_000, "only {cut} runs cut short");
}
