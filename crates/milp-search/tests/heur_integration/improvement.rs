// The improvement over tiny integer programs, started from every point of their boxes that meets
// the rows and checked against all of them.

use std::sync::Arc;

use milp_core::model::level;
use milp_core::space::point;
use milp_search::heur::candidate;
use milp_search::heur::improvement;

use super::construction::instance;

const SEEDS: u64 = 2_000;

fn value(problem: &milp_core::model::problem::MipProblem, point: &point::Point) -> i128 {
    problem
        .objectives()
        .objective(
            problem
                .objectives()
                .level(level::Id::new(0))
                .unwrap()
                .objective(),
        )
        .unwrap()
        .terms()
        .iter()
        .map(|(column, cost)| i128::from(*cost) * i128::from(point.value(*column).unwrap()))
        .sum()
}

// None for a start whose indicator literal at one leaves its column below zero, which the
// instance allows and the improvement, which reads a record as forcing its column to zero, does
// not.
fn start(
    problem: &Arc<milp_core::model::problem::MipProblem>,
    point: &point::Point,
) -> Option<improvement::Improvement> {
    let layout = Arc::new(improvement::Layout::new(Arc::clone(problem), &[], &[]));
    improvement::Improvement::new(layout, level::Id::new(0), point)
}

fn whole(candidate: candidate::Candidate) -> point::Point {
    match candidate {
        candidate::Candidate::Complete(point) => point,
        _ => panic!("a point that is not whole"),
    }
}

// From every point that meets the rows: each point taken meets every box, row and indicator
// record and is strictly better than the one before it, the run ends, and on some instances it
// improves the start.
#[test]
fn every_point_the_improvement_gives_meets_the_rows_and_is_better_than_the_last() {
    let mut improved = 0;
    for seed in 0..SEEDS {
        let instance = instance::Instance::draw(seed);
        let problem = Arc::new(instance.problem());
        for point in instance
            .points()
            .into_iter()
            .filter(|point| instance.meets(point))
        {
            let Some(mut running) = start(&problem, &point) else {
                continue;
            };
            let mut last = value(&problem, &point);
            loop {
                let stride = running.advance(
                    running.touched().saturating_add(64),
                    improvement::Until::Limit,
                );
                if let Some(candidate) = running.take() {
                    let taken = whole(candidate);
                    assert!(
                        instance.meets(&taken),
                        "seed {seed}: {taken:?} breaks a row"
                    );
                    let now = value(&problem, &taken);
                    assert!(now < last, "seed {seed}: {taken:?} is no better");
                    last = now;
                    improved += 1;
                }
                if stride == improvement::Stride::Exhausted {
                    break;
                }
            }
        }
    }

    assert!(improved > 0);
}

// A smaller limit takes the same tries up to where it stops: a run in steps of a few entries
// reads what one call does and ends at the same point, and so does one that also stops at every
// try it keeps, each stop handing a point back.
#[test]
fn a_run_in_small_steps_takes_the_same_tries_as_one_call() {
    for seed in 0..SEEDS {
        let instance = instance::Instance::draw(seed);
        let problem = Arc::new(instance.problem());
        for point in instance
            .points()
            .into_iter()
            .filter(|point| instance.meets(point))
        {
            let Some(mut once) = start(&problem, &point) else {
                continue;
            };
            assert_eq!(
                once.advance(u64::MAX, improvement::Until::Limit),
                improvement::Stride::Exhausted
            );
            let ended = once.take().map(whole);
            for (step, until) in [1_u64, 3, 8]
                .map(|step| (step, improvement::Until::Limit))
                .into_iter()
                .chain([1_u64, 8, u64::MAX].map(|step| (step, improvement::Until::Kept)))
            {
                let mut stepped = start(&problem, &point).unwrap();
                let mut last = None;
                loop {
                    let stride = stepped.advance(stepped.touched().saturating_add(step), until);
                    let taken = stepped.take();
                    assert!(
                        stride != improvement::Stride::Kept || taken.is_some(),
                        "seed {seed}: a stop at a kept try with no point"
                    );
                    if let Some(candidate) = taken {
                        last = Some(whole(candidate));
                    }
                    if stride == improvement::Stride::Exhausted {
                        break;
                    }
                }
                assert_eq!(last, ended, "seed {seed} in steps of {step} ({until:?})");
                assert_eq!(
                    stepped.touched(),
                    once.touched(),
                    "seed {seed} in steps of {step} ({until:?})"
                );
            }
        }
    }
}
