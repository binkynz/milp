// The weighted-violation repair over small covering programs of two levels with opening columns,
// a row of mixed signs and an indicator record, from every column at its lower bound and from
// points that break rows.

use std::sync::Arc;

use milp_core::model::{level, problem};
use milp_core::space::point;
use milp_search::heur::breakout::{self, frame};
use milp_search::heur::candidate;
use milp_search::heur::coverdrop;
use milp_search::heur::improvement;
use milp_simplex::row;

use super::opendrop::facility;

const SEEDS: u64 = 2_000;
const CAP: u64 = 100_000;

// Every facility program, with the start it draws under each rotation, met or not.
fn programs() -> Vec<(u64, Arc<problem::MipProblem>, Vec<point::Point>)> {
    (0..SEEDS)
        .filter_map(|seed| {
            let drawn = facility::Facility::draw(seed);
            let problem = Arc::new(drawn.problem()?);
            let starts = (0..3)
                .filter_map(|rotation| drawn.start(rotation))
                .collect();
            Some((seed, problem, starts))
        })
        .collect()
}

// The point meets every box, row and indicator record of the problem.
fn meets(problem: &problem::MipProblem, point: &point::Point) -> bool {
    let value = |column: milp_core::model::column::Id| i128::from(point.value(column).unwrap_or(0));
    let boxes = point.values().len() == problem.columns().len()
        && problem.columns().iter().all(|(id, listed)| {
            let at = value(id);
            i128::from(listed.bounds().lower()) <= at && at <= i128::from(listed.bounds().upper())
        });
    let rows = problem.rows().iter().all(|(_, row)| {
        let activity: i128 = row
            .terms()
            .iter()
            .map(|(column, a)| i128::from(*a) * value(*column))
            .sum();
        match row.range() {
            row::Range::AtMost(upper) => activity <= i128::from(upper),
            row::Range::AtLeast(lower) => activity >= i128::from(lower),
            row::Range::Equal(at) => activity == i128::from(at),
            row::Range::Between(between) => {
                i128::from(between.lower()) <= activity && activity <= i128::from(between.upper())
            }
        }
    });
    let records = problem
        .indicators()
        .records()
        .iter()
        .all(|record| value(record.literal()) < 1 || value(record.forced()) <= 0);

    boxes && rows && records
}

fn frame(problem: &Arc<problem::MipProblem>) -> Arc<frame::Frame> {
    Arc::new(frame::Frame::new(
        Arc::new(improvement::Layout::new(Arc::clone(problem), &[], &[])),
        coverdrop::CoverDrop::openers(problem, &[]),
    ))
}

// The repair from every column at its lower bound, or from the start given with its first gated
// column raised by one, which may break a cover row's upper side, a gating row or the mixed row.
fn repair(
    problem: &Arc<problem::MipProblem>,
    level: level::Id,
    start: Option<&point::Point>,
) -> Option<breakout::Breakout> {
    match start {
        None => breakout::Breakout::lowest(frame(problem), level, CAP),
        Some(point) => {
            let mut values = point.values().to_vec();
            let openers = coverdrop::CoverDrop::openers(problem, &[]).openers().len();
            if let Some(value) = values.get_mut(openers) {
                *value += 1;
            }
            breakout::Breakout::new(frame(problem), level, &point::Point::new(values), CAP, None)
        }
    }
}

// What a run hands out and how it ends, with the entries read after each call, under calls each
// allowed `step` more entries than the last read.
fn run(mut repair: breakout::Breakout, step: u64) -> (Vec<breakout::Ended>, u64) {
    let mut seen = Vec::new();
    loop {
        let limit = repair.touched().saturating_add(step);
        match repair.advance(limit) {
            breakout::Ended::Paused => continue,
            breakout::Ended::Exhausted => {
                seen.push(breakout::Ended::Exhausted);
                break;
            }
            handed @ breakout::Ended::Found(_) => seen.push(handed),
            built @ breakout::Ended::Built(_) => {
                seen.push(built);
                break;
            }
        }
    }

    (seen, repair.touched())
}

fn whole(candidate: &candidate::Candidate) -> &point::Point {
    match candidate {
        candidate::Candidate::Complete(point) => point,
        _ => panic!("a point that is not whole"),
    }
}

// Every start: each level's repair from the lower bounds and from each broken start.
fn arms() -> Vec<(
    u64,
    Arc<problem::MipProblem>,
    level::Id,
    Option<point::Point>,
)> {
    programs()
        .into_iter()
        .flat_map(|(seed, problem, starts)| {
            [0, 1].into_iter().flat_map(move |level| {
                let problem = Arc::clone(&problem);
                std::iter::once(None)
                    .chain(starts.clone().into_iter().map(Some))
                    .map(move |start| (seed, Arc::clone(&problem), level::Id::new(level), start))
            })
        })
        .collect()
}

// Every point the repair hands out meets every box, row and indicator record, the close-down's
// point is no higher at the level than the first, and on many programs there is one.
#[test]
fn every_point_the_repair_hands_out_meets_the_rows() {
    let mut found = 0;
    for (seed, problem, level, start) in arms() {
        let Some(repair) = repair(&problem, level, start.as_ref()) else {
            continue;
        };
        let (seen, _) = run(repair, u64::MAX / 2);
        let objective = |point: &point::Point| -> i128 {
            let objectives = problem.objectives();
            let listed = objectives.level(level).unwrap().objective();
            objectives
                .objective(listed)
                .unwrap()
                .terms()
                .iter()
                .map(|(column, cost)| i128::from(*cost) * i128::from(point.value(*column).unwrap()))
                .sum()
        };
        let points: Vec<&point::Point> = seen
            .iter()
            .filter_map(|ended| match ended {
                breakout::Ended::Found(candidate) | breakout::Ended::Built(candidate) => {
                    Some(whole(candidate))
                }
                breakout::Ended::Paused | breakout::Ended::Exhausted => None,
            })
            .collect();
        for point in &points {
            assert!(
                meets(&problem, point),
                "seed {seed} level {level:?} start {start:?}"
            );
        }
        if let [first, .., last] = points.as_slice() {
            assert!(
                objective(last) <= objective(first),
                "seed {seed} level {level:?} start {start:?}"
            );
        }
        found += usize::from(!points.is_empty());
    }
    assert!(found > 1_000, "{found}");
}

// A run in calls of one entry each, or of 97, hands out the same points and reads the same
// entries as one call.
#[test]
fn a_run_in_small_steps_takes_the_same_actions_as_one_call() {
    for (seed, problem, level, start) in arms().into_iter().step_by(7) {
        let Some(once) = repair(&problem, level, start.as_ref()) else {
            continue;
        };
        let whole = run(once, u64::MAX / 2);
        for step in [1, 97] {
            let Some(stepped) = repair(&problem, level, start.as_ref()) else {
                continue;
            };
            assert_eq!(
                run(stepped, step),
                whole,
                "seed {seed} level {level:?} step {step}"
            );
        }
    }
}
