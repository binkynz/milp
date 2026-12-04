// The drop move over small covering programs of two levels with opening columns, a row of mixed
// signs and an indicator record, from starts that meet their rows.

pub(crate) mod facility;

use std::sync::Arc;

use milp_core::model::{level, problem};
use milp_core::space::point;
use milp_search::heur::{candidate, coverdrop, improvement, opendrop};
use milp_simplex::row;

const SEEDS: u64 = 2_000;

// Every facility program, with every start that meets its rows, boxes and record.
fn programs() -> Vec<(u64, Arc<problem::MipProblem>, point::Point)> {
    (0..SEEDS)
        .filter_map(|seed| {
            let drawn = facility::Facility::draw(seed);
            Some((seed, drawn.clone(), Arc::new(drawn.problem()?)))
        })
        .flat_map(|(seed, drawn, problem)| {
            (0..3)
                .filter_map(|rotation| drawn.start(rotation))
                .filter(|point| meets(&problem, point))
                .map(|point| (seed, Arc::clone(&problem), point))
                .collect::<Vec<_>>()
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

// The point's value at the level.
fn value(problem: &problem::MipProblem, level: level::Id, point: &point::Point) -> i128 {
    let objectives = problem.objectives();
    let objective = objectives.level(level).unwrap().objective();
    objectives
        .objective(objective)
        .unwrap()
        .terms()
        .iter()
        .map(|(column, cost)| i128::from(*cost) * i128::from(point.value(*column).unwrap()))
        .sum()
}

fn run(
    problem: &Arc<problem::MipProblem>,
    level: level::Id,
    keep: opendrop::Keep,
    limit: u64,
    point: &point::Point,
) -> opendrop::Ran {
    let layout = improvement::Layout::new(Arc::clone(problem), &[], &[]);
    let openers = coverdrop::CoverDrop::openers(problem, &[]);
    let drop = opendrop::OpenDrop {
        limit,
        dense: 256,
        keep,
    };

    drop.run(&layout, level, &openers, point)
}

fn whole(candidate: &candidate::Candidate) -> point::Point {
    match candidate {
        candidate::Candidate::Complete(point) => point.clone(),
        _ => panic!("a point that is not whole"),
    }
}

// Each level, under each rule for keeping a drop.
fn arms() -> Vec<(level::Id, opendrop::Keep)> {
    [0, 1]
        .into_iter()
        .flat_map(|level| {
            [opendrop::Keep::Own, opendrop::Keep::Lexicographic]
                .map(|keep| (level::Id::new(level), keep))
        })
        .collect()
}

// From every start, at each level and under each rule: the point handed out, if any, meets every
// box, row and indicator record and is strictly lower at the level than the start, and on some
// programs there is one.
#[test]
fn every_point_the_pass_hands_out_meets_the_rows_and_is_lower_at_the_level() {
    let mut lowered = 0;
    for (seed, problem, point) in programs() {
        for (level, keep) in arms() {
            let ran = run(&problem, level, keep, u64::MAX, &point);
            assert_eq!(ran.ended(), opendrop::Ended::Settled, "seed {seed}");
            let Some(candidate) = ran.candidate() else {
                continue;
            };
            let found = whole(candidate);
            assert!(
                meets(&problem, &found),
                "seed {seed}: {found:?} breaks a row"
            );
            assert!(
                value(&problem, level, &found) < value(&problem, level, &point),
                "seed {seed}: {found:?} is not lower at {level:?}"
            );
            lowered += 1;
        }
    }
    eprintln!("lowered {lowered} starts");

    assert!(lowered > 0);
}

// A smaller limit takes the same steps up to where it stops: its kept drops begin the larger
// limit's, it tries no more, and a run the limit did not stop is the larger limit's whole; a
// point a stopped run hands out meets the rows and is lower at the level too.
#[test]
fn a_smaller_limit_takes_the_same_steps_up_to_where_it_stops() {
    let mut stopped = 0;
    for (seed, problem, point) in programs() {
        for (level, keep) in arms() {
            let whole_run = run(&problem, level, keep, u64::MAX, &point);
            let mut limits: Vec<u64> = (0..=whole_run.touched())
                .step_by(whole_run.touched().div_ceil(12).max(1) as usize)
                .collect();
            limits.push(whole_run.touched());
            let mut before: Option<opendrop::Ran> = None;
            for limit in limits {
                let ran = run(&problem, level, keep, limit, &point);
                assert!(
                    whole_run.drops().starts_with(ran.drops()),
                    "seed {seed} limit {limit}"
                );
                assert!(
                    ran.tried() <= whole_run.tried(),
                    "seed {seed} limit {limit}"
                );
                if let Some(smaller) = before.as_ref() {
                    assert!(
                        ran.drops().starts_with(smaller.drops()),
                        "seed {seed} limit {limit}"
                    );
                    assert!(smaller.tried() <= ran.tried(), "seed {seed} limit {limit}");
                }
                match ran.ended() {
                    opendrop::Ended::Settled => {
                        assert_eq!(ran, whole_run, "seed {seed} limit {limit}")
                    }
                    opendrop::Ended::Capped => {
                        assert!(ran.touched() >= limit, "seed {seed} limit {limit}");
                        stopped += 1;
                    }
                }
                if let Some(candidate) = ran.candidate() {
                    let found = whole(candidate);
                    assert!(
                        meets(&problem, &found),
                        "seed {seed}: {found:?} breaks a row"
                    );
                    assert!(value(&problem, level, &found) < value(&problem, level, &point));
                }
                before = Some(ran);
            }
        }
    }

    assert!(stopped > 0);
}

// From the point a run ends at, which no drop of one opening column lowers further, a second run
// hands out nothing and keeps no drop.
#[test]
fn a_locally_optimal_incumbent_gives_no_candidate() {
    let mut ended_at = 0;
    for (seed, problem, point) in programs() {
        for (level, keep) in arms() {
            let first = run(&problem, level, keep, u64::MAX, &point);
            let Some(candidate) = first.candidate() else {
                continue;
            };
            let again = run(&problem, level, keep, u64::MAX, &whole(candidate));
            assert!(again.candidate().is_none(), "seed {seed} at {level:?}");
            assert!(again.drops().is_empty(), "seed {seed} at {level:?}");
            ended_at += 1;
        }
    }

    assert!(ended_at > 0);
}
