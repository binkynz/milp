// The open-and-close move over small covering programs with opening columns, and over the
// construction's tiny integer programs, started from points that meet their rows.

pub(crate) mod facility;
use std::sync::Arc;

use milp_core::model::{level, problem};
use milp_core::space::point;
use milp_core::testing::rng;
use milp_search::heur::{candidate, coverdrop, improvement};

use super::construction::instance;

const SEEDS: u64 = 2_000;

fn start(
    problem: &Arc<problem::MipProblem>,
    point: &point::Point,
    steer: Option<&point::Relaxed>,
) -> Option<coverdrop::CoverDrop> {
    coverdrop::CoverDrop::new(
        Arc::new(improvement::Layout::new(Arc::clone(problem), &[], &[])),
        level::Id::new(0),
        coverdrop::CoverDrop::openers(problem, &[]),
        point,
        steer,
    )
}

fn whole(candidate: candidate::Candidate) -> point::Point {
    match candidate {
        candidate::Candidate::Complete(point) => point,
        _ => panic!("a point that is not whole"),
    }
}

// A steering point drawn from the seed, of the problem's width, or none on every third seed.
fn steer(seed: u64, width: usize) -> Option<point::Relaxed> {
    let mut rng = rng::Rng::new(seed, 0x57EE);
    (!seed.is_multiple_of(3)).then(|| point::Relaxed::new((0..width).map(|_| rng.unit()).collect()))
}

// The point the improvement ends at from the start.
fn polished(problem: &Arc<problem::MipProblem>, point: &point::Point) -> point::Point {
    let layout = Arc::new(improvement::Layout::new(Arc::clone(problem), &[], &[]));
    let mut improving = improvement::Improvement::new(layout, level::Id::new(0), point).unwrap();
    assert_eq!(
        improving.advance(u64::MAX, improvement::Until::Limit),
        improvement::Stride::Exhausted
    );

    improving.take().map(whole).unwrap_or(point.clone())
}

// Every facility program with a start, under each rotation of the start's assignment, and the
// point the improvement ends at from each, which has openers closed.
fn facilities() -> Vec<(
    u64,
    facility::Facility,
    Arc<problem::MipProblem>,
    point::Point,
)> {
    (0..SEEDS)
        .filter_map(|seed| {
            let drawn = facility::Facility::draw(seed);
            let problem = Arc::new(drawn.problem()?);
            Some((seed, drawn, problem))
        })
        .flat_map(|(seed, drawn, problem)| {
            (0..3).flat_map(move |rotation| {
                let point = drawn.start(rotation);
                let ended = point.as_ref().map(|point| polished(&problem, point));
                [point, ended]
                    .into_iter()
                    .flatten()
                    .map(|point| (seed, drawn.clone(), Arc::clone(&problem), point))
                    .collect::<Vec<_>>()
            })
        })
        .collect()
}

// Runs to the end in steps of the given size, checking each point taken against `meets` and the
// one before it; the last point taken.
fn run(
    mut running: coverdrop::CoverDrop,
    step: u64,
    from: i128,
    meets: &dyn Fn(&point::Point) -> bool,
    value: &dyn Fn(&point::Point) -> i128,
) -> Option<point::Point> {
    let mut last = from;
    let mut taken = None;
    loop {
        let stride = running.advance(
            running.touched().saturating_add(step),
            improvement::Until::Limit,
        );
        if let Some(candidate) = running.take() {
            let point = whole(candidate);
            assert!(meets(&point), "{point:?} breaks a row");
            let now = value(&point);
            assert!(now < last, "{point:?} is no better");
            last = now;
            taken = Some(point);
        }
        if stride == improvement::Stride::Exhausted {
            return taken;
        }
    }
}

// From every start: each point taken meets every box, row and indicator record and is strictly
// better than the one before it, the run ends, and on some facility programs it improves the
// start.
#[test]
fn every_point_the_move_gives_meets_the_rows_and_is_better_than_the_last() {
    let mut improved = 0;
    for (seed, drawn, problem, point) in facilities() {
        let steering = steer(seed, drawn.width());
        let running = start(&problem, &point, steering.as_ref()).unwrap();
        let ended = run(
            running,
            64,
            drawn.value(&point),
            &|point| drawn.meets(point),
            &|point| drawn.value(point),
        );
        improved += usize::from(ended.is_some());
    }
    eprintln!("improved {improved} facility starts");
    for seed in 0..SEEDS {
        let instance = instance::Instance::draw(seed);
        let problem = Arc::new(instance.problem());
        for point in instance
            .points()
            .into_iter()
            .filter(|point| instance.meets(point))
        {
            let Some(running) = start(&problem, &point, None) else {
                continue;
            };
            let value = |point: &point::Point| -> i128 {
                let costs = problem
                    .objectives()
                    .objective(
                        problem
                            .objectives()
                            .level(level::Id::new(0))
                            .unwrap()
                            .objective(),
                    )
                    .unwrap();
                costs
                    .terms()
                    .iter()
                    .map(|(column, cost)| {
                        i128::from(*cost) * i128::from(point.value(*column).unwrap())
                    })
                    .sum()
            };
            run(
                running,
                64,
                value(&point),
                &|point| instance.meets(point),
                &value,
            );
        }
    }

    assert!(improved > 0);
}

// A smaller limit takes the same steps up to where it stops: a run in steps of a few entries
// reads what one call does and ends at the same point, and so does one that also stops at every
// move it keeps, each stop handing a point back.
#[test]
fn a_run_in_small_steps_takes_the_same_steps_as_one_call() {
    for (seed, drawn, problem, point) in facilities() {
        let steering = steer(seed, drawn.width());
        let mut once = start(&problem, &point, steering.as_ref()).unwrap();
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
            let mut stepped = start(&problem, &point, steering.as_ref()).unwrap();
            let mut last = None;
            loop {
                let stride = stepped.advance(stepped.touched().saturating_add(step), until);
                let taken = stepped.take();
                assert!(
                    stride != improvement::Stride::Kept || taken.is_some(),
                    "seed {seed}: a stop at a kept move with no point"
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

// On some facility programs the move improves the point the improvement ends at, which a try of
// one column could not.
#[test]
fn the_move_improves_on_points_the_improvement_ends_at() {
    let mut beyond = 0;
    for (seed, drawn, problem, point) in facilities() {
        let ended = polished(&problem, &point);
        if ended != point {
            continue;
        }
        let steering = steer(seed, drawn.width());
        let running = start(&problem, &point, steering.as_ref()).unwrap();
        let moved = run(
            running,
            u64::MAX,
            drawn.value(&point),
            &|point| drawn.meets(point),
            &|point| drawn.value(point),
        );
        beyond += usize::from(moved.is_some());
    }
    eprintln!("improved past the improvement on {beyond}");

    assert!(beyond > 0);
}
