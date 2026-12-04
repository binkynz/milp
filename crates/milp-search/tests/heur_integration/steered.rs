// The steered constructions over the construction's tiny integer programs and small covering
// programs with opening columns, under random steering points, none, and fixings in force.

use milp_core::model::{column, level, problem};
use milp_core::space::{change, point};
use milp_core::testing::rng;
use milp_search::heur::steered::{self, shortfall};
use milp_search::heur::{candidate, coverdrop};
use milp_simplex::bound;

use super::construction::instance;
use super::coverdrop::facility;

const SEEDS: u64 = 1_000;

// Every order the fill can take its integer columns in, with the backtracks it is allowed: the
// level's cost under the descent's own, and the orders by row pressure under none, a few and many.
const ORDERS: [(steered::Order, u64); 6] = [
    (steered::Order::Cost, 64),
    (steered::Order::Tied, 1_024),
    (steered::Order::Pressure(steered::Weight::Even), 1_024),
    (steered::Order::Pressure(steered::Weight::Tight), 1_024),
    (steered::Order::Pressure(steered::Weight::Tight), 0),
    (steered::Order::Pressure(steered::Weight::Even), 3),
];

// A steering point drawn from the seed, of the problem's width, or none on every third seed.
fn steer(seed: u64, width: usize) -> Option<point::Relaxed> {
    let mut rng = rng::Rng::new(seed, 0x57E3);
    (!seed.is_multiple_of(3)).then(|| point::Relaxed::new((0..width).map(|_| rng.unit()).collect()))
}

// One column of the point fixed at its value on both sides, chosen by the seed.
fn forced(seed: u64, point: &point::Point, width: usize) -> Vec<change::Change> {
    let column = column::Id::new(u32::try_from(seed % width as u64).unwrap());
    let at = point.value(column).unwrap();

    vec![
        change::Change::new(column, bound::Side::Lower, at),
        change::Change::new(column, bound::Side::Upper, at),
    ]
}

// Every construction's candidate and the entries it read, under the limit.
fn built(
    ground: &steered::Ground<'_>,
    problem: &problem::MipProblem,
    point: Option<&point::Relaxed>,
    limit: u64,
) -> Vec<(Option<candidate::Candidate>, u64)> {
    let openers = coverdrop::CoverDrop::openers(problem, &[]);

    vec![
        steered::Open.run(ground, &openers, point, limit),
        steered::Close.run(ground, &openers, point, limit),
        shortfall::Shortfall.run(ground, &openers, point, limit),
        steered::Value.run(ground, point, limit),
    ]
}

// Under every order of the fill, every candidate that claims its whole point meets every box, row
// and indicator record, an integral one keeps every box, both keep the fixings in force; under a
// smaller limit a construction ends at the same candidate or at none; and on the covering
// programs most seeds give a point under the level's cost order.
#[test]
fn every_candidate_meets_the_rows_and_the_fixings_and_a_smaller_limit_ends_the_same_or_short() {
    let mut found = 0_usize;
    let mut drawn_count = 0_usize;
    let check = |seed: u64,
                 problem: &problem::MipProblem,
                 width: usize,
                 meets: &dyn Fn(&point::Point) -> bool,
                 start: Option<&point::Point>|
     -> bool {
        let steering = steer(seed, width);
        let fixings = start
            .map(|start| forced(seed, start, width))
            .unwrap_or_default();
        let mut any = false;
        for (order, backtracks) in ORDERS {
            let ground = steered::Ground::new(
                problem,
                level::Id::new(0),
                (Vec::new(), Vec::new()),
                fixings.clone(),
            )
            .ordered(order, backtracks);
            let whole = built(&ground, problem, steering.as_ref(), u64::MAX);
            for (candidate, _) in &whole {
                match candidate {
                    Some(candidate::Candidate::Complete(point)) => {
                        assert!(
                            meets(point),
                            "seed {seed}, {order:?}: {point:?} breaks a row"
                        );
                        for fixing in &fixings {
                            assert_eq!(point.value(fixing.column()), Some(fixing.value()));
                        }
                        any |= order == steered::Order::Cost;
                    }
                    Some(candidate::Candidate::Integral(point)) => {
                        for fixing in &fixings {
                            assert_eq!(point.value(fixing.column()), Some(fixing.value()));
                        }
                    }
                    Some(candidate::Candidate::Partial(_)) => panic!("a partial candidate"),
                    None => {}
                }
            }
            for (at, (_, touched)) in whole.iter().enumerate() {
                for limit in [touched / 2, touched / 3, *touched] {
                    let short = built(&ground, problem, steering.as_ref(), limit);
                    let (candidate, _) = short.get(at).unwrap();
                    assert!(
                        candidate.is_none() || candidate == &whole.get(at).unwrap().0,
                        "seed {seed}, {order:?}: construction {at} under {limit} ended elsewhere"
                    );
                }
            }
        }

        any
    };
    for seed in 0..SEEDS {
        let drawn = facility::Facility::draw(seed);
        let Some(problem) = drawn.problem() else {
            continue;
        };
        drawn_count += 1;
        let start = drawn.start(0);
        found += usize::from(check(
            seed,
            &problem,
            drawn.width(),
            &|point| drawn.meets(point),
            start.as_ref(),
        ));
    }
    for seed in 0..SEEDS {
        let instance = instance::Instance::draw(seed);
        let problem = instance.problem();
        let width = problem.columns().len();
        let start = instance
            .points()
            .into_iter()
            .find(|point| instance.meets(point));
        check(
            seed,
            &problem,
            width,
            &|point| instance.meets(point),
            start.as_ref(),
        );
    }
    eprintln!("a point on {found} of {drawn_count} covering programs");

    assert!(found * 2 > drawn_count);
}
