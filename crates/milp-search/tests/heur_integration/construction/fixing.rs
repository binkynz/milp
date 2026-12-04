// The lock-guided fixing on hand-built rows and at a dead end past its share, where it asks its
// sub-solve.

use std::cell::Cell;

use milp_core::control::work;
use milp_core::model::row as core_row;
use milp_core::model::{builder, column, level, problem, ratio};
use milp_core::space::{method, point};
use milp_search::heur::first::{self, fixing};
use milp_search::heur::{self, candidate, construction};
use milp_simplex::{column as engine_column, row};

use super::first::{Enumerated, advance, held, rules as ruled};
use super::instance;

// A sub-solve never asked.
struct Unasked;

impl method::SubSolve for Unasked {
    fn solve(
        &self,
        _: &problem::MipProblem,
        _: work::Units,
        _: &mut work::Meter,
    ) -> method::SubSolveOutcome {
        panic!("a fixing with no child asked for one");
    }
}

// A program of binaries given by hand: each row's terms with its range, and the costs.
fn binaries(rows: &[(Vec<i64>, row::Range)], costs: &[i64]) -> problem::MipProblem {
    let mut built = builder::Builder::new();
    for _ in costs {
        built
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
    }
    let terms = |dense: &[i64]| -> Vec<(column::Id, i64)> {
        dense
            .iter()
            .enumerate()
            .map(|(slot, a)| (column::Id::new(slot as u32), *a))
            .collect()
    };
    for (slot, (row, range)) in rows.iter().enumerate() {
        built
            .row(
                terms(row),
                *range,
                core_row::Origin::Model(core_row::Tag::new(slot as u32)),
            )
            .unwrap();
    }
    let objective = built.objective(terms(costs)).unwrap();
    built
        .level(level::Level::new(
            objective,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();

    built.build()
}

// The lock-guided fixing takes the side that pushes fewer open rows towards breaking: on a
// covering row over two binaries it raises the first, which the row locks down, and leaves the
// second at the lower bound its cost prefers; with each side of a column breaking a row for
// certain, a dead end, it gives nothing.
#[test]
fn the_lock_guided_fixing_takes_the_unlocked_side_and_gives_nothing_at_a_dead_end() {
    let fixed = |problem: problem::MipProblem| {
        let mut stage = fixing::Fixing::new(
            held(problem.clone()),
            ruled(construction::Narrowing::Placed, 0, first::Ties::Bounds),
            heur::Id::new(6),
            (super::cap(), work::Weights::default()),
            (None, work::Grain::new(super::cap(), super::cap())),
        );
        advance(&mut stage, &problem, &Unasked).0
    };

    assert_eq!(
        fixed(binaries(&[(vec![1, 1], row::Range::AtLeast(1))], &[3, 1])),
        heur::Step::Done(vec![candidate::Candidate::Complete(point::Point::new(
            vec![1, 0]
        ))])
    );
    let split = fixed(binaries(
        &[
            (vec![1], row::Range::AtLeast(1)),
            (vec![1], row::Range::AtMost(0)),
        ],
        &[1],
    ));
    assert!(matches!(split, heur::Step::Failed(_)), "{split:?}");
}

// At a dead end with at least half the integer columns fixed, the fixing hands the problem with
// those columns fixed to its sub-solve, which narrows integer boxes alone, and offers the point
// the sub-solve ends with by its integer values; below the share it asks for nothing.
#[test]
fn a_dead_end_past_the_share_goes_to_the_child() {
    let (mut asked, mut offered) = (0, 0);
    for seed in 0..super::SEEDS {
        let instance = instance::Instance::draw(seed);
        let problem = instance.problem();
        let enumerated = Enumerated {
            instance: &instance,
            problem: &problem,
            calls: Cell::new(0),
        };
        let mut stage = fixing::Fixing::new(
            held(problem.clone()),
            first::Rules {
                child: Some(first::Child {
                    share: ratio::Ratio::new(1, 2).unwrap(),
                    readings: 8,
                    floor: work::Units::new(1 << 16),
                    ceiling: work::Units::new(1 << 19),
                }),
                ..ruled(construction::Narrowing::Placed, 0, first::Ties::Bounds)
            },
            heur::Id::new(6),
            (super::cap(), work::Weights::default()),
            (None, work::Grain::new(super::cap(), super::cap())),
        );
        let (step, _) = advance(&mut stage, &problem, &enumerated);
        asked += enumerated.calls.get();
        if enumerated.calls.get() > 0
            && let heur::Step::Done(candidates) = step
        {
            for candidate in candidates {
                let candidate::Candidate::Integral(point) = candidate else {
                    panic!("seed {seed}: a child's point offered whole");
                };
                assert!(instance.meets(&point), "seed {seed}: {point:?}");
                offered += 1;
            }
        }
    }

    assert!(asked > 0 && offered > 0, "asked {asked}, offered {offered}");
}
