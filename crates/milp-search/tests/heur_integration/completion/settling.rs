use std::sync::Arc;

use milp_core::model::column as core_column;
use milp_core::model::row as core_row;
use milp_core::model::{builder, level, problem};
use milp_core::space::point;
use milp_search::heur::completion;
use milp_search::heur::improvement;
use milp_simplex::{column, row};

use super::instance;
use super::{READING, SEEDS};

fn value(problem: &problem::MipProblem, point: &point::Point) -> i128 {
    problem
        .objectives()
        .level(level::Id::new(0))
        .and_then(|listed| problem.objectives().objective(listed.objective()))
        .unwrap()
        .terms()
        .iter()
        .map(|(column, cost)| i128::from(*cost) * i128::from(point.value(*column).unwrap()))
        .sum()
}

// Over tiny integer programs with indicator records, from every point the passes' start takes:
// told the witness has the point's own value, the completion hands the point back unread; told
// it has a lower one, every point it hands back meets every box, row and indicator record, is a
// start, is no worse than the given one and no better than the witness's value allows by more
// than its last move, and is better on some.
#[test]
fn a_settled_point_meets_the_rows_and_is_no_worse() {
    let (mut starts, mut settled) = (0, 0);
    for seed in 0..SEEDS {
        let instance = instance::Instance::draw(seed);
        let problem = Arc::new(instance.problem());
        let layout = Arc::new(improvement::Layout::new(Arc::clone(&problem), &[], &[]));
        let level = level::Id::new(0);
        let part = completion::Part::new(&layout);
        let completion = completion::Completion::new(&layout, &part, level, &[]);
        for point in instance
            .points()
            .into_iter()
            .filter(|point| instance.meets(point))
            .filter(|point| {
                improvement::Improvement::new(Arc::clone(&layout), level, point).is_some()
            })
        {
            starts += 1;
            let own = value(&problem, &point);
            let kept = completion.run(&point, Some(own), READING);
            assert_eq!(kept.point(), Some(&point), "seed {seed}");
            assert_eq!(
                (kept.ended(), kept.touched()),
                (completion::Ended::Filled, 0)
            );
            assert_eq!(completion.run(&point, None, READING), kept, "seed {seed}");

            for below in [1, 3, 1_000] {
                let ran = completion.run(&point, Some(own - below), READING);
                let moved = ran.point().unwrap();
                assert!(instance.meets(moved), "seed {seed}: {moved:?} breaks a row");
                assert!(
                    improvement::Improvement::new(Arc::clone(&layout), level, moved).is_some(),
                    "seed {seed}: {moved:?} is no start"
                );
                let now = value(&problem, moved);
                assert!(now <= own, "seed {seed}: {moved:?} is worse");
                assert_eq!(
                    ran.ended() == completion::Ended::Settled,
                    moved != &point,
                    "seed {seed}"
                );
                // It stops once the value is no longer above the witness's: the last move alone
                // can pass it, by at most the largest cost times the widest box.
                assert!(now > own - below - 5 * 3, "seed {seed}: {moved:?} moved on");
                if now < own {
                    settled += 1;
                }
            }
        }
    }

    assert!(starts > 5_000, "only {starts} starts");
    assert!(settled > 1_000, "only {settled} settled");
}

// Two binaries each gated by an integer column of its own, `p ≤ u`, and a level that counts the
// gating columns. A point found where they had no cost left both up with one binary up: told
// the witness's count is one, the completion closes the one no row needs and stops; told nothing,
// or that the count is two, it leaves the point as it stands.
#[test]
fn a_column_left_where_no_row_needs_it_is_settled_to_the_witness_value() {
    let mut built = builder::Builder::new();
    let columns = [(); 4].map(|()| {
        built
            .column(
                column::Bounds::new(0, 1).unwrap(),
                core_column::Integrality::Integer,
            )
            .unwrap()
    });
    let [first, second, gate_first, gate_second] = columns;
    for (slot, (binary, gate)) in [(first, gate_first), (second, gate_second)]
        .into_iter()
        .enumerate()
    {
        built
            .row(
                vec![(binary, 1), (gate, -1)],
                row::Range::AtMost(0),
                core_row::Origin::Model(core_row::Tag::new(slot as u32)),
            )
            .unwrap();
    }
    let counted = built
        .objective(vec![(gate_first, 1), (gate_second, 1)])
        .unwrap();
    built
        .level(level::Level::new(
            counted,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
    let problem = Arc::new(built.build());
    let layout = Arc::new(improvement::Layout::new(Arc::clone(&problem), &[], &[]));
    let level = level::Id::new(0);
    let part = completion::Part::new(&layout);
    let completion = completion::Completion::new(&layout, &part, level, &[]);
    let offered = point::Point::new(vec![1, 0, 1, 1]);

    let settled = completion.run(&offered, Some(1), READING);
    assert_eq!(settled.ended(), completion::Ended::Settled);
    assert_eq!(settled.point(), Some(&point::Point::new(vec![1, 0, 1, 0])));
    assert!(settled.touched() > 0);

    for witness in [None, Some(2), Some(5)] {
        let kept = completion.run(&offered, witness, READING);
        assert_eq!(kept.ended(), completion::Ended::Filled);
        assert_eq!(kept.point(), Some(&offered));
        assert_eq!(kept.touched(), 0);
    }

    // A point of other columns than the problem's is not one of its points.
    let foreign = completion.run(&point::Point::new(vec![1, 0, 1]), Some(1), READING);
    assert_eq!(
        (foreign.point(), foreign.ended()),
        (None, completion::Ended::Foreign)
    );
}
