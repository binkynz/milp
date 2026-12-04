// The LP of a problem's rows and boxes alone: its ray named on the problem's rows with every
// column's box, re-derived here as a contradiction in integers, and no ray where a point meets
// the rows.

use std::collections::BTreeMap;

use milp_core::model::row as core_row;
use milp_core::model::{builder, column, level, problem};
use milp_search::refute;
use milp_simplex::{column as engine_column, row};

// x0 + x1 >= 3, x1 + x2 >= 3 and x0 + x1 + x2 <= `most`, over boxes [0, 2]: each row within its
// columns' reach alone; together they need x0 + 2 x1 + x2 >= 6 with x1 <= 2, so x0 + x2 >= 2
// and a total of at least 4.
fn problem(most: i64) -> problem::MipProblem {
    let mut built = builder::Builder::new();
    for _ in 0..3 {
        built
            .column(
                engine_column::Bounds::new(0, 2).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
    }
    let id = |slot: u32| column::Id::new(slot);
    let model = |slot: u32| core_row::Origin::Model(core_row::Tag::new(slot));
    built
        .row(
            vec![(id(0), 1), (id(1), 1)],
            row::Range::AtLeast(3),
            model(0),
        )
        .unwrap();
    built
        .row(
            vec![(id(1), 1), (id(2), 1)],
            row::Range::AtLeast(3),
            model(1),
        )
        .unwrap();
    built
        .row(
            vec![(id(0), 1), (id(1), 1), (id(2), 1)],
            row::Range::AtMost(most),
            model(2),
        )
        .unwrap();
    let objective = built.objective(vec![(id(0), 1)]).unwrap();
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

// The rows' weighted sum, scaled to integers, against the boxes: the sides it asks for and the
// activity the boxes allow, each as (least, most) with none for an open side.
#[test]
fn an_infeasible_lps_ray_contradicts_the_boxes_on_the_problems_rows() {
    let problem = problem(3);
    let refute::Outcome::Refuted(refuted) =
        refute::Refute::new(&problem, milp_search::tree::settings::Settings::default())
            .run()
            .unwrap()
    else {
        panic!("the LP has no point");
    };

    assert!(!refuted.rows().is_empty());
    let deepest = refuted
        .rows()
        .iter()
        .map(|weight| weight.exponent())
        .max()
        .unwrap();
    let mut entries: BTreeMap<column::Id, i128> = BTreeMap::new();
    let mut least = Some(0_i128);
    let mut most = Some(0_i128);
    for weight in refuted.rows() {
        let scaled = i128::from(weight.numerator()) << (deepest - weight.exponent());
        let row = problem.rows().get(weight.row()).unwrap();
        for (column, value) in row.terms() {
            *entries.entry(*column).or_default() += scaled * i128::from(*value);
        }
        let (lower, upper) = match row.range() {
            row::Range::Equal(side) => (Some(side), Some(side)),
            row::Range::AtLeast(side) => (Some(side), None),
            row::Range::AtMost(side) => (None, Some(side)),
            row::Range::Between(_) => panic!("no such row here"),
        };
        let (low, high) = match scaled >= 0 {
            true => (lower, upper),
            false => (upper, lower),
        };
        least = least
            .zip(low)
            .map(|(sum, side)| sum + scaled * i128::from(side));
        most = most
            .zip(high)
            .map(|(sum, side)| sum + scaled * i128::from(side));
    }
    let (floor, ceiling) =
        entries
            .iter()
            .fold((0_i128, 0_i128), |(floor, ceiling), (column, entry)| {
                let held = refuted.bounds(*column).unwrap();
                let ends = [
                    entry * i128::from(held.lower()),
                    entry * i128::from(held.upper()),
                ];

                (
                    floor + ends.into_iter().min().unwrap(),
                    ceiling + ends.into_iter().max().unwrap(),
                )
            });

    assert!(least.is_some_and(|least| least > ceiling) || most.is_some_and(|most| most < floor));
    for (id, listed) in problem.columns().iter() {
        assert_eq!(refuted.bounds(id), Some(listed.bounds()));
    }
    assert_eq!(refuted.bounds(column::Id::new(3)), None);
}

#[test]
fn an_lp_with_a_point_is_left_open() {
    let ran = refute::Refute::new(
        &problem(4),
        milp_search::tree::settings::Settings::default(),
    )
    .run()
    .unwrap();

    assert_eq!(ran, refute::Outcome::Open);
}

// x0 >= 3 and x0 <= 1 over a free x0: the rows alone refute it, so the ray weighs both and the
// result gives no box for the free column, which the ray does not rest on; with x0 <= 4 in
// place of the second row the problem has a point and is left open.
#[test]
fn a_problem_with_a_free_side_is_refuted_by_its_rows_alone() {
    let mut built = builder::Builder::new();
    let free = column::Column::sided(
        column::Side::Free,
        column::Side::Free,
        column::Integrality::Continuous,
    )
    .unwrap();
    let x = built.sided(free).unwrap();
    let model = |slot: u32| core_row::Origin::Model(core_row::Tag::new(slot));
    built
        .row(vec![(x, 1)], row::Range::AtLeast(3), model(0))
        .unwrap();
    built
        .row(vec![(x, 1)], row::Range::AtMost(1), model(1))
        .unwrap();
    let objective = built.objective(vec![(x, 1)]).unwrap();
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

    let ran = refute::Refute::new(
        &built.build(),
        milp_search::tree::settings::Settings::default(),
    )
    .run()
    .unwrap();

    let refute::Outcome::Refuted(refuted) = ran else {
        panic!("expected a ray, got {ran:?}");
    };
    assert_eq!(refuted.rows().len(), 2);
    assert_eq!(refuted.bounds(x), None);

    let mut open = builder::Builder::new();
    let x = open.sided(free).unwrap();
    open.row(vec![(x, 1)], row::Range::AtLeast(3), model(0))
        .unwrap();
    open.row(vec![(x, 1)], row::Range::AtMost(4), model(1))
        .unwrap();
    let objective = open.objective(vec![(x, 1)]).unwrap();
    open.level(level::Level::new(
        objective,
        0,
        Some(1),
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    let ran = refute::Refute::new(
        &open.build(),
        milp_search::tree::settings::Settings::default(),
    )
    .run()
    .unwrap();

    assert_eq!(ran, refute::Outcome::Open);
}
