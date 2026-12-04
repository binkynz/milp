use std::sync::Arc;

use milp_core::model::column as core_column;
use milp_core::model::{builder, level, problem, row};
use milp_core::space::point;
use milp_search::heur::completion;
use milp_search::heur::improvement;
use milp_simplex::{column, row as engine_row};

use super::READING;

// A program whose rows define columns no code names a kind for: a sum `t = 3a + 5b + 7c` over
// three binaries of which two must be up, a selector per binary, at most one of them up and
// none above its binary, and a column `r` with `2r ≥ t + 1`, so its least value is not a whole
// number. Two levels: the binaries' count, held by a row, then `r` less each selector at its
// binary's weight.
fn derived() -> problem::MipProblem {
    let mut built = builder::Builder::new();
    let column = |built: &mut builder::Builder, upper: i64, integrality| {
        built
            .column(column::Bounds::new(0, upper).unwrap(), integrality)
            .unwrap()
    };
    let integer = core_column::Integrality::Integer;
    let continuous = core_column::Integrality::Continuous;
    let binaries = [(); 3].map(|()| column(&mut built, 1, integer));
    let sum = column(&mut built, 100, continuous);
    let selectors = [(); 3].map(|()| column(&mut built, 1, continuous));
    let halved = column(&mut built, 100, continuous);
    let mut tags = 0_u32..;
    let mut row = |built: &mut builder::Builder, terms: Vec<(core_column::Id, i64)>, range| {
        built
            .row(
                terms,
                range,
                row::Origin::Model(row::Tag::new(tags.next().unwrap())),
            )
            .unwrap()
    };
    let weights = [3, 5, 7];
    row(
        &mut built,
        binaries.iter().map(|binary| (*binary, 1)).collect(),
        engine_row::Range::AtLeast(2),
    );
    row(
        &mut built,
        binaries
            .iter()
            .zip(weights)
            .map(|(binary, weight)| (*binary, -weight))
            .chain([(sum, 1)])
            .collect(),
        engine_row::Range::Equal(0),
    );
    for (selector, binary) in selectors.iter().zip(binaries) {
        row(
            &mut built,
            vec![(*selector, 1), (binary, -1)],
            engine_row::Range::AtMost(0),
        );
    }
    row(
        &mut built,
        selectors.iter().map(|selector| (*selector, 1)).collect(),
        engine_row::Range::AtMost(1),
    );
    row(
        &mut built,
        vec![(halved, 2), (sum, -1)],
        engine_row::Range::AtLeast(1),
    );
    let count: Vec<(core_column::Id, i64)> = binaries.iter().map(|binary| (*binary, 1)).collect();
    let counted = built.objective(count.clone()).unwrap();
    let held = built
        .row(
            count,
            engine_row::Range::AtMost(column::Bounds::LIMIT),
            row::Origin::Level(level::Id::new(0)),
        )
        .unwrap();
    built
        .level(level::Level::new(
            counted,
            0,
            Some(1),
            level::Rule::Exact,
            Some(held),
            level::Position::Earlier,
        ))
        .unwrap();
    let weighed = built
        .objective(
            selectors
                .iter()
                .zip(weights)
                .map(|(selector, weight)| (*selector, -weight))
                .chain([(halved, 1)])
                .collect(),
        )
        .unwrap();
    built
        .level(level::Level::new(
            weighed,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();

    built.build()
}

// A point as a method offers it, its integer values the claim and its other columns at zero,
// is no start as it stands; completed, it is one at each level: the sum where its equality puts
// it, the column with the fractional bound at the next whole number, and the selectors down at
// the level that gives them no cost and on the dearest binary that is up at the level that
// does.
#[test]
fn a_point_with_columns_of_no_known_kind_still_gets_a_start() {
    let problem = Arc::new(derived());
    let offered = point::Point::new(vec![1, 1, 0, 0, 0, 0, 0, 0]);

    let first = level::Id::new(0);
    let layout = Arc::new(improvement::Layout::new(Arc::clone(&problem), &[], &[]));
    assert!(improvement::Improvement::new(Arc::clone(&layout), first, &offered).is_none());
    let ran = completion::Completion::new(&layout, &completion::Part::new(&layout), first, &[])
        .run(&offered, Some(2), READING);
    assert_eq!(ran.ended(), completion::Ended::Filled);
    let start = ran.point().unwrap();
    assert_eq!(start, &point::Point::new(vec![1, 1, 0, 8, 0, 0, 0, 5]));
    assert!(improvement::Improvement::new(Arc::clone(&layout), first, start).is_some());

    let second = level::Id::new(1);
    let limited = vec![(problem.objectives().level(first).unwrap().row().unwrap(), 2)];
    let layout = Arc::new(improvement::Layout::new(
        Arc::clone(&problem),
        &limited,
        &[],
    ));
    assert!(improvement::Improvement::new(Arc::clone(&layout), second, &offered).is_none());
    let ran =
        completion::Completion::new(&layout, &completion::Part::new(&layout), second, &limited)
            .run(&offered, Some(0), READING);
    assert_eq!(ran.ended(), completion::Ended::Filled);
    let start = ran.point().unwrap();
    assert_eq!(start, &point::Point::new(vec![1, 1, 0, 8, 0, 1, 0, 5]));
    assert!(improvement::Improvement::new(Arc::clone(&layout), second, start).is_some());

    // The selectors' level held at the weight of the dearest binary that is up, and a later level
    // running:
    // the limited row asks the selector up, though the running level gives it no cost.
    let weighed = problem
        .objectives()
        .objective(problem.objectives().level(second).unwrap().objective())
        .unwrap()
        .terms()
        .to_vec();
    let mut built = builder::Builder::new();
    for (_, listed) in problem.columns().iter() {
        built.column(listed.bounds(), listed.integrality()).unwrap();
    }
    let rows: Vec<row::Id> = problem
        .rows()
        .iter()
        .map(|(_, listed)| {
            built
                .row(listed.terms().to_vec(), listed.range(), listed.origin())
                .unwrap()
        })
        .collect();
    let cap = built
        .row(
            weighed,
            engine_row::Range::AtMost(column::Bounds::LIMIT),
            row::Origin::Model(row::Tag::new(99)),
        )
        .unwrap();
    let count = built
        .objective(vec![
            (core_column::Id::new(0), 1),
            (core_column::Id::new(1), 1),
            (core_column::Id::new(2), 1),
        ])
        .unwrap();
    built
        .level(level::Level::new(
            count,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
    let capped = Arc::new(built.build());
    assert_eq!(rows.len() + 1, capped.rows().len());
    let limited = vec![(cap, 0)];
    let layout = Arc::new(improvement::Layout::new(Arc::clone(&capped), &limited, &[]));
    let ran =
        completion::Completion::new(&layout, &completion::Part::new(&layout), first, &limited).run(
            &offered,
            Some(2),
            READING,
        );
    assert_eq!(
        ran.point(),
        Some(&point::Point::new(vec![1, 1, 0, 8, 0, 1, 0, 5]))
    );
    assert!(improvement::Improvement::new(layout, first, ran.point().unwrap()).is_some());
}
