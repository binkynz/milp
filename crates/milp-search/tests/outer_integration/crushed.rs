// The caller's domain wrapped over a hand-built reduction: its effects, its support and the
// points it accepts name the reduced problem's columns and rows, the postsolve maps points, rows
// and multipliers across, and the fixings and points the members share cross in the caller's
// columns.

mod brute;
mod echo;
mod holds;
mod ranked;

use std::sync::Arc;

use milp_core::control::work;
use milp_core::model::{builder, column, level, row};
use milp_core::presolve::postsolve;
use milp_core::presolve::{self, outcome, settings};
use milp_core::space::{self, acceptor, change, hold, point};
use milp_search::member::crushed;
use milp_simplex::{bound, column as engine_column, row as engine_row};

// x0 + x1 + x2 <= 0 over boxes [0, 2] fixes all three at 0; x3 + x4 >= 1 keeps x3 and x4; x0
// is in the hold support, so it stays as a fixed column, and row 1 (x0 + x3 <= 2) is in it too,
// so it stays with x0's value moved into its side.
#[test]
fn effects_and_points_cross_the_reduction_by_the_reduced_ids() {
    let mut built = builder::Builder::new();
    for _ in 0..5 {
        built
            .column(
                engine_column::Bounds::new(0, 2).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
    }
    let id = |slot: u32| column::Id::new(slot);
    let model = |slot: u32| row::Origin::Model(row::Tag::new(slot));
    built
        .row(
            vec![(id(0), 1), (id(1), 1), (id(2), 1)],
            engine_row::Range::AtMost(0),
            model(0),
        )
        .unwrap();
    built
        .row(
            vec![(id(0), 1), (id(3), 1)],
            engine_row::Range::AtMost(2),
            model(1),
        )
        .unwrap();
    built
        .row(
            vec![(id(3), 1), (id(4), 1)],
            engine_row::Range::AtLeast(1),
            model(2),
        )
        .unwrap();
    let objective = built.objective(vec![(id(1), 3), (id(4), 1)]).unwrap();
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
    let problem = built.build();
    let support = holds::Holds {
        columns: vec![id(0), id(3)],
        rows: vec![row::Id::new(1)],
    };
    let outcome::Outcome::Reduced(reduced) = presolve::Presolve::new(settings::Settings {
        mode: settings::Mode::On(settings::Caps::new(32, 24, 0)),
        ..settings::Settings::off()
    })
    .run(&problem, &support) else {
        panic!("not reduced");
    };
    let postsolve = reduced.postsolve();
    assert_eq!(postsolve.status(id(0)), Some(postsolve::Fate::Kept(id(0))));
    assert!(matches!(
        postsolve.status(id(1)),
        Some(postsolve::Fate::Fixed { value: 0, .. })
    ));
    assert!(matches!(
        postsolve.status(id(2)),
        Some(postsolve::Fate::Fixed { value: 0, .. })
    ));
    assert_eq!(postsolve.status(id(3)), Some(postsolve::Fate::Kept(id(1))));
    assert_eq!(postsolve.status(id(4)), Some(postsolve::Fate::Kept(id(2))));
    assert_eq!(
        postsolve.row(row::Id::new(0)),
        Some(postsolve::RowFate::Removed)
    );
    let kept = Some(postsolve::RowFate::Kept {
        row: row::Id::new(0),
        constant: 0,
    });
    assert_eq!(postsolve.row(row::Id::new(1)), kept);
    assert_eq!(reduced.problem().columns().len(), 3);

    let wrapped = crushed::Crushed::new(support.clone(), Arc::clone(postsolve));
    let effect = hold::HoldLowering::hold(&wrapped, level::Id::new(0), 1).unwrap();
    assert_eq!(effect.boxes(), &[(id(0), 1), (id(1), 1)]);
    assert_eq!(effect.ranges(), &[(row::Id::new(0), 1)]);
    let (columns, rows) = hold::HoldLowering::support(&wrapped, level::Id::new(0));
    assert_eq!((columns, rows), (vec![id(0), id(1)], vec![row::Id::new(0)]));

    // A cap on a column the reduction holds at one value is left out, whatever it says: an
    // effect never lowers a bound below the lower bound in force, which there is the value. So
    // a lowering that names nothing for a rewrite to keep still crosses.
    let unnamed = holds::Holds {
        columns: vec![id(1), id(3), id(2)],
        rows: Vec::new(),
    };
    let wrapped = crushed::Crushed::new(unnamed, Arc::clone(postsolve));
    let effect = hold::HoldLowering::hold(&wrapped, level::Id::new(0), 1).unwrap();
    assert_eq!(effect.boxes(), &[(id(1), 1)]);

    let echo = crushed::Crushed::new(echo::Echo, Arc::clone(postsolve));
    let witness = acceptor::Acceptor::accept(
        &echo,
        &point::Point::new(vec![0, 1, 0]),
        &mut work::Meter::default(),
    )
    .unwrap();
    assert_eq!(witness.witness(), &point::Point::new(vec![0, 0, 0, 1, 0]));
    assert_eq!(
        postsolve.crush(point::Point::new(vec![0, 0, 0, 1, 0])),
        Some(point::Point::new(vec![0, 1, 0]))
    );
    assert_eq!(
        postsolve.crush(point::Point::new(vec![0, 1, 0, 1, 0])),
        None
    );
    let cut = postsolve.crush_row(&[(id(1), 2), (id(4), 1)], engine_row::Range::AtMost(3));
    assert_eq!(cut, Some((vec![(id(2), 1)], engine_row::Range::AtMost(3))));
    assert_eq!(postsolve.crush_multipliers(&[5, 6, 7]), vec![6, 7]);

    // A fixing crosses by the column it stands for, one on a removed column is read as none, and
    // a lent point takes each removed column's value.
    let change = |slot: u32, value: i64| change::Change::new(id(slot), bound::Side::Upper, value);
    assert_eq!(
        space::Space::outward(&echo, change(1, 0)),
        Some(change(3, 0))
    );
    assert_eq!(
        space::Space::outward(&echo, change(2, 1)),
        Some(change(4, 1))
    );
    assert_eq!(
        space::Space::inward(&echo, change(4, 1)),
        Some(change(2, 1))
    );
    assert_eq!(
        space::Space::inward(&echo, change(0, 1)),
        Some(change(0, 1))
    );
    assert_eq!(space::Space::inward(&echo, change(1, 0)), None);
    assert_eq!(space::Space::inward(&echo, change(5, 0)), None);
    assert_eq!(
        space::Space::point_outward(&echo, point::Relaxed::new(vec![0.0, 0.5, 0.25])),
        point::Relaxed::new(vec![0.0, 0.0, 0.0, 0.5, 0.25])
    );
    // An offered point is written with each removed column at its value and read back without
    // them, and one that holds a removed column off its value is not one of the reduced
    // problem's.
    assert_eq!(
        space::Space::exact_outward(&echo, point::Point::new(vec![0, 1, 0])),
        Some(point::Point::new(vec![0, 0, 0, 1, 0]))
    );
    assert_eq!(
        space::Space::exact_inward(&echo, point::Point::new(vec![0, 0, 0, 1, 0])),
        Some(point::Point::new(vec![0, 1, 0]))
    );
    assert_eq!(
        space::Space::exact_inward(&echo, point::Point::new(vec![0, 1, 0, 1, 0])),
        None
    );
    let own = crushed::Crushed::new(echo::Echo, Arc::new(postsolve::Postsolve::identity()));
    assert_eq!(
        space::Space::exact_outward(&own, point::Point::new(vec![0, 1, 0, 1, 0])),
        Some(point::Point::new(vec![0, 1, 0, 1, 0]))
    );
    assert_eq!(
        space::Space::exact_inward(&own, point::Point::new(vec![0, 1, 0, 1, 0])),
        Some(point::Point::new(vec![0, 1, 0, 1, 0]))
    );
    assert_eq!(space::Space::inward(&own, change(4, 1)), Some(change(4, 1)));
    assert_eq!(
        space::Space::outward(&own, change(1, 0)),
        Some(change(1, 0))
    );
}
