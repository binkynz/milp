//! A domain that ranks its witness by the original tie amounts, because the wrapper must rank a point the domain accepted on another route against the reduced search's own.

use std::sync::Arc;

use milp_core::certificate::proof;
use milp_core::control::work;
use milp_core::model::row as core_row;
use milp_core::model::{builder, column, level, objective, tie};
use milp_core::presolve::{outcome, settings, stage};
use milp_core::space::{acceptor, point, solution};
use milp_search::member::crushed;
use milp_simplex::{column as engine_column, row};

use super::holds;

// Accepts every point as its witness and ranks it by its first two columns, the original
// problem's two tie coordinates, each at scale 1.
struct Tied;

impl acceptor::Acceptor for Tied {
    type Witness = point::Point;

    fn accept(
        &self,
        point: &point::Point,
        _meter: &mut work::Meter,
    ) -> Result<proof::Accepted<point::Point>, acceptor::Refusal> {
        Ok(proof::Accepted::new(point.clone(), self.rank(point)))
    }

    fn rank(&self, witness: &point::Point) -> solution::Rank {
        solution::Rank::new(
            Vec::<i128>::new(),
            witness.values().iter().take(2).copied().collect(),
        )
    }
}

// x0 and x1 in [0, 2] are equal in the one row and the one cost and sit on tie coordinates 0
// and 1, so they merge into one column of box [0, 4] whose total the way back fills into x0
// first. An incumbent offered at (1, 2, 2), which ranks after (2, 1, 2) in the original, must
// rank after the reduced search's own point at the same total, which is (2, 1, 2) back, so the
// search replaces it and ends where the original's tie order does.
#[test]
fn an_offered_split_ranks_after_the_split_the_reduction_gives_back() {
    let mut built = builder::Builder::new();
    for upper in [2, 2, 5] {
        built
            .column(
                engine_column::Bounds::new(0, upper).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
    }
    let id = |slot: u32| column::Id::new(slot);
    built
        .row(
            vec![(id(0), 1), (id(1), 1), (id(2), 1)],
            row::Range::Equal(5),
            core_row::Origin::Model(core_row::Tag::new(0)),
        )
        .unwrap();
    built
        .objective(vec![(id(0), 1), (id(1), 1), (id(2), 5)])
        .unwrap();
    built
        .level(level::Level::new(
            objective::Id::new(0),
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
    for (slot, at) in [(0, 0), (1, 1)] {
        built
            .tie(tie::Entry::new(tie::Coordinate::new(at), id(slot), 1))
            .unwrap();
    }
    let problem = built.build();
    let outcome::Outcome::Reduced(reduced) = stage::Stage::new(settings::Columns::on()).run(
        &problem,
        &holds::Holds::default(),
        acceptor::Acceptance::Every,
    ) else {
        panic!("not reduced");
    };
    let wrapped = crushed::Crushed::new(Tied, Arc::clone(reduced.postsolve()));

    let offered = point::Point::new(vec![1, 2, 2]);
    let found = acceptor::Acceptor::accept(
        &wrapped,
        &point::Point::new(vec![3, 2]),
        &mut work::Meter::default(),
    )
    .unwrap();
    assert_eq!(found.witness(), &point::Point::new(vec![2, 1, 2]));
    let incumbent = acceptor::Acceptor::rank(&wrapped, &offered);
    let reached = acceptor::Acceptor::rank(&wrapped, found.witness());
    assert_eq!(reached, solution::Rank::new(Vec::<i128>::new(), vec![3, 0]));
    assert_eq!(
        incumbent,
        solution::Rank::new(Vec::<i128>::new(), vec![3, -1])
    );
    assert!(reached < incumbent, "{reached:?} against {incumbent:?}");
}
