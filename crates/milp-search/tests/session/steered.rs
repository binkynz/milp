use std::sync::Arc;

use milp_core::lp::{column, vertex};
use milp_core::model::value;
use milp_core::testing::mixed;
use milp_search::branch;
use milp_search::lex::{self, record};
use milp_simplex::row;

use crate::{arms, fixture, formed};

// Row 0 asked from column 0, row 1 from column 1 at 10 or from column 2 at 1, which is open only
// where column 3 is (`x₂ − g ≤ 0`); column 4, the open column's relief, at 1 a unit, may stand above
// zero only while column 3 is closed, by the indicator record `r + 5g ≤ 5`, the last row.
fn relief() -> mixed::Mixed {
    mixed::Mixed {
        integers: vec![(0, 1), (0, 1), (0, 1), (0, 1), (0, 5)],
        continuous: Vec::new(),
        rows: vec![
            (vec![1, 0, 0, 0, 0], row::Range::Equal(1)),
            (vec![0, 1, 1, 0, 0], row::Range::Equal(1)),
            (vec![0, 0, 1, -1, 0], row::Range::AtMost(0)),
            (vec![0, 0, 0, 5, 1], row::Range::AtMost(5)),
        ],
        objectives: vec![vec![10, 10, 1, 0, 1]],
        indicators: vec![(3, 4, 3)],
    }
}

// The root opens column 3 and takes the cheap column 2, at 11, with no relief: an integral point.
// The record still steers: at a point with column 3 at one and its relief at 5, which only its
// row left out of the LP lets through, the open column is branched on, below one, although the
// point is integral. A session proves the root's value.
#[test]
fn an_integral_point_with_an_open_column_taking_relief_branches_on_the_record() {
    let mut formed = formed::Formed::new(relief().problem().unwrap());
    let (vertex, domain, value) = formed.root();
    let lp = &formed.lp;

    assert!(vertex.integral(lp.formulation().map()));
    assert_eq!(value, 11.0);
    let column = |slot: u32| {
        lp.formulation()
            .column(milp_core::model::column::Id::new(slot))
            .unwrap()
    };
    let (open, relief): (column::Id, column::Id) = (column(3), column(4));
    let values: Vec<f64> = lp
        .formulation()
        .map()
        .columns()
        .map(|(id, _)| match id {
            _ if id == relief => 5.0,
            _ => vertex.value(id),
        })
        .collect();
    let taking = vertex::Vertex::new(values);
    assert!(taking.integral(lp.formulation().map()));
    assert_eq!(taking.value(open), 1.0);
    let candidate = branch::Branching::new(lp.formulation())
        .integral(&taking, &domain)
        .unwrap();
    assert_eq!(candidate.column(), open);
    assert_eq!(candidate.below(), 0);

    let program = fixture::Program {
        name: "relief".to_owned(),
        problem: Arc::clone(&formed.problem),
    };
    let budget = milp_core::control::budget::Budget::CALIBRATED.units().get();
    let (ended, _) = fixture::solve(&[program], &arms::calibrated(), budget);
    let lex::End::Solved { records, .. } = ended else {
        panic!("{ended:?}");
    };
    let proven: Vec<_> = records
        .iter()
        .map(|record| (record.status(), record.value()))
        .collect();
    assert_eq!(
        proven,
        vec![(record::Status::Proven, Some(value::Value::from(11)))]
    );
}
