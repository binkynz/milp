//! Exact `i128` row min/max activity maintenance and variable-indexed watch lists.
//!
//! # References
//!
//! - A. L. Brearley, G. Mitra, H. P. Williams (1975). Analysis of mathematical programming
//!   problems prior to applying the simplex algorithm. Mathematical Programming 8(1):54-83.
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer
//!   programming problems. ORSA Journal on Computing 6(4):445-454.

pub mod activity;
pub mod lists;
pub mod row_activity;

#[cfg(test)]
mod tests {
    use milp_core::model::{builder, column, level, row};
    use milp_core::{clock, domain};

    use crate::propagation::activity;

    #[test]
    fn activity_propagator_tightens_reverts_and_detects_empty() {
        let mut b = builder::Builder::new();
        let x = b
            .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
            .unwrap();
        let y = b
            .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
            .unwrap();
        // 2x + 3y <= 7
        b.add_row(row::Row::at_most(
            vec![(x, 2), (y, 3)],
            7,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        let obj = b.objective(vec![(x, 1), (y, 1)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = b.build();

        let mut prop = activity::ActivityPropagator::new(&problem);
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

        assert_eq!(
            prop.propagate(1_000, &mut clk),
            activity::PropagationVerdict::Holds
        );
        // x <= floor(7 / 2) = 3, y <= floor(7 / 3) = 2
        assert_eq!(
            prop.bounds(x),
            Some((domain::Endpoint::Finite(0), domain::Endpoint::Finite(3)))
        );
        assert_eq!(
            prop.bounds(y),
            Some((domain::Endpoint::Finite(0), domain::Endpoint::Finite(2)))
        );

        let mark = prop.mark();
        assert_eq!(
            prop.tighten(x, domain::Side::Lower, 2),
            activity::PropagationVerdict::Holds
        );
        assert_eq!(
            prop.propagate(1_000, &mut clk),
            activity::PropagationVerdict::Holds
        );
        // With x >= 2: 3y <= 3 => y <= 1.
        assert_eq!(
            prop.bounds(y),
            Some((domain::Endpoint::Finite(0), domain::Endpoint::Finite(1)))
        );

        prop.undo(mark);
        assert_eq!(
            prop.bounds(y),
            Some((domain::Endpoint::Finite(0), domain::Endpoint::Finite(2)))
        );

        // x >= 4 violates 2x + 3y <= 7 since x <= 3.
        assert_eq!(
            prop.tighten(x, domain::Side::Lower, 4),
            activity::PropagationVerdict::Empty
        );
    }
}
