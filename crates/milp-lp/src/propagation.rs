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

    use crate::propagation::{activity, lists, row_activity};
    use crate::structure::{self, graph, tables};

    const fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn propagation_types_are_send_sync() {
        assert_send_sync::<activity::ActivityPropagator>();
        assert_send_sync::<lists::WatchLists<u32>>();
        assert_send_sync::<row_activity::RowActivity>();
    }

    #[test]
    fn continuous_columns_round_outward_while_integer_columns_round_inward() {
        let mut b = builder::Builder::new();
        let ci = b
            .add_column(column::Column::bounded(-10, 10, column::Integrality::Integer).unwrap())
            .unwrap();
        let cc = b
            .add_column(column::Column::bounded(-10, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        let di = b
            .add_column(column::Column::bounded(-10, 10, column::Integrality::Integer).unwrap())
            .unwrap();
        let dc = b
            .add_column(column::Column::bounded(-10, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        // 2*ci <= 5 -> ci <= 2; 2*cc <= 5 -> cc <= 3 (outward)
        // 2*di >= 5 -> di >= 3; 2*dc >= 5 -> dc >= 2 (outward)
        b.add_row(row::Row::at_most(
            vec![(ci, 2)],
            5,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        b.add_row(row::Row::at_most(
            vec![(cc, 2)],
            5,
            row::Origin::Model(row::Tag::new(1)),
        ))
        .unwrap();
        b.add_row(row::Row::at_least(
            vec![(di, 2)],
            5,
            row::Origin::Model(row::Tag::new(2)),
        ))
        .unwrap();
        b.add_row(row::Row::at_least(
            vec![(dc, 2)],
            5,
            row::Origin::Model(row::Tag::new(3)),
        ))
        .unwrap();
        let obj = b.objective(vec![(ci, 1)]).unwrap();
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
        assert_eq!(
            prop.bounds(ci),
            Some((domain::Endpoint::Finite(-10), domain::Endpoint::Finite(2)))
        );
        assert_eq!(
            prop.bounds(cc),
            Some((domain::Endpoint::Finite(-10), domain::Endpoint::Finite(3)))
        );
        assert_eq!(
            prop.bounds(di),
            Some((domain::Endpoint::Finite(3), domain::Endpoint::Finite(10)))
        );
        assert_eq!(
            prop.bounds(dc),
            Some((domain::Endpoint::Finite(2), domain::Endpoint::Finite(10)))
        );
    }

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

    #[test]
    fn gub_link_propagation_distinguishes_exactly_one_from_at_most_one_and_propagates_two_way() {
        let mut b = builder::Builder::new();
        let x_eq = b
            .add_column(column::Column::bounded(0, 100, column::Integrality::Continuous).unwrap())
            .unwrap();
        let x_amo = b
            .add_column(column::Column::bounded(0, 100, column::Integrality::Continuous).unwrap())
            .unwrap();
        let z1 = b.add_column(column::Column::binary().unwrap()).unwrap();
        let z2 = b.add_column(column::Column::binary().unwrap()).unwrap();
        let z3 = b.add_column(column::Column::binary().unwrap()).unwrap();

        let clique_row = b
            .add_row(row::Row::equal(
                vec![(z1, 1), (z2, 1), (z3, 1)],
                1,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
        let eq_row = b
            .add_row(row::Row::at_least(
                vec![(x_eq, 1), (z1, -10), (z2, -25)],
                0,
                row::Origin::Model(row::Tag::new(1)),
            ))
            .unwrap();
        let amo_row = b
            .add_row(row::Row::equal(
                vec![(x_amo, 2), (z1, -5), (z2, -7)],
                0,
                row::Origin::Model(row::Tag::new(2)),
            ))
            .unwrap();
        let obj = b.objective(vec![(x_eq, 1)]).unwrap();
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

        let gub_links = vec![
            // z3 omitted in eq_row => weight 0, so [s_min, s_max] = [0, 25] initially, then [10, 25] once z3 = 0.
            tables::GubLink::new(
                (eq_row, Some(clique_row)),
                (x_eq, 1),
                (Some(0), None),
                graph::CliqueSense::ExactlyOne,
                vec![
                    tables::GubTerm::new(
                        graph::BinaryLiteral::new(z1, graph::LiteralPolarity::Positive),
                        10,
                    ),
                    tables::GubTerm::new(
                        graph::BinaryLiteral::new(z2, graph::LiteralPolarity::Positive),
                        25,
                    ),
                    tables::GubTerm::new(
                        graph::BinaryLiteral::new(z3, graph::LiteralPolarity::Positive),
                        0,
                    ),
                ],
                problem.validity(),
            ),
            // AtMostOne: 0 must stay included in [s_min, s_max] = [0, 7] until a member is fixed to 1.
            tables::GubLink::new(
                (amo_row, None),
                (x_amo, 2),
                (Some(0), Some(0)),
                graph::CliqueSense::AtMostOne,
                vec![
                    tables::GubTerm::new(
                        graph::BinaryLiteral::new(z1, graph::LiteralPolarity::Positive),
                        5,
                    ),
                    tables::GubTerm::new(
                        graph::BinaryLiteral::new(z2, graph::LiteralPolarity::Positive),
                        7,
                    ),
                ],
                problem.validity(),
            ),
        ];

        let mut prop = activity::ActivityPropagator::new(&problem).with_gub_links(&gub_links);
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        assert_eq!(
            prop.propagate(1_000, &mut clk),
            activity::PropagationVerdict::Holds
        );
        assert_eq!(
            prop.bounds(x_amo),
            Some((domain::Endpoint::Finite(0), domain::Endpoint::Finite(4)))
        );
        assert_eq!(
            prop.bounds(x_eq),
            Some((domain::Endpoint::Finite(0), domain::Endpoint::Finite(100)))
        );

        let mark = prop.mark();
        assert_eq!(
            prop.tighten(z3, domain::Side::Upper, 0),
            activity::PropagationVerdict::Holds
        );
        assert_eq!(
            prop.propagate(1_000, &mut clk),
            activity::PropagationVerdict::Holds
        );
        assert_eq!(
            prop.bounds(x_eq),
            Some((domain::Endpoint::Finite(10), domain::Endpoint::Finite(100)))
        );
        assert_eq!(
            prop.bounds(x_amo),
            Some((domain::Endpoint::Finite(0), domain::Endpoint::Finite(4)))
        );

        assert_eq!(
            prop.tighten(x_eq, domain::Side::Upper, 15),
            activity::PropagationVerdict::Holds
        );
        assert_eq!(
            prop.propagate(1_000, &mut clk),
            activity::PropagationVerdict::Holds
        );
        assert_eq!(
            prop.bounds(z2),
            Some((domain::Endpoint::Finite(0), domain::Endpoint::Finite(0)))
        );
        assert_eq!(
            prop.bounds(z1),
            Some((domain::Endpoint::Finite(1), domain::Endpoint::Finite(1)))
        );
        assert_eq!(
            prop.bounds(x_amo),
            Some((domain::Endpoint::Finite(2), domain::Endpoint::Finite(3)))
        );

        prop.undo(mark);
        assert_eq!(
            prop.bounds(x_eq),
            Some((domain::Endpoint::Finite(0), domain::Endpoint::Finite(100)))
        );
        assert_eq!(
            prop.tighten(x_amo, domain::Side::Lower, 4),
            activity::PropagationVerdict::Holds
        );
        assert_eq!(
            prop.propagate(1_000, &mut clk),
            activity::PropagationVerdict::Empty
        );
        assert_eq!(structure::Structure::new().gub_links.records().len(), 0);
    }

    #[test]
    fn clique_and_implication_propagation_tightens_and_rewinds() {
        let mut b = builder::Builder::new();
        let x0 = b
            .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
            .unwrap();
        let x1 = b
            .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
            .unwrap();
        let x2 = b
            .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
            .unwrap();
        let cap = b
            .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
            .unwrap();
        let obj = b.objective(vec![(cap, 1)]).unwrap();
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

        let mut st = structure::Structure::new();
        st.cliques.insert(graph::CliqueRecord::new(
            vec![
                graph::BinaryLiteral::new(x0, graph::LiteralPolarity::Positive),
                graph::BinaryLiteral::new(x1, graph::LiteralPolarity::Positive),
                graph::BinaryLiteral::new(x2, graph::LiteralPolarity::Positive),
            ],
            graph::CliqueSense::ExactlyOne,
            None,
            problem.validity(),
        ));
        st.implications.insert(graph::ImplicationRecord::new(
            x0,
            Some(graph::BoundImplication::new(cap, domain::Side::Upper, 4)),
            Some(graph::BoundImplication::new(cap, domain::Side::Upper, 2)),
            None,
            problem.validity(),
        ));

        let mut prop = activity::ActivityPropagator::new(&problem).with_structure(&st);
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        assert_eq!(
            prop.propagate(1_000, &mut clk),
            activity::PropagationVerdict::Holds
        );

        let mark = prop.mark();
        assert_eq!(
            prop.tighten(x0, domain::Side::Lower, 1),
            activity::PropagationVerdict::Holds
        );
        assert_eq!(
            prop.propagate(1_000, &mut clk),
            activity::PropagationVerdict::Holds
        );
        assert_eq!(
            prop.bounds(x1),
            Some((domain::Endpoint::Finite(0), domain::Endpoint::Finite(0)))
        );
        assert_eq!(
            prop.bounds(x2),
            Some((domain::Endpoint::Finite(0), domain::Endpoint::Finite(0)))
        );
        assert_eq!(
            prop.bounds(cap),
            Some((domain::Endpoint::Finite(0), domain::Endpoint::Finite(2)))
        );

        prop.undo(mark);
        assert_eq!(
            prop.bounds(cap),
            Some((domain::Endpoint::Finite(0), domain::Endpoint::Finite(10)))
        );

        // Contrapositive: tightening `cap >= 3` rules out `x0 == 1`, leaving `x0 == 0`.
        assert_eq!(
            prop.tighten(cap, domain::Side::Lower, 3),
            activity::PropagationVerdict::Holds
        );
        assert_eq!(
            prop.propagate(1_000, &mut clk),
            activity::PropagationVerdict::Holds
        );
        assert_eq!(
            prop.bounds(x0),
            Some((domain::Endpoint::Finite(0), domain::Endpoint::Finite(0)))
        );
        assert_eq!(
            prop.bounds(cap),
            Some((domain::Endpoint::Finite(3), domain::Endpoint::Finite(4)))
        );

        // If `x1 == 0` too, `ExactlyOne` forces `x2 == 1`.
        assert_eq!(
            prop.tighten(x1, domain::Side::Upper, 0),
            activity::PropagationVerdict::Holds
        );
        assert_eq!(
            prop.propagate(1_000, &mut clk),
            activity::PropagationVerdict::Holds
        );
        assert_eq!(
            prop.bounds(x2),
            Some((domain::Endpoint::Finite(1), domain::Endpoint::Finite(1)))
        );

        // Tightening `cap >= 5` contradicts the already-propagated `when_zero: cap <= 4`.
        assert_eq!(
            prop.tighten(cap, domain::Side::Lower, 5),
            activity::PropagationVerdict::Empty
        );
    }
}
