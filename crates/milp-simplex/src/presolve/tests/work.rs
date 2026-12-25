//! What the presolve passes charge for, and what they may leave out.

use proptest::prelude::*;

use milp_core::clock;

use crate::model::{self, builder, column, fixture, row};
use crate::presolve::{self, working};

fn presolve_scan(model: &model::Model) -> (presolve::Stats, u64) {
    let mut clock = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let presolve::Outcome::Presolved(presolved) =
        presolve::presolve_with_clock(model, presolve::PresolveConfig::default(), None, &mut clock)
    else {
        panic!("the model is feasible");
    };
    (
        presolved.stats(),
        clock.family_count(clock::CounterFamily::Scan),
    )
}

/// Dense covering rows nothing reduces, each with one more column than the last so none are
/// parallel, and one row a singleton column drops, which asks for a second round.
fn dense_with_one_reduction(rows: usize) -> model::Model {
    let mut b = builder::Builder::new();
    let columns: Vec<column::Id> = (0..rows * 4)
        .map(|_| b.column(fixture::bounds(0, 1)).unwrap())
        .collect();
    let slack = b.column(fixture::bounds(0, 1_000_000)).unwrap();
    let costs: Vec<_> = (3_i64..)
        .step_by(2)
        .zip(&columns)
        .map(|(cost, &column)| (column, cost))
        .collect();
    for at in 0..rows {
        let width = columns.len() - at;
        b.row(
            fixture::terms(columns.iter().take(width).map(|&column| (column, 1))),
            row::Range::AtLeast(2),
        )
        .unwrap();
    }
    let mut open: Vec<_> = columns.iter().take(3).map(|&column| (column, -1)).collect();
    open.push((slack, 1));
    b.row(fixture::terms(open), row::Range::AtLeast(0)).unwrap();
    b.objective(fixture::terms(costs)).unwrap().0.build()
}

#[test]
fn a_dense_model_is_read_a_few_times_whatever_the_rounds() {
    for rows in [8_usize, 16, 32] {
        let model = dense_with_one_reduction(rows);
        let (stats, scan) = presolve_scan(&model);
        assert_eq!(stats.columns.dual_col_singletons, 1);
        let lines = u64::from(model.rows() + model.columns());
        // Loading, the row pass, column signatures, and emission each read the matrix once.
        let most = 5 * model.nonzeros() + 20 * lines;
        assert!(scan <= most, "{rows} rows: scanned {scan}, at most {most}");
    }
}

#[test]
fn singleton_columns_of_one_row_share_its_activity() {
    let scan = |singletons: u32| {
        let mut b = builder::Builder::new();
        let mut terms = Vec::new();
        let mut costs = Vec::new();
        for at in 0..singletons {
            let column = b.column(fixture::bounds(0, 9)).unwrap();
            terms.push((column, 1));
            costs.push((column, 2 * i64::from(at) + 3));
        }
        b.row(fixture::terms(terms), row::Range::AtLeast(5))
            .unwrap();
        let model = b.objective(fixture::terms(costs)).unwrap().0.build();
        presolve_scan(&model).1
    };
    let (few, many) = (scan(50), scan(400));
    assert!(many <= 9 * few, "8 times the columns: {few} to {many}");
}

/// The cheapest of three parallel columns costs less than the two that merge.
#[test]
fn equal_columns_merge_beside_a_cheaper_parallel_one() {
    let mut b = builder::Builder::new();
    let columns: Vec<_> = (0..4)
        .map(|_| b.column(fixture::bounds(0, 4)).unwrap())
        .collect();
    for last in [1_i64, 2] {
        let coeffs = [1, 1, 1, last];
        b.row(
            fixture::terms(columns.iter().copied().zip(coeffs)),
            row::Range::AtLeast(6),
        )
        .unwrap();
    }
    let costs = columns.iter().copied().zip([5, 7, 7, 9]);
    let model = b.objective(fixture::terms(costs)).unwrap().0.build();
    let (stats, _) = presolve_scan(&model);
    assert_eq!(stats.columns.parallel_cols, 1);
}

proptest! {
    /// No two columns that could merge, or fix one another, are left out as unpairable.
    #[test]
    fn columns_that_can_pair_are_kept(
        specs in prop::collection::vec(
            (prop::collection::vec(-2_i64..=2, 3), 1_i64..4, -3_i64..=3, prop::bool::weighted(0.2)),
            2..8),
    ) {
        let mut b = builder::Builder::new();
        let columns: Vec<_> = specs
            .iter()
            .map(|&(.., open)| {
                let steering = if open { column::Steering::BOTH } else { column::Steering::NONE };
                b.steered(fixture::bounds(0, 5), steering).unwrap()
            })
            .collect();
        for at in 0..3 {
            let terms: Vec<_> = columns
                .iter()
                .zip(&specs)
                .filter_map(|(&column, (coeffs, scale, ..))| Some((column, coeffs.get(at)? * scale)))
                .filter(|&(_, coeff)| coeff != 0)
                .collect();
            prop_assume!(!terms.is_empty());
            b.row(fixture::terms(terms), row::Range::AtLeast(0)).unwrap();
        }
        let costs = columns
            .iter()
            .zip(&specs)
            .map(|(&column, (_, scale, cost, _))| (column, cost * scale))
            .filter(|&(_, cost)| cost != 0);
        let model = b.objective(fixture::terms(costs)).unwrap().0.build();
        let pairable = working::Working::from_model(&model).pairable_columns();
        for (at, (coeffs, _, cost, open)) in (0_u32..).zip(&specs) {
            let pairs = (0_u32..).zip(&specs).any(|(other, (theirs, _, price, opened))| {
                other != at && theirs == coeffs && (*open || *opened || price == cost)
            });
            let present = coeffs.iter().any(|&coeff| coeff != 0);
            prop_assert!(!(pairs && present) || pairable.contains(&at), "column {at}");
        }
    }

    /// A row the row pass calls settled is one activity propagation finds nothing in.
    #[test]
    fn settled_rows_tighten_nothing(
        boxes in prop::collection::vec((-6_i64..4, 0_i64..6, 0_u8..8), 2..6),
        rows in prop::collection::vec(
            (prop::collection::vec(-4_i64..=4, 6), -20_i64..20, 0_i64..25, 0_u8..3), 1..5),
    ) {
        let mut b = builder::Builder::new();
        let columns: Vec<_> = boxes
            .iter()
            .map(|&(lower, span, steering)| {
                let steering = match steering {
                    0 => column::Steering {
                        lower: column::SideRole::Steering,
                        upper: column::SideRole::Owned,
                    },
                    1 => column::Steering {
                        lower: column::SideRole::Owned,
                        upper: column::SideRole::Steering,
                    },
                    2 => column::Steering::BOTH,
                    _ => column::Steering::NONE,
                };
                let span = if steering.any() { span + 1 } else { span };
                b.steered(fixture::bounds(lower, lower + span), steering).unwrap()
            })
            .collect();
        for (coeffs, lower, span, side) in &rows {
            let terms: Vec<_> = columns
                .iter()
                .zip(coeffs)
                .filter(|&(_, &coeff)| coeff != 0)
                .map(|(&column, &coeff)| (column, coeff))
                .collect();
            if terms.is_empty() {
                continue;
            }
            let range = match side {
                0 => row::Range::AtLeast(*lower),
                1 => row::Range::AtMost(*lower),
                _ => row::Range::between(*lower, *lower + *span).unwrap(),
            };
            // The builder turns away a row its columns cannot reach.
            if b.row(fixture::terms(terms), range).is_err() {
                continue;
            }
        }
        let cost = columns.iter().take(1).map(|&column| (column, 1));
        let (b, _) = b.objective(fixture::terms(cost)).unwrap();
        let mut skipping = working::Working::from_model(&b.build());
        let (status, _) = skipping.process_rows().unwrap();
        prop_assume!(status == working::WorkingStatus::Ready);

        let mut visiting = skipping.clone();
        for row in &mut visiting.rows {
            row.seen = working::RowSeen::default();
        }
        let mut clock = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let skipped = skipping.propagate_activity_bounds(4, None, &mut clock).unwrap();
        let visited = visiting.propagate_activity_bounds(4, None, &mut clock).unwrap();
        prop_assert!(skipped == visited);
        prop_assert_eq!(skipping.stats, visiting.stats);
        if skipped == working::WorkingStatus::Ready {
            for (left, right) in skipping.cols.iter().zip(&visiting.cols) {
                prop_assert_eq!((left.lower, left.upper), (right.lower, right.upper));
            }
        }
    }
}
