#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! Tree progress telemetry: searched trees report a closed weight fraction and remaining-work
//! estimate across a size ladder, and the reported values are deterministic.

use milp::{model, options};

/// Two-row multi-dimensional knapsack: `n` binaries, odd capacities and correlated values, so
/// the relaxation stays fractional and the solve branches.
fn two_row_knapsack(n: usize) -> model::BuiltModel {
    let mut m = model::Model::new();
    let xs: Vec<model::Var> = (0..n).map(|_| m.bin_var().unwrap()).collect();
    let row = |mult: usize, add: usize| -> model::LinearExpr {
        xs.iter()
            .enumerate()
            .map(|(i, &v)| (v, i64::try_from(add + (i * mult) % 23).unwrap()))
            .collect()
    };
    let cap = i64::try_from(5 * n + 1).unwrap();
    m.constrain(row(7, 4).le(cap)).unwrap();
    m.constrain(row(11, 3).le(cap)).unwrap();
    let value: model::LinearExpr = xs
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, i64::try_from(9 + (i * 5) % 19).unwrap()))
        .collect();
    m.maximize(value).unwrap();
    m.build().unwrap()
}

#[test]
fn searched_trees_report_progress_across_ladder() {
    let opts = options::Options::default();
    let mut searched = 0;
    let mut closed = 0;
    for n in [10_usize, 20, 30, 40] {
        let built = two_row_knapsack(n);
        let out = built.solve(&opts).unwrap();
        let again = built.solve(&opts).unwrap();
        let stats = out.stats();
        assert!(out.is_optimal(), "n={n}");
        assert_eq!(stats.tree_progress_ppm, again.stats().tree_progress_ppm);
        assert_eq!(
            stats.tree_remaining_work_units,
            again.stats().tree_remaining_work_units
        );
        assert!(stats.tree_progress_ppm <= 1_000_000, "n={n}");
        if stats.nodes > 1 {
            searched += 1;
            assert!(stats.tree_progress_ppm > 0, "n={n}: {stats:?}");
            if stats.tree_progress_ppm == 1_000_000 {
                closed += 1;
                assert_eq!(stats.tree_remaining_work_units, Some(0), "n={n}");
            }
        }
    }
    assert!(searched > 0, "ladder never branched");
    assert!(closed > 0, "no searched tree closed its full weight");
}

#[test]
fn models_solved_without_a_tree_report_no_progress() {
    let mut m = model::Model::new();
    let x = m.int_var(0..=5).unwrap();
    m.maximize(x).unwrap();
    let out = m
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert!(out.is_optimal());
    assert_eq!(out.stats().tree_progress_ppm, 0);
    assert_eq!(out.stats().tree_remaining_work_units, None);
}
