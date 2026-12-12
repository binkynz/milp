#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! Tree progress telemetry: searched trees report a closed weight fraction and remaining-work
//! estimate across a size ladder, and the reported values are deterministic.

use milp::{model, options, outcome};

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

/// Collects `(work, ppm, remaining)` from every committed epoch.
#[derive(Default)]
struct EpochTrace(Vec<(u64, u32, Option<u64>)>);

impl outcome::Observer for EpochTrace {
    fn on_event(&mut self, event: &outcome::ProgressEvent) {
        if let outcome::ProgressEvent::EpochCommitted {
            work_units,
            tree_progress_ppm,
            tree_remaining_work_units,
            ..
        } = event
        {
            self.0
                .push((*work_units, *tree_progress_ppm, *tree_remaining_work_units));
        }
    }
}

#[test]
fn epoch_events_carry_the_tree_estimate_across_ladder() {
    let opts = options::Options::default();
    let mut traced = 0;
    for n in [10_usize, 20, 30, 40] {
        let built = two_row_knapsack(n);
        let mut trace = EpochTrace::default();
        let out = built
            .solve_with(&opts, &[], None, Some(&mut trace))
            .unwrap();
        let mut again = EpochTrace::default();
        built
            .solve_with(&opts, &[], None, Some(&mut again))
            .unwrap();
        assert_eq!(trace.0, again.0, "n={n}");
        let Some(&(_, last_ppm, last_remaining)) = trace.0.last() else {
            continue;
        };
        traced += 1;
        assert!(trace.0.iter().all(|&(_, ppm, _)| ppm <= 1_000_000), "n={n}");
        assert_eq!(last_ppm, out.stats().tree_progress_ppm, "n={n}");
        assert_eq!(
            last_remaining,
            out.stats().tree_remaining_work_units,
            "n={n}"
        );
    }
    assert!(traced > 0, "ladder never committed an epoch");
}
