#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! Tree progress telemetry: searched trees report a progress fraction and remaining-work
//! estimate across a size ladder, and the reported values are deterministic.

use milp::{exact, model, options, outcome};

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
            // The optimality proof prunes every node still open, so the whole tree closes.
            searched += 1;
            assert_eq!(stats.tree_progress_ppm, 1_000_000, "n={n}: {stats:?}");
            assert_eq!(stats.tree_remaining_work_units, Some(0), "n={n}");
        }
    }
    assert!(searched > 0, "ladder never branched");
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
        // Only a closed tree reports full progress, and it has nothing left.
        assert!(
            trace
                .0
                .iter()
                .all(|&(_, ppm, rest)| ppm < 1_000_000 || rest == Some(0)),
            "n={n}"
        );
        // A proof after the last commit closes the open weight, so statistics end at one.
        assert!(out.is_optimal(), "n={n}");
        assert!(last_ppm <= out.stats().tree_progress_ppm, "n={n}");
        assert_eq!(out.stats().tree_progress_ppm, 1_000_000, "n={n}");
        assert_eq!(out.stats().tree_remaining_work_units, Some(0), "n={n}");
        if last_ppm == 1_000_000 {
            assert_eq!(last_remaining, Some(0), "n={n}");
        }
    }
    assert!(traced > 0, "ladder never committed an epoch");
}

/// Dual bounds (`DualBoundImproved` and epoch commits) and incumbents of level 0, in order.
#[derive(Default)]
struct BoundTrace {
    root_bounds: Vec<(u64, exact::Rational)>,
    epoch_bounds: Vec<exact::Rational>,
    incumbents: Vec<exact::Rational>,
    first_epoch_at: Option<usize>,
    stamps: Vec<u64>,
}

impl outcome::Observer for BoundTrace {
    fn on_event(&mut self, event: &outcome::ProgressEvent) {
        match event {
            outcome::ProgressEvent::DualBoundImproved {
                dual_bound,
                work_units,
                ..
            } => {
                self.root_bounds.push((*work_units, dual_bound.clone()));
                self.stamps.push(*work_units);
            }
            outcome::ProgressEvent::EpochCommitted {
                dual_bound,
                work_units,
                ..
            } => {
                self.first_epoch_at.get_or_insert(self.root_bounds.len());
                self.epoch_bounds.extend(dual_bound.clone());
                self.stamps.push(*work_units);
            }
            outcome::ProgressEvent::IncumbentAccepted {
                objective,
                work_units,
                ..
            } => {
                self.incumbents.push(objective.clone());
                self.stamps.push(*work_units);
            }
            _ => {}
        }
    }
}

/// Checks a maximization trace: every reported bound is valid (at least the optimum), root bounds
/// strictly tighten, no root bound is weaker than an earlier epoch bound, and stamps never
/// decrease.
fn check_max_trace(trace: &BoundTrace, optimum: &exact::Rational, label: &str) {
    assert!(
        !trace.root_bounds.is_empty(),
        "{label}: no root bound reported"
    );
    assert!(
        trace.root_bounds.iter().all(|(_, b)| b >= optimum),
        "{label}: invalid bound below the optimum {optimum}"
    );
    assert!(
        trace
            .root_bounds
            .iter()
            .zip(trace.root_bounds.iter().skip(1))
            .all(|(a, b)| b.1 < a.1),
        "{label}: root bounds not strictly tightening"
    );
    assert!(
        trace
            .stamps
            .iter()
            .zip(trace.stamps.iter().skip(1))
            .all(|(a, b)| a <= b),
        "{label}: stamps {:?}",
        trace.stamps
    );
    if let (Some(at), Some(first_epoch)) = (trace.first_epoch_at, trace.epoch_bounds.first()) {
        assert!(
            at > 0,
            "{label}: root bound arrived only after the first epoch"
        );
        assert!(
            trace
                .root_bounds
                .iter()
                .skip(at)
                .all(|(_, b)| b < first_epoch)
        );
    }
}

#[test]
fn root_dual_bounds_reach_observers_before_the_tree_across_ladder() {
    let opts = options::Options::default();
    for n in [10_usize, 20, 30, 40] {
        let built = two_row_knapsack(n);
        let mut trace = BoundTrace::default();
        let out = built
            .solve_with(&opts, &[], None, Some(&mut trace))
            .unwrap();
        let mut again = BoundTrace::default();
        built
            .solve_with(&opts, &[], None, Some(&mut again))
            .unwrap();
        assert_eq!(trace.root_bounds, again.root_bounds, "n={n}");
        let optimum = out.objective().unwrap().clone();
        check_max_trace(&trace, &optimum, &format!("n={n}"));
    }
}

#[test]
fn component_values_are_lifted_to_the_level_across_ladder() {
    // `k` disjoint knapsacks: each component's bound covers only its own variables.
    let opts = options::Options::default();
    for k in [1_usize, 2, 3] {
        let mut m = model::Model::new();
        let mut terms: Vec<(model::Var, i64)> = Vec::new();
        for c in 0..k {
            let n = 12 + 4 * c;
            let xs: Vec<model::Var> = (0..n).map(|_| m.bin_var().unwrap()).collect();
            let row: model::LinearExpr = xs
                .iter()
                .enumerate()
                .map(|(i, &v)| (v, i64::try_from(4 + (i * 7) % 23).unwrap()))
                .collect();
            m.constrain(row.le(i64::try_from(5 * n + 1).unwrap()))
                .unwrap();
            for (i, &v) in xs.iter().enumerate() {
                terms.push((v, i64::try_from(9 + (i * 5 + c) % 19).unwrap()));
            }
        }
        m.maximize(terms.into_iter().collect::<model::LinearExpr>())
            .unwrap();
        let built = m.build().unwrap();
        let mut trace = BoundTrace::default();
        let out = built
            .solve_with(&opts, &[], None, Some(&mut trace))
            .unwrap();
        assert!(out.is_optimal(), "k={k}");
        let optimum = out.objective().unwrap().clone();
        // Component values are lifted to the whole objective: every bound covers the optimum
        // and the last incumbent reported is the optimum itself, not one component's share.
        check_max_trace(&trace, &optimum, &format!("k={k}"));
        assert!(trace.epoch_bounds.iter().all(|b| *b >= optimum), "k={k}");
        assert_eq!(trace.incumbents.last(), Some(&optimum), "k={k}");
    }
}

#[test]
fn partial_multi_block_stop_never_reports_closed_tree_progress() {
    // Block 0 is small and closes Optimal; Block 1 is large and stays open under a tight budget.
    let mut m = model::Model::new();
    let b0_vars: Vec<model::Var> = (0..8).map(|_| m.bin_var().unwrap()).collect();
    let r0: model::LinearExpr = b0_vars
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, i64::try_from(3 + i % 5).unwrap()))
        .collect();
    m.constrain(r0.le(17)).unwrap();
    let obj0: model::LinearExpr = b0_vars
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, i64::try_from(5 + i % 7).unwrap()))
        .collect();

    let b1_vars: Vec<model::Var> = (0..36).map(|_| m.bin_var().unwrap()).collect();
    let r1_a: model::LinearExpr = b1_vars
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, i64::try_from(4 + (i * 7) % 23).unwrap()))
        .collect();
    let r1_b: model::LinearExpr = b1_vars
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, i64::try_from(3 + (i * 11) % 23).unwrap()))
        .collect();
    m.constrain(r1_a.le(181)).unwrap();
    m.constrain(r1_b.le(181)).unwrap();
    let obj1: model::LinearExpr = b1_vars
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, i64::try_from(9 + (i * 5) % 19).unwrap()))
        .collect();

    m.maximize(obj0 + obj1).unwrap();
    let built = m.build().unwrap();

    for budget in [150_u64, 400, 900] {
        let opts = options::Options::new()
            .with_effort(options::Effort::SearchOnly)
            .with_budget(options::Budget::Work(
                options::WorkUnits::new(budget).unwrap(),
            ));
        let out = built.solve(&opts).unwrap();
        if !out.is_optimal() {
            assert!(
                out.stats().tree_progress_ppm < 1_000_000,
                "budget={budget}: open multi-block MIP falsely reported closed tree_progress_ppm"
            );
        }
    }
}
