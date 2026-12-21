//! First/final incumbent attribution tests: attribution is filled for solved models across a
//! size ladder and reading it never changes deterministic work, node counts, or objectives.

use milp::{model, options, outcome};

const STAGES: [&str; 6] = [
    "pre_lp",
    "root_lp",
    "root_cuts",
    "root_heuristics",
    "tree",
    "sub_mip",
];

/// Covering knapsack ladder: `n` binaries with mixed weights and a `>=` demand row.
fn covering_knapsack(n: usize) -> model::BuiltModel {
    let mut m = model::Model::new();
    let xs: Vec<model::Var> = (0..n).map(|_| m.bin_var().unwrap()).collect();
    let weights: model::LinearExpr = xs
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, i64::try_from(3 + (i * 7) % 11).unwrap()))
        .collect();
    let demand = i64::try_from(4 * n).unwrap();
    m.constrain(weights.ge(demand)).unwrap();
    let cost: model::LinearExpr = xs
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, i64::try_from(5 + (i * 13) % 17).unwrap()))
        .collect();
    m.minimize(cost).unwrap();
    m.build().unwrap()
}

#[test]
fn attribution_is_filled_and_reading_it_is_path_neutral_across_ladder() {
    let opts = options::Options::default();
    for n in [4_usize, 8, 16, 32] {
        let built = covering_knapsack(n);
        let quiet = built.solve(&opts).unwrap();
        let read = built.solve(&opts).unwrap();
        assert!(read.is_optimal(), "n={n}");

        let stats = read.stats();
        let first = stats.incumbents.first.expect("first incumbent attributed");
        let last = stats
            .incumbents
            .final_incumbent
            .expect("final incumbent attributed");
        assert!(STAGES.contains(&first.stage), "n={n}: {first:?}");
        assert!(STAGES.contains(&last.stage), "n={n}: {last:?}");
        assert!(!first.source.is_empty() && !last.source.is_empty());
        assert!(first.work_units <= last.work_units, "n={n}");

        // Path neutrality: the unread solve spends identical work and reaches the same optimum.
        let q = quiet.stats();
        assert_eq!(q.work_units, stats.work_units, "n={n}");
        assert_eq!(q.nodes, stats.nodes, "n={n}");
        assert_eq!(q.simplex_pivots, stats.simplex_pivots, "n={n}");
        assert_eq!(quiet.objective(), read.objective(), "n={n}");
        assert_eq!(q.incumbents.first, stats.incumbents.first, "n={n}");
        assert_eq!(
            q.incumbents.final_incumbent, stats.incumbents.final_incumbent,
            "n={n}"
        );
    }
}

#[test]
fn warm_start_is_attributed_as_start_before_lp() {
    let built = covering_knapsack(8);
    let ws = outcome::WarmStart::from_vec(vec![milp::exact::Rational::ONE; built.num_vars()]);
    let out = built
        .solve_with(&options::Options::default(), &[ws], None, None)
        .unwrap();
    let first = out.stats().incumbents.first.expect("first");
    assert_eq!(first.source, "start");
    assert_eq!(first.stage, "pre_lp");
    assert!(out.stats().incumbents.final_incumbent.is_some());
}

#[test]
fn infeasible_model_reports_no_attribution() {
    let mut m = model::Model::new();
    let b = m.bin_var().unwrap();
    m.constrain(b.le(0)).unwrap();
    m.constrain(b.ge(1)).unwrap();
    m.minimize(b).unwrap();
    let out = m
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert!(out.is_infeasible());
    assert_eq!(out.stats().incumbents.first, None);
    assert_eq!(out.stats().incumbents.final_incumbent, None);
}
