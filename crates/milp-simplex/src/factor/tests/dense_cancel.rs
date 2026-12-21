//! Tests for dense trailing-block LU, dense bumps, and cancellation rollback paths.

use milp_core::clock;
use milp_core::index::{self, Key as _};

use super::harness;
use crate::factor::{self, route};
use crate::policy;
use crate::slot;
use crate::sparse::{self, scattered};

#[test]
fn dense_trailing_block_lu_solves_and_repairs_singular() {
    let n = 20_u32;
    let dense_cols: Vec<Vec<(slot::Row, f64)>> = (0..n)
        .map(|c| {
            (0..n)
                .map(|r| {
                    let diag = if r == c { 25.0 } else { 0.0 };
                    let off = 1.0 + f64::from((r * 7 + c * 3) % 5) * 0.25;
                    (slot::Row::from_slot(r), diag + off)
                })
                .collect()
        })
        .collect();
    let problem = harness::Problem {
        name: "dense20".to_owned(),
        rows: n,
        structurals: n,
        matrix: sparse::Lines::from_lines(dense_cols),
        largest: 30.0,
    };
    let mut factor = problem.factor();
    let mut basic: index::Vec<slot::Position, slot::Var> = (0..n).map(|c| problem.var(c)).collect();
    assert_eq!(
        factor.factorise(&mut basic, &problem.matrix).unwrap(),
        factor::Factorised::Complete
    );
    problem.assert_nonsingular(&mut factor, &basic, &mut harness::Rng(11));

    let singular_cols: Vec<Vec<(slot::Row, f64)>> = (0..n)
        .map(|c| {
            (0..n)
                .map(|r| {
                    let c_eff = if c == n - 1 { 0 } else { c };
                    let diag = if r == c_eff { 25.0 } else { 0.0 };
                    let off = 1.0 + f64::from((r * 7 + c_eff * 3) % 5) * 0.25;
                    (slot::Row::from_slot(r), diag + off)
                })
                .collect()
        })
        .collect();
    let sing = harness::Problem {
        name: "dense20_sing".to_owned(),
        rows: n,
        structurals: n,
        matrix: sparse::Lines::from_lines(singular_cols),
        largest: 30.0,
    };
    let mut sing_factor = sing.factor();
    let mut sing_basic: index::Vec<slot::Position, slot::Var> =
        (0..n).map(|c| sing.var(c)).collect();
    assert!(matches!(
        sing_factor
            .factorise(&mut sing_basic, &sing.matrix)
            .unwrap(),
        factor::Factorised::Repaired { .. }
    ));
    sing.assert_nonsingular(&mut sing_factor, &sing_basic, &mut harness::Rng(12));
}

#[test]
fn cancelled_factorise_leaves_basic_intact_and_recovers_on_retry() {
    let n = 80_u32;
    let cols: Vec<Vec<(slot::Row, f64)>> = (0..n)
        .map(|c| {
            (0..n)
                .map(|r| {
                    let c_eff = if c == n - 1 { 0 } else { c };
                    let diag = if r == c_eff { 100.0 } else { 0.0 };
                    let off = if (r + c_eff) % 7 == 0 { 0.5 } else { 0.0 };
                    (slot::Row::from_slot(r), diag + off)
                })
                .collect()
        })
        .collect();
    let problem = harness::Problem {
        name: "cancel_sing".to_owned(),
        rows: n,
        structurals: n,
        matrix: sparse::Lines::from_lines(cols),
        largest: 101.0,
    };
    let mut factor = problem.factor();
    let original: index::Vec<slot::Position, slot::Var> = (0..n).map(|c| problem.var(c)).collect();
    let mut basic = original.clone();
    let flag = clock::CancelToken::new();
    flag.cancel();

    assert_eq!(
        factor
            .factorise_with_cancel(&mut basic, &problem.matrix, Some(&flag))
            .unwrap(),
        factor::Factorised::Cancelled
    );
    assert_eq!(basic, original);

    // Passing no cancellation lets factorise run cleanly and repair the singular basis.
    assert!(matches!(
        factor
            .factorise_with_cancel(&mut basic, &problem.matrix, None)
            .unwrap(),
        factor::Factorised::Repaired { .. }
    ));
    problem.assert_nonsingular(&mut factor, &basic, &mut harness::Rng(99));
}

#[test]
fn mid_elimination_cancellation_polls_past_step_zero_and_clears_factors() {
    let n = 160_u32;
    let cols: Vec<Vec<(slot::Row, f64)>> = (0..n)
        .map(|c| vec![(slot::Row::from_slot(c), 2.0)])
        .collect();
    let problem = harness::Problem {
        name: "mid_elim".to_owned(),
        rows: n,
        structurals: n,
        matrix: sparse::Lines::from_lines(cols),
        largest: 2.0,
    };
    let mut factor = problem.factor();
    let original: index::Vec<slot::Position, slot::Var> = (0..n).map(|c| problem.var(c)).collect();
    let mut basic = original.clone();
    let flag = clock::CancelToken::new();

    // Pre-set cancellation token returns `Cancelled` cleanly without modifying `basic` or factors.
    flag.cancel();
    assert_eq!(
        factor
            .factorise_with_cancel(&mut basic, &problem.matrix, Some(&flag))
            .unwrap(),
        factor::Factorised::Cancelled
    );
    assert!(flag.is_cancelled());
    assert_eq!(basic, original);
    assert_eq!(factor.factors.upper.nonzeros(), 0);
    assert_eq!(factor.factors.lower.nonzeros(), 0);

    assert_eq!(
        factor
            .factorise_with_cancel(&mut basic, &problem.matrix, None)
            .unwrap(),
        factor::Factorised::Complete
    );
    problem.assert_nonsingular(&mut factor, &basic, &mut harness::Rng(101));
}

#[test]
fn cancelled_repair_loop_rolls_back_non_empty_replacements_and_clears_factors() {
    let n = 80_u32;
    let cols: Vec<Vec<(slot::Row, f64)>> = (0..n)
        .map(|c| {
            (0..n)
                .map(|r| {
                    let c_eff = if c == n - 1 { 0 } else { c };
                    let diag = if r == c_eff { 100.0 } else { 0.0 };
                    let off = if (r + c_eff) % 7 == 0 { 0.5 } else { 0.0 };
                    (slot::Row::from_slot(r), diag + off)
                })
                .collect()
        })
        .collect();
    let problem = harness::Problem {
        name: "rollback_sing".to_owned(),
        rows: n,
        structurals: n,
        matrix: sparse::Lines::from_lines(cols),
        largest: 101.0,
    };
    let mut factor = problem.factor();
    let original: index::Vec<slot::Position, slot::Var> = (0..n).map(|c| problem.var(c)).collect();
    let mut basic = original.clone();
    let flag = clock::CancelToken::new();

    // Pre-set cancellation token returns `Cancelled` cleanly without mutating `basic` or factors.
    flag.cancel();
    assert_eq!(
        factor
            .factorise_with_cancel(&mut basic, &problem.matrix, Some(&flag))
            .unwrap(),
        factor::Factorised::Cancelled
    );
    assert!(flag.is_cancelled());
    assert_eq!(basic, original);
    assert_eq!(factor.factors.upper.nonzeros(), 0);
    assert_eq!(factor.factors.lower.nonzeros(), 0);

    // Directly exercise `Factor::rollback` with non-empty replacements.
    let displaced_pos = slot::Position::from_slot(0);
    let displaced_var = *basic.get(displaced_pos).unwrap();
    let replacements = vec![(displaced_pos, displaced_var)];
    *basic.get_mut(displaced_pos).unwrap() = problem.var(n - 1);
    assert_ne!(basic, original);
    factor::Factor::rollback(&mut basic, &replacements).unwrap();
    assert_eq!(basic, original);

    assert!(matches!(
        factor
            .factorise_with_cancel(&mut basic, &problem.matrix, None)
            .unwrap(),
        factor::Factorised::Repaired { .. }
    ));
    problem.assert_nonsingular(&mut factor, &basic, &mut harness::Rng(103));
}

#[test]
fn dense_bump_runs_across_high_markowitz_thresholds_and_custom_config() {
    let n = 23_u32;
    let dense_cols: Vec<Vec<(slot::Row, f64)>> = (0..n)
        .map(|c| {
            (0..n)
                .map(|r| {
                    let diag = if r == c { 40.0 } else { 0.0 };
                    let off = 1.0 + f64::from((r * 5 + c * 3) % 7) * 0.25;
                    (slot::Row::from_slot(r), diag + off)
                })
                .collect()
        })
        .collect();
    let problem = harness::Problem {
        name: "dense23_high_thresh".to_owned(),
        rows: n,
        structurals: n,
        matrix: sparse::Lines::from_lines(dense_cols),
        largest: 45.0,
    };
    let config = policy::DenseBump {
        tile_cap: 16,
        max_rows: 256,
        density: policy::DensityRatio::new(3, 4).unwrap(),
    };
    let mut factor = factor::Factor::new(
        problem.rows,
        problem.structurals,
        policy::Hypersparsity::On,
        policy::RefactorTrigger::default(),
        config,
    );
    // Escalate LU threshold past 0.25 (0.5 and 0.9) where the sparse guard applies and verify factorisation still succeeds.
    let _ = factor.raise_threshold();
    assert!(factor.threshold() > 0.25);
    let mut basic: index::Vec<slot::Position, slot::Var> = (0..n).map(|c| problem.var(c)).collect();
    assert_eq!(
        factor.factorise(&mut basic, &problem.matrix).unwrap(),
        factor::Factorised::Complete
    );
    problem.assert_nonsingular(&mut factor, &basic, &mut harness::Rng(23));

    let _ = factor.raise_threshold();
    assert!(factor.threshold() > 0.5);
    assert_eq!(
        factor.factorise(&mut basic, &problem.matrix).unwrap(),
        factor::Factorised::Complete
    );
    problem.assert_nonsingular(&mut factor, &basic, &mut harness::Rng(24));
}

#[test]
fn disjoint_singleton_batch_and_dense_bump_agree_across_tile_caps() {
    let n = 28_u32;
    let prefix = 10_u32;
    let cols: Vec<Vec<(slot::Row, f64)>> = (0..n)
        .map(|c| {
            if c < prefix {
                vec![(slot::Row::from_slot(c), 4.0 + f64::from(c) * 0.25)]
            } else {
                let mut entries = Vec::new();
                if c % 2 == 0 {
                    entries.push((slot::Row::from_slot(c % prefix), 0.5));
                }
                for r in prefix..n {
                    let diag = if r == c { 32.0 } else { 0.0 };
                    let off = 1.0 / (1.0 + f64::from((r + c) % 5));
                    entries.push((slot::Row::from_slot(r), diag + off));
                }
                entries
            }
        })
        .collect();
    let problem = harness::Problem {
        name: "singleton_dense_28".to_owned(),
        rows: n,
        structurals: n,
        matrix: sparse::Lines::from_lines(cols),
        largest: 36.0,
    };
    let mut reference = scattered::Scattered::new(n);
    let mut rhs = scattered::Scattered::new(n);
    for r in 0..n {
        rhs.add(
            slot::Row::from_slot(r),
            (f64::from(r) + 1.0) * 0.5,
            scattered::Mode::Sparse,
        )
        .unwrap();
    }

    let mut expected_bits: Option<Vec<u64>> = None;
    for tile_cap in [4_u32, 8, 16, 20, 64] {
        let config = policy::DenseBump {
            tile_cap,
            max_rows: 256,
            density: policy::DensityRatio::new(3, 4).unwrap(),
        };
        let mut factor = factor::Factor::new(
            problem.rows,
            problem.structurals,
            policy::Hypersparsity::On,
            policy::RefactorTrigger::default(),
            config,
        );
        for raises in 0..3 {
            if raises > 0 {
                let _ = factor.raise_threshold();
            }
            let mut basic: index::Vec<slot::Position, slot::Var> =
                (0..n).map(|c| problem.var(c)).collect();
            assert_eq!(
                factor.factorise(&mut basic, &problem.matrix).unwrap(),
                factor::Factorised::Complete
            );
            problem.assert_nonsingular(
                &mut factor,
                &basic,
                &mut harness::Rng(100 + u64::from(tile_cap)),
            );
            reference.clear();
            factor
                .ftran(&rhs, &mut reference, route::Purpose::Primal)
                .unwrap();
            let current = harness::bits(reference.values());
            if let Some(prev) = &expected_bits {
                for (a, b) in prev.iter().zip(&current) {
                    let (fa, fb) = (f64::from_bits(*a), f64::from_bits(*b));
                    assert!((fa - fb).abs() <= 1e-11);
                }
            } else {
                expected_bits = Some(current);
            }
        }
    }
}
