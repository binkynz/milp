//! Tests for Forrest-Tomlin updates, row etas, order compaction, and update rebuild triggers.

use milp_core::index::{self, Key as _};

use super::harness;
use crate::factor::{self, eta, policy as factor_policy, route};
use crate::policy;
use crate::slot;
use crate::sparse::{self, scattered};

#[test]
fn forrest_tomlin_agrees_with_product_form() {
    for (seed, problem) in (1_u64..).zip(harness::Problem::generated()) {
        let mut rng = harness::Rng(seed);
        let mut basic = problem.walk(&mut rng, problem.rows / 2);
        let mut ours = problem.factor();
        assert_eq!(
            ours.factorise(&mut basic, &problem.matrix).unwrap(),
            factor::Factorised::Complete
        );

        let mut base = problem.factor();
        let mut copy = basic.clone();
        base.factorise(&mut copy, &problem.matrix).unwrap();
        let mut oracle = harness::ProductForm::new(base, problem.rows);

        let mut updates = 0;
        let mut refactors = 0;
        for step in 0..80 {
            let entering = problem.nonbasic(&mut rng, &basic);
            let column = problem.column(entering);
            let mut alpha = scattered::Scattered::new(problem.rows);
            ours.ftran(&column, &mut alpha, route::Purpose::Entering)
                .unwrap();

            let reference = oracle.ftran(&column);
            let dense: Vec<f64> = (0..problem.rows)
                .map(|slot| alpha.value(slot::Position::from_slot(slot)).unwrap())
                .collect();
            harness::agreement(&problem.name, step, &dense, &reference);

            let pairs: Vec<(slot::Position, f64)> = (0_u32..)
                .zip(&reference)
                .filter(|&(_, &value)| value != 0.0)
                .map(|(slot, &value)| (slot::Position::from_slot(slot), value))
                .collect();
            let Some(leaving) = harness::Problem::leaving(&mut rng, &pairs) else {
                continue;
            };

            let reason = ours.update(leaving).unwrap();
            *basic.get_mut(leaving).unwrap() = entering;
            updates += 1;
            let fill = (ours.factors.upper.nonzeros() + ours.factors.update.nonzeros()) as f64;
            let grown = fill > policy::FILL_GROWTH * ours.schedule.policy.factorised() as f64;
            assert!(
                matches!(
                    (reason, grown),
                    (None, false)
                        | (Some(factor_policy::Reason::SmallDiagonal), _)
                        | (Some(factor_policy::Reason::FillGrowth), true)
                ),
                "{}: step {step}: {reason:?} at fill {fill}",
                problem.name
            );
            if reason.is_some() {
                refactors += 1;
                assert_eq!(
                    ours.factorise(&mut basic, &problem.matrix).unwrap(),
                    factor::Factorised::Complete,
                    "{}",
                    problem.name
                );
                let mut base = problem.factor();
                base.factorise(&mut basic.clone(), &problem.matrix).unwrap();
                oracle = harness::ProductForm::new(base, problem.rows);
            } else {
                oracle.push(leaving, &reference);
            }

            for _ in 0..3 {
                let rhs = problem.random_rows(&mut rng);
                let x = problem.solve(&mut ours, &rhs);
                harness::agreement(&problem.name, step, &x, &oracle.ftran(&rhs));

                let rhs = problem.random_positions(&mut rng);
                let y = problem.solve_transposed(&mut ours, &rhs);
                harness::agreement(&problem.name, step, &y, &oracle.btran(&rhs));
            }
        }

        assert!(updates >= 20, "{}: only {updates} updates", problem.name);
        assert!(refactors <= 4, "{}: {refactors} rebuilds", problem.name);
        problem.assert_nonsingular(&mut ours, &basic, &mut rng);
    }
}

#[test]
fn update_without_a_kept_spike_is_an_invariant_error() {
    let problem = harness::small(&[(0, 1)], &[&[(0, 1)]]);
    let mut basic = problem.slack();
    let mut factor = problem.factor();
    factor.factorise(&mut basic, &problem.matrix).unwrap();

    let mut alpha = scattered::Scattered::new(problem.rows);
    factor
        .ftran(
            &problem.column(problem.var(0)),
            &mut alpha,
            route::Purpose::Primal,
        )
        .unwrap();
    assert!(factor.update(slot::Position::from_slot(0),).is_err());
}

#[test]
fn small_diagonal_asks_for_a_rebuild() {
    let problem = harness::small(&[(0, 1), (0, 1)], &[&[(0, 1), (1, 1)], &[(0, 1), (1, 1)]]);
    let mut basic = problem.slack();
    let mut factor = problem.factor();
    factor.factorise(&mut basic, &problem.matrix).unwrap();

    let mut alpha = scattered::Scattered::new(problem.rows);
    factor
        .ftran(
            &problem.column(problem.var(0)),
            &mut alpha,
            route::Purpose::Entering,
        )
        .unwrap();
    assert_eq!(factor.update(slot::Position::from_slot(0),).unwrap(), None);

    factor
        .ftran(
            &problem.column(problem.var(1)),
            &mut alpha,
            route::Purpose::Entering,
        )
        .unwrap();
    assert_eq!(
        factor.update(slot::Position::from_slot(1),).unwrap(),
        Some(factor_policy::Reason::SmallDiagonal)
    );
}

#[test]
fn discard_keeps_an_earlier_kept_spike() {
    let problem = harness::small(&[(0, 1), (0, 1)], &[&[(0, 2), (1, 1)], &[(0, 1), (1, 3)]]);
    let mut basic = problem.slack();
    let mut factor = problem.factor();
    factor.factorise(&mut basic, &problem.matrix).unwrap();
    let mut oracle = harness::ProductForm::new(factor.clone(), problem.rows);

    let entering = problem.var(0);
    let column = problem.column(entering);
    let mut alpha = scattered::Scattered::new(problem.rows);
    factor
        .ftran(&column, &mut alpha, route::Purpose::Entering)
        .unwrap();
    let reference = oracle.ftran(&column);

    let mut other = scattered::Scattered::new(problem.rows);
    factor
        .ftran(
            &problem.column(problem.var(1)),
            &mut other,
            route::Purpose::Primal,
        )
        .unwrap();

    let leaving = slot::Position::from_slot(0);
    assert_eq!(factor.update(leaving).unwrap(), None);
    *basic.get_mut(leaving).unwrap() = entering;
    oracle.push(leaving, &reference);

    let mut rng = harness::Rng(6);
    for step in 0..5 {
        let rhs = problem.random_rows(&mut rng);
        let x = problem.solve(&mut factor, &rhs);
        harness::agreement(&problem.name, step, &x, &oracle.ftran(&rhs));

        let rhs = problem.random_positions(&mut rng);
        let y = problem.solve_transposed(&mut factor, &rhs);
        harness::agreement(&problem.name, step, &y, &oracle.btran(&rhs));
    }
    problem.assert_nonsingular(&mut factor, &basic, &mut rng);
}

#[test]
fn threshold_defers_a_small_row_singleton() {
    let problem = harness::small(
        &[(0, 1), (0, 1), (0, 1)],
        &[
            &[(0, 1)],
            &[(0, 1_000_000), (1, 1), (2, 1)],
            &[(0, 1_000_000), (1, 1), (2, 2)],
        ],
    );
    let mut basic = index::Vec::new();
    for column in 0..3 {
        basic.push(problem.var(column));
    }

    let mut factor = problem.factor();
    assert_eq!(
        factor.factorise(&mut basic, &problem.matrix).unwrap(),
        factor::Factorised::Complete
    );
    assert_ne!(factor.factors.upper.rank(slot::Row::from_slot(0)), Some(0));
    problem.assert_nonsingular(&mut factor, &basic, &mut harness::Rng(8));
}

#[test]
fn small_diagonal_is_relative_to_the_spike() {
    let reason = |pivot: i64| {
        let problem = harness::small(
            &[(0, 1), (0, 1)],
            &[&[(0, pivot), (1, 1)], &[(0, pivot - 1), (1, 1)]],
        );
        let mut basic = problem.slack();
        let mut factor = problem.factor();
        factor.factorise(&mut basic, &problem.matrix).unwrap();

        let mut alpha = scattered::Scattered::new(problem.rows);
        factor
            .ftran(
                &problem.column(problem.var(0)),
                &mut alpha,
                route::Purpose::Entering,
            )
            .unwrap();
        assert_eq!(factor.update(slot::Position::from_slot(0),).unwrap(), None);

        factor
            .ftran(
                &problem.column(problem.var(1)),
                &mut alpha,
                route::Purpose::Entering,
            )
            .unwrap();
        factor.update(slot::Position::from_slot(1)).unwrap()
    };

    assert_eq!(
        reason(1_000_000_000_000),
        Some(factor_policy::Reason::SmallDiagonal)
    );
    assert_eq!(
        reason(1_100_000_000),
        Some(factor_policy::Reason::SmallDiagonal)
    );
    assert_eq!(reason(900_000_000), None);
}

#[test]
fn update_limit_asks_for_a_rebuild() {
    let problem = harness::small(&[(0, 1)], &[&[(0, 1)]]);
    let mut basic = problem.slack();
    let mut factor = problem.factor();
    factor.factorise(&mut basic, &problem.matrix).unwrap();

    for update in 1..=policy::RefactorTrigger::UpdateLimit.limit(0) {
        let entering = problem.var(update % 2);
        let mut alpha = scattered::Scattered::new(problem.rows);
        factor
            .ftran(
                &problem.column(entering),
                &mut alpha,
                route::Purpose::Entering,
            )
            .unwrap();

        let expected = (update == policy::RefactorTrigger::UpdateLimit.limit(0))
            .then_some(factor_policy::Reason::UpdateLimit);
        assert_eq!(
            factor.update(slot::Position::from_slot(0),).unwrap(),
            expected,
            "update {update}"
        );
    }
}

#[test]
fn fill_growth_asks_for_a_rebuild() {
    let problem = harness::small(
        &[(0, 1), (0, 1), (0, 1), (0, 1)],
        &[
            &[(0, 4), (1, 1), (2, 1), (3, 1)],
            &[(0, 1), (1, 4), (2, 1), (3, 1)],
            &[(0, 1), (1, 1), (2, 4), (3, 1)],
            &[(0, 1), (1, 1), (2, 1), (3, 4)],
        ],
    );
    let mut basic = problem.slack();
    let mut factor = problem.factor();
    factor.factorise(&mut basic, &problem.matrix).unwrap();

    let mut grown = 0;
    for column in 0..problem.structurals {
        let mut alpha = scattered::Scattered::new(problem.rows);
        factor
            .ftran(
                &problem.column(problem.var(column)),
                &mut alpha,
                route::Purpose::Entering,
            )
            .unwrap();

        let reason = factor.update(slot::Position::from_slot(column)).unwrap();
        let fill = (factor.factors.upper.nonzeros() + factor.factors.update.nonzeros()) as f64;
        let expected = (fill > policy::FILL_GROWTH * factor.schedule.policy.factorised() as f64)
            .then_some(factor_policy::Reason::FillGrowth);
        assert_eq!(reason, expected, "column {column} at fill {fill}");
        grown += usize::from(reason.is_some());
    }

    assert!(grown > 0);
}

#[test]
fn forrest_tomlin_replace_deduplicates_overlapping_rows_and_preserves_solves() {
    // 6x6 dense upper-triangular matrix so leaving rows touch shared downstream columns
    // and multiple Forrest-Tomlin replacements hit the same `after` positions.
    let problem = harness::small(
        &[(0, 1); 12],
        &[
            &[
                (0, 10),
                (1, 2),
                (2, 1),
                (3, 1),
                (4, 1),
                (5, 1),
                (6, 3),
                (7, 1),
            ],
            &[(1, 10), (2, 3), (3, 1), (4, 2), (5, 1), (7, 2), (8, 1)],
            &[(2, 10), (3, 2), (4, 1), (5, 2), (8, 3), (9, 1)],
            &[(3, 10), (4, 3), (5, 1), (9, 2), (10, 1)],
            &[(4, 10), (5, 2), (10, 3), (11, 1)],
            &[(5, 10), (6, 1), (7, 1), (8, 1), (9, 1), (10, 1), (11, 4)],
        ],
    );
    let mut basic = problem.slack();
    for slot in 0..6 {
        *basic.get_mut(slot::Position::from_slot(slot)).unwrap() = problem.var(slot);
    }
    let mut factor = problem.factor();
    factor.factorise(&mut basic, &problem.matrix).unwrap();

    let mut rng = harness::Rng(17);
    for (position, entering) in [(0, 6), (2, 7), (1, 8), (3, 9)] {
        let mut alpha = scattered::Scattered::new(problem.rows);
        factor
            .ftran(
                &problem.column(problem.var(entering)),
                &mut alpha,
                route::Purpose::Entering,
            )
            .unwrap();
        let pos = slot::Position::from_slot(position);
        *basic.get_mut(pos).unwrap() = problem.var(entering);
        factor.update(pos).unwrap();
        problem.assert_nonsingular(&mut factor, &basic, &mut rng);
    }
}

// A row-eta file solved entry by entry, counting only the etas a tracked pattern reads: the
// values' bits, the pattern in the order it grew, and the work.
fn row_etas_by_hand(
    etas: &[(usize, Vec<(usize, f64)>)],
    rhs: &[(usize, f64)],
    rows: usize,
    transposed: bool,
) -> (Vec<u64>, Vec<usize>, u64) {
    let mut x = vec![0.0_f64; rows];
    let mut held: Vec<usize> = Vec::new();
    for &(row, value) in rhs {
        *x.get_mut(row).unwrap() += value;
        held.push(row);
    }
    let entries: usize = etas.iter().map(|(_, line)| line.len()).sum();
    let limit = if transposed { etas.len() } else { entries };
    let every = held.len() >= limit;
    let mut work = 0;
    let order: Vec<_> = if transposed {
        etas.iter().rev().collect()
    } else {
        etas.iter().collect()
    };
    for (pivot, line) in order {
        if transposed {
            if !every && !held.contains(pivot) {
                continue;
            }
            let value = *x.get(*pivot).unwrap();
            work += 1;
            if value == 0.0 {
                continue;
            }
            work += line.len() as u64;
            for (row, multiplier) in line {
                if !held.contains(row) {
                    held.push(*row);
                }
                *x.get_mut(*row).unwrap() += multiplier * -value;
            }
        } else {
            if !every && !line.iter().any(|(row, _)| held.contains(row)) {
                continue;
            }
            work += 1 + line.len() as u64;
            let mut sum = 0.0;
            for (row, multiplier) in line {
                sum += multiplier * x.get(*row).unwrap();
            }
            if sum != 0.0 {
                if !held.contains(pivot) {
                    held.push(*pivot);
                }
                *x.get_mut(*pivot).unwrap() += -sum;
            }
        }
    }
    (harness::bits(&x), held, work)
}

// Swept and linked, on files short and long against the pattern, with rows that cancel to zero
// yet stay in it, and with links brought up to date between solves as the file grows.
#[test]
fn row_etas_give_the_bits_pattern_and_work_of_a_solve_by_hand() {
    let rows = 200_u32;
    let mut rng = harness::Rng(41);
    let mut etas = eta::Etas::new();
    let mut listed = Vec::new();
    for step in 0..150_u32 {
        let pivot = rng.below(rows);
        let mut line: Vec<(usize, f64)> = Vec::new();
        for _ in 0..=rng.below(6) {
            let row = rng.below(rows);
            if row != pivot && line.iter().all(|&(held, _)| held != row as usize) {
                line.push((row as usize, if step % 3 == 0 { 1.0 } else { rng.unit() }));
            }
        }
        for &(row, value) in &line {
            etas.push(slot::Row::from_slot(row as u32), value);
        }
        etas.finish(slot::Row::from_slot(pivot)).unwrap();
        if !line.is_empty() {
            listed.push((pivot as usize, line));
        }

        for count in [1_u32, 2, 12, 90] {
            let mut rhs: Vec<(usize, f64)> = Vec::new();
            for at in 0..count {
                let row = rng.below(rows) as usize;
                if rhs.iter().all(|&(held, _)| held != row) {
                    rhs.push((row, if at % 2 == 0 { 1.0 } else { -1.0 }));
                }
            }
            for transposed in [false, true] {
                let mut x = scattered::Scattered::new(rows);
                for &(row, value) in &rhs {
                    x.add_sparse(slot::Row::from_slot(row as u32), value)
                        .unwrap();
                }
                let touched = if transposed {
                    etas.btran_row(&mut x, scattered::Mode::Sparse)
                } else {
                    etas.ftran_row(&mut x, scattered::Mode::Sparse)
                };
                let pattern: Vec<usize> = x.keys().map(|row| row.slot()).collect();
                assert_eq!(
                    (harness::bits(x.values()), pattern, touched.unwrap()),
                    row_etas_by_hand(&listed, &rhs, rows as usize, transposed),
                    "{step} {count} {transposed}"
                );
            }
        }
    }
}

#[test]
fn row_etas_sparse_index_matches_dense_sweep_past_512() {
    let rows = 640_u32;
    let mut etas = eta::Etas::new();
    let mut rng = harness::Rng(99);
    for step in 0..720_u32 {
        let pivot = slot::Row::from_slot((step * 7) % rows);
        let r1 = slot::Row::from_slot((step * 11 + 3) % rows);
        let r2 = slot::Row::from_slot((step * 19 + 5) % rows);
        if r1 != pivot {
            etas.push(r1, rng.unit());
        }
        if r2 != pivot && r2 != r1 {
            etas.push(r2, rng.unit());
        }
        etas.finish(pivot).unwrap();
    }

    for count in [3_u32, 32] {
        let mut rhs = scattered::Scattered::new(rows);
        for _ in 0..count {
            let slot = rng.below(rows);
            rhs.add(
                slot::Row::from_slot(slot),
                rng.unit(),
                scattered::Mode::Sparse,
            )
            .unwrap();
        }
        rhs.tidy();

        let mut ftran_indexed = rhs.clone();
        etas.ftran_row(&mut ftran_indexed, scattered::Mode::Sparse)
            .unwrap();
        let mut ftran_dense = rhs.clone();
        etas.ftran_row(&mut ftran_dense, scattered::Mode::Dense)
            .unwrap();
        assert_eq!(
            harness::bits(ftran_indexed.values()),
            harness::bits(ftran_dense.values())
        );

        let mut btran_indexed = rhs.clone();
        etas.btran_row(&mut btran_indexed, scattered::Mode::Sparse)
            .unwrap();
        let mut btran_dense = rhs.clone();
        etas.btran_row(&mut btran_dense, scattered::Mode::Dense)
            .unwrap();
        assert_eq!(
            harness::bits(btran_indexed.values()),
            harness::bits(btran_dense.values())
        );
    }
}

#[test]
fn order_compaction_past_quarter_holes_matches_dense_and_hypersparse_solves() {
    let n = 20_u32;
    let cols: Vec<Vec<(slot::Row, f64)>> = (0..n)
        .map(|c| {
            (0..n)
                .map(|r| {
                    let diag = if r == c { 30.0 } else { 0.0 };
                    let off = if (r + c) % 3 == 0 { 1.0 } else { 0.25 };
                    (slot::Row::from_slot(r), diag + off)
                })
                .collect()
        })
        .collect();
    let problem = harness::Problem {
        name: "order_compact_20".to_owned(),
        rows: n,
        structurals: n,
        matrix: sparse::Lines::from_lines(cols),
        largest: 35.0,
    };
    let mut rng = harness::Rng(77);
    let mut basic: index::Vec<slot::Position, slot::Var> = (0..n).map(|c| problem.var(c)).collect();

    let mut dense_factor = factor::Factor::new(
        problem.rows,
        problem.structurals,
        policy::Hypersparsity::Off,
        policy::RefactorTrigger::default(),
        policy::DenseBump::default(),
    );
    let mut hyper_factor = problem.factor();
    dense_factor.factorise(&mut basic, &problem.matrix).unwrap();
    let mut hyper_basic = basic.clone();
    hyper_factor
        .factorise(&mut hyper_basic, &problem.matrix)
        .unwrap();
    assert_eq!(basic, hyper_basic);

    // Perform 14 updates (> n/4 holes, crossing both Sequence->Dense and Dense compaction).
    let mut updates = 0_u32;
    for _ in 0..40 {
        if updates >= 14 {
            break;
        }
        let entering = problem.nonbasic(&mut rng, &basic);
        let mut alpha_dense = scattered::Scattered::new(problem.rows);
        let mut alpha_hyper = scattered::Scattered::new(problem.rows);
        dense_factor
            .ftran(
                &problem.column(entering),
                &mut alpha_dense,
                route::Purpose::Entering,
            )
            .unwrap();
        hyper_factor
            .ftran(
                &problem.column(entering),
                &mut alpha_hyper,
                route::Purpose::Entering,
            )
            .unwrap();
        assert_eq!(
            harness::bits(alpha_dense.values()),
            harness::bits(alpha_hyper.values())
        );

        let Some(leaving) =
            harness::Problem::leaving(&mut rng, &alpha_dense.entries().collect::<Vec<_>>())
        else {
            continue;
        };
        *basic.get_mut(leaving).unwrap() = entering;
        assert!(dense_factor.update(leaving).unwrap().is_none());
        assert!(hyper_factor.update(leaving).unwrap().is_none());
        updates += 1;

        // Verify FTRAN and BTRAN remain bit-identical on dense sweep vs hypersparse route.
        let mut rhs_row = scattered::Scattered::new(problem.rows);
        rhs_row
            .add(
                slot::Row::from_slot(updates % n),
                1.5,
                scattered::Mode::Sparse,
            )
            .unwrap();
        let mut out_d = scattered::Scattered::new(problem.rows);
        let mut out_h = scattered::Scattered::new(problem.rows);
        dense_factor
            .ftran(&rhs_row, &mut out_d, route::Purpose::Primal)
            .unwrap();
        hyper_factor
            .ftran(&rhs_row, &mut out_h, route::Purpose::Primal)
            .unwrap();
        assert_eq!(harness::bits(out_d.values()), harness::bits(out_h.values()));

        let mut rhs_pos = scattered::Scattered::new(problem.rows);
        rhs_pos.add(leaving, -2.0, scattered::Mode::Sparse).unwrap();
        let mut bout_d = scattered::Scattered::new(problem.rows);
        let mut bout_h = scattered::Scattered::new(problem.rows);
        dense_factor
            .btran(&rhs_pos, &mut bout_d, route::Purpose::Unit)
            .unwrap();
        hyper_factor
            .btran(&rhs_pos, &mut bout_h, route::Purpose::Unit)
            .unwrap();
        assert_eq!(
            harness::bits(bout_d.values()),
            harness::bits(bout_h.values())
        );
    }
    assert!(updates >= 10);
    problem.assert_nonsingular(&mut dense_factor, &basic, &mut harness::Rng(88));
    problem.assert_nonsingular(&mut hyper_factor, &basic, &mut harness::Rng(88));
}

#[test]
fn forrest_tomlin_empty_leaving_row_fast_path_preserves_solves() {
    let n = 6_u32;
    let mut cols: Vec<Vec<(slot::Row, f64)>> = (0..n)
        .map(|c| {
            (c..n)
                .map(|r| {
                    let val = if r == c { 3.0 } else { 0.5 };
                    (slot::Row::from_slot(r), val)
                })
                .collect()
        })
        .collect();
    cols.push(
        (0..n)
            .map(|r| (slot::Row::from_slot(r), if r == 0 { 2.5 } else { 0.5 }))
            .collect(),
    );
    let problem = harness::Problem {
        name: "ft_empty_row".to_owned(),
        rows: n,
        structurals: n + 1,
        matrix: sparse::Lines::from_lines(cols),
        largest: 3.0,
    };

    let mut updated_factor = problem.factor();
    let mut basic: index::Vec<slot::Position, slot::Var> = (0..n).map(|c| problem.var(c)).collect();
    assert_eq!(
        updated_factor
            .factorise(&mut basic, &problem.matrix)
            .unwrap(),
        factor::Factorised::Complete
    );

    let entering = problem.var(n);
    let mut alpha = scattered::Scattered::new(n);
    updated_factor
        .ftran(
            &problem.column(entering),
            &mut alpha,
            route::Purpose::Entering,
        )
        .unwrap();
    let leaving = alpha
        .entries()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .unwrap()
        .0;
    assert!(updated_factor.update(leaving).unwrap().is_none());
    *basic.get_mut(leaving).unwrap() = entering;

    let mut fresh_factor = problem.factor();
    let mut fresh_basic = basic.clone();
    assert_eq!(
        fresh_factor
            .factorise(&mut fresh_basic, &problem.matrix)
            .unwrap(),
        factor::Factorised::Complete
    );

    let mut rhs = scattered::Scattered::new(n);
    for r in 0..n {
        rhs.add(
            slot::Row::from_slot(r),
            f64::from(r) + 1.0,
            scattered::Mode::Sparse,
        )
        .unwrap();
    }
    let mut out_ft = scattered::Scattered::new(n);
    let mut out_fresh = scattered::Scattered::new(n);
    updated_factor
        .ftran(&rhs, &mut out_ft, route::Purpose::Primal)
        .unwrap();
    fresh_factor
        .ftran(&rhs, &mut out_fresh, route::Purpose::Primal)
        .unwrap();
    for (a, b) in out_ft.values().iter().zip(out_fresh.values()) {
        assert!((a - b).abs() <= 1e-12);
    }
}
