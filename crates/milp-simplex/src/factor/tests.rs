use milp_core::index::IndexVec;
use milp_core::sparse::Scattered;

use super::Factorization;
use crate::error::Error;
use crate::policy::SimplexPolicy;
use crate::slot::{Position, Row};

fn mat_vec(dim: usize, entries: &[(Row, Position, f64)], x: &IndexVec<Position, f64>) -> Vec<f64> {
    let mut out = vec![0.0_f64; dim];
    for &(row, col, val) in entries {
        if let Some(slot) = out.get_mut(row.index()) {
            *slot += val * x.get(col).copied().unwrap_or(0.0);
        }
    }
    out
}

fn mat_t_vec(dim: usize, entries: &[(Row, Position, f64)], y: &IndexVec<Row, f64>) -> Vec<f64> {
    let mut out = vec![0.0_f64; dim];
    for &(row, col, val) in entries {
        if let Some(slot) = out.get_mut(col.index()) {
            *slot += val * y.get(row).copied().unwrap_or(0.0);
        }
    }
    out
}

fn max_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .max_by(f64::total_cmp)
        .unwrap_or(0.0)
}

#[test]
fn markowitz_lu_ftran_and_btran_accuracy() {
    let dim = 4;
    let entries = vec![
        (Row::new(0), Position::new(1), 2.0),
        (Row::new(0), Position::new(3), -1.0),
        (Row::new(1), Position::new(0), 3.0),
        (Row::new(1), Position::new(2), 1.0),
        (Row::new(2), Position::new(0), -1.0),
        (Row::new(2), Position::new(1), 4.0),
        (Row::new(2), Position::new(2), 2.0),
        (Row::new(3), Position::new(2), -3.0),
        (Row::new(3), Position::new(3), 5.0),
    ];
    let policy = SimplexPolicy::default();
    let factor = Factorization::from_triplets(dim, &entries, &policy).expect("lu");

    let mut rhs: IndexVec<Row, f64> = IndexVec::new();
    for val in [1.0, -2.0, 3.5, 4.0] {
        rhs.push(val).expect("rhs");
    }
    let x = factor.ftran(&rhs).expect("ftran");
    assert!(max_diff(&mat_vec(dim, &entries, &x), rhs.as_slice()) < 1e-11);

    let mut dual_rhs: IndexVec<Position, f64> = IndexVec::new();
    for val in [2.0, -1.5, 0.25, 3.0] {
        dual_rhs.push(val).expect("dual_rhs");
    }
    let y = factor.btran(&dual_rhs).expect("btran");
    assert!(max_diff(&mat_t_vec(dim, &entries, &y), dual_rhs.as_slice()) < 1e-11);

    // Sparse solves match dense solves exactly.
    let dim_u32 = u32::try_from(dim).expect("dim");
    let mut sp_rhs: Scattered<Row> = Scattered::new(dim_u32);
    sp_rhs.set(Row::new(2), 3.5).expect("set");
    let mut sp_out: Scattered<Position> = Scattered::new(dim_u32);
    let mut work: IndexVec<Position, f64> = IndexVec::new();
    work.fill(dim, 0.0);
    factor
        .ftran_sparse(&sp_rhs, &mut sp_out, &mut work, policy.zero_tol().get())
        .expect("ftran_sparse");
    let mut dense_single: IndexVec<Row, f64> = IndexVec::new();
    dense_single.fill(dim, 0.0);
    *dense_single.get_mut(Row::new(2)).expect("slot") = 3.5;
    let dense_x = factor.ftran(&dense_single).expect("dense");
    for (pos, &expected) in dense_x.iter() {
        assert!((sp_out.get(pos).unwrap_or(0.0) - expected).abs() < 1e-12);
    }
}

#[test]
fn forrest_tomlin_multiple_updates_preserve_accuracy() {
    let dim = 4;
    let mut entries = vec![
        (Row::new(0), Position::new(0), 2.0),
        (Row::new(0), Position::new(2), 1.0),
        (Row::new(1), Position::new(0), -1.0),
        (Row::new(1), Position::new(1), 3.0),
        (Row::new(2), Position::new(1), 2.0),
        (Row::new(2), Position::new(2), -4.0),
        (Row::new(3), Position::new(2), 1.0),
        (Row::new(3), Position::new(3), 5.0),
    ];
    let policy = SimplexPolicy::default();
    let mut factor = Factorization::from_triplets(dim, &entries, &policy).expect("lu");

    let replacements: Vec<(Position, Vec<(Row, f64)>)> = vec![
        (
            Position::new(1),
            vec![(Row::new(0), 1.5), (Row::new(1), -2.0), (Row::new(3), 1.0)],
        ),
        (
            Position::new(0),
            vec![(Row::new(0), 3.0), (Row::new(2), 2.5)],
        ),
        (
            Position::new(3),
            vec![(Row::new(1), 1.0), (Row::new(2), -1.0), (Row::new(3), 2.0)],
        ),
        (
            Position::new(2),
            vec![(Row::new(0), -1.0), (Row::new(2), 3.0), (Row::new(3), 0.5)],
        ),
    ];

    for (leaving, new_col) in replacements {
        let mut spike: IndexVec<Row, f64> = IndexVec::new();
        spike.fill(dim, 0.0);
        for &(r, v) in &new_col {
            *spike.get_mut(r).expect("row") = v;
        }
        entries.retain(|&(_, c, _)| c != leaving);
        for &(r, v) in &new_col {
            entries.push((r, leaving, v));
        }

        factor
            .update(
                leaving,
                &spike,
                policy.pivot_tol().get(),
                policy.zero_tol().get(),
            )
            .expect("update");

        let mut rhs: IndexVec<Row, f64> = IndexVec::new();
        for val in [1.0, -2.0, 3.0, -0.5] {
            rhs.push(val).expect("rhs");
        }
        let x = factor.ftran(&rhs).expect("ftran");
        assert!(max_diff(&mat_vec(dim, &entries, &x), rhs.as_slice()) < 1e-10);

        let mut dual_rhs: IndexVec<Position, f64> = IndexVec::new();
        for val in [-1.0, 2.5, 0.5, 4.0] {
            dual_rhs.push(val).expect("dual_rhs");
        }
        let y = factor.btran(&dual_rhs).expect("btran");
        assert!(max_diff(&mat_t_vec(dim, &entries, &y), dual_rhs.as_slice()) < 1e-10);
    }
    assert_eq!(factor.eta_count(), 4);
}

#[test]
fn singular_basis_and_bad_update_report_structured_error() {
    let dim = 3;
    let singular = vec![
        (Row::new(0), Position::new(0), 1.0),
        (Row::new(0), Position::new(1), 2.0),
        (Row::new(1), Position::new(0), 2.0),
        (Row::new(1), Position::new(1), 4.0),
        (Row::new(2), Position::new(2), 1.0),
    ];
    let policy = SimplexPolicy::default();
    let err = Factorization::from_triplets(dim, &singular, &policy).expect_err("singular");
    assert!(matches!(err, Error::SingularBasis { dim: 3, .. }));

    // Updating column 0 of I_2 with [0, 1] makes it singular.
    let id = vec![
        (Row::new(0), Position::new(0), 1.0),
        (Row::new(1), Position::new(1), 1.0),
    ];
    let mut fact = Factorization::from_triplets(2, &id, &policy).expect("id");
    let mut bad_spike: IndexVec<Row, f64> = IndexVec::new();
    bad_spike.push(0.0).expect("0");
    bad_spike.push(1.0).expect("1");
    let upd_err = fact
        .update(
            Position::new(0),
            &bad_spike,
            policy.pivot_tol().get(),
            policy.zero_tol().get(),
        )
        .expect_err("singular update");
    assert!(matches!(upd_err, Error::SingularBasis { dim: 2, .. }));
}

#[test]
fn failed_eta_update_leaves_factor_unchanged() {
    let entries = vec![
        (Row::new(0), Position::new(0), 1.0),
        (Row::new(1), Position::new(0), 2.0),
        (Row::new(1), Position::new(1), 1.0),
    ];
    let policy = SimplexPolicy::default();
    let mut fact = Factorization::from_triplets(2, &entries, &policy).expect("lu");

    let mut rhs: IndexVec<Row, f64> = IndexVec::new();
    rhs.push(3.0).expect("r0");
    rhs.push(11.0).expect("r1");
    let before_x = fact.ftran(&rhs).expect("before ftran");
    let before_nnz = fact.current_nnz();
    let before_etas = fact.eta_count();

    // Overflow in L^-1 P * spike produces a finite diagonal and non-finite off-diagonal f_vec entry.
    let mut overflow_spike: IndexVec<Row, f64> = IndexVec::new();
    overflow_spike.push(1e308).expect("s0");
    overflow_spike.push(-1e308).expect("s1");
    let err = fact
        .update(
            Position::new(0),
            &overflow_spike,
            policy.pivot_tol().get(),
            policy.zero_tol().get(),
        )
        .expect_err("non-finite f_vec must fail");
    assert_eq!(
        err,
        Error::NumericalFailure {
            stage: "forrest_tomlin_spike"
        }
    );
    assert_eq!(fact.current_nnz(), before_nnz);
    assert_eq!(fact.eta_count(), before_etas);
    let after_x = fact.ftran(&rhs).expect("after ftran");
    assert!(
        max_diff(before_x.as_slice(), after_x.as_slice())
            .total_cmp(&0.0)
            .is_eq()
    );

    // Exhausting eta_count capacity must also leave the factor untouched.
    fact.eta_count = u32::MAX;
    let mut valid_spike: IndexVec<Row, f64> = IndexVec::new();
    valid_spike.push(2.0).expect("v0");
    valid_spike.push(1.0).expect("v1");
    let cap_err = fact
        .update(
            Position::new(0),
            &valid_spike,
            policy.pivot_tol().get(),
            policy.zero_tol().get(),
        )
        .expect_err("eta capacity exceeded must fail");
    assert!(matches!(
        cap_err,
        Error::CapacityExceeded {
            kind: "factor.etas",
            max: u32::MAX,
            ..
        }
    ));
    assert_eq!(fact.current_nnz(), before_nnz);
    assert_eq!(fact.eta_count(), u32::MAX);
    let after_cap_x = fact.ftran(&rhs).expect("after cap ftran");
    assert!(
        max_diff(before_x.as_slice(), after_cap_x.as_slice())
            .total_cmp(&0.0)
            .is_eq()
    );
}

#[test]
fn lower_rows_matches_lower_cols_transpose_and_is_sorted() {
    let entries = vec![
        (Row::new(0), Position::new(0), 2.0),
        (Row::new(1), Position::new(0), 4.0),
        (Row::new(2), Position::new(0), 6.0),
        (Row::new(1), Position::new(1), 3.0),
        (Row::new(2), Position::new(1), 5.0),
        (Row::new(2), Position::new(2), 1.0),
    ];
    let fact = Factorization::from_triplets(3, &entries, &SimplexPolicy::default()).expect("lu");
    let mut from_cols: Vec<(Position, Position, f64)> = Vec::new();
    for (col, col_entries) in fact.lower_cols().iter() {
        for &(row, val) in col_entries {
            from_cols.push((row, col, val));
        }
    }
    from_cols.sort_by_key(|&(row, col, _)| (row, col));
    let mut from_rows: Vec<(Position, Position, f64)> = Vec::new();
    for (row, row_entries) in fact.lower_rows().iter() {
        assert!(
            row_entries
                .windows(2)
                .all(|w| matches!(w, [(a, _), (b, _)] if a < b))
        );
        for &(col, val) in row_entries {
            from_rows.push((row, col, val));
        }
    }
    assert_eq!(from_cols.len(), from_rows.len());
    for ((r1, c1, v1), (r2, c2, v2)) in from_cols.iter().zip(&from_rows) {
        assert_eq!((r1, c1), (r2, c2));
        assert!((v1 - v2).abs() < 1e-15);
    }
}
