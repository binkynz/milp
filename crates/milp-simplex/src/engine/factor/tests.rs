use std::collections::BTreeMap;

use milp_core::index::{IndexVec, Key};
use milp_core::sparse::{Lines, Matrix, Scattered};
use milp_core::util::f64_max;
use proptest::prelude::*;

use super::{DfsScratch, Factorization};
use crate::error::{Error, Stage, TableKind};
use crate::policy::{Numerics, SimplexPolicy};
use crate::slot::{LpCol, LpRow, Position};

const ZERO_TOL: f64 = 1e-14;

fn key<K: Key>(index: usize) -> K {
    K::try_from_usize(index).expect("small index")
}

fn solve_ftran(
    factor: &Factorization,
    rhs: &IndexVec<LpRow, f64>,
) -> Result<IndexVec<Position, f64>, Error> {
    let dim = factor.dim();
    let dim_u32 = u32::try_from(dim).expect("dim");
    let mut sp_rhs = Scattered::new(dim_u32);
    for (row, &val) in rhs.iter() {
        if val != 0.0 {
            sp_rhs.set(row, val)?;
        }
    }
    let mut sp_out = Scattered::new(dim_u32);
    let mut work = IndexVec::constant(dim, 0.0);
    let mut dfs = DfsScratch::default();
    factor.ftran_sparse_with(&sp_rhs, &mut sp_out, &mut work, 0.0, &mut dfs)?;
    let mut out = IndexVec::constant(dim, 0.0);
    for &pos in sp_out.touched() {
        *out.get_mut(pos).expect("pos") = sp_out.get(pos).expect("val");
    }
    Ok(out)
}

fn solve_btran(
    factor: &Factorization,
    rhs: &IndexVec<Position, f64>,
) -> Result<IndexVec<LpRow, f64>, Error> {
    let dim = factor.dim();
    let dim_u32 = u32::try_from(dim).expect("dim");
    let mut sp_rhs = Scattered::new(dim_u32);
    for (pos, &val) in rhs.iter() {
        if val != 0.0 {
            sp_rhs.set(pos, val)?;
        }
    }
    let mut sp_out = Scattered::new(dim_u32);
    let mut work = IndexVec::constant(dim, 0.0);
    let mut dfs = DfsScratch::default();
    factor.btran_sparse_with(&sp_rhs, &mut sp_out, &mut work, 0.0, &mut dfs)?;
    let mut out = IndexVec::constant(dim, 0.0);
    for &row in sp_out.touched() {
        *out.get_mut(row).expect("row") = sp_out.get(row).expect("val");
    }
    Ok(out)
}

fn apply_update(
    factor: &mut Factorization,
    leaving: Position,
    spike: &IndexVec<LpRow, f64>,
    numerics: &Numerics,
) -> Result<(), Error> {
    let dim = factor.dim();
    let dim_u32 = u32::try_from(dim).expect("dim");
    let mut sp_spike = Scattered::new(dim_u32);
    for (row, &val) in spike.iter() {
        if val != 0.0 {
            sp_spike.set(row, val)?;
        }
    }
    let mut factor_scratch = super::FactorScratch::new(dim_u32);
    let mut work = IndexVec::constant(dim, 0.0);
    factor.update_sparse(
        leaving,
        &sp_spike,
        numerics,
        super::UpdateScratch {
            factor: &mut factor_scratch,
            work: &mut work,
        },
    )
}

fn mat_vec(
    dim: usize,
    entries: &[(LpRow, Position, f64)],
    x: &IndexVec<Position, f64>,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; dim];
    for &(row, col, val) in entries {
        if let Some(slot) = out.get_mut(row.index()) {
            *slot += val * x.get(col).copied().unwrap_or(0.0);
        }
    }
    out
}

fn mat_t_vec(dim: usize, entries: &[(LpRow, Position, f64)], y: &IndexVec<LpRow, f64>) -> Vec<f64> {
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

fn dominant_factor(dim: usize, off: &[(usize, usize, i8)], rotate: usize) -> Factorization {
    let mut entries: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    for &(r, c, v) in off {
        let (r, c) = (r % dim, c % dim);
        if r != c && v != 0 {
            let _ = entries.insert((r, c), f64::from(v));
        }
    }
    let mut diag = vec![2.0_f64; dim];
    for (&(r, _), v) in &entries {
        *diag.get_mut(r).expect("row") += v.abs();
    }
    for (idx, d) in diag.into_iter().enumerate() {
        let _ = entries.insert((idx, idx), d);
    }
    let triplets: Vec<(LpRow, Position, f64)> = entries
        .into_iter()
        .map(|((r, c), v)| (key(r), key((c + rotate) % dim), v))
        .collect();
    Factorization::from_triplets(dim, &triplets, SimplexPolicy::default().numerics()).expect("lu")
}

fn replace_column(
    factor: &mut Factorization,
    leaving: usize,
    rotate: usize,
    spike: &[(usize, i8)],
) -> bool {
    let dim = factor.dim();
    let _policy = SimplexPolicy::default();
    let mut dense: IndexVec<LpRow, f64> = IndexVec::constant(dim, 0.0);
    for &(r, v) in spike {
        *dense.get_mut(key(r % dim)).expect("row") = f64::from(v);
    }
    *dense.get_mut(key(leaving)).expect("row") = 40.0;
    apply_update(
        factor,
        key((leaving + rotate) % dim),
        &dense,
        SimplexPolicy::default().numerics(),
    )
    .is_ok()
}

fn assert_sparse_with_scratch(
    factor: &Factorization,
    support: &[(usize, f64)],
    scratch: f64,
) -> (usize, usize) {
    let dim = factor.dim();
    let dim_u32 = u32::try_from(dim).expect("dim");
    let mut work: IndexVec<Position, f64> = IndexVec::constant(dim, scratch);
    let mut dfs = DfsScratch::default();

    let mut rhs: IndexVec<LpRow, f64> = IndexVec::constant(dim, 0.0);
    let mut sparse_rhs: Scattered<LpRow> = Scattered::new(dim_u32);
    let mut dual_rhs: IndexVec<Position, f64> = IndexVec::constant(dim, 0.0);
    let mut sparse_dual: Scattered<Position> = Scattered::new(dim_u32);
    for &(idx, val) in support {
        *rhs.get_mut(key(idx)).expect("row") = val;
        sparse_rhs.set(key(idx), val).expect("row");
        *dual_rhs.get_mut(key(idx)).expect("pos") = val;
        sparse_dual.set(key(idx), val).expect("pos");
    }

    let mut x: Scattered<Position> = Scattered::new(dim_u32);
    x.set(Position::new(0), 3.0).expect("stale entry");
    factor
        .ftran_sparse_with(&sparse_rhs, &mut x, &mut work, ZERO_TOL, &mut dfs)
        .expect("ftran_sparse");
    for (pos, &expected) in solve_ftran(factor, &rhs).expect("ftran").iter() {
        let got = x.get(pos).expect("in range");
        assert!(
            (got - expected).abs() <= 1e-9 * f64_max(expected.abs(), 1.0),
            "ftran {pos:?}: {got} vs {expected}"
        );
    }
    assert!(scratch != 0.0 || work.iter().all(|(_, &v)| v == 0.0));

    work.fill(dim, scratch);
    let mut y: Scattered<LpRow> = Scattered::new(dim_u32);
    y.set(LpRow::new(0), 3.0).expect("stale entry");
    factor
        .btran_sparse_with(&sparse_dual, &mut y, &mut work, ZERO_TOL, &mut dfs)
        .expect("btran_sparse");
    for (row, &expected) in solve_btran(factor, &dual_rhs).expect("btran").iter() {
        let got = y.get(row).expect("in range");
        assert!(
            (got - expected).abs() <= 1e-9 * f64_max(expected.abs(), 1.0),
            "btran {row:?}: {got} vs {expected}"
        );
    }
    assert!(scratch != 0.0 || work.iter().all(|(_, &v)| v == 0.0));
    (x.touched_count(), y.touched_count())
}

fn assert_sparse_matches_dense(factor: &Factorization, support: &[(usize, f64)]) -> (usize, usize) {
    let clean = assert_sparse_with_scratch(factor, support, 0.0);
    for stale in [7.5, f64::NAN] {
        assert_eq!(clean, assert_sparse_with_scratch(factor, support, stale));
    }
    clean
}

#[test]
fn markowitz_lu_ftran_and_btran_accuracy() {
    let dim = 4;
    let entries = vec![
        (LpRow::new(0), Position::new(1), 2.0),
        (LpRow::new(0), Position::new(3), -1.0),
        (LpRow::new(1), Position::new(0), 3.0),
        (LpRow::new(1), Position::new(2), 1.0),
        (LpRow::new(2), Position::new(0), -1.0),
        (LpRow::new(2), Position::new(1), 4.0),
        (LpRow::new(2), Position::new(2), 2.0),
        (LpRow::new(3), Position::new(2), -3.0),
        (LpRow::new(3), Position::new(3), 5.0),
    ];
    let factor = Factorization::from_triplets(dim, &entries, SimplexPolicy::default().numerics())
        .expect("lu");
    let mut rhs: IndexVec<LpRow, f64> = IndexVec::new();
    for val in [1.0, -2.0, 3.5, 4.0] {
        rhs.push(val).expect("rhs");
    }
    let x = solve_ftran(&factor, &rhs).expect("ftran");
    assert!(max_diff(&mat_vec(dim, &entries, &x), rhs.as_slice()) < 1e-11);

    let mut dual_rhs: IndexVec<Position, f64> = IndexVec::new();
    for val in [2.0, -1.5, 0.25, 3.0] {
        dual_rhs.push(val).expect("dual_rhs");
    }
    let y = solve_btran(&factor, &dual_rhs).expect("btran");
    assert!(max_diff(&mat_t_vec(dim, &entries, &y), dual_rhs.as_slice()) < 1e-11);
}

#[test]
fn forrest_tomlin_multiple_updates_preserve_accuracy() {
    let dim = 4;
    let mut entries = vec![
        (LpRow::new(0), Position::new(0), 2.0),
        (LpRow::new(0), Position::new(2), 1.0),
        (LpRow::new(1), Position::new(0), -1.0),
        (LpRow::new(1), Position::new(1), 3.0),
        (LpRow::new(2), Position::new(1), 2.0),
        (LpRow::new(2), Position::new(2), -4.0),
        (LpRow::new(3), Position::new(2), 1.0),
        (LpRow::new(3), Position::new(3), 5.0),
    ];
    let policy = SimplexPolicy::default();
    let mut factor = Factorization::from_triplets(dim, &entries, policy.numerics()).expect("lu");

    let replacements: Vec<(Position, Vec<(LpRow, f64)>)> = vec![
        (
            Position::new(1),
            vec![
                (LpRow::new(0), 1.5),
                (LpRow::new(1), -2.0),
                (LpRow::new(3), 1.0),
            ],
        ),
        (
            Position::new(0),
            vec![(LpRow::new(0), 3.0), (LpRow::new(2), 2.5)],
        ),
        (
            Position::new(3),
            vec![
                (LpRow::new(1), 1.0),
                (LpRow::new(2), -1.0),
                (LpRow::new(3), 2.0),
            ],
        ),
        (
            Position::new(2),
            vec![
                (LpRow::new(0), -1.0),
                (LpRow::new(2), 3.0),
                (LpRow::new(3), 0.5),
            ],
        ),
    ];
    for (leaving, new_col) in replacements {
        let mut spike: IndexVec<LpRow, f64> = IndexVec::constant(dim, 0.0);
        for &(r, v) in &new_col {
            *spike.get_mut(r).expect("row") = v;
        }
        entries.retain(|&(_, c, _)| c != leaving);
        for &(r, v) in &new_col {
            entries.push((r, leaving, v));
        }
        apply_update(&mut factor, leaving, &spike, policy.numerics()).expect("update");
        let mut rhs: IndexVec<LpRow, f64> = IndexVec::new();
        for val in [1.0, -2.0, 3.0, -0.5] {
            rhs.push(val).expect("rhs");
        }
        let x = solve_ftran(&factor, &rhs).expect("ftran");
        assert!(max_diff(&mat_vec(dim, &entries, &x), rhs.as_slice()) < 1e-10);
        let mut dual_rhs: IndexVec<Position, f64> = IndexVec::new();
        for val in [-1.0, 2.5, 0.5, 4.0] {
            dual_rhs.push(val).expect("dual_rhs");
        }
        let y = solve_btran(&factor, &dual_rhs).expect("btran");
        assert!(max_diff(&mat_t_vec(dim, &entries, &y), dual_rhs.as_slice()) < 1e-10);
    }
    assert_eq!(factor.eta_count(), 4);
}

#[test]
fn singular_basis_and_bad_update_report_structured_error() {
    let singular = vec![
        (LpRow::new(0), Position::new(0), 1.0),
        (LpRow::new(0), Position::new(1), 2.0),
        (LpRow::new(1), Position::new(0), 2.0),
        (LpRow::new(1), Position::new(1), 4.0),
        (LpRow::new(2), Position::new(2), 1.0),
    ];
    let policy = SimplexPolicy::default();
    let err = Factorization::from_triplets(3, &singular, policy.numerics()).expect_err("singular");
    assert!(matches!(err, Error::SingularBasis { dim: 3, .. }));

    let id = vec![
        (LpRow::new(0), Position::new(0), 1.0),
        (LpRow::new(1), Position::new(1), 1.0),
    ];
    let mut fact = Factorization::from_triplets(2, &id, policy.numerics()).expect("id");
    let mut bad_spike: IndexVec<LpRow, f64> = IndexVec::new();
    bad_spike.push(0.0).expect("0");
    bad_spike.push(1.0).expect("1");
    let upd_err = apply_update(&mut fact, Position::new(0), &bad_spike, policy.numerics())
        .expect_err("singular update");
    assert!(matches!(upd_err, Error::SingularBasis { dim: 2, .. }));
}

#[test]
fn failed_eta_update_leaves_factor_unchanged() {
    let entries = vec![
        (LpRow::new(0), Position::new(0), 1.0),
        (LpRow::new(1), Position::new(0), 2.0),
        (LpRow::new(1), Position::new(1), 1.0),
    ];
    let policy = SimplexPolicy::default();
    let mut fact = Factorization::from_triplets(2, &entries, policy.numerics()).expect("lu");
    let mut rhs: IndexVec<LpRow, f64> = IndexVec::new();
    rhs.push(3.0).expect("r0");
    rhs.push(11.0).expect("r1");
    let before_x = solve_ftran(&fact, &rhs).expect("before ftran");
    let before_nnz = fact.current_nnz();
    let before_etas = fact.eta_count();

    let mut overflow_spike: IndexVec<LpRow, f64> = IndexVec::new();
    overflow_spike.push(1e308).expect("s0");
    overflow_spike.push(-1e308).expect("s1");
    let err = apply_update(
        &mut fact,
        Position::new(0),
        &overflow_spike,
        policy.numerics(),
    )
    .expect_err("non-finite f_vec must fail");
    assert_eq!(
        err,
        Error::NumericalFailure {
            stage: Stage::ForrestTomlinSpike
        }
    );
    assert_eq!(fact.current_nnz(), before_nnz);
    assert_eq!(fact.eta_count(), before_etas);
    let after_x = solve_ftran(&fact, &rhs).expect("after ftran");
    assert!(
        max_diff(before_x.as_slice(), after_x.as_slice())
            .total_cmp(&0.0)
            .is_eq()
    );

    let cap_err =
        super::EtaLog::check_capacity(usize::try_from(u32::MAX).expect("fits").saturating_add(1))
            .expect_err("eta capacity exceeded must fail");
    assert!(matches!(
        cap_err,
        Error::CapacityExceeded {
            kind: TableKind::FactorEtas,
            max: u32::MAX,
            ..
        }
    ));
    assert_eq!(fact.current_nnz(), before_nnz);
    assert_eq!(fact.eta_count(), before_etas);
}

#[test]
fn growth_check_does_not_overflow_near_f64_max() {
    // Case 1: Hadamard 2x2 at 1e308 overflows Schur update to +inf; rejected with LuGrowth.
    let overflow_entries = vec![
        (LpRow::new(0), Position::new(0), 1e308),
        (LpRow::new(0), Position::new(1), 1e308),
        (LpRow::new(1), Position::new(0), -1e308),
        (LpRow::new(1), Position::new(1), 1e308),
    ];
    let err =
        Factorization::from_triplets(2, &overflow_entries, SimplexPolicy::default().numerics())
            .expect_err("overflowing growth must fail");
    assert_eq!(
        err,
        Error::NumericalFailure {
            stage: Stage::LuGrowth
        }
    );

    // Case 2: Finite Schur update 1.6e308 exceeds ratio 1.5 * 8e307 without multiplying into +inf.
    let finite_entries = vec![
        (LpRow::new(0), Position::new(0), 8e307),
        (LpRow::new(0), Position::new(1), 8e307),
        (LpRow::new(1), Position::new(0), -8e307),
        (LpRow::new(1), Position::new(1), 8e307),
    ];
    let policy = SimplexPolicy::builder()
        .growth_limit(milp_core::units::FiniteF64::new(1.5).expect("growth"))
        .build()
        .expect("policy");
    let err = Factorization::from_triplets(2, &finite_entries, policy.numerics())
        .expect_err("finite growth past limit must fail");
    assert_eq!(
        err,
        Error::NumericalFailure {
            stage: Stage::LuGrowth
        }
    );
}

#[test]
fn lower_rows_matches_lower_cols_transpose_and_is_sorted() {
    let entries = vec![
        (LpRow::new(0), Position::new(0), 2.0),
        (LpRow::new(1), Position::new(0), 4.0),
        (LpRow::new(2), Position::new(0), 6.0),
        (LpRow::new(1), Position::new(1), 3.0),
        (LpRow::new(2), Position::new(1), 5.0),
        (LpRow::new(2), Position::new(2), 1.0),
    ];
    let fact =
        Factorization::from_triplets(3, &entries, SimplexPolicy::default().numerics()).expect("lu");
    let mut from_cols: Vec<(Position, Position, f64)> = Vec::new();
    for (col, col_entries) in fact.lower.cols.iter() {
        for &(row, val) in col_entries {
            from_cols.push((row, col, val));
        }
    }
    from_cols.sort_by_key(|&(row, col, _)| (row, col));
    let mut from_rows: Vec<(Position, Position, f64)> = Vec::new();
    for (row, row_entries) in fact.lower.rows.iter() {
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

#[test]
fn sparse_solves_touch_only_the_reach() {
    let dim = 200;
    let off: Vec<(usize, usize, i8)> = (0..dim)
        .filter(|idx| idx % 4 != 3)
        .map(|idx| (idx + 1, idx, 1))
        .collect();
    let factor = dominant_factor(dim, &off, 17);
    for idx in [0, 1, 50, 99, 199] {
        let (x_nnz, y_nnz) = assert_sparse_matches_dense(&factor, &[(idx, 2.5)]);
        assert!((1..=4).contains(&x_nnz), "{x_nnz}");
        assert!((1..=4).contains(&y_nnz), "{y_nnz}");
    }
}

#[test]
fn sparse_solves_handle_empty_dense_and_long_chain_inputs() {
    let factor = dominant_factor(60, &[], 7);
    assert_eq!(assert_sparse_matches_dense(&factor, &[]), (0, 0));
    let all: Vec<(usize, f64)> = (0..60).map(|idx| (idx, 1.5)).collect();
    assert_eq!(assert_sparse_matches_dense(&factor, &all), (60, 60));

    for (dim, len) in [(600, 50), (300, 299)] {
        let off: Vec<(usize, usize, i8)> = (0..len).map(|idx| (idx + 1, idx, 1)).collect();
        let chain = dominant_factor(dim, &off, 0);
        for idx in [0, len / 2, len] {
            let _ = assert_sparse_matches_dense(&chain, &[(idx, 1.0)]);
        }
    }
}

#[test]
fn sparse_solves_follow_row_etas_and_handle_dense_fallback() {
    let dim = 120;
    let off: Vec<(usize, usize, i8)> = (0..dim - 1)
        .filter(|idx| idx % 3 != 2)
        .flat_map(|idx| [(idx, idx + 1, 1), (idx + 1, idx, -1)])
        .collect();
    let mut factor = dominant_factor(dim, &off, 5);
    for leaving in [3, 40, 41, 77, 3] {
        assert!(replace_column(
            &mut factor,
            leaving,
            5,
            &[(leaving + 1, 2), (leaving + 9, -3)]
        ));
        for idx in 0..dim {
            let _ = assert_sparse_matches_dense(&factor, &[(idx, 1.0)]);
        }
    }
    assert_eq!(factor.eta_count(), 5);
    assert!(
        factor
            .etas
            .entries
            .iter()
            .any(|eta| !eta.entries().is_empty())
    );

    let dim_hub = 200;
    let off_hub: Vec<(usize, usize, i8)> = (0..30).map(|idx| (100, 3 * idx, 1)).collect();
    for rotate in [0, 9] {
        let mut factor = dominant_factor(dim_hub, &off_hub, rotate);
        for leaving in [100, 0, 3, 100] {
            assert!(replace_column(
                &mut factor,
                leaving,
                rotate,
                &[(6, 2), (101, -3)]
            ));
            for idx in 0..dim_hub {
                let _ = assert_sparse_matches_dense(&factor, &[(idx, 1.0)]);
            }
        }
    }

    let dim_tri = 200;
    let off_tri: Vec<(usize, usize, i8)> = (1..dim_tri)
        .flat_map(|idx| [(idx - 1, idx, 3), (idx, idx - 1, -3)])
        .collect();
    for rotate in [0, 31] {
        let factor = dominant_factor(dim_tri, &off_tri, rotate);
        for idx in 0..dim_tri {
            let _ = assert_sparse_matches_dense(&factor, &[(idx, 1.0)]);
        }
    }
}

#[test]
fn sparse_solves_reject_bad_input_and_leave_buffers_clean() {
    let factor = dominant_factor(40, &[(1, 0, 1)], 0);
    let mut work: IndexVec<Position, f64> = IndexVec::constant(40, 0.0);
    let mut dfs = DfsScratch::default();
    let mut out: Scattered<Position> = Scattered::new(40);
    let mut rhs: Scattered<LpRow> = Scattered::new(40);
    rhs.set(LpRow::new(3), f64::INFINITY).expect("set");
    let err = factor
        .ftran_sparse_with(&rhs, &mut out, &mut work, ZERO_TOL, &mut dfs)
        .expect_err("non-finite input");
    assert_eq!(
        err,
        Error::NumericalFailure {
            stage: Stage::FtranInput
        }
    );

    rhs.clear();
    rhs.set(LpRow::new(0), f64::MAX).expect("set");
    rhs.set(LpRow::new(1), -f64::MAX).expect("set");
    let err = factor
        .ftran_sparse_with(&rhs, &mut out, &mut work, ZERO_TOL, &mut dfs)
        .expect_err("non-finite output");
    assert_eq!(
        err,
        Error::NumericalFailure {
            stage: Stage::FtranOutput
        }
    );
    assert_eq!(out.touched_count(), 0);
    assert!(work.iter().all(|(_, &v)| v == 0.0));
    let mut wrong: Scattered<Position> = Scattered::new(39);
    assert_eq!(
        factor.ftran_sparse_with(&rhs, &mut wrong, &mut work, ZERO_TOL, &mut dfs),
        Err(Error::DimensionMismatch)
    );
    assert!(work.iter().all(|(_, &v)| v == 0.0));

    let off: Vec<(usize, usize, i8)> = (1..10).map(|row| (row, 0, 1)).collect();
    for dim in [40_u32, 200] {
        let len = usize::try_from(dim).expect("dim");
        let factor = dominant_factor(len, &off, 0);
        let mut infinite: Scattered<Position> = Scattered::new(dim);
        infinite.set(Position::new(3), f64::INFINITY).expect("set");
        let mut overflowing: Scattered<Position> = Scattered::new(dim);
        for idx in 0..10 {
            let val = if idx == 0 { f64::MAX } else { -f64::MAX };
            overflowing.set(Position::new(idx), val).expect("set");
        }
        for (brhs, expected) in [
            (infinite, Stage::BtranInput),
            (overflowing, Stage::BtranOutput),
        ] {
            let mut bwork: IndexVec<Position, f64> = IndexVec::constant(len, f64::NAN);
            let mut bout: Scattered<LpRow> = Scattered::new(dim);
            bout.set(LpRow::new(5), 3.0).expect("stale entry");
            let err = factor
                .btran_sparse_with(&brhs, &mut bout, &mut bwork, ZERO_TOL, &mut dfs)
                .expect_err("non-finite solve");
            assert_eq!(err, Error::NumericalFailure { stage: expected });
            assert_eq!(bout.touched_count(), 0);
            assert!(bwork.iter().all(|(_, &v)| v == 0.0));
        }
    }
}

proptest! {
    #[test]
    fn sparse_matrix_transpose_matches_triplets(
        rows in 1_u32..8,
        cols in 1_u32..8,
        vals in prop::collection::vec((-5_i64..=5).prop_filter("nonzero", |&v| v != 0), 0..24),
        coords in prop::collection::vec((0_u32..8, 0_u32..8), 0..24),
    ) {
        let mut seen = std::collections::BTreeSet::new();
        let mut triplets = Vec::new();
        let cols_usize = usize::try_from(cols).expect("small cols");
        let mut buckets: Vec<Vec<(LpRow, i64)>> = (0..cols_usize).map(|_| Vec::new()).collect();
        for ((r, c), v) in coords.into_iter().zip(vals) {
            let rr = r % rows;
            let cc = c % cols;
            if seen.insert((rr, cc)) {
                let row = LpRow::new(rr);
                let col = LpCol::new(cc);
                triplets.push((row, col, v));
                if let Some(bucket) = buckets.get_mut(usize::try_from(cc).expect("small col")) {
                    bucket.push((row, v));
                }
            }
        }
        let mut by_col = Lines::with_capacity(rows, cols_usize, triplets.len());
        for mut bucket in buckets {
            bucket.sort_by_key(|&(row, _)| row);
            by_col.push_line(bucket).expect("push_line");
        }
        let matrix: Matrix<LpRow, LpCol, i64> = Matrix::from_columns(by_col).expect("matrix");
        prop_assert_eq!(matrix.nnz(), triplets.len());
        for &(row, col, v) in &triplets {
            let (row_cols, row_vals) = matrix.row(row).expect("row");
            let pos = row_cols.iter().position(|&k| k == col).expect("present");
            prop_assert_eq!(row_vals.get(pos).copied(), Some(v));
            let (col_rows, col_vals) = matrix.col(col).expect("col");
            let cpos = col_rows.iter().position(|&k| k == row).expect("present");
            prop_assert_eq!(col_vals.get(cpos).copied(), Some(v));
        }
    }

    #[test]
    fn sparse_solves_match_dense_solves(
        dim in 1_usize..90,
        off in prop::collection::vec((0_usize..90, 0_usize..90, -3_i8..=3), 0..140),
        rotate in 0_usize..90,
        updates in prop::collection::vec(
            (0_usize..90, prop::collection::vec((0_usize..90, -3_i8..=3), 0..5)),
            0..6,
        ),
        support in prop::collection::btree_map(0_usize..90, -9_i8..=9, 0..6),
    ) {
        let mut factor = dominant_factor(dim, &off, rotate);
        let rhs: BTreeMap<usize, f64> =
            support.iter().map(|(&idx, &v)| (idx % dim, f64::from(v))).collect();
        let rhs: Vec<(usize, f64)> = rhs.into_iter().collect();
        let _ = assert_sparse_matches_dense(&factor, &rhs);
        for (leaving, spike) in &updates {
            if !replace_column(&mut factor, leaving % dim, rotate, spike) {
                break;
            }
            let _ = assert_sparse_matches_dense(&factor, &rhs);
        }
    }

    #[test]
    fn markowitz_lu_and_forrest_tomlin_round_trip(
        dim in 2_usize..8,
        off_diag in prop::collection::vec(-3_i8..=3, 64),
        rhs_raw in prop::collection::vec(-10_i8..=10, 8),
        leaving_raw in 0_usize..8,
        spike_raw in prop::collection::vec(-3_i8..=3, 8),
    ) {
        let mut triplets = Vec::new();
        let mut idx = 0_usize;
        for r in 0..dim {
            let mut row_sum = 0.0_f64;
            for c in 0..dim {
                if r == c {
                    continue;
                }
                let raw = off_diag.get(idx % off_diag.len()).copied().unwrap_or(0);
                idx += 1;
                if raw != 0 {
                    let v = f64::from(raw);
                    row_sum += v.abs();
                    triplets.push((key(r), key(c), v));
                }
            }
            triplets.push((key(r), key(r), row_sum + 2.0));
        }

        let policy = SimplexPolicy::default();
        let mut factor = Factorization::from_triplets(dim, &triplets, policy.numerics()).expect("lu");
        let mut rhs: IndexVec<LpRow, f64> = IndexVec::new();
        let mut dual_rhs: IndexVec<Position, f64> = IndexVec::new();
        for i in 0..dim {
            rhs.push(f64::from(rhs_raw.get(i % rhs_raw.len()).copied().unwrap_or(0)))
                .expect("rhs");
            dual_rhs
                .push(f64::from(rhs_raw.get((i + 1) % rhs_raw.len()).copied().unwrap_or(0)))
                .expect("dual_rhs");
        }
        let x = solve_ftran(&factor, &rhs).expect("ftran");
        prop_assert!(max_diff(&mat_vec(dim, &triplets, &x), rhs.as_slice()) < 1e-9);
        let y = solve_btran(&factor, &dual_rhs).expect("btran");
        prop_assert!(max_diff(&mat_t_vec(dim, &triplets, &y), dual_rhs.as_slice()) < 1e-9);

        let leaving = Position::new(u32::try_from(leaving_raw % dim).expect("leaving"));
        let mut spike: IndexVec<LpRow, f64> = IndexVec::new();
        let mut off_sum = 0.0_f64;
        for r in 0..dim {
            if r == leaving.index() {
                spike.push(0.0).expect("diag placeholder");
            } else {
                let v = f64::from(spike_raw.get(r % spike_raw.len()).copied().unwrap_or(0));
                off_sum += v.abs();
                spike.push(v).expect("off");
            }
        }
        *spike.get_mut(LpRow::new(leaving.get())).expect("diag") = off_sum + 10.0;
        triplets.retain(|&(_, c, _)| c != leaving);
        for (r, &v) in spike.iter() {
            if v != 0.0 {
                triplets.push((r, leaving, v));
            }
        }
        if apply_update(&mut factor, leaving, &spike, policy.numerics()).is_ok() {
            let x2 = solve_ftran(&factor, &rhs).expect("ftran2");
            prop_assert!(max_diff(&mat_vec(dim, &triplets, &x2), rhs.as_slice()) < 1e-8);
            let y2 = solve_btran(&factor, &dual_rhs).expect("btran2");
            prop_assert!(max_diff(&mat_t_vec(dim, &triplets, &y2), dual_rhs.as_slice()) < 1e-8);
        }
    }
}
