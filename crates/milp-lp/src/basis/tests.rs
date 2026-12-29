//! Unit and property tests for `basis`: partition bijection, peer matrix invariants, crash
//! basis, sparse and dense-trailing LU residuals, Forrest-Tomlin updates, hyper-sparse solves,
//! tableau row extraction, singular-slot repair, and 5-tier Markowitz escalation.

use milp_core::clock::{Deadline, DetClock, FamilyWeights, WorkMark};
use milp_core::coord::WorkerId;
use milp_core::domain::{Endpoint, Interval};
use milp_core::index::{IndexVec, PackedOpt};
use milp_core::sparse::{PeerMatrix, Scattered, SlotOffset};
use milp_core::units::OpenUnitF64;
use milp_core::util::f64_max;
use proptest::prelude::*;

use super::eta::EtaArena;
use super::lu::active::{Active, DegreeList, LoadScratch};
use super::lu::dense::{DenseLimits, DensePivot, DenseSink, DenseTrailingLu};
use super::lu::{FactorResult, Factorization, LuWork, MarkowitzLadder, MarkowitzTier};
use super::types::{LuStep, RawLines};

fn factorize_basis(
    dim: usize,
    policy: &Policy,
    requested_tol: f64,
    work: &mut LuWork,
) -> Result<FactorResult, Error> {
    let mut clock = make_clock();
    let mut control = RunControl::new(&mut clock, RunLimits::unbounded());
    let tol = OpenUnitF64::new(requested_tol).expect("markowitz tol");
    Ok(
        Factorization::factorize_tiered(dim, policy, tol, MarkowitzTier::BASE, work, &mut control)?
            .result,
    )
}
use milp_core::clock::{RunControl, RunLimits};
use milp_core::coord::{LpCol, LpRow};

use super::crash::build_crash_basis;
use super::solve::DfsScratch;
use super::{
    Basis, CrashMode, NonbasicStatus, Partition, PivotOutcome, PivotSpec, RefactorReason,
    RepairMode, SolveScratch, Status,
};
use crate::error::{Error, Stage};
use crate::lp::{Col, Model, Position, ScaledLp, Scaling, WorkingView};
use crate::policy::Policy;

fn make_clock() -> DetClock {
    DetClock::new(WorkerId::new(0), FamilyWeights::default())
}

fn verify_peer_matrix(mat: &PeerMatrix<LpRow, Position, f64>, row_count: u32, col_count: u32) {
    let mut row_entries = Vec::new();
    let mut col_entries = Vec::new();
    for r in 0..row_count {
        let row = LpRow::new(r);
        let (cols, vals) = mat.row_entries(row).expect("row entries");
        assert_eq!(cols.len(), vals.len());
        for (&col, &val) in cols.iter().zip(vals) {
            row_entries.push((row, col, val));
        }
    }
    for c in 0..col_count {
        let col = Position::new(c);
        let (rows, vals) = mat.col_entries(col).expect("col entries");
        assert_eq!(rows.len(), vals.len());
        for (&row, &val) in rows.iter().zip(vals) {
            col_entries.push((row, col, val));
        }
    }
    let cmp = |a: &(LpRow, Position, f64), b: &(LpRow, Position, f64)| {
        a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1))
    };
    row_entries.sort_unstable_by(cmp);
    col_entries.sort_unstable_by(cmp);
    assert_eq!(row_entries.len(), mat.nnz());
    assert_eq!(row_entries.len(), col_entries.len());
    for (a, b) in row_entries.iter().zip(&col_entries) {
        assert_eq!((a.0, a.1), (b.0, b.1));
        assert!(a.2.total_cmp(&b.2).is_eq());
    }
}

fn load_dense_basis(dim: usize, mat: &[Vec<f64>], work: &mut LuWork) {
    let (basis_cols, _) = work.build_buffers_mut();
    basis_cols.reset(dim, dim * dim);
    let mut entries = Vec::new();
    for c in 0..dim {
        entries.clear();
        for (r, row) in mat.iter().enumerate() {
            let v = row.get(c).copied().expect("col in bounds");
            if v != 0.0 {
                entries.push((LpRow::new(u32::try_from(r).expect("small r")), v));
            }
        }
        basis_cols.push_line(&entries).expect("push line");
    }
}

fn max_pbq_minus_lu_residual(dim: usize, b: &[Vec<f64>], factor: &Factorization) -> f64 {
    let mut max_err = 0.0_f64;
    for i in 0..dim {
        let step_i = LuStep::new(u32::try_from(i).expect("i"));
        let orig_row = factor
            .core
            .row_perm
            .fwd
            .get(step_i)
            .expect("row perm")
            .index();
        for j in 0..dim {
            let step_j = LuStep::new(u32::try_from(j).expect("j"));
            let orig_col = factor
                .core
                .col_perm
                .fwd
                .get(step_j)
                .expect("col perm")
                .index();
            let pbq = b
                .get(orig_row)
                .and_then(|r| r.get(orig_col))
                .copied()
                .expect("b entry");
            let mut lu = 0.0_f64;
            let k_max = i.min(j);
            for k in 0..=k_max {
                let step_k = LuStep::new(u32::try_from(k).expect("k"));
                let l_ik = if i == k {
                    1.0
                } else {
                    let (rows, vals) = factor
                        .core
                        .lower
                        .by_col()
                        .line(step_k.get())
                        .expect("l col");
                    rows.iter()
                        .zip(vals)
                        .find_map(|(&r, &v)| (r.index() == i).then_some(v))
                        .unwrap_or(0.0)
                };
                let u_kj = if k == j {
                    factor.upper.diag.get(step_k).expect("u diag").val()
                } else {
                    let (cols, vals) = factor.upper.mat.row_entries(step_k).expect("u row");
                    cols.iter()
                        .zip(vals)
                        .find_map(|(&c, &v)| (c.index() == j).then_some(v))
                        .unwrap_or(0.0)
                };
                lu += l_ik * u_kj;
            }
            max_err = f64_max(max_err, (pbq - lu).abs());
        }
    }
    max_err
}

fn mat_vec_mul(mat: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
    mat.iter()
        .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

fn mat_t_vec_mul(mat: &[Vec<f64>], y: &[f64]) -> Vec<f64> {
    let dim = mat.len();
    let mut out = vec![0.0_f64; dim];
    for (r, row) in mat.iter().enumerate() {
        for (c, &a) in row.iter().enumerate() {
            if let (Some(dst), Some(&yr)) = (out.get_mut(c), y.get(r)) {
                *dst += a * yr;
            }
        }
    }
    out
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0_f64, |acc, (x, y)| f64_max(acc, (x - y).abs()))
}

fn scaled_from_model(model: &Model) -> ScaledLp {
    let scaling = Scaling::identity(model.var_count(), model.row_count()).expect("identity");
    ScaledLp::materialize(WorkingView::from_model(model), &scaling).expect("scaled")
}

fn make_dense_basis_model(dim: usize, mat: &[Vec<f64>]) -> Model {
    let mut builder = Model::builder();
    let mut cols = Vec::with_capacity(dim);
    for c in 0..dim {
        cols.push(
            builder
                .add_var(
                    Interval::new(Endpoint::Finite(0), Endpoint::Finite(100)).expect("iv"),
                    i64::try_from((c % 7) + 1).expect("c"),
                )
                .expect("var"),
        );
    }
    for row in mat {
        let mut entries = Vec::new();
        for (c, &val) in row.iter().enumerate() {
            let rounded = val.round();
            assert!((val - rounded).abs() == 0.0, "model coeffs must be integer");
            #[expect(
                clippy::cast_possible_truncation,
                reason = "test matrix uses small integers"
            )]
            let iv = rounded as i64;
            if iv != 0 {
                entries.push((cols.get(c).copied().expect("col"), iv));
            }
        }
        let _ = builder
            .add_row_with_entries(
                Interval::new(Endpoint::Finite(1), Endpoint::Finite(10)).expect("iv"),
                &entries,
            )
            .expect("row");
    }
    builder.build().expect("build model")
}

#[test]
fn partition_swap_validate_and_snapshot_roundtrip() {
    let mut part = Partition::logical(4, 3).expect("logical");
    part.validate().expect("valid");
    assert_eq!(part.var_count(), 4);
    assert_eq!(part.row_count(), 3);
    assert_eq!(part.col_count(), 7);

    let snap0 = part.snapshot();
    let leaving = part
        .swap(Position::new(1), Col::new(2), NonbasicStatus::AtUpper)
        .expect("swap");
    assert_eq!(leaving, Col::new(5));
    assert_eq!(part.basic_col(Position::new(1)), Some(Col::new(2)));
    assert_eq!(part.position_of(Col::new(2)), Some(Position::new(1)));
    assert_eq!(
        part.status(Col::new(5)),
        Some(Status::Nonbasic(NonbasicStatus::AtUpper))
    );
    part.validate().expect("valid after swap");

    part.set_nonbasic_status(Col::new(5), NonbasicStatus::SuperBasic)
        .expect("reclassify");
    assert_eq!(
        part.status(Col::new(5)),
        Some(Status::Nonbasic(NonbasicStatus::SuperBasic))
    );
    assert!(
        part.set_nonbasic_status(Col::new(2), NonbasicStatus::AtLower)
            .is_err()
    );

    let restored = Partition::from_snapshot(&snap0);
    restored.validate().expect("valid restored");
    assert_eq!(restored.basic_col(Position::new(1)), Some(Col::new(5)));
}

proptest! {
    #[test]
    fn peer_matrix_and_degree_list_invariants(
        ops in prop::collection::vec((0u32..8, 0u32..8, 1i8..20, any::<bool>()), 1..80)
    ) {
        let mut mat: PeerMatrix<LpRow, Position, f64> = PeerMatrix::default();
        mat.reset_with_counts(&[0; 8], &[0; 8]).expect("reset");
        let mut row_deg: DegreeList<LpRow> = DegreeList::default();
        row_deg.reset(8).expect("deg reset");
        let mut ref_mat = [[0.0_f64; 8]; 8];
        let mut lookup: IndexVec<Position, PackedOpt<SlotOffset>> =
            IndexVec::try_constant(8, PackedOpt::NONE).expect("lookup");

        for (r, c, v_int, insert) in ops {
            let row = LpRow::new(r);
            let col = Position::new(c);
            let val = f64::from(v_int);
            let ri = usize::try_from(r).expect("r");
            let ci = usize::try_from(c).expect("c");
            if insert {
                if ref_mat.get(ri).and_then(|rr| rr.get(ci)).copied().unwrap_or(0.0) == 0.0 {
                    let _ = mat.insert(row, col, val).expect("insert");
                    if let Some(cell) = ref_mat.get_mut(ri).and_then(|rr| rr.get_mut(ci)) {
                        *cell = val;
                    }
                } else {
                    let (cols, _) = mat.row_entries(row).expect("row");
                    if let Some(off) = cols.iter().position(|&k| k == col) {
                        mat.set_value_in_row(row, off, val).expect("update");
                        if let Some(cell) = ref_mat.get_mut(ri).and_then(|rr| rr.get_mut(ci)) {
                            *cell = val;
                        }
                    }
                }
            } else if ref_mat.get(ri).and_then(|rr| rr.get(ci)).copied().unwrap_or(0.0) != 0.0 {
                let (cols, _) = mat.row_entries(row).expect("row");
                for (off, &k) in cols.iter().enumerate() {
                    let off_u32 = u32::try_from(off).expect("small off");
                    *lookup.get_mut(k).expect("lk") = PackedOpt::some(SlotOffset::new(off_u32)).expect("packed");
                }
                let off = lookup.get(col).expect("lk").get().expect("some").index();
                let _ = mat.remove_in_row_sync(row, off, &mut lookup).expect("remove");
                for off_k in lookup.as_mut_slice() {
                    *off_k = PackedOpt::NONE;
                }
                if let Some(cell) = ref_mat.get_mut(ri).and_then(|rr| rr.get_mut(ci)) {
                    *cell = 0.0;
                }
            }
            row_deg.set(row, mat.row_len(row));
            verify_peer_matrix(&mat, 8, 8);
        }
        let mut total = 0_usize;
        for row_vals in &ref_mat {
            for &v in row_vals {
                if v != 0.0 {
                    total += 1;
                }
            }
        }
        prop_assert_eq!(mat.nnz(), total);
        if let Some(k) = row_deg.head(1) {
            row_deg.remove(k);
            assert_ne!(row_deg.head(1), Some(k));
        }
    }
}

#[test]
fn crash_basis_dual_primal_and_edge_cases() {
    let empty = Model::builder().build().expect("empty");
    let empty_lp = scaled_from_model(&empty);
    assert_eq!(
        build_crash_basis(&empty_lp, CrashMode::Dual)
            .expect("empty dual")
            .row_count(),
        0
    );

    // Triangular 3x5 rectangular model with one equality, one inequality, one ranged row.
    let mut b = Model::builder();
    let x0 = b
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Finite(5)).expect("iv"),
            -3,
        )
        .expect("x0");
    let x1 = b
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Finite(8)).expect("iv"),
            2,
        )
        .expect("x1");
    let x2 = b.add_var(Interval::unbounded(), 1).expect("x2");
    let x3 = b
        .add_var(
            Interval::new(Endpoint::Finite(2), Endpoint::Finite(2)).expect("iv"),
            4,
        )
        .expect("x3");
    let x4 = b
        .add_var(
            Interval::new(Endpoint::Finite(-10), Endpoint::Finite(1)).expect("iv"),
            5,
        )
        .expect("x4");
    let _ = b
        .add_row_with_entries(
            Interval::new(Endpoint::Finite(4), Endpoint::Finite(4)).expect("iv"),
            &[(x0, 2), (x3, 1)],
        )
        .expect("r0");
    let _ = b
        .add_row_with_entries(
            Interval::new(Endpoint::Finite(0), Endpoint::Finite(20)).expect("iv"),
            &[(x0, 1), (x1, 3)],
        )
        .expect("r1");
    let _ = b
        .add_row_with_entries(
            Interval::new(Endpoint::Finite(1), Endpoint::Finite(9)).expect("iv"),
            &[(x1, 1), (x2, 4), (x4, 1)],
        )
        .expect("r2");
    let model = b.build().expect("model");
    let lp = scaled_from_model(&model);

    let d1 = build_crash_basis(&lp, CrashMode::Dual).expect("dual1");
    let d2 = build_crash_basis(&lp, CrashMode::Dual).expect("dual2");
    assert_eq!(d1, d2, "crash basis must be deterministic");
    d1.validate().expect("valid dual");

    let p1 = build_crash_basis(&lp, CrashMode::Primal).expect("primal");
    p1.validate().expect("valid primal");
    // Fixed column x3 stays nonbasic Fixed; free x2 should be pivoted into basis.
    assert_eq!(
        d1.status(Col::structural(x3)),
        Some(Status::Nonbasic(NonbasicStatus::Fixed))
    );
    assert!(d1.is_basic(Col::structural(x2)));
    // x4 has bounds [-10, 1] and positive cost -> Primal picks AtUpper (nearest zero).
    assert_eq!(
        p1.status(Col::structural(x4)),
        Some(Status::Nonbasic(NonbasicStatus::AtUpper))
    );
    // x0 has bounds [0, 5] and negative cost -> Dual orients AtUpper if nonbasic.
    assert_eq!(
        d1.status(Col::structural(x2)),
        Some(Status::Basic(Position::new(2)))
    );
}

#[test]
fn sparse_lu_and_dense_trailing_residuals_under_1e11() {
    let policy = Policy::new();
    let mut work = LuWork::default();

    // Sparse 6x6 nonsingular matrix.
    let sparse_mat = vec![
        vec![4.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        vec![1.0, 5.0, 2.0, 0.0, 0.0, 0.0],
        vec![0.0, 2.0, 6.0, 1.0, 0.0, 0.0],
        vec![0.0, 0.0, 1.0, 7.0, 2.0, 0.0],
        vec![0.0, 0.0, 0.0, 2.0, 8.0, 1.0],
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 9.0],
    ];
    load_dense_basis(6, &sparse_mat, &mut work);
    let FactorResult::Factored(factor) =
        factorize_basis(6, &policy, policy.markowitz_tol(), &mut work).expect("lu")
    else {
        panic!("expected full rank");
    };
    let res = max_pbq_minus_lu_residual(6, &sparse_mat, &factor);
    assert!(res < 1e-11, "sparse ||PBQ-LU|| = {res}");

    // Dense 20x20 matrix triggers DenseTrailingLu!
    let dim = 20_usize;
    let mut dense_mat = vec![vec![0.0_f64; dim]; dim];
    let mut dense_nnz = 0_usize;
    for (r, row) in dense_mat.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            if r == c {
                *cell = 25.0 + f64::from(u32::try_from(r).expect("r"));
                dense_nnz += 1;
            } else if (r + c) % 2 == 0 {
                *cell = f64::from(u32::try_from(((r * 3 + c) % 5) + 1).expect("v"));
                dense_nnz += 1;
            }
        }
    }
    assert!(DenseTrailingLu::should_switch(dim, dense_nnz));
    load_dense_basis(dim, &dense_mat, &mut work);
    let FactorResult::Factored(d_factor) =
        factorize_basis(dim, &policy, policy.markowitz_tol(), &mut work).expect("dlu")
    else {
        panic!("expected full rank dense");
    };
    let d_res = max_pbq_minus_lu_residual(dim, &dense_mat, &d_factor);
    assert!(d_res < 1e-11, "dense trailing ||PBQ-LU|| = {d_res}");
}

#[test]
fn forrest_tomlin_multi_pivot_and_eta_mask() {
    let dim = 5_usize;
    let mut b = Model::builder();
    // 8 structural vars, 5 rows.
    let vars: Vec<LpCol> = (0..8)
        .map(|i| {
            b.add_var(
                Interval::new(Endpoint::Finite(0), Endpoint::Finite(50)).expect("iv"),
                i64::from(i + 1),
            )
            .expect("var")
        })
        .collect();
    let coeffs: [[i64; 8]; 5] = [
        [3, 1, 0, 2, 0, 1, 2, 0],
        [0, 4, 1, 0, 2, 0, 1, 3],
        [1, 0, 5, 1, 0, 3, 0, 1],
        [0, 2, 0, 6, 1, 1, 2, 0],
        [2, 0, 1, 0, 7, 0, 3, 2],
    ];
    for row in &coeffs {
        let entries: Vec<(LpCol, i64)> = row
            .iter()
            .enumerate()
            .filter(|&(_, &v)| v != 0)
            .map(|(j, &v)| (vars.get(j).copied().expect("v"), v))
            .collect();
        let _ = b
            .add_row_with_entries(
                Interval::new(Endpoint::Finite(1), Endpoint::Finite(20)).expect("iv"),
                &entries,
            )
            .expect("row");
    }
    let model = b.build().expect("model");
    let lp = scaled_from_model(&model);
    let policy = Policy::new();
    let mut clock = make_clock();
    let mut control = RunControl::new(&mut clock, RunLimits::unbounded());
    let mut lu_work = LuWork::default();
    let mut scratch = SolveScratch::new();

    let mut basis = Basis::logical(8, 5, &policy).expect("basis");
    basis
        .refactorize_with(&lp, &policy, &mut lu_work, &mut control)
        .expect("lu");

    // Repeated replacements including replacing the same slot twice!
    let pivots: [(u32, usize); 8] = [
        (0, 0),
        (1, 1),
        (2, 2),
        (3, 3),
        (4, 4),
        (1, 5),
        (0, 6),
        (3, 7),
    ];
    for (slot, var_idx) in pivots {
        let enter = Col::structural(vars.get(var_idx).copied().expect("var"));
        let outcome = basis
            .pivot_with(
                &lp,
                PivotSpec {
                    leaving: Position::new(slot),
                    entering: enter,
                    leaving_status: NonbasicStatus::AtLower,
                    residual: 0.0,
                },
                &policy,
                &mut scratch,
                &mut control,
            )
            .expect("pivot");
        assert_eq!(outcome, PivotOutcome::Applied);
    }
    assert_eq!(basis.eta_count(), pivots.len());
    basis.partition().validate().expect("valid after pivots");

    // Compare FT-updated FTRAN and BTRAN against a fresh refactorization.
    let mut rhs_f = Scattered::new(5);
    rhs_f.set(LpRow::new(0), 1.5).expect("s");
    rhs_f.set(LpRow::new(2), -2.25).expect("s");
    rhs_f.set(LpRow::new(4), 0.75).expect("s");
    let mut sol_ftran = Scattered::new(5);
    basis
        .ftran_with(&rhs_f, &mut sol_ftran, &policy, &mut scratch, &mut control)
        .expect("ftran ft");

    let mut rhs_b = Scattered::new(5);
    rhs_b.set(Position::new(1), -1.0).expect("s");
    rhs_b.set(Position::new(3), 3.0).expect("s");
    let mut dual_sol = Scattered::new(5);
    basis
        .btran_with(&rhs_b, &mut dual_sol, &policy, &mut scratch, &mut control)
        .expect("btran ft");

    let mut fresh = basis.clone();
    fresh
        .refactorize_with(&lp, &policy, &mut lu_work, &mut control)
        .expect("fresh lu");
    let mut out_fresh = Scattered::new(5);
    fresh
        .ftran_with(&rhs_f, &mut out_fresh, &policy, &mut scratch, &mut control)
        .expect("ftran fresh");
    let mut out_bt_fresh = Scattered::new(5);
    fresh
        .btran_with(
            &rhs_b,
            &mut out_bt_fresh,
            &policy,
            &mut scratch,
            &mut control,
        )
        .expect("btran fresh");

    for i in 0..dim {
        let p = Position::new(u32::try_from(i).expect("i"));
        let r = LpRow::new(u32::try_from(i).expect("i"));
        assert!((sol_ftran.get(p).unwrap_or(0.0) - out_fresh.get(p).unwrap_or(0.0)).abs() < 1e-11);
        assert!(
            (dual_sol.get(r).unwrap_or(0.0) - out_bt_fresh.get(r).unwrap_or(0.0)).abs() < 1e-11
        );
    }

    // Smoke-check EtaArena construction and push_slice.
    let mut arena = EtaArena::new();
    assert_eq!(arena.len(), 0);
    arena
        .push_slice(LuStep::new(2), &[(LuStep::new(0), 0.5)])
        .expect("push eta");
    assert_eq!(arena.len(), 1);
    let arena = EtaArena::new();
    assert_eq!(arena.len(), 0);
}

#[test]
fn hypersparse_vs_dense_solves_and_tableau_row_exactness() {
    let dim = 24_usize;
    let mut mat = vec![vec![0.0_f64; dim]; dim];
    for (i, row) in mat.iter_mut().enumerate() {
        if let Some(d) = row.get_mut(i) {
            *d = 10.0;
        }
        if let Some(u) = row.get_mut(i + 1) {
            *u = 2.0;
        }
        if i > 0
            && let Some(l) = row.get_mut(i - 1)
        {
            *l = -1.0;
        }
    }
    let model = make_dense_basis_model(dim, &mat);
    let lp = scaled_from_model(&model);
    let policy = Policy::new();
    let mut clock = make_clock();
    let mut control = RunControl::new(&mut clock, RunLimits::unbounded());
    let mut lu_work = LuWork::default();
    let mut basis = Basis::logical(dim, dim, &policy).expect("basis");
    for i in 0..dim {
        let p = Position::new(u32::try_from(i).expect("i"));
        let _ = basis
            .partition_mut()
            .swap(
                p,
                Col::structural(LpCol::new(p.get())),
                NonbasicStatus::AtLower,
            )
            .expect("swap");
    }
    basis
        .refactorize_with(&lp, &policy, &mut lu_work, &mut control)
        .expect("lu");

    // Sparse unit RHS exercises DFS reach path.
    let dim_u32 = u32::try_from(dim).expect("dim");
    let mut rhs_f = Scattered::new(dim_u32);
    rhs_f.set(LpRow::new(5), 3.0).expect("s");
    let mut x_sparse = Scattered::new(dim_u32);
    let mut scratch_sparse = SolveScratch::new();
    basis
        .ftran_with(
            &rhs_f,
            &mut x_sparse,
            &policy,
            &mut scratch_sparse,
            &mut control,
        )
        .expect("ftran sparse");
    assert!(scratch_sparse.dfs.reach_ema > 0.0);

    let x_vec: Vec<f64> = (0..dim_u32)
        .map(|i| x_sparse.get(Position::new(i)).unwrap_or(0.0))
        .collect();
    let b_vec: Vec<f64> = (0..dim_u32)
        .map(|i| rhs_f.get(LpRow::new(i)).unwrap_or(0.0))
        .collect();
    assert!(max_abs_diff(&mat_vec_mul(&mat, &x_vec), &b_vec) < 1e-11);

    // Dense RHS forces dense sweep path and verifies exact agreement.
    let mut rhs_dense = Scattered::new(dim_u32);
    let mut b_dense = vec![0.0_f64; dim];
    for (i, slot) in b_dense.iter_mut().enumerate() {
        let v = f64::from(i32::try_from((i % 5) + 1).expect("v"));
        *slot = v;
        rhs_dense
            .set(LpRow::new(u32::try_from(i).expect("i")), v)
            .expect("s");
    }
    let mut x_dense = Scattered::new(dim_u32);
    basis
        .ftran_with(
            &rhs_dense,
            &mut x_dense,
            &policy,
            &mut scratch_sparse,
            &mut control,
        )
        .expect("ftran dense");
    let dense_x: Vec<f64> = (0..dim_u32)
        .map(|i| x_dense.get(Position::new(i)).unwrap_or(0.0))
        .collect();
    assert!(max_abs_diff(&mat_vec_mul(&mat, &dense_x), &b_dense) < 1e-11);

    let mut rhs_bt = Scattered::new(dim_u32);
    rhs_bt.set(Position::new(7), -2.0).expect("s");
    let mut y_sparse = Scattered::new(dim_u32);
    basis
        .btran_with(
            &rhs_bt,
            &mut y_sparse,
            &policy,
            &mut scratch_sparse,
            &mut control,
        )
        .expect("btran");
    let y_vec: Vec<f64> = (0..dim_u32)
        .map(|i| y_sparse.get(LpRow::new(i)).unwrap_or(0.0))
        .collect();
    let mut e7 = vec![0.0_f64; dim];
    if let Some(slot) = e7.get_mut(7) {
        *slot = -2.0;
    }
    assert!(max_abs_diff(&mat_t_vec_mul(&mat, &y_vec), &e7) < 1e-11);

    // Tableau row extraction matches FTRAN on each nonbasic logical column!
    let mut tab_row = Scattered::new(dim_u32 * 2);
    let pos = Position::new(4);
    basis
        .extract_tableau_row(
            &lp,
            pos,
            &policy,
            &mut tab_row,
            &mut scratch_sparse,
            &mut control,
        )
        .expect("tableau row");
    for r in 0..dim_u32 {
        let log_col = Col::logical(dim, LpRow::new(r)).expect("log");
        let mut col_rhs = Scattered::new(dim_u32);
        Basis::extract_col_scaled(&lp, log_col, &mut col_rhs).expect("col");
        let mut col_sol = Scattered::new(dim_u32);
        basis
            .ftran_with(
                &col_rhs,
                &mut col_sol,
                &policy,
                &mut scratch_sparse,
                &mut control,
            )
            .expect("ftran col");
        let expected = col_sol.get(pos).unwrap_or(0.0);
        let got = tab_row.get(log_col).unwrap_or(0.0);
        assert!(
            (got - expected).abs() < 1e-11,
            "tableau[{r}] got={got} expected={expected}"
        );
    }
}

#[test]
fn singular_slot_repair_both_modes_and_nested() {
    // 3x3 matrix where cols 0 and 1 are identical (rank 2), col 2 is independent.
    let mut b = Model::builder();
    let iv = Interval::new(Endpoint::Finite(0), Endpoint::Finite(10)).expect("iv");
    let x0 = b.add_var(iv, 1).expect("x0");
    let x1 = b.add_var(iv, 2).expect("x1");
    let x2 = b.add_var(iv, 3).expect("x2");
    let _ = b.add_row_with_entries(iv, &[(x0, 1), (x1, 1)]).expect("r0");
    let _ = b.add_row_with_entries(iv, &[(x0, 2), (x1, 2)]).expect("r1");
    let _ = b.add_row_with_entries(iv, &[(x2, 1)]).expect("r2");
    let model = b.build().expect("model");
    let lp = scaled_from_model(&model);
    let view = WorkingView::from_model(&model);
    let policy = Policy::new();
    let mut clock = make_clock();
    let mut control = RunControl::new(&mut clock, RunLimits::unbounded());
    let mut lu_work = LuWork::default();

    for mode in [RepairMode::RestingBound, RepairMode::EjectToSuperBasic] {
        let mut basis = Basis::logical(3, 3, &policy).expect("basis");
        for i in 0..3_u32 {
            let _ = basis
                .partition_mut()
                .swap(Position::new(i), Col::new(i), NonbasicStatus::AtLower)
                .expect("swap");
        }
        assert!(
            basis
                .refactorize_with(&lp, &policy, &mut lu_work, &mut control)
                .is_err()
        );

        let report = basis
            .refactorize_or_repair(&lp, view, &policy, mode, &mut lu_work, &mut control)
            .expect("repair");
        assert!(!report.is_intact());
        assert_eq!(report.repaired_slots.len(), 1);
        let rep = *report.repaired_slots.first().expect("repaired slot");
        assert!(basis.is_singular_slot(rep.slot));
        match mode {
            RepairMode::RestingBound => {
                assert_eq!(rep.status, NonbasicStatus::AtLower);
            }
            RepairMode::EjectToSuperBasic => {
                assert_eq!(rep.status, NonbasicStatus::SuperBasic);
            }
        }
        basis.partition().validate().expect("valid repaired");
        basis
            .refactorize_with(&lp, &policy, &mut lu_work, &mut control)
            .expect("now full rank");
    }

    // Two dependent pairs (rank 1 in 3x3) exercises multi-slot repair cleanly.
    let mut b2 = Model::builder();
    let y0 = b2.add_var(iv, 1).expect("y0");
    let y1 = b2.add_var(iv, 1).expect("y1");
    let y2 = b2.add_var(iv, 1).expect("y2");
    let _ = b2
        .add_row_with_entries(iv, &[(y0, 1), (y1, 1), (y2, 1)])
        .expect("r0");
    let _ = b2
        .add_row_with_entries(iv, &[(y0, 2), (y1, 2), (y2, 2)])
        .expect("r1");
    let _ = b2
        .add_row_with_entries(iv, &[(y0, 3), (y1, 3), (y2, 3)])
        .expect("r2");
    let m2 = b2.build().expect("m2");
    let lp2 = scaled_from_model(&m2);
    let mut basis2 = Basis::logical(3, 3, &policy).expect("b2");
    for i in 0..3_u32 {
        let _ = basis2
            .partition_mut()
            .swap(Position::new(i), Col::new(i), NonbasicStatus::AtLower)
            .expect("swap");
    }
    let rep2 = basis2
        .refactorize_or_repair(
            &lp2,
            WorkingView::from_model(&m2),
            &policy,
            RepairMode::EjectToSuperBasic,
            &mut lu_work,
            &mut control,
        )
        .expect("multi repair");
    assert_eq!(rep2.repaired_slots.len(), 2);
}

#[test]
fn markowitz_five_tier_escalation_on_ill_conditioned_basis() {
    let ladder = MarkowitzLadder::from_requested(milp_core::units::open_unit_f64!(0.01));
    assert_eq!(ladder.len(), 5);
    assert_eq!(
        ladder
            .as_slice()
            .iter()
            .map(|t| t.get())
            .collect::<Vec<_>>(),
        vec![0.01, 0.1, 0.25, 0.5, 0.99]
    );
    let sat = MarkowitzLadder::from_requested(milp_core::units::open_unit_f64!(0.99));
    assert_eq!(sat.len(), 1);
    assert!(
        sat.as_slice()
            .first()
            .is_some_and(|t| t.get().total_cmp(&0.99).is_eq())
    );

    // Trigger diagonal spread > 1e8 so Markowitz escalates across tiers and keeps lowest spread.
    let mat = vec![
        vec![1e-5, 1.0, 0.0],
        vec![1.0, 1e5, 1.0],
        vec![0.0, 1.0, 1e-4],
    ];
    let policy = Policy::new().with_markowitz_tol(0.01).expect("tol");
    let mut work = LuWork::default();
    load_dense_basis(3, &mat, &mut work);
    let FactorResult::Factored(factor) =
        factorize_basis(3, &policy, policy.markowitz_tol(), &mut work).expect("escalate")
    else {
        panic!("expected nonsingular");
    };
    let res = max_pbq_minus_lu_residual(3, &mat, &factor);
    assert!(res < 1e-10, "ill-conditioned residual = {res}");
}

fn make_tridiag_with_extras(dim: usize, extras: usize) -> (Model, Vec<LpCol>) {
    let mut b = Model::builder();
    let iv = Interval::new(Endpoint::Finite(0), Endpoint::Finite(100)).expect("iv");
    let mut cols = Vec::with_capacity(dim + extras);
    for c in 0..(dim + extras) {
        cols.push(
            b.add_var(iv, i64::try_from((c % 7) + 1).expect("c"))
                .expect("var"),
        );
    }
    for (r, row_entries) in (0..dim).map(|r| {
        let mut entries = vec![(cols.get(r).copied().expect("diag"), 10_i64)];
        if r + 1 < dim {
            entries.push((cols.get(r + 1).copied().expect("sup"), 2));
        }
        if r > 0 {
            entries.push((cols.get(r - 1).copied().expect("sub"), -1));
        }
        for e in 0..extras {
            let main_row = ((e % 3) * 2) % dim;
            if r == main_row {
                entries.push((
                    cols.get(dim + e).copied().expect("ext"),
                    7 + i64::try_from(e).expect("e"),
                ));
            } else if r == (main_row + 3 + e) % dim {
                entries.push((cols.get(dim + e).copied().expect("ext"), 1));
            }
        }
        (r, entries)
    }) {
        let _ = (r, b.add_row_with_entries(iv, &row_entries).expect("row"));
    }
    (b.build().expect("model"), cols)
}

#[test]
fn sparse_ft_multi_pivot_and_nonbasic_structural_tableau_row() {
    let dim = 16_usize;
    let dim_u32 = u32::try_from(dim).expect("dim");
    let extras = 6_usize;
    let (model, cols) = make_tridiag_with_extras(dim, extras);
    let lp = scaled_from_model(&model);
    let policy = Policy::new();
    let mut clock = make_clock();
    let mut control = RunControl::new(&mut clock, RunLimits::unbounded());
    let mut lu_work = LuWork::default();
    let mut scratch = SolveScratch::new();

    let mut basis = Basis::logical(dim + extras, dim, &policy).expect("basis");
    for i in 0..dim_u32 {
        let _ = basis
            .partition_mut()
            .swap(
                Position::new(i),
                Col::structural(LpCol::new(i)),
                NonbasicStatus::AtLower,
            )
            .expect("swap");
    }
    basis
        .refactorize_with(&lp, &policy, &mut lu_work, &mut control)
        .expect("lu");

    // Pivots include replacing the same slot twice while dim >= DENSE_REACH_DIVISOR (10).
    let swaps = [
        (0_u32, dim),
        (2, dim + 1),
        (4, dim + 2),
        (0, dim + 3),
        (2, dim + 4),
        (4, dim + 5),
    ];
    for (slot, col_idx) in swaps {
        let entering = Col::structural(cols.get(col_idx).copied().expect("col"));
        let out = basis
            .pivot_with(
                &lp,
                PivotSpec {
                    leaving: Position::new(slot),
                    entering,
                    leaving_status: NonbasicStatus::AtLower,
                    residual: 0.0,
                },
                &policy,
                &mut scratch,
                &mut control,
            )
            .expect("pivot");
        assert_eq!(out, PivotOutcome::Applied);
    }
    assert_eq!(basis.eta_count(), swaps.len());

    let mut rhs_f = Scattered::new(dim_u32);
    rhs_f.set(LpRow::new(2), 1.5).expect("s");
    let mut rhs_b = Scattered::new(dim_u32);
    rhs_b.set(Position::new(7), -2.0).expect("s");
    let (mut x_ft, mut y_ft) = (Scattered::new(dim_u32), Scattered::new(dim_u32));
    basis
        .ftran_with(&rhs_f, &mut x_ft, &policy, &mut scratch, &mut control)
        .expect("ftran ft");
    basis
        .btran_with(&rhs_b, &mut y_ft, &policy, &mut scratch, &mut control)
        .expect("btran ft");
    assert!(
        scratch.dfs.reach_ema > 0.0,
        "expected sparse DFS reach path"
    );

    let mut fresh = basis.clone();
    fresh
        .refactorize_with(&lp, &policy, &mut lu_work, &mut control)
        .expect("fresh");
    let (mut x_ref, mut y_ref) = (Scattered::new(dim_u32), Scattered::new(dim_u32));
    fresh
        .ftran_with(&rhs_f, &mut x_ref, &policy, &mut scratch, &mut control)
        .expect("ftran ref");
    fresh
        .btran_with(&rhs_b, &mut y_ref, &policy, &mut scratch, &mut control)
        .expect("btran ref");
    for i in 0..dim_u32 {
        assert!(
            (x_ft.get(Position::new(i)).unwrap_or(0.0)
                - x_ref.get(Position::new(i)).unwrap_or(0.0))
            .abs()
                < 1e-10
        );
        assert!(
            (y_ft.get(LpRow::new(i)).unwrap_or(0.0) - y_ref.get(LpRow::new(i)).unwrap_or(0.0))
                .abs()
                < 1e-10
        );
    }

    // Verify tableau row against BOTH nonbasic structural columns and nonbasic logicals with etas.
    let mut tab_row = Scattered::new(dim_u32 + u32::try_from(extras).expect("ext"));
    let pos = Position::new(7);
    basis
        .extract_tableau_row(&lp, pos, &policy, &mut tab_row, &mut scratch, &mut control)
        .expect("tab");
    let total_cols = dim + extras + dim;
    for c_raw in 0..u32::try_from(total_cols).expect("tot") {
        let col = Col::new(c_raw);
        if basis.partition().is_basic(col) {
            continue;
        }
        let mut col_rhs = Scattered::new(dim_u32);
        Basis::extract_col_scaled(&lp, col, &mut col_rhs).expect("col");
        let mut col_sol = Scattered::new(dim_u32);
        basis
            .ftran_with(&col_rhs, &mut col_sol, &policy, &mut scratch, &mut control)
            .expect("ftran col");
        let expected = col_sol.get(pos).unwrap_or(0.0);
        let got = tab_row.get(col).unwrap_or(0.0);
        assert!(
            (got - expected).abs() < 1e-10,
            "col {c_raw}: got={got} expected={expected}"
        );
    }
}

#[test]
fn dim_gt_64_mask_aliasing_and_order_compaction() {
    let dim = 70_usize;
    let dim_u32 = u32::try_from(dim).expect("dim");
    let (model, _cols) = make_tridiag_with_extras(dim, 0);
    let lp = scaled_from_model(&model);
    let policy = Policy::new().with_refactor_max_updates(500).expect("upd");
    let mut clock = make_clock();
    let mut control = RunControl::new(&mut clock, RunLimits::unbounded());
    let mut lu_work = LuWork::default();
    let mut scratch = SolveScratch::new();

    // Start with all-logical basis, then swap in structural cols 0..70 and back out repeatedly
    // to exercise mod-64 src_mask aliasing (slot 0 vs slot 64) and force upper.order compaction.
    let mut basis = Basis::logical(dim, dim, &policy).expect("basis");
    basis
        .refactorize_with(&lp, &policy, &mut lu_work, &mut control)
        .expect("lu");
    let mut pivot_count = 0_usize;
    for i in 0..dim_u32 {
        let out = basis
            .pivot_with(
                &lp,
                PivotSpec {
                    leaving: Position::new(i),
                    entering: Col::structural(LpCol::new(i)),
                    leaving_status: NonbasicStatus::AtLower,
                    residual: 0.0,
                },
                &policy,
                &mut scratch,
                &mut control,
            )
            .expect("swap in");
        assert_eq!(out, PivotOutcome::Applied);
        pivot_count += 1;
    }
    // Now repeatedly cycle early slots (0 and 64) with their logicals (> 80 extra moves -> > 2*dim).
    for _ in 0..85_usize {
        for slot_u in [0_u32, 64] {
            let slot = Position::new(slot_u);
            let cur = basis.partition().basic_col(slot).expect("basic");
            let log = Col::logical(dim, LpRow::new(slot_u)).expect("log");
            let next_col = if cur == log {
                Col::structural(LpCol::new(slot_u))
            } else {
                log
            };
            let out = basis
                .pivot_with(
                    &lp,
                    PivotSpec {
                        leaving: slot,
                        entering: next_col,
                        leaving_status: NonbasicStatus::AtLower,
                        residual: 0.0,
                    },
                    &policy,
                    &mut scratch,
                    &mut control,
                )
                .expect("cycle");
            assert_eq!(out, PivotOutcome::Applied);
            pivot_count += 1;
        }
    }
    assert_eq!(basis.eta_count(), pivot_count);
    let factor = basis.require_factor().expect("factored");
    assert!(
        factor.upper.order.len() <= dim * 2,
        "expected order compaction <= {}, got {}",
        dim * 2,
        factor.upper.order.len()
    );

    let mut rhs = Scattered::new(dim_u32);
    rhs.set(LpRow::new(0), 2.0).expect("s");
    rhs.set(LpRow::new(64), -3.0).expect("s");
    let (mut x_ft, mut x_ref) = (Scattered::new(dim_u32), Scattered::new(dim_u32));
    basis
        .ftran_with(&rhs, &mut x_ft, &policy, &mut scratch, &mut control)
        .expect("ftran ft");
    let mut fresh = basis.clone();
    fresh
        .refactorize_with(&lp, &policy, &mut lu_work, &mut control)
        .expect("fresh");
    fresh
        .ftran_with(&rhs, &mut x_ref, &policy, &mut scratch, &mut control)
        .expect("ftran ref");
    for i in 0..dim_u32 {
        let p = Position::new(i);
        assert!((x_ft.get(p).unwrap_or(0.0) - x_ref.get(p).unwrap_or(0.0)).abs() < 1e-10);
    }
}

#[test]
fn pivot_spec_validation_atomicity_and_outcomes() {
    let mut b = Model::builder();
    let iv = Interval::new(Endpoint::Finite(0), Endpoint::Finite(50)).expect("iv");
    let x0 = b.add_var(iv, 1).expect("x0");
    let x1 = b.add_var(iv, 2).expect("x1");
    let x2 = b.add_var(iv, 3).expect("x2");
    let _ = b.add_row_with_entries(iv, &[(x0, 2), (x1, 1)]).expect("r0");
    let _ = b
        .add_row_with_entries(iv, &[(x0, 1), (x1, 3), (x2, 1)])
        .expect("r1");
    let model = b.build().expect("model");
    let lp = scaled_from_model(&model);
    let policy = Policy::new().with_refactor_max_updates(3).expect("upd");
    let mut clock = make_clock();
    let mut control = RunControl::new(&mut clock, RunLimits::unbounded());
    let mut lu_work = LuWork::default();
    let mut scratch = SolveScratch::new();

    let mut basis = Basis::logical(3, 2, &policy).expect("basis");
    let _ = basis
        .partition_mut()
        .swap(
            Position::new(0),
            Col::structural(x0),
            NonbasicStatus::AtLower,
        )
        .expect("swap");
    basis
        .refactorize_with(&lp, &policy, &mut lu_work, &mut control)
        .expect("lu");

    let mut rhs = Scattered::new(2);
    rhs.set(LpRow::new(0), 4.0).expect("s");
    rhs.set(LpRow::new(1), 5.0).expect("s");
    let mut before = Scattered::new(2);
    basis
        .ftran_with(&rhs, &mut before, &policy, &mut scratch, &mut control)
        .expect("before");

    // Invalid specs must reject BEFORE mutating factor or need_refactor.
    let bad_specs = [
        PivotSpec {
            leaving: Position::new(0),
            entering: Col::structural(x0),
            leaving_status: NonbasicStatus::AtLower,
            residual: 0.0,
        },
        PivotSpec {
            leaving: Position::new(9),
            entering: Col::structural(x1),
            leaving_status: NonbasicStatus::AtLower,
            residual: 0.0,
        },
        PivotSpec {
            leaving: Position::new(0),
            entering: Col::new(99),
            leaving_status: NonbasicStatus::AtLower,
            residual: 0.0,
        },
    ];
    for spec in bad_specs {
        assert!(
            basis
                .pivot_with(&lp, spec, &policy, &mut scratch, &mut control)
                .is_err()
        );
        assert!(!basis.need_refactor());
        assert_eq!(basis.eta_count(), 0);
    }
    let mut after = Scattered::new(2);
    basis
        .ftran_with(&rhs, &mut after, &policy, &mut scratch, &mut control)
        .expect("after");
    assert_eq!(before.get(Position::new(0)), after.get(Position::new(0)));
    assert_eq!(before.get(Position::new(1)), after.get(Position::new(1)));
}

#[test]
fn pivot_outcomes_and_partition_mut_clears_singular() {
    let mut b = Model::builder();
    let iv = Interval::new(Endpoint::Finite(0), Endpoint::Finite(50)).expect("iv");
    let x0 = b.add_var(iv, 1).expect("x0");
    let x1 = b.add_var(iv, 2).expect("x1");
    let x2 = b.add_var(iv, 3).expect("x2");
    let _ = b.add_row_with_entries(iv, &[(x0, 2), (x1, 1)]).expect("r0");
    let _ = b
        .add_row_with_entries(iv, &[(x0, 1), (x1, 3), (x2, 1)])
        .expect("r1");
    let model = b.build().expect("model");
    let lp = scaled_from_model(&model);
    let policy = Policy::new().with_refactor_max_updates(3).expect("upd");
    let mut clock = make_clock();
    let mut control = RunControl::new(&mut clock, RunLimits::unbounded());
    let mut lu_work = LuWork::default();
    let mut scratch = SolveScratch::new();
    let mut basis = Basis::logical(3, 2, &policy).expect("basis");
    let _ = basis
        .partition_mut()
        .swap(
            Position::new(0),
            Col::structural(x0),
            NonbasicStatus::AtLower,
        )
        .expect("swap");
    basis
        .refactorize_with(&lp, &policy, &mut lu_work, &mut control)
        .expect("lu");

    // SingularUpdate when entering x2 (which has 0 in row 0) replaces slot 0.
    let sing = basis
        .pivot_with(
            &lp,
            PivotSpec {
                leaving: Position::new(0),
                entering: Col::structural(x2),
                leaving_status: NonbasicStatus::AtLower,
                residual: 0.0,
            },
            &policy,
            &mut scratch,
            &mut control,
        )
        .expect("singular update");
    assert_eq!(sing, PivotOutcome::SingularUpdate);
    assert_eq!(
        basis.refactor_reason(),
        Some(RefactorReason::SingularUpdate)
    );

    // Non-finite residual must trigger ResidualDrift.
    basis
        .refactorize_with(&lp, &policy, &mut lu_work, &mut control)
        .expect("re-lu");
    assert_eq!(
        basis
            .require_factor()
            .ok()
            .and_then(|f| f.check_refactor_trigger(&policy, f64::NAN)),
        Some(RefactorReason::ResidualDrift)
    );
    assert_eq!(
        basis
            .require_factor()
            .ok()
            .and_then(|f| f.check_refactor_trigger(&policy, f64::INFINITY)),
        Some(RefactorReason::ResidualDrift)
    );
    let drift = basis
        .pivot_with(
            &lp,
            PivotSpec {
                leaving: Position::new(1),
                entering: Col::structural(x1),
                leaving_status: NonbasicStatus::AtLower,
                residual: 1.0,
            },
            &policy,
            &mut scratch,
            &mut control,
        )
        .expect("drift");
    assert_eq!(
        drift,
        PivotOutcome::NeedsRefactor(RefactorReason::ResidualDrift)
    );

    // UpdateLimit when eta_count hits refactor_max_updates (3).
    basis
        .refactorize_with(&lp, &policy, &mut lu_work, &mut control)
        .expect("re-lu");
    for (slot, col) in [
        (
            Position::new(0),
            Col::logical(3, LpRow::new(0)).expect("l0"),
        ),
        (Position::new(0), Col::structural(x0)),
        (
            Position::new(1),
            Col::logical(3, LpRow::new(1)).expect("l1"),
        ),
    ] {
        let out = basis
            .pivot_with(
                &lp,
                PivotSpec {
                    leaving: slot,
                    entering: col,
                    leaving_status: NonbasicStatus::AtLower,
                    residual: 0.0,
                },
                &policy,
                &mut scratch,
                &mut control,
            )
            .expect("piv");
        if basis.eta_count() == 3 {
            assert_eq!(
                out,
                PivotOutcome::NeedsRefactor(RefactorReason::UpdateLimit)
            );
        }
    }

    // partition_mut() must clear singular_slots.
    let mut sb = Basis::logical(3, 2, &policy).expect("sb");
    let _ = sb
        .partition_mut()
        .swap(
            Position::new(0),
            Col::structural(x2),
            NonbasicStatus::AtLower,
        )
        .expect("swap");
    assert!(
        sb.refactorize_with(&lp, &policy, &mut lu_work, &mut control)
            .is_err()
    );
    assert!(sb.is_singular_slot(Position::new(0)));
    let _ = sb.partition_mut();
    assert!(!sb.is_singular_slot(Position::new(0)));
    assert_eq!(sb.refactor_reason(), Some(RefactorReason::BasisReset));
}

#[test]
fn edge_cases_dim1_zero_line_nan_and_singleton_retention() {
    let policy = Policy::new();
    let mut work = LuWork::default();

    // dim == 1 factorization, FTRAN, BTRAN, and pivot.
    let m1 = make_dense_basis_model(1, &[vec![5.0]]);
    let lp1 = scaled_from_model(&m1);
    let mut clock = make_clock();
    let mut control = RunControl::new(&mut clock, RunLimits::unbounded());
    let mut lu_work = LuWork::default();
    let mut scratch = SolveScratch::new();
    let mut b1 = Basis::logical(1, 1, &policy).expect("b1");
    b1.refactorize_with(&lp1, &policy, &mut lu_work, &mut control)
        .expect("lu1");
    assert_eq!(
        b1.pivot_with(
            &lp1,
            PivotSpec {
                leaving: Position::new(0),
                entering: Col::structural(LpCol::new(0)),
                leaving_status: NonbasicStatus::AtLower,
                residual: 0.0,
            },
            &policy,
            &mut scratch,
            &mut control,
        )
        .expect("piv1"),
        PivotOutcome::Applied
    );
    let mut rhs1 = Scattered::new(1);
    rhs1.set(LpRow::new(0), 10.0).expect("s");
    let mut x1 = Scattered::new(1);
    b1.ftran_with(&rhs1, &mut x1, &policy, &mut scratch, &mut control)
        .expect("ftran1");
    assert!((x1.get(Position::new(0)).unwrap_or(0.0) - 2.0).abs() < 1e-12);

    // Zero row/col singularity.
    load_dense_basis(2, &[vec![3.0, 0.0], vec![0.0, 0.0]], &mut work);
    assert!(matches!(
        factorize_basis(2, &policy, policy.markowitz_tol(), &mut work),
        Ok(FactorResult::Singular(_))
    ));

    // NaN and Inf rejection in basis columns and RHS.
    for bad in [f64::NAN, f64::INFINITY] {
        load_dense_basis(2, &[vec![bad, 0.0], vec![0.0, 1.0]], &mut work);
        assert!(matches!(
            factorize_basis(2, &policy, policy.markowitz_tol(), &mut work),
            Err(Error::NumericalFailure {
                stage: Stage::Factorization
            })
        ));
    }
    let mut bad_rhs = Scattered::new(1);
    bad_rhs.set(LpRow::new(0), f64::NAN).expect("s");
    assert!(matches!(
        b1.ftran_with(&bad_rhs, &mut x1, &policy, &mut scratch, &mut control),
        Err(Error::NumericalFailure {
            stage: Stage::Solve
        })
    ));

    // Rejected singleton stays in DegreeList so min_live_deg() remains 1.
    // Use a 3x3 matrix with a row singleton (row 0, col 0) whose value is tiny vs col_max (100.0).
    let mut active = Active::default();
    let mut load = LoadScratch::default();
    load_dense_basis(
        3,
        &[
            vec![1e-4, 0.0, 0.0],
            vec![100.0, 2.0, 1.0],
            vec![0.0, 1.0, 3.0],
        ],
        &mut work,
    );
    let (basis_cols, _) = work.build_buffers_mut();
    active
        .load_from_columns(3, basis_cols, policy.zero_tol(), &mut load)
        .expect("load");
    assert_eq!(active.row_deg.min_live_deg(), 1);
    let piv = active
        .select_singleton(0.1, policy.pivot_tol())
        .expect("sel");
    assert!(piv.is_none(), "tiny singleton must be rejected");
    assert_eq!(
        active.row_deg.min_live_deg(),
        1,
        "rejected singleton must stay in degree-1 bucket"
    );

    // Exhausting reset_to_logical work budget leaves need_refactor == true while factor is None.
    let zero_limits =
        RunLimits::unbounded().with_stop_deadline(Deadline::from_option(Some(clock.now())));
    let mut zero_control = RunControl::new(&mut clock, zero_limits);
    assert!(
        b1.reset_to_logical(&lp1, &policy, &mut lu_work, &mut zero_control)
            .is_err()
    );
    assert!(b1.need_refactor());
    assert_eq!(b1.refactor_reason(), Some(RefactorReason::BasisReset));
}

#[test]
fn peer_matrix_compaction_and_dfs_reprobe() {
    let mut mat: PeerMatrix<LpRow, Position, f64> = PeerMatrix::default();
    mat.reset_with_counts(&[0; 4], &[0; 300]).expect("reset");
    // Repeatedly grow row 0 past > 256 cap while keeping other rows small, then remove entries.
    for c in 0_u32..200 {
        let _ = mat
            .insert(LpRow::new(0), Position::new(c), 1.0)
            .expect("ins");
        let _ = mat
            .insert(LpRow::new(1), Position::new(c), 2.0)
            .expect("ins");
    }
    for _ in 0..190_usize {
        let _ = mat.pop_row_entry(LpRow::new(0)).expect("pop");
        let _ = mat.pop_row_entry(LpRow::new(1)).expect("pop");
    }
    assert_eq!(mat.nnz(), 20);
    mat.compact_if_fragmented().expect("compact");
    verify_peer_matrix(&mat, 4, 300);
    assert_eq!(mat.nnz(), 20);

    // DfsScratch skips DFS for EMA_PROBE_INTERVAL (16) calls then re-probes.
    let mut dfs = DfsScratch::default();
    for _ in 0..20 {
        dfs.observe_reach(0.8);
    }
    for i in 0..16 {
        assert!(dfs.should_skip_dfs(), "expected skip on call {i}");
    }
    assert!(!dfs.should_skip_dfs(), "expected re-probe after 16 skips");
}

#[test]
fn dd_exact_transformations_and_guards() {
    use milp_exact::dyadic::mul_pow2;

    use super::types::Dd;

    // Knuth two_sum preserves 1e-16 lost in IEEE-754 f64 addition.
    let s = Dd::two_sum(1.0, 1e-16);
    assert!(s.hi().total_cmp(&1.0).is_eq());
    assert!((s.lo() - 1e-16).abs() < 1e-31);
    assert!((s.sub(Dd::from_f64(1.0)).to_f64() - 1e-16).abs() < 1e-31);

    // quick_two_sum matches when |a| >= |b|.
    let qs = Dd::quick_two_sum(1.0, 1e-16);
    assert!(qs.hi().total_cmp(&s.hi()).is_eq());
    assert!(qs.lo().total_cmp(&s.lo()).is_eq());

    // Exact cancellation recovers the small tail term cleanly.
    let big = Dd::from_f64(1e10).add(Dd::from_f64(1e-6));
    assert!(
        big.sub(Dd::from_f64(1e10))
            .to_f64()
            .total_cmp(&1e-6)
            .is_eq()
    );

    // two_prod captures the exact rounding error of (1 + 2^-27)^2 = 1 + 2^-26 + 2^-54.
    let x = 1.0 + mul_pow2(1.0, -27);
    let p = Dd::two_prod(x, x);
    let exact_tail = mul_pow2(1.0, -54);
    assert!(p.lo().total_cmp(&exact_tail).is_eq());
    assert!(p.to_f64().total_cmp(&(x * x)).is_eq());

    // mul_f64 preserves low-order bits across scalar multiplication.
    let m = Dd::two_sum(1.0, 1e-16).mul_f64(3.0);
    assert!((m.sub(Dd::from_f64(3.0)).to_f64() - 3e-16).abs() < 1e-30);

    // Non-finite inputs are flagged rather than turned into 0.0.
    assert!(!Dd::two_sum(f64::INFINITY, 1.0).is_finite());
    assert!(!Dd::two_sum(f64::NEG_INFINITY, 1.0).is_finite());
    assert!(!Dd::two_prod(f64::MAX, 2.0).is_finite());
    assert!(!Dd::from_f64(f64::NAN).is_finite());

    // Signed zero, subnormals, and large finite values behave cleanly without Veltkamp overflow.
    assert!(Dd::two_sum(-0.0, 0.0).is_zero());
    assert!(Dd::from_f64(f64::MIN_POSITIVE * 0.5).to_f64().is_finite());
    let big_sum = Dd::two_sum(1e200, 1e180);
    assert!(big_sum.is_finite());
    assert!(big_sum.sub(Dd::from_f64(1e200)).to_f64().is_finite());
    let big_prod = Dd::two_prod(1e150, 1e150);
    assert!(big_prod.is_finite());
    assert!(big_prod.hi().total_cmp(&(1e150_f64 * 1e150_f64)).is_eq());
    assert!(Dd::from_f64(1e200).mul_f64(1e100).is_finite());
    assert!(Dd::from_f64(1e200).add(Dd::from_f64(-1e200)).is_zero());
}

fn build_hilbert_basis(n: usize, scale: i64) -> (Model, Partition) {
    let mut builder = Model::builder();
    let iv = Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).expect("iv");
    let vars: Vec<LpCol> = (0..n)
        .map(|_| builder.add_var(iv, 1).expect("var"))
        .collect();
    for i in 0..n {
        let mut entries = Vec::with_capacity(n);
        let mut row_sum = 0_i64;
        for (j, &var) in vars.iter().enumerate() {
            let denom = i64::try_from(i + j + 1).expect("denom");
            let coeff = scale / denom;
            entries.push((var, coeff));
            row_sum += coeff;
        }
        let _ = builder
            .add_row_with_entries(
                Interval::new(Endpoint::Finite(row_sum), Endpoint::Finite(row_sum)).expect("row"),
                &entries,
            )
            .expect("add row");
    }
    let model = builder.build().expect("model");
    let mut part = Partition::logical(n, n).expect("part");
    for (i, &var) in vars.iter().enumerate() {
        let pos = Position::new(u32::try_from(i).expect("u32"));
        let _ = part
            .swap(pos, Col::structural(var), NonbasicStatus::AtLower)
            .expect("swap");
    }
    (model, part)
}

fn hilbert_entry(scale: i64, row: usize, col: usize) -> f64 {
    f64::from(i32::try_from(scale / i64::try_from(row + col + 1).expect("d")).expect("c"))
}

#[test]
fn dd_refinement_improves_ill_conditioned_ftran_and_btran() {
    use super::FactorPrecision;
    use super::types::Dd;

    // Exact integer-scaled 10x10 Hilbert matrix: H_ij = lcm(1..=19) / (i + j + 1).
    // (Rank-4 panel LU puts 8x8/9x9 within the f64 rounding floor; 10x10 keeps both FTRAN and
    // BTRAN well above the floor so Dd refinement improves even after rounding back to f64.)
    let n: usize = 10;
    let scale: i64 = 232_792_560;
    let (model, part) = build_hilbert_basis(n, scale);
    let view = WorkingView::from_model(&model);
    let scaling = Scaling::identity(n, n).expect("scaling");
    let lp = ScaledLp::materialize(view, &scaling).expect("lp");
    let policy = Policy::new();
    let mut clock = make_clock();
    let mut control = RunControl::new(&mut clock, RunLimits::unbounded());
    let mut lu_work = LuWork::new();
    let mut scratch = SolveScratch::new();

    // Right-hand side b = e_0 so ||B|| * ||x|| >> ||b||, making f64 LU residual >> 1e-14.
    let n_u32 = u32::try_from(n).expect("n_u32");
    let mut rhs_fwd = Scattered::<LpRow, f64>::new(n_u32);
    let mut rhs_adj = Scattered::<Position, f64>::new(n_u32);
    rhs_fwd.set(LpRow::new(0), 1.0).expect("set");
    rhs_adj.set(Position::new(0), 1.0).expect("set");

    let fwd_residual = |x: &Scattered<Position, f64>| -> f64 {
        (0..n).fold(0.0_f64, |max_r, i| {
            let r_i = rhs_fwd
                .get(LpRow::new(u32::try_from(i).expect("r")))
                .expect("rhs");
            let acc = (0..n).fold(Dd::from_f64(r_i), |sum, j| {
                let xj = x
                    .get(Position::new(u32::try_from(j).expect("p")))
                    .expect("x");
                sum.sub(Dd::from_f64(xj).mul_f64(hilbert_entry(scale, i, j)))
            });
            f64_max(max_r, acc.to_f64().abs())
        })
    };
    let adj_residual = |y: &Scattered<LpRow, f64>| -> f64 {
        (0..n).fold(0.0_f64, |max_r, j| {
            let r_j = rhs_adj
                .get(Position::new(u32::try_from(j).expect("p")))
                .expect("rhs");
            let acc = (0..n).fold(Dd::from_f64(r_j), |sum, i| {
                let yi = y.get(LpRow::new(u32::try_from(i).expect("r"))).expect("y");
                sum.sub(Dd::from_f64(yi).mul_f64(hilbert_entry(scale, i, j)))
            });
            f64_max(max_r, acc.to_f64().abs())
        })
    };

    let mut basis_f64 = Basis::from_partition(part);
    basis_f64
        .refactorize_with(&lp, &policy, &mut lu_work, &mut control)
        .expect("fac64");
    let mut x64 = Scattered::<Position, f64>::new(n_u32);
    let mut y64 = Scattered::<LpRow, f64>::new(n_u32);
    basis_f64
        .ftran_with(&rhs_fwd, &mut x64, &policy, &mut scratch, &mut control)
        .expect("f64");
    basis_f64
        .btran_with(&rhs_adj, &mut y64, &policy, &mut scratch, &mut control)
        .expect("b64");
    let (fwd_f64, adj_f64) = (fwd_residual(&x64), adj_residual(&y64));

    // Switching an already-factored F64 basis to Dd clears the stale factor and keeps the partition.
    let mut basis_dd = basis_f64;
    basis_dd.set_precision(FactorPrecision::Dd);
    assert_eq!(basis_dd.precision(), FactorPrecision::Dd);
    assert!(!basis_dd.has_factor());
    basis_dd
        .refactorize_with(&lp, &policy, &mut lu_work, &mut control)
        .expect("facdd");
    let mut xdd = Scattered::<Position, f64>::new(n_u32);
    let mut ydd = Scattered::<LpRow, f64>::new(n_u32);
    basis_dd
        .ftran_with(&rhs_fwd, &mut xdd, &policy, &mut scratch, &mut control)
        .expect("fdd");
    basis_dd
        .btran_with(&rhs_adj, &mut ydd, &policy, &mut scratch, &mut control)
        .expect("bdd");
    let (fwd_dd, adj_dd) = (fwd_residual(&xdd), adj_residual(&ydd));

    assert!(
        fwd_dd < fwd_f64,
        "Dd FTRAN ({fwd_dd:e}) >= F64 ({fwd_f64:e})"
    );
    assert!(
        adj_dd < adj_f64,
        "Dd BTRAN ({adj_dd:e}) >= F64 ({adj_f64:e})"
    );
    let mat_norm = (0..n).fold(0.0_f64, |m, i| {
        f64_max(m, (0..n).map(|j| hilbert_entry(scale, i, j).abs()).sum())
    });
    let x_norm = (0..n).fold(0.0_f64, |m, j| {
        f64_max(
            m,
            xdd.get(Position::new(u32::try_from(j).expect("p")))
                .expect("x")
                .abs(),
        )
    });
    let y_norm = (0..n).fold(0.0_f64, |m, i| {
        f64_max(
            m,
            ydd.get(LpRow::new(u32::try_from(i).expect("r")))
                .expect("y")
                .abs(),
        )
    });
    assert!(fwd_dd < 1e-13 * f64_max(1.0, mat_norm * x_norm));
    assert!(adj_dd < 1e-13 * f64_max(1.0, mat_norm * y_norm));

    // Non-finite RHS is rejected cleanly without mutating into zeroed output.
    let mut bad_rhs = Scattered::<LpRow, f64>::new(n_u32);
    bad_rhs.set(LpRow::new(0), f64::INFINITY).expect("inf");
    assert!(matches!(
        basis_dd.ftran_with(&bad_rhs, &mut xdd, &policy, &mut scratch, &mut control),
        Err(Error::NumericalFailure {
            stage: Stage::Solve
        })
    ));

    // Tiny RHS (norm << 1e-14) still scales its refinement target relative to rhs_norm.
    let mut tiny_rhs = Scattered::<LpRow, f64>::new(n_u32);
    tiny_rhs.set(LpRow::new(0), 1e-20).expect("tiny");
    let mut x_tiny = Scattered::<Position, f64>::new(n_u32);
    let ops_before = control.tallies().ops;
    basis_dd
        .ftran_with(&tiny_rhs, &mut x_tiny, &policy, &mut scratch, &mut control)
        .expect("tiny ftran");
    assert!(control.tallies().ops > ops_before);
    let small_resid = (0..n).fold(0.0_f64, |max_r, i| {
        let r_i = tiny_rhs
            .get(LpRow::new(u32::try_from(i).expect("r")))
            .expect("rhs");
        let acc = (0..n).fold(Dd::from_f64(r_i), |sum, j| {
            let xj = x_tiny
                .get(Position::new(u32::try_from(j).expect("p")))
                .expect("x");
            sum.sub(Dd::from_f64(xj).mul_f64(hilbert_entry(scale, i, j)))
        });
        f64_max(max_r, acc.to_f64().abs())
    });
    let x_tiny_norm = (0..n).fold(0.0_f64, |m, j| {
        f64_max(
            m,
            x_tiny
                .get(Position::new(u32::try_from(j).expect("p")))
                .expect("x")
                .abs(),
        )
    });
    assert!(x_tiny_norm > 0.0, "tiny RHS solution must not be dropped");
    assert!(
        small_resid < 1e-13 * mat_norm * x_tiny_norm,
        "tiny residual too large: {small_resid:e} (mat={mat_norm:e}, x={x_tiny_norm:e})"
    );
}

#[test]
fn dd_pivot_tableau_snapshot_and_early_exit_metering() {
    use super::FactorPrecision;

    // 4x4 Hilbert basis plus a slack column exchanged in via Forrest-Tomlin pivot_with.
    let n: usize = 4;
    let scale: i64 = 12;
    let (model, part) = build_hilbert_basis(n, scale);
    let view = WorkingView::from_model(&model);
    let scaling = Scaling::identity(n, n).expect("scaling");
    let lp = ScaledLp::materialize(view, &scaling).expect("lp");
    let policy = Policy::new();
    let mut clock = make_clock();
    let mut control = RunControl::new(&mut clock, RunLimits::unbounded());
    let mut lu_work = LuWork::new();
    let mut scratch = SolveScratch::new();
    let n_u32 = u32::try_from(n).expect("n_u32");

    let mut basis = Basis::from_partition(part);
    basis.set_precision(FactorPrecision::Dd);
    basis
        .refactorize_with(&lp, &policy, &mut lu_work, &mut control)
        .expect("fac");

    // Snapshot / restore_snapshot preserves FactorPrecision::Dd.
    let snap = basis.snapshot();
    basis.restore_snapshot(&snap);
    assert_eq!(basis.precision(), FactorPrecision::Dd);
    assert!(!basis.has_factor());
    basis
        .refactorize_with(&lp, &policy, &mut lu_work, &mut control)
        .expect("refac");

    // Pivot a logical column into slot 0 -> exercises DdBasis::replace_col + FT eta update.
    let leaving = Position::new(0);
    let entering = Col::logical(n, LpRow::new(0)).expect("log");
    let outcome = basis
        .pivot_with(
            &lp,
            PivotSpec {
                leaving,
                entering,
                leaving_status: NonbasicStatus::AtLower,
                residual: 0.0,
            },
            &policy,
            &mut scratch,
            &mut control,
        )
        .expect("pivot");
    assert_eq!(outcome, PivotOutcome::Applied);
    assert_eq!(basis.eta_count(), 1);

    // Solving B x = A_{entering} = -e_0 under Dd with an active FT eta must return x = e_0.
    let mut rhs = Scattered::<LpRow, f64>::new(n_u32);
    rhs.set(LpRow::new(0), -1.0).expect("rhs");
    let mut x = Scattered::<Position, f64>::new(n_u32);
    let ops0 = control.tallies().ops;
    basis
        .ftran_with(&rhs, &mut x, &policy, &mut scratch, &mut control)
        .expect("ftran eta");
    // Early-exit Dd solve still charges the initial residual pass ops.
    assert!(control.tallies().ops > ops0 + 1);
    assert!((x.get(Position::new(0)).expect("x0") - 1.0).abs() < 1e-13);
    for i in 1..n {
        assert!(
            x.get(Position::new(u32::try_from(i).expect("p")))
                .expect("xi")
                .abs()
                < 1e-13
        );
    }

    // BTRAN with Dd + FT eta solves B^T y = e_0; row 0 of B^T is column 0 of B = -e_0 -> y_0 = -1.
    let mut brhs = Scattered::<Position, f64>::new(n_u32);
    brhs.set(Position::new(0), 1.0).expect("brhs");
    let mut y = Scattered::<LpRow, f64>::new(n_u32);
    basis
        .btran_with(&brhs, &mut y, &policy, &mut scratch, &mut control)
        .expect("btran eta");
    assert!((y.get(LpRow::new(0)).expect("y0") + 1.0).abs() < 1e-13);

    // extract_tableau_row under Dd with active FT eta extracts nonbasic entries cleanly.
    let mut tab = Scattered::<Col, f64>::new(u32::try_from(2 * n).expect("cols"));
    basis
        .extract_tableau_row(&lp, leaving, &policy, &mut tab, &mut scratch, &mut control)
        .expect("tab");
    assert!(tab.touched_count() > 0);

    // refine_ftran preserves the best iterate when a correction fails or worsens the residual.
    let mut bad_sol = Scattered::<Position, f64>::new(n_u32);
    bad_sol.set(Position::new(0), f64::INFINITY).expect("inf");
    let (factor, dd_opt) = basis.require_factor_parts().expect("factor");
    let dd = dd_opt.expect("dd");
    assert!(matches!(
        super::dd::DdBasis::refine_ftran(
            super::dd::DdSystem { factor, dd },
            &rhs,
            &mut bad_sol,
            policy.zero_tol(),
            &mut scratch,
            &mut control
        ),
        Err(Error::NumericalFailure {
            stage: Stage::Solve
        })
    ));

    // A nearly exact non-finite RHS returns NumericalFailure rather than silent Ok(()).
    let mut bad_rhs = Scattered::<LpRow, f64>::new(n_u32);
    bad_rhs.set(LpRow::new(0), f64::NAN).expect("nan");
    assert!(matches!(
        super::dd::DdBasis::refine_ftran(
            super::dd::DdSystem { factor, dd },
            &bad_rhs,
            &mut x,
            policy.zero_tol(),
            &mut scratch,
            &mut control
        ),
        Err(Error::NumericalFailure {
            stage: Stage::Solve
        })
    ));

    // Worsening/stalled refinement on a zero-factor singular-like correction preserves exact sol.
    let mut exact_sol = Scattered::<Position, f64>::new(n_u32);
    exact_sol.set(Position::new(0), 1.0).expect("x0");
    // Corrupt dd_basis column 0 with a huge unrelated multiplier so the LU correction worsens
    // B * x - rhs; refine_ftran must reject the worsening candidate and leave exact_sol unchanged.
    let mut corrupted_dd = dd.clone();
    let mut corrupt_col = Scattered::<LpRow, f64>::new(n_u32);
    corrupt_col.set(LpRow::new(0), 100.0).expect("bad");
    corrupt_col.set(LpRow::new(1), 100.0).expect("bad");
    corrupted_dd
        .replace_col(Position::new(0), &corrupt_col)
        .expect("replace");
    super::dd::DdBasis::refine_ftran(
        super::dd::DdSystem {
            factor,
            dd: &corrupted_dd,
        },
        &rhs,
        &mut exact_sol,
        policy.zero_tol(),
        &mut scratch,
        &mut control,
    )
    .expect("rollback");
    assert!(
        (exact_sol.get(Position::new(0)).expect("x0") - 1.0).abs() < 1e-15,
        "worsening correction must preserve original iterate"
    );
    assert_eq!(exact_sol.touched_count(), 1);
}

#[test]
fn dense_trailing_lu_pivots_columns_past_dependent_column_before_logical() {
    // 10x10 dense block (>= 25% dense, in 8..=64) where slot 0 and slot 1 are identical
    // dependent columns, and a full-rank logical column sits at slot 9 (after the dependent col).
    let dim = 10_usize;
    let mut b = Model::builder();
    let iv = Interval::new(Endpoint::Finite(0), Endpoint::Finite(50)).expect("iv");
    let vars: Vec<LpCol> = (0..9).map(|_| b.add_var(iv, 1).expect("v")).collect();
    for r in 0..dim {
        let mut entries = Vec::new();
        for (c, &var) in vars.iter().enumerate() {
            let val = if c == 0 || c == 1 {
                i64::try_from((r % 3) + 1).expect("small")
            } else if r == c || (r + c) % 2 == 0 {
                i64::try_from(((r * 3 + c) % 5) + 1).expect("small")
            } else {
                0
            };
            if val != 0 {
                entries.push((var, val));
            }
        }
        let _ = b.add_row_with_entries(iv, &entries).expect("row");
    }
    let model = b.build().expect("model");
    let lp = scaled_from_model(&model);
    let view = WorkingView::from_model(&model);
    let policy = Policy::new();
    let mut clock = make_clock();
    let mut control = RunControl::new(&mut clock, RunLimits::unbounded());
    let mut lu_work = LuWork::default();

    // Put vars 0..9 in slots 0..9, leaving logical row 9 in slot 9.
    let mut basis = Basis::logical(9, dim, &policy).expect("basis");
    for i in 0..9_u32 {
        let _ = basis
            .partition_mut()
            .swap(Position::new(i), Col::new(i), NonbasicStatus::AtLower)
            .expect("swap");
    }
    let report = basis
        .refactorize_or_repair(
            &lp,
            view,
            &policy,
            RepairMode::RestingBound,
            &mut lu_work,
            &mut control,
        )
        .expect("repair");
    assert!(!report.is_intact());
    assert!(
        report
            .repaired_slots
            .iter()
            .all(|rep| rep.ejected != Col::logical(9, LpRow::new(9)).expect("l9")),
        "full-rank logical column must not be marked singular: {:?}",
        report.repaired_slots
    );
    basis.partition().validate().expect("valid");
    basis
        .refactorize_with(&lp, &policy, &mut lu_work, &mut control)
        .expect("repaired basis is full rank");

    // Direct DenseTrailingLu test: 10x10 matrix with zeroed col 0 and full-rank col 9.
    let mut dense = vec![vec![1.0_f64; dim]; dim];
    for (r, row) in dense.iter_mut().enumerate() {
        if let Some(first) = row.first_mut() {
            *first = 0.0;
        }
        for (c, cell) in row.iter_mut().enumerate().skip(1) {
            *cell = if r == c { 10.0 } else { 2.0 };
        }
    }
    load_dense_basis(dim, &dense, &mut lu_work);
    let FactorResult::Singular(info) =
        factorize_basis(dim, &policy, policy.markowitz_tol(), &mut lu_work).expect("factor")
    else {
        panic!("expected singular");
    };
    assert_eq!(info.rank, dim - 1);
    assert_eq!(info.singular_cols, vec![Position::new(0)]);
}

#[test]
fn lu_dense_and_ft_retain_small_multiplier_against_large_u_entry() {
    // B = [[1e6, 1e9], [1e-7, 0]]: mult = 1e-13 <= zero_tol (1e-12), but mult * 1e9 = 1e-4.
    let b_mat = vec![vec![1e6, 1e9], vec![1e-7, 0.0]];
    let policy = Policy::new();
    let mut work = LuWork::default();
    load_dense_basis(2, &b_mat, &mut work);
    let FactorResult::Factored(factor) =
        factorize_basis(2, &policy, policy.markowitz_tol(), &mut work).expect("lu")
    else {
        panic!("expected full-rank factorization on B");
    };

    // Solve B x = [1e9, 1e-4] -> exact x = [1000.0, 0.0].
    let mut rhs = Scattered::new(2);
    rhs.set(LpRow::new(0), 1e9).expect("r0");
    rhs.set(LpRow::new(1), 1e-4).expect("r1");
    let mut sol = Scattered::new(2);
    let mut scratch = SolveScratch::new();
    factor
        .ftran_sparse(&rhs, &mut sol, policy.zero_tol(), &mut scratch)
        .expect("ftran");
    let x0 = sol.get(Position::new(0)).unwrap_or(0.0);
    let x1 = sol.get(Position::new(1)).unwrap_or(0.0);
    assert!((x0 - 1000.0).abs() < 1e-6, "x0={x0}");
    assert!(x1.abs() < 1e-9, "x1={x1}");

    // Solve B x = [1.0, 2.0] -> exact x = [2e7, -2e4 + 1e-9].
    let mut rhs2 = Scattered::new(2);
    rhs2.set(LpRow::new(0), 1.0).expect("r0");
    rhs2.set(LpRow::new(1), 2.0).expect("r1");
    let mut sol2 = Scattered::new(2);
    factor
        .ftran_sparse(&rhs2, &mut sol2, policy.zero_tol(), &mut scratch)
        .expect("ftran2");
    let y0 = sol2.get(Position::new(0)).unwrap_or(0.0);
    let y1 = sol2.get(Position::new(1)).unwrap_or(0.0);
    assert!((1e6 * y0 + 1e9 * y1 - 1.0).abs() < 1e-3);
    assert!((1e-7 * y0 - 2.0).abs() < 1e-10);

    // Also verify DenseTrailingLu retains mult = 1e-13 and computes U[1,1] = -1e-4.
    let mut active = Active::default();
    let mut load = LoadScratch::default();
    active
        .load_from_columns(2, work.basis_cols(), policy.zero_tol(), &mut load)
        .expect("load");
    let mut dense = DenseTrailingLu::default();
    dense
        .load_from_active(&active, &mut load.col_map)
        .expect("dense load");
    let mut raw_l = RawLines::default();
    let mut raw_u = RawLines::default();
    raw_l.reset(2, 4);
    raw_u.reset(2, 4);
    let mut pivots: Vec<DensePivot> = Vec::new();
    let sing = dense
        .factorize_and_emit(
            DenseLimits {
                base_step: 0,
                pivot_tol: policy.pivot_tol(),
                zero_tol: policy.zero_tol(),
                max_initial: 1e9,
                growth_limit: policy.growth_limit(),
            },
            &mut 1e9,
            &mut 0_u64,
            &mut RunControl::new(&mut make_clock(), RunLimits::unbounded()),
            DenseSink {
                raw_lower: &mut raw_l,
                raw_upper: &mut raw_u,
                pivots: &mut pivots,
            },
        )
        .expect("dense emit");
    assert!(sing.is_none());
    assert!(
        (pivots.get(1).expect("p1").diag - (-1e-4)).abs() < 1e-12,
        "piv={pivots:?}"
    );
    let (_, l_vals) = raw_l.line(0).expect("l0");
    assert_eq!(l_vals.len(), 1);
    assert!((l_vals.first().copied().expect("l00") - 1e-13).abs() < 1e-24);

    // Verify Forrest-Tomlin retains mult = 1e-13 when replacing row 1 of B.
    let mut ft_factor = (*factor).clone();
    let mut spike = Scattered::new(2);
    spike.set(LpRow::new(0), 1e9).expect("s0");
    spike.set(LpRow::new(1), 1.0).expect("s1");
    ft_factor
        .push_update(
            Position::new(1),
            &spike,
            policy.pivot_tol(),
            policy.zero_tol(),
            &mut scratch,
        )
        .expect("ft update");
    let mut ft_sol = Scattered::new(2);
    ft_factor
        .ftran_sparse(&rhs, &mut ft_sol, policy.zero_tol(), &mut scratch)
        .expect("ft ftran");
    let fx0 = ft_sol.get(Position::new(0)).unwrap_or(0.0);
    let fx1 = ft_sol.get(Position::new(1)).unwrap_or(0.0);
    assert!((1e6 * fx0 + 1e9 * fx1 - 1e9).abs() < 1e-3);
    assert!((1e-7 * fx0 + fx1 - 1e-4).abs() < 1e-12);

    // Verify FT retains sub-zero_tol entry val = 5e-13 when divided by U[0,0] ≈ 2e-9 (mult ≈ 2.5e-4).
    // Factorize with a tighter zero_tol so 5e-13 enters U (simulating prior FT fill/cancellation),
    // then update with policy.zero_tol() = 1e-12 so eliminate_leaving_row sees |val| <= zero_tol.
    let b_tiny = vec![vec![2e-9, 1.0], vec![5e-13, 1.0]];
    load_dense_basis(2, &b_tiny, &mut work);
    let tight_zero_pol = policy.with_zero_tol(1e-15).expect("tight zero_tol");
    let FactorResult::Factored(tiny_factor) = factorize_basis(
        2,
        &tight_zero_pol,
        tight_zero_pol.markowitz_tol(),
        &mut work,
    )
    .expect("tiny lu") else {
        panic!("expected full-rank factorization on tiny B");
    };
    let mut ft_tiny = (*tiny_factor).clone();
    let mut tiny_spike = Scattered::new(2);
    tiny_spike.set(LpRow::new(0), 2.0).expect("ts0");
    tiny_spike.set(LpRow::new(1), 1.0).expect("ts1");
    ft_tiny
        .push_update(
            Position::new(1),
            &tiny_spike,
            policy.pivot_tol(),
            policy.zero_tol(),
            &mut scratch,
        )
        .expect("tiny ft update");
    let mut tiny_rhs = Scattered::new(2);
    tiny_rhs.set(LpRow::new(0), 1.0).expect("tr0");
    tiny_rhs.set(LpRow::new(1), 0.0).expect("tr1");
    let mut tiny_sol = Scattered::new(2);
    ft_tiny
        .ftran_sparse(&tiny_rhs, &mut tiny_sol, policy.zero_tol(), &mut scratch)
        .expect("tiny ft ftran");
    let tx0 = tiny_sol.get(Position::new(0)).unwrap_or(0.0);
    let tx1 = tiny_sol.get(Position::new(1)).unwrap_or(0.0);
    // Updated B_new = [[2e-9, 2.0], [5e-13, 1.0]]; check both residuals and nonzero tx1.
    assert!(
        (2e-9 * tx0 + 2.0 * tx1 - 1.0).abs() < 1e-9,
        "r0 residual failed: tx0={tx0}, tx1={tx1}"
    );
    assert!(
        tx1.abs() > 1e-5 && (5e-13 * tx0 + tx1).abs() < 1e-9,
        "sub-zero_tol multiplier dropped: tx0={tx0}, tx1={tx1}"
    );
}

#[test]
fn crash_basis_metered_improves_structural_count_and_respects_stop() {
    use milp_core::clock::{DetClock, FamilyWeights, RunControl, RunLimits, StopKind, Work};
    use milp_core::coord::WorkerId;
    use milp_core::domain::{Endpoint, Interval};

    use crate::lp::Scaling;

    let ge = |v: i64| Interval::new(Endpoint::Finite(v), Endpoint::Unbounded).expect("ge");
    let le = |v: i64| Interval::new(Endpoint::Unbounded, Endpoint::Finite(v)).expect("le");
    // Build a 4-row triangular system with a free variable, fixed variable, and empty row.
    let mut b = Model::builder();
    let x0 = b.add_var(ge(0), 1).expect("x0");
    let x1 = b.add_var(Interval::unbounded(), 2).expect("x1");
    let x2 = b.add_var(Interval::point(3), 1).expect("x2");
    let x3 = b.add_var(ge(0), -1).expect("x3");
    let _ = b
        .add_row_with_entries(Interval::point(1), &[(x0, 1)])
        .expect("r0");
    let _ = b
        .add_row_with_entries(Interval::point(2), &[(x0, 1), (x1, 1)])
        .expect("r1");
    let _ = b
        .add_row_with_entries(Interval::point(4), &[(x1, 1), (x3, 2), (x2, 1)])
        .expect("r2");
    let _ = b.add_row_with_entries(le(5), &[]).expect("r3");
    let model = b.build().expect("model");
    let scaling = Scaling::identity(model.var_count(), model.row_count()).expect("id");
    let lp = ScaledLp::materialize(WorkingView::from_model(&model), &scaling).expect("lp");

    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());
    let part = super::build_crash_basis_metered(&lp, CrashMode::Dual, &mut ctrl).expect("crash");
    assert!(ctrl.tallies().ops > 0, "crash must charge Setup ops");
    assert!(ctrl.tallies().work > Work::ZERO, "crash must charge work");

    let structural_basic = part
        .basic_cols()
        .iter()
        .filter(|(_, col)| col.index() < model.var_count())
        .count();
    assert!(
        structural_basic >= 3,
        "expected triangular crash to pivot >= 3 structural columns, got {structural_basic}"
    );
    assert_eq!(
        part.status(Col::structural(x2)),
        Some(Status::Nonbasic(NonbasicStatus::Fixed))
    );
    assert!(
        !part
            .basic_cols()
            .iter()
            .any(|(_, c)| *c == Col::structural(x2))
    );

    // Verify cooperative stop via zero deadline stops cleanly.
    let mut stopped_clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let limits = RunLimits::unbounded().with_stop_deadline(Deadline::at(WorkMark::ZERO));
    let mut stopped_ctrl = RunControl::new(&mut stopped_clock, limits);
    let err = super::build_crash_basis_metered(&lp, CrashMode::Primal, &mut stopped_ctrl)
        .expect_err("expected LimitReached");
    assert_eq!(err, Error::LimitReached(StopKind::WorkStop));
}

#[test]
fn sound4_extract_tableau_row_rejects_non_finite() {
    // 18x18 upper-bidiagonal basis with 1 on diagonal and 10^18 on superdiagonal:
    // btran returns finite pi[17] = -10^306, then multiplying by nonbasic column entry 10^10
    // overflows accumulate_row_transpose to -Infinity inside extract_tableau_row.
    let n = 18_usize;
    let big = 1_000_000_000_000_000_000_i64;
    let iv_var = Interval::new(Endpoint::Finite(0), Endpoint::Finite(10)).expect("iv");
    let iv_eq0 = Interval::point(0);
    let mut b = Model::builder();
    let vars: Vec<_> = (0..n).map(|_| b.add_var(iv_var, 0).expect("var")).collect();
    let extra = b.add_var(iv_var, 0).expect("extra");
    for (i, &vi) in vars.iter().enumerate() {
        let mut entries = vec![(vi, 1_i64)];
        if let Some(&vnext) = vars.get(i + 1) {
            entries.push((vnext, big));
        }
        if i + 1 == n {
            entries.push((extra, 10_000_000_000_i64));
        }
        let _ = b.add_row_with_entries(iv_eq0, &entries).expect("row");
    }
    let model = b.build().expect("model");
    let policy = Policy::new().with_scaling(crate::policy::ScalingMode::Off);
    let lp = scaled_from_model(&model);
    let mut part = Partition::logical(n + 1, n).expect("part");
    for (i, &v) in vars.iter().enumerate() {
        let _ = part
            .swap(
                Position::new(u32::try_from(i).expect("u32")),
                Col::structural(v),
                NonbasicStatus::Fixed,
            )
            .expect("swap");
    }
    let mut basis = Basis::from_partition(part);
    let mut lu = LuWork::new();
    let mut scratch = SolveScratch::new();
    let mut clk = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = RunControl::new(&mut clk, RunLimits::unbounded());
    basis
        .refactorize_with(&lp, &policy, &mut lu, &mut ctrl)
        .expect("factor");
    let mut out = Scattered::<Col, f64>::new(u32::try_from(2 * n + 1).expect("cols"));
    let res = basis.extract_tableau_row(
        &lp,
        Position::new(0),
        &policy,
        &mut out,
        &mut scratch,
        &mut ctrl,
    );
    assert!(
        matches!(
            res,
            Err(Error::NumericalFailure {
                stage: Stage::Factorization
            })
        ),
        "expected NumericalFailure(Factorization) for non-finite tableau row, got {res:?}"
    );
}
