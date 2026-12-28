//! Integration and property tests for `milp-simplex` foundation invariants.

use milp_core::clock::{BudgetCap, CancelToken, DetClock, FamilyWeights, Ops, StopCap, Work};
use milp_core::coord::WorkerId;
use milp_core::domain::{Endpoint, Interval, ObjSense};
use milp_core::index::{BitSet, IndexVec};
use milp_core::sparse::{Lines, Matrix, Scattered};
use milp_core::units::FiniteF64;
use milp_exact::value::Value;
use milp_simplex::basis::{PricingWeights, RefactorReason, RefactorTrigger, SimplexCore};
use milp_simplex::cert::{
    FarkasCertificate, OptimalityCertificate, UnboundedRayCertificate, exact_residuals,
};
use milp_simplex::counter::{RunControl, StopKind};
use milp_simplex::factor::Factorization;
use milp_simplex::model::Model;
use milp_simplex::policy::{PricingMode, RefactorLimits, ScalingMode, SimplexPolicy};
use milp_simplex::slot::{Position, Row, Var};
use milp_simplex::state::{Status, structural_col};
use proptest::prelude::*;

fn max_abs_diff(lhs: &[f64], rhs: &[f64]) -> f64 {
    lhs.iter()
        .zip(rhs)
        .map(|(a, b)| (a - b).abs())
        .max_by(f64::total_cmp)
        .unwrap_or(0.0)
}

fn mat_mul_vec(dim: usize, triplets: &[(Row, Position, f64)], x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; dim];
    for &(row, col, val) in triplets {
        if let (Some(slot), Some(&xj)) = (out.get_mut(row.index()), x.get(col.index())) {
            *slot += val * xj;
        }
    }
    out
}

fn mat_t_mul_vec(dim: usize, triplets: &[(Row, Position, f64)], y: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; dim];
    for &(row, col, val) in triplets {
        if let (Some(slot), Some(&yi)) = (out.get_mut(col.index()), y.get(row.index())) {
            *slot += val * yi;
        }
    }
    out
}

proptest! {
    #[test]
    fn bitmap_and_scattered_preserve_sorted_support(
        len in 1_u32..64,
        ops in prop::collection::vec((0_u32..64, -20_i32..20), 0..40),
    ) {
        let len_usize = usize::try_from(len).expect("small len");
        let mut bitmap: BitSet<Var> = BitSet::new(len);
        let mut scattered: Scattered<Var> = Scattered::new(len);
        let mut expected = vec![0.0_f64; len_usize];

        for (raw_idx, delta_i) in ops {
            let idx = raw_idx % len;
            let delta = f64::from(delta_i);
            let var = Var::new(idx);
            let _ = bitmap.insert(var);
            scattered.accumulate(var, delta, |cur, d| cur + d).expect("accumulate");
            if let Some(slot) = expected.get_mut(usize::try_from(idx).expect("small index")) {
                *slot += delta;
            }
        }

        let ones: Vec<Var> = bitmap.iter().collect();
        prop_assert!(ones.windows(2).all(|w| matches!(w, [a, b] if a < b)));
        prop_assert_eq!(ones.len(), usize::try_from(bitmap.count_ones()).expect("count"));

        let drained = scattered.drain_sorted();
        prop_assert_eq!(scattered.touched_count(), 0);
        prop_assert!(drained.windows(2).all(|w| matches!(w, [(a, _), (b, _)] if a < b)));
        for (idx, exp) in expected.iter().enumerate() {
            let var = Var::new(u32::try_from(idx).expect("small index"));
            let found = drained.iter().find(|&&(v, _)| v == var).map_or(0.0, |&(_, val)| val);
            prop_assert!((found - exp).abs() < 1e-12);
        }
    }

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
        let mut buckets: Vec<Vec<(Row, i64)>> = (0..cols_usize).map(|_| Vec::new()).collect();
        for ((r, c), v) in coords.into_iter().zip(vals) {
            let rr = r % rows;
            let cc = c % cols;
            if seen.insert((rr, cc)) {
                let row = Row::new(rr);
                let var = Var::new(cc);
                triplets.push((row, var, v));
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
        let matrix = Matrix::from_columns(by_col).expect("matrix");
        prop_assert_eq!(matrix.nnz(), triplets.len());
        for &(row, var, v) in &triplets {
            let (row_vars, row_vals) = matrix.row(row).expect("row");
            let pos = row_vars.iter().position(|&k| k == var).expect("present");
            prop_assert_eq!(row_vals.get(pos).copied(), Some(v));
            let (col_rows, col_vals) = matrix.col(var).expect("col");
            let cpos = col_rows.iter().position(|&k| k == row).expect("present");
            prop_assert_eq!(col_vals.get(cpos).copied(), Some(v));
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
                    triplets.push((
                        Row::new(u32::try_from(r).expect("r")),
                        Position::new(u32::try_from(c).expect("c")),
                        v,
                    ));
                }
            }
            // Strict diagonal dominance guarantees non-singularity.
            triplets.push((
                Row::new(u32::try_from(r).expect("r")),
                Position::new(u32::try_from(r).expect("c")),
                row_sum + 2.0,
            ));
        }

        let policy = SimplexPolicy::default();
        let mut factor = Factorization::from_triplets(dim, &triplets, &policy).expect("lu");

        let mut rhs: IndexVec<Row, f64> = IndexVec::new();
        let mut dual_rhs: IndexVec<Position, f64> = IndexVec::new();
        for i in 0..dim {
            rhs.push(f64::from(rhs_raw.get(i % rhs_raw.len()).copied().unwrap_or(0)))
                .expect("rhs");
            dual_rhs
                .push(f64::from(
                    rhs_raw.get((i + 1) % rhs_raw.len()).copied().unwrap_or(0),
                ))
                .expect("dual_rhs");
        }

        let x = factor.ftran(&rhs).expect("ftran");
        prop_assert!(max_abs_diff(&mat_mul_vec(dim, &triplets, x.as_slice()), rhs.as_slice()) < 1e-9);
        let y = factor.btran(&dual_rhs).expect("btran");
        prop_assert!(
            max_abs_diff(&mat_t_mul_vec(dim, &triplets, y.as_slice()), dual_rhs.as_slice()) < 1e-9
        );

        // Apply one diagonally dominant Forrest-Tomlin column replacement.
        let leaving = Position::new(u32::try_from(leaving_raw % dim).expect("leaving"));
        let mut spike: IndexVec<Row, f64> = IndexVec::new();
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
        let diag_row = Row::new(leaving.get());
        *spike.get_mut(diag_row).expect("diag") = off_sum + 10.0;

        triplets.retain(|&(_, c, _)| c != leaving);
        for (r, &v) in spike.iter() {
            if v != 0.0 {
                triplets.push((r, leaving, v));
            }
        }
        if factor
            .update(leaving, &spike, policy.pivot_tol().get(), policy.zero_tol().get())
            .is_ok()
        {
            let x2 = factor.ftran(&rhs).expect("ftran2");
            prop_assert!(
                max_abs_diff(&mat_mul_vec(dim, &triplets, x2.as_slice()), rhs.as_slice()) < 1e-8
            );
            let y2 = factor.btran(&dual_rhs).expect("btran2");
            prop_assert!(
                max_abs_diff(
                    &mat_t_mul_vec(dim, &triplets, y2.as_slice()),
                    dual_rhs.as_slice()
                ) < 1e-8
            );
        }
    }

    #[test]
    fn exact_optimality_cert_holds_for_box_lps(
        cost_raw in prop::collection::vec(-10_i64..=10, 1..6),
        lower_raw in prop::collection::vec(-5_i64..=5, 1..6),
        span_raw in prop::collection::vec(0_i64..=5, 1..6),
    ) {
        let mut builder = Model::builder().with_sense(ObjSense::Minimize);
        let mut primal: IndexVec<Var, Value> = IndexVec::new();
        for ((&lo, &span), &c) in lower_raw.iter().zip(&span_raw).zip(&cost_raw) {
            let hi = lo + span;
            let _ = builder
                .add_var(Interval::new(Endpoint::Finite(lo), Endpoint::Finite(hi)).expect("iv"), c)
                .expect("var");
            let opt_x = if c >= 0 { lo } else { hi };
            primal.push(Value::from_i64(opt_x)).expect("x");
        }
        let model = builder.build().expect("model");
        let dual: IndexVec<Row, Value> = IndexVec::new();
        let res = exact_residuals(&model, &primal, &dual).expect("residuals");
        prop_assert!(res.is_optimal());
        let cert = OptimalityCertificate::verify(&model, primal, dual).expect("cert");
        cert.reverify(&model).expect("reverify");
    }
}

#[test]
fn run_control_determinism_and_stop_precedence() {
    let mut clock = DetClock::new(WorkerId::new(0), FamilyWeights::default());
    let cancel = CancelToken::new();
    let mut control = RunControl::new(&mut clock)
        .with_budget(BudgetCap::new(Work::new(100)))
        .with_stop(StopCap::new(Work::new(500)))
        .with_cancel(&cancel)
        .with_iteration_limit(Some(2));

    assert_eq!(control.stop_reason(), None);
    control.record_iteration();
    control.record_iteration();
    assert_eq!(control.stop_reason(), Some(StopKind::IterationLimit));

    cancel.cancel();
    assert_eq!(control.stop_reason(), Some(StopKind::Cancelled));

    // Replaying identical operations yields identical work totals.
    let mut c1 = DetClock::new(WorkerId::new(0), FamilyWeights::default());
    let mut c2 = DetClock::new(WorkerId::new(0), FamilyWeights::default());
    let mut r1 = RunControl::new(&mut c1);
    let mut r2 = RunControl::new(&mut c2);
    let _ = r1.record_refactorization(Ops::new(12));
    let _ = r1.record_update(Ops::new(5));
    let _ = r2.record_refactorization(Ops::new(12));
    let _ = r2.record_update(Ops::new(5));
    assert_eq!(r1.elapsed(), r2.elapsed());
    assert_eq!(r1.finish(), r2.finish());
}

#[test]
fn simplex_core_and_certificates_integrate_cleanly() {
    // min -x0 s.t. x0 <= 2, x0 >= 0 -> x* = 2, y* = -1, obj = -2.
    let mut builder = Model::builder().with_sense(ObjSense::Minimize);
    let x0 = builder
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).expect("iv"),
            -1,
        )
        .expect("x0");
    let r0 = builder
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(2)).expect("r0"),
            &[(x0, 1)],
        )
        .expect("r0");
    let model = builder.build().expect("model");

    let policy = SimplexPolicy::default()
        .with_scaling(ScalingMode::Equilibrate)
        .with_pricing(PricingMode::Devex)
        .with_refactor(RefactorLimits {
            max_etas: 4,
            max_fill_ratio: FiniteF64::new(2.0).expect("fill"),
        })
        .expect("refactor");
    let mut core = SimplexCore::new(&model, policy).expect("core");
    let mut clock = DetClock::new(WorkerId::new(0), FamilyWeights::default());
    let mut control = RunControl::new(&mut clock);

    core.ensure_factor(&model, &mut control).expect("factor");
    let reason = core
        .pivot(
            &model,
            Position::new(0),
            structural_col(x0),
            Status::AtUpper,
            &mut control,
        )
        .expect("pivot");
    assert_eq!(reason, None);
    core.recompute_duals(&model, &mut control).expect("duals");
    core.recompute_primal_basic(&model, &mut control)
        .expect("primal");
    assert!(core.max_primal_residual(&model) < 1e-12);
    assert!(core.max_dual_residual(&model) < 1e-12);

    let mut primal = IndexVec::new();
    primal.push(Value::from_i64(2)).expect("x0");
    let mut dual = IndexVec::new();
    dual.push(Value::from_i64(-1)).expect("y0");
    let cert = OptimalityCertificate::verify(&model, primal, dual).expect("opt");
    assert_eq!(cert.objective(), Value::from_i64(-2));
    cert.reverify(&model).expect("reverify");

    // Confirm PricingWeights and RefactorTrigger behave cleanly together.
    let mut weights = PricingWeights::new(
        PricingMode::SteepestEdge,
        1,
        FiniteF64::new(1e-4).expect("f"),
    );
    weights.set_weight(Position::new(0), 0.0).expect("clamp");
    assert!((weights.weight(Position::new(0)) - 1e-4).abs() < 1e-12);
    let trig = RefactorTrigger::new(policy.refactor(), FiniteF64::new(1e-4).expect("d"));
    assert_eq!(
        trig.check(4, 1.0, 0.0),
        Some(RefactorReason::EtaLimit { count: 4, max: 4 })
    );

    // Quick Farkas & unbounded checks on separate tiny models.
    let mut inf_b = Model::builder();
    let ix = inf_b
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).expect("iv"),
            0,
        )
        .expect("ix");
    let ir = inf_b
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(-1)).expect("r"),
            &[(ix, 1)],
        )
        .expect("ir");
    let inf_model = inf_b.build().expect("inf");
    let farkas =
        FarkasCertificate::verify(&inf_model, &[(ir, Value::from_i64(-1))]).expect("farkas");
    farkas.reverify(&inf_model).expect("reverify");

    let mut unb_b = Model::builder();
    let ux = unb_b
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).expect("iv"),
            -1,
        )
        .expect("ux");
    let unb_model = unb_b.build().expect("unb");
    let mut base = IndexVec::new();
    base.push(Value::ZERO).expect("0");
    let ray = UnboundedRayCertificate::verify(&unb_model, &base, &[(ux, Value::ONE)]).expect("ray");
    ray.reverify(&unb_model, &base).expect("reverify");
    let _ = r0;
}
