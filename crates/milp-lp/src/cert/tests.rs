//! Unit and property tests for `cert` (`CertValue`, verification, reconstruction, basis solves).

#[cfg(feature = "bigint")]
use milp_core::clock::{BudgetCap, CounterFamily, StopCap, Work};
use milp_core::clock::{DetClock, FamilyWeights, RunControl, RunLimits};
use milp_core::coord::{LpCol, LpRow, WorkerId};
use milp_core::domain::{Endpoint, Interval, ObjSense};
use milp_core::index::{IndexVec, Key};
use milp_core::util::i64_to_f64;
#[cfg(feature = "bigint")]
use milp_exact::integer::Integer;
#[cfg(feature = "bigint")]
use milp_exact::linear::{self, SquareSystem};
use milp_exact::value::Value;
use milp_exact::wide::Wide;
use proptest::prelude::*;

use super::verify::Verifier;
use super::{
    BasisMatrix, CertValue, DualFarkasCertificate, FarkasCertificate, OptimalityCertificate,
    ReconMode, UnboundedRayCertificate,
};
use crate::error::Error;
use crate::lp::{Col, Model, Position, WorkingView};

fn make_clock() -> DetClock {
    DetClock::new(WorkerId::new(0), FamilyWeights::default())
}

fn interval(lo: Option<i64>, hi: Option<i64>) -> Interval<i64> {
    let l = lo.map_or(Endpoint::Unbounded, Endpoint::Finite);
    let h = hi.map_or(Endpoint::Unbounded, Endpoint::Finite);
    Interval::new(l, h).unwrap_or_else(|_| Interval::unbounded())
}

fn make_vec<K: Key>(vals: &[CertValue]) -> IndexVec<K, CertValue> {
    let mut out = IndexVec::with_capacity(vals.len());
    for v in vals {
        assert!(out.push(v.clone()).is_ok());
    }
    out
}

fn optimal_model(sense: ObjSense) -> Model {
    // min x0 + 2 x1 (or max -x0 - 2 x1) s.t. x0 + x1 >= 4, x0 >= 0, x1 >= 0
    // Optimal at (4, 0), min obj = 4, y0 = 1.
    let mut b = Model::builder().with_sense(sense);
    let (c0, c1) = match sense {
        ObjSense::Minimize => (1, 2),
        ObjSense::Maximize => (-1, -2),
    };
    let Ok(x0) = b.add_var(interval(Some(0), None), c0) else {
        panic!("x0");
    };
    let Ok(x1) = b.add_var(interval(Some(0), None), c1) else {
        panic!("x1");
    };
    let Ok(_) = b.add_row_with_entries(interval(Some(4), None), &[(x0, 1), (x1, 1)]) else {
        panic!("row0");
    };
    let Ok(model) = b.build() else {
        panic!("build");
    };
    model
}

#[test]
fn cert_value_arithmetic_and_ordering() {
    let a = CertValue::from_i64(3);
    let b = CertValue::from_i64(2);
    let frac = a.checked_div(&b).unwrap_or(CertValue::ZERO);
    assert!(frac > CertValue::ONE);
    assert!(frac < CertValue::from_i64(2));
    assert_eq!(frac.checked_mul(&b), Some(a.clone()));
    assert_eq!(frac.checked_sub(&frac), Some(CertValue::ZERO));
    assert_eq!(frac.checked_neg().and_then(|n| n.checked_abs()), Some(frac));
    assert_eq!(a.checked_div(&CertValue::ZERO), None);
}

#[test]
fn optimality_certificate_min_and_max_and_rejections() {
    for (sense, expected_obj) in [(ObjSense::Minimize, 4_i64), (ObjSense::Maximize, -4_i64)] {
        let model = optimal_model(sense);
        let primal = make_vec::<LpCol>(&[CertValue::from_i64(4), CertValue::ZERO]);
        let dual = make_vec::<LpRow>(&[CertValue::ONE]);
        assert_eq!(
            OptimalityCertificate::verify_ref(&model, &primal, &dual),
            Ok(CertValue::from_i64(expected_obj))
        );
        let Ok(cert) = OptimalityCertificate::verify(&model, primal.clone(), dual.clone()) else {
            panic!("valid optimality certificate must pass");
        };
        assert_eq!(cert.objective(), &CertValue::from_i64(expected_obj));
        assert_eq!(cert.verify_against(&model), Ok(()));

        // Reject infeasible primal.
        let bad_p = make_vec::<LpCol>(&[CertValue::from_i64(3), CertValue::ZERO]);
        assert!(matches!(
            OptimalityCertificate::verify(&model, bad_p, dual.clone()),
            Err(Error::InvalidCertificate(_))
        ));

        // Reject invalid dual multiplier.
        let bad_d = make_vec::<LpRow>(&[CertValue::from_i64(3)]);
        assert!(matches!(
            OptimalityCertificate::verify(&model, primal, bad_d),
            Err(Error::InvalidCertificate(_))
        ));
    }
}

#[test]
fn farkas_and_unbounded_certificates() {
    // Infeasible: x in [5, 10], 2x <= 4.
    let mut b = Model::builder();
    let Ok(x) = b.add_var(interval(Some(5), Some(10)), 1) else {
        panic!("x");
    };
    let Ok(r0) = b.add_row_with_entries(interval(None, Some(4)), &[(x, 2)]) else {
        panic!("r0");
    };
    let Ok(infeas) = b.build() else {
        panic!("build");
    };
    let Ok(farkas) = FarkasCertificate::verify(&infeas, vec![(r0, CertValue::from_i64(-1))]) else {
        panic!("valid farkas must pass");
    };
    assert_eq!(farkas.margin(), &CertValue::from_i64(6));
    assert_eq!(farkas.verify_against(&infeas), Ok(()));
    assert!(matches!(
        FarkasCertificate::verify(&infeas, vec![(r0, CertValue::ONE)]),
        Err(Error::InvalidCertificate(_))
    ));
    assert!(matches!(
        FarkasCertificate::verify(
            &infeas,
            vec![(r0, CertValue::ZERO), (r0, CertValue::from_i64(-1))]
        ),
        Err(Error::InvalidCertificate(_))
    ));

    // Unbounded: min -x0 s.t. x0 >= 0, x0 - x1 = 0, x1 >= 0.
    let mut bu = Model::builder();
    let Ok(u0) = bu.add_var(interval(Some(0), None), -1) else {
        panic!("u0");
    };
    let Ok(u1) = bu.add_var(interval(Some(0), None), 0) else {
        panic!("u1");
    };
    let Ok(_) = bu.add_row_with_entries(interval(Some(0), Some(0)), &[(u0, 1), (u1, -1)]) else {
        panic!("eq row");
    };
    let Ok(unb) = bu.build() else {
        panic!("build");
    };
    let base = make_vec::<LpCol>(&[CertValue::ZERO, CertValue::ZERO]);
    // Out-of-order ray canonicalizes to ascending order and drops zeros.
    let ray = vec![(u1, CertValue::ONE), (u0, CertValue::ONE)];
    let Ok(ucert) = UnboundedRayCertificate::verify(&unb, base.clone(), ray) else {
        panic!("valid unbounded ray must pass");
    };
    assert_eq!(ucert.objective_rate(), &CertValue::from_i64(-1));
    assert_eq!(ucert.ray().first().map(|e| e.0), Some(u0));
    assert_eq!(ucert.ray().get(1).map(|e| e.0), Some(u1));
    assert_eq!(ucert.verify_against(&unb), Ok(()));
    assert!(matches!(
        UnboundedRayCertificate::verify(&unb, base, vec![(u0, CertValue::ONE)]),
        Err(Error::InvalidCertificate(_))
    ));

    // DualFarkasCertificate requires NO feasible base point:
    // min -x0 s.t. x0 >= 0, x1 >= 5, x1 <= 2 (infeasible!), x0 - x2 = 0, x2 >= 0.
    let mut bd = Model::builder();
    let Ok(d0) = bd.add_var(interval(Some(0), None), -1) else {
        panic!("d0");
    };
    let Ok(d1) = bd.add_var(interval(Some(5), Some(10)), 0) else {
        panic!("d1");
    };
    let Ok(_) = bd.add_row_with_entries(interval(None, Some(2)), &[(d1, 1)]) else {
        panic!("d_infeas");
    };
    let Ok(d2) = bd.add_var(interval(Some(0), None), 0) else {
        panic!("d2");
    };
    let Ok(_) = bd.add_row_with_entries(interval(Some(0), Some(0)), &[(d0, 1), (d2, -1)]) else {
        panic!("d_eq");
    };
    let Ok(dual_inf) = bd.build() else {
        panic!("dual_inf build");
    };
    let Ok(df) =
        DualFarkasCertificate::verify(&dual_inf, vec![(d2, CertValue::ONE), (d0, CertValue::ONE)])
    else {
        panic!("valid DualFarkasCertificate must pass without feasible base point");
    };
    assert_eq!(df.objective_rate(), &CertValue::from_i64(-1));
    assert_eq!(df.ray().first().map(|e| e.0), Some(d0));
    assert_eq!(df.ray().get(1).map(|e| e.0), Some(d2));
    assert_eq!(df.verify_against(&dual_inf), Ok(()));
    assert!(matches!(
        DualFarkasCertificate::verify(&dual_inf, vec![(d0, CertValue::ONE)]),
        Err(Error::InvalidCertificate(_))
    ));
    assert!(matches!(
        DualFarkasCertificate::verify(&dual_inf, vec![]),
        Err(Error::InvalidCertificate(_))
    ));
    #[cfg(feature = "bigint")]
    {
        assert_eq!(df.to_core_ray(|_| None), Ok(None));
        assert!(
            df.to_core_ray(|c| Some(milp_core::coord::OrigCol::new(c.get())))
                .is_ok_and(|o| o.is_some())
        );
    }
}

#[test]
fn basis_solve_pair_and_non_unit_farkas_rhs() {
    // 2x + y = 5, y = 3 => x = 1, y = 3.
    let mut b = Model::builder();
    let Ok(x0) = b.add_var(interval(Some(0), None), 4) else {
        panic!("x0");
    };
    let Ok(x1) = b.add_var(interval(Some(0), None), 5) else {
        panic!("x1");
    };
    let Ok(_) = b.add_row_with_entries(interval(Some(5), Some(5)), &[(x0, 2), (x1, 1)]) else {
        panic!("r0");
    };
    let Ok(_) = b.add_row_with_entries(interval(Some(3), Some(3)), &[(x1, 1)]) else {
        panic!("r1");
    };
    let Ok(model) = b.build() else {
        panic!("build");
    };
    let view = WorkingView::from_model(&model);
    let basis = [Col::structural(x0), Col::structural(x1)];
    let mut clock = make_clock();
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());

    let mat = BasisMatrix::extract(view, &basis).unwrap_or_else(|_| panic!("extract"));
    let p_rhs = make_vec::<LpRow>(&[CertValue::from_i64(5), CertValue::from_i64(3)]);
    let d_rhs = make_vec::<Position>(&[CertValue::from_i64(4), CertValue::from_i64(5)]);
    let Ok(x) = mat.solve_primal(&p_rhs, &mut ctrl) else {
        panic!("solve_basis_exact");
    };
    assert_eq!(x.as_slice(), &[CertValue::ONE, CertValue::from_i64(3)]);

    let Ok((xp, yd)) = mat.solve_pair(&p_rhs, &d_rhs, &mut ctrl) else {
        panic!("solve_basis_pair");
    };
    assert_eq!(xp, x);
    assert_eq!(
        yd.as_slice(),
        &[CertValue::from_i64(2), CertValue::from_i64(3)]
    );

    // Non-unit Farkas RHS: B^T y = [2, 3] => y0 = 1, y1 = 2 (both kept!).
    let f_rhs = make_vec::<Position>(&[CertValue::from_i64(2), CertValue::from_i64(3)]);
    let Ok(farkas_vec) = mat.solve_farkas(&f_rhs, &mut ctrl) else {
        panic!("solve_farkas_basis");
    };
    assert_eq!(
        farkas_vec,
        vec![
            (LpRow::new(0), CertValue::ONE),
            (LpRow::new(1), CertValue::from_i64(2))
        ]
    );

    // Logical column convention check (-1 diagonal).
    let Ok(log0) = Col::logical(model.var_count(), LpRow::new(0)) else {
        panic!("log0");
    };
    let Ok(log_mat) = BasisMatrix::extract(view, &[log0, Col::structural(x1)]) else {
        panic!("log extract");
    };
    let l_rhs = make_vec::<LpRow>(&[CertValue::from_i64(7), CertValue::from_i64(3)]);
    let Ok(sl) = log_mat.solve_primal(&l_rhs, &mut ctrl) else {
        panic!("logical basis solve");
    };
    assert_eq!(
        sl.as_slice(),
        &[CertValue::from_i64(-4), CertValue::from_i64(3)]
    );
}

#[test]
fn cf_reconstruction_and_dyadic_fallback() {
    let third = ReconMode::Rational.reconstruct_f64::<Value>(1.0 / 3.0);
    assert_eq!(third, Value::new(Wide::ONE, Wide::from_i64(3)));
    let zero = ReconMode::Rational.reconstruct_cert(1e-16);
    assert_eq!(zero, Some(CertValue::ZERO));
    let dyadic = ReconMode::Dyadic.reconstruct_f64::<Value>(0.375);
    assert_eq!(dyadic, Value::new(Wide::from_i64(3), Wide::from_i64(8)));
    assert_eq!(ReconMode::Rational.reconstruct_cert(f64::NAN), None);
    assert_eq!(ReconMode::Dyadic.reconstruct_cert(f64::INFINITY), None);
    assert_eq!(
        ReconMode::Rational.reconstruct_cert(f64::NEG_INFINITY),
        None
    );
    assert_eq!(
        ReconMode::Dyadic.reconstruct_cert(f64::MIN_POSITIVE / 2.0),
        Some(CertValue::ZERO)
    );
    assert_eq!(
        ReconMode::Rational.reconstruct_cert(-0.5),
        CertValue::from_i64(-1).checked_div(&CertValue::from_i64(2))
    );
}

#[test]
fn empty_offset_ranged_free_fixed_certificates() {
    // Empty model (m=0, n=0) with nonzero offset.
    let mut eb = Model::builder().with_sense(ObjSense::Maximize);
    assert_eq!(eb.set_obj_offset(7), Ok(()));
    let Ok(empty) = eb.build() else {
        panic!("empty");
    };
    let Ok(ecert) = OptimalityCertificate::verify(&empty, IndexVec::new(), IndexVec::new()) else {
        panic!("empty optimal");
    };
    assert_eq!(ecert.objective(), &CertValue::from_i64(7));

    // Min & Max with nonzero offset, ranged row, equality row, free row, free & fixed vars.
    for (sense, expected) in [(ObjSense::Minimize, 9_i64), (ObjSense::Maximize, -9_i64)] {
        let mut b = Model::builder().with_sense(sense);
        assert_eq!(
            b.set_obj_offset(if sense == ObjSense::Minimize { 5 } else { -5 }),
            Ok(())
        );
        let c0 = if sense == ObjSense::Minimize { 2 } else { -2 };
        let Ok(x0) = b.add_var(interval(None, None), c0) else {
            panic!("x0")
        };
        let Ok(x1) = b.add_var(interval(Some(3), Some(3)), 0) else {
            panic!("x1")
        };
        // x0 + x1 == 5 (forces x0 = 2), ranged 0 <= x0 <= 10, free row x1
        assert!(
            b.add_row_with_entries(interval(Some(5), Some(5)), &[(x0, 1), (x1, 1)])
                .is_ok()
        );
        assert!(
            b.add_row_with_entries(interval(Some(0), Some(10)), &[(x0, 1)])
                .is_ok()
        );
        assert!(
            b.add_row_with_entries(interval(None, None), &[(x1, 1)])
                .is_ok()
        );
        let Ok(m) = b.build() else { panic!("build") };
        let p = make_vec::<LpCol>(&[CertValue::from_i64(2), CertValue::from_i64(3)]);
        let d = make_vec::<LpRow>(&[CertValue::from_i64(2), CertValue::ZERO, CertValue::ZERO]);
        let Ok(cert) = OptimalityCertificate::verify(&m, p, d) else {
            panic!("offset/ranged/free/fixed cert must verify");
        };
        assert_eq!(cert.objective(), &CertValue::from_i64(expected));
    }
}

#[cfg(not(feature = "bigint"))]
#[test]
fn overflow_without_bigint_reports_exact_overflow() {
    let mut b = Model::builder().with_sense(ObjSense::Maximize);
    let Ok(_) = b.add_var(interval(None, None), 1) else {
        panic!("x");
    };
    let Ok(m) = b.build() else {
        panic!("build");
    };
    let Some(w_min) = Value::new(Wide::MIN, Wide::ONE) else {
        panic!("w_min");
    };
    let p = make_vec::<LpCol>(&[CertValue::from_value(w_min)]);
    assert_eq!(
        Verifier::new(WorkingView::from_model(&m)).objective(&p),
        Err(Error::ExactOverflow)
    );
}

#[cfg(feature = "bigint")]
#[test]
fn exact_objective_max_wide_min_escalates_and_hash_matches_eq() {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    use milp_exact::Rational;

    let hash_of = |v: &CertValue| {
        let mut h = DefaultHasher::new();
        v.hash(&mut h);
        h.finish()
    };
    let a = CertValue::from_rational(Rational::ONE);
    let b = CertValue::ONE;
    assert_eq!(a, b);
    assert_eq!(hash_of(&a), hash_of(&b));

    let mut mb = Model::builder().with_sense(ObjSense::Maximize);
    let Ok(_) = mb.add_var(interval(None, None), -1) else {
        panic!("x");
    };
    let Ok(m) = mb.build() else {
        panic!("build");
    };
    let Some(w_min) = Value::new(Wide::MIN, Wide::ONE) else {
        panic!("w_min");
    };
    let p = make_vec::<LpCol>(&[CertValue::from_value(w_min)]);
    let expected = CertValue::from_rational(-w_min.to_rational());
    assert_eq!(
        Verifier::new(WorkingView::from_model(&m)).objective(&p),
        Ok(expected)
    );
}

#[cfg(feature = "bigint")]
#[test]
fn value_to_rational_overflow_escalation() {
    use milp_exact::Rational;

    // Construct a rational whose numerator exceeds 384 bits (2^400).
    let big_r = Rational::ONE.mul_pow2(400);
    let big_cv = CertValue::from_rational(big_r.clone());
    assert!(big_cv.to_value().is_none());

    let model = optimal_model(ObjSense::Minimize);
    let primal = make_vec::<LpCol>(&[big_cv, CertValue::ZERO]);
    let dual = make_vec::<LpRow>(&[CertValue::ONE]);
    // Must escalate cleanly to Rational instead of failing with ExactOverflow.
    assert!(matches!(
        OptimalityCertificate::verify(&model, primal, dual),
        Err(Error::InvalidCertificate(_))
    ));

    // Also verify solve_basis_exact escalates cleanly via SquareSystem on huge RHS.
    let mut b = Model::builder();
    let Ok(x0) = b.add_var(interval(None, None), 0) else {
        panic!("x0");
    };
    let Ok(x1) = b.add_var(interval(None, None), 0) else {
        panic!("x1");
    };
    let Ok(_) = b.add_row_with_entries(interval(None, None), &[(x0, 3), (x1, 1)]) else {
        panic!("r0");
    };
    let Ok(m) = b.build() else {
        panic!("m");
    };
    let mut clock = make_clock();
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());
    let half_big = make_vec::<LpRow>(&[CertValue::from_rational(big_r.mul_pow2(-1))]);
    let Ok(sol) = BasisMatrix::extract(WorkingView::from_model(&m), &[Col::structural(x0)])
        .and_then(|mat| mat.solve_primal(&half_big, &mut ctrl))
    else {
        panic!("bigint escalated basis solve must succeed");
    };
    let expected = (&big_r / Rational::from(6_i64)).unwrap_or(Rational::ZERO);
    assert_eq!(
        sol.get(Position::new(0)).map(CertValue::to_rational),
        Some(expected)
    );
}

#[cfg(feature = "bigint")]
#[test]
fn bigint_error_charges_work_and_latches_true_stop_kind() {
    use milp_core::clock::{Deadline, StopKind, WorkMark};

    // LimitReached with rem_ops = Some(limit) charges ops.max(limit) and latches WorkStop.
    let mut clock = make_clock();
    let mut ctrl = RunControl::new(
        &mut clock,
        RunLimits::unbounded().with_stop_deadline(Deadline::at(WorkMark::new(500))),
    );
    let rem = ctrl.remaining_factor_ops().expect("rem");
    let err =
        BasisMatrix::run_bounded_exact::<()>(&mut ctrl, |_opts| Err(linear::Error::LimitReached));
    assert_eq!(err, Err(Error::LimitReached(StopKind::WorkStop)));
    assert!(ctrl.tallies().ops >= rem);
    assert_eq!(ctrl.stop_reason(), Some(StopKind::WorkStop));

    // WorkBudget deadline is latched as WorkBudget (not IterLimit).
    let mut clock_b = make_clock();
    let mut ctrl_b = RunControl::new(
        &mut clock_b,
        RunLimits::unbounded().with_budget_deadline(Deadline::at(WorkMark::new(500))),
    );
    let _rem_b = ctrl_b.remaining_factor_ops().expect("rem_b");
    let err_b =
        BasisMatrix::run_bounded_exact::<()>(&mut ctrl_b, |_opts| Err(linear::Error::LimitReached));
    assert_eq!(err_b, Err(Error::LimitReached(StopKind::WorkBudget)));
    assert_eq!(ctrl_b.stop_reason(), Some(StopKind::WorkBudget));
    assert!(ctrl_b.clock().now() >= WorkMark::new(500));

    // Active ClockStack frames bound remaining_factor_ops; zero Factorisation rate returns None.
    let mut clock_f = make_clock();
    std::mem::forget(
        clock_f.push_budget_with_stop(BudgetCap::new(Work::new(200)), StopCap::new(Work::new(100))),
    );
    let ctrl_f = RunControl::new(&mut clock_f, RunLimits::unbounded());
    let rate = u64::from(ctrl_f.clock().weights().rate(CounterFamily::Factorisation)).max(1);
    assert_eq!(ctrl_f.remaining_factor_ops(), Some(100_u64.div_ceil(rate)));
    // Prefix invariance: remaining_budget ignores StopCap.
    assert_eq!(ctrl_f.remaining_budget(), Some(Work::new(200)));
    let zero_weights = FamilyWeights::default().with_rate(CounterFamily::Factorisation, 0);
    let mut clock_z = DetClock::new(WorkerId::MAIN, zero_weights);
    let ctrl_z = RunControl::new(
        &mut clock_z,
        RunLimits::unbounded().with_stop_deadline(Deadline::at(WorkMark::new(500))),
    );
    assert_eq!(ctrl_z.remaining_factor_ops(), None);

    // Non-limit error still records actual ops performed before propagating Err.
    let mut clock_s = make_clock();
    let mut ctrl_s = RunControl::new(&mut clock_s, RunLimits::unbounded());
    let err_s =
        BasisMatrix::run_bounded_exact::<()>(&mut ctrl_s, |_opts| Err(linear::Error::Singular));
    assert_eq!(err_s, Err(Error::SingularBasis));
}

#[cfg(feature = "bigint")]
#[test]
fn bounded_exact_trips_work_stop_on_spend_overflow() {
    use milp_core::clock::{Deadline, StopKind, WorkMark};

    let mut clock = make_clock();
    let mut ctrl = RunControl::new(
        &mut clock,
        RunLimits::unbounded().with_stop_deadline(Deadline::at(WorkMark::new(1_000))),
    );
    let err =
        BasisMatrix::run_bounded_exact::<()>(&mut ctrl, |_opts| Err(linear::Error::Cancelled));
    assert_eq!(err, Err(Error::LimitReached(StopKind::Cancelled)));

    let mut clock_w = make_clock();
    let mut ctrl_w = RunControl::new(
        &mut clock_w,
        RunLimits::unbounded().with_stop_deadline(Deadline::at(WorkMark::new(1))),
    );
    let rows = vec![
        vec![(0_usize, 3_i64), (1, 1)],
        vec![(0, 1), (1, 3), (2, 1)],
        vec![(1, 1), (2, 3), (3, 1)],
        vec![(2, 1), (3, 3)],
    ];
    let rhs = [1_i64, 2, 3, 4].map(Integer::from_i64);
    let sys = SquareSystem::<i64>::new(4, &rows, &rhs).expect("sys");
    let err_w = BasisMatrix::run_bounded_exact(&mut ctrl_w, |opts| sys.solve_scaled(opts));
    assert_eq!(err_w, Err(Error::LimitReached(StopKind::WorkStop)));
    assert_eq!(ctrl_w.stop_reason(), Some(StopKind::WorkStop));
}

#[cfg(feature = "bigint")]
#[test]
fn work_counter_enforces_exact_cap_without_atomics() {
    use milp_exact::linear::WorkCounter;

    let mut counter = WorkCounter::with_limit(10);
    assert!(counter.record(4));
    assert!(!counter.limit_reached());
    assert!(!counter.record(6));
    assert!(counter.limit_reached());
    assert_eq!(counter.ops(), 10);
}

proptest! {
    #[test]
    fn cert_value_roundtrip_and_cf_recon(num in -1000_i64..=1000_i64, den in 1_i64..=200_i64) {
        let a = CertValue::from_i64(num);
        let b = CertValue::from_i64(den);
        let Some(q) = a.checked_div(&b) else {
            return Err(TestCaseError::fail("nonzero division failed"));
        };
        let Some(back) = q.checked_mul(&b) else {
            return Err(TestCaseError::fail("mul failed"));
        };
        prop_assert_eq!(back, a);

        let approx = i64_to_f64(num) / i64_to_f64(den);
        let recon = ReconMode::Rational.reconstruct_cert(approx);
        prop_assert!(recon.is_some());
    }
}
