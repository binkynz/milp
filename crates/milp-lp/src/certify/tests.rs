//! Unit tests for rank-4 exact certification (`Certifier`, `BasisRhs`, and ray-only mode).

use milp_core::clock::{DetClock, FamilyWeights, RunControl, RunLimits, StopKind};
use milp_core::coord::{LpRow, WorkerId};
use milp_core::domain::{BoundSide, Endpoint, Interval, ObjSense};
use milp_core::exec::Execution;
use milp_core::index::IndexVec;

use super::basis::{BasisRhs, CertInput};
use super::{CertResolution, Certifier};
use crate::basis::{NonbasicStatus, Partition};
use crate::cert::{CertValue, LpOutcome};
use crate::error::Stage;
use crate::lp::{BoundOverlay, Col, EngineOutcome, Model, Position, RayHint, Scaling, WorkingView};
use crate::oneshot::solve;
use crate::policy::{Method, Policy, PresolveMode, ScalingMode};
use crate::simplex::Iterate;

fn iv(lo: Option<i64>, hi: Option<i64>) -> Interval<i64> {
    let l = lo.map_or(Endpoint::Unbounded, Endpoint::Finite);
    let h = hi.map_or(Endpoint::Unbounded, Endpoint::Finite);
    Interval::new(l, h).expect("valid interval")
}

fn run_control_unbounded(clock: &mut DetClock) -> RunControl<'_> {
    RunControl::new(clock, RunLimits::unbounded())
}

#[test]
fn try_exact_dual_bound_solves_transpose_on_nonsymmetric_basis() {
    // Non-symmetric 2x2 basis B = [[1, 3], [0, 1]], c_B = [2, 5]^T:
    // B^T y = c_B => y_0 = 2, 3*y_0 + y_1 = 5 => y_1 = -1.
    // Equality rows: x0 + 3 x1 == 1, x1 == 2 with free x0, x1 -> opt x1=2, x0=-5, obj = 0.
    // dual obj = 2*1 + (-1)*2 = 0 (exact!).
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let x0 = b.add_var(iv(None, None), 2).expect("x0");
    let x1 = b.add_var(iv(None, None), 5).expect("x1");
    let _ = b
        .add_row_with_entries(iv(Some(1), Some(1)), &[(x0, 1), (x1, 3)])
        .expect("r0");
    let _ = b
        .add_row_with_entries(iv(Some(2), Some(2)), &[(x1, 1)])
        .expect("r1");
    let model = b.build().expect("model");
    let scaling = Scaling::identity(model.var_count(), model.row_count()).expect("scaling");

    let mut part = Partition::logical(2, 2).expect("logical");
    let _ = part
        .swap(Position::new(0), Col::structural(x0), NonbasicStatus::Fixed)
        .expect("swap x0");
    let _ = part
        .swap(Position::new(1), Col::structural(x1), NonbasicStatus::Fixed)
        .expect("swap x1");
    let mut iterate = Iterate::new(model.var_count(), model.row_count()).expect("iterate");
    // Deliberately leave floating-point dual vector NaN so exact B^T y = c_B fallback must run.
    iterate.set_dual(LpRow::new(0), f64::NAN).expect("d0");

    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded().with_iter_limit(0));
    assert_eq!(ctrl.record_iteration(), Err(StopKind::IterLimit));
    assert_eq!(ctrl.stop_reason(), Some(StopKind::IterLimit));

    let input = CertInput {
        partition: &part,
        primal: iterate.primal(),
        dual: iterate.dual(),
    };
    let bound =
        BasisRhs::try_exact_dual_bound(WorkingView::from_model(&model), &scaling, input, &mut ctrl)
            .expect("try_exact_dual_bound");
    assert_eq!(bound, Some(CertValue::ZERO));
}

#[test]
fn solve_basis_unbounded_probes_logical_entering_columns() {
    // Case 1: AtLower logical with upper == +inf (min -x s.t. x >= 0).
    let mut b1 = Model::builder().with_sense(ObjSense::Minimize);
    let x1 = b1.add_var(iv(None, None), -1).expect("x1");
    let _ = b1
        .add_row_with_entries(iv(Some(0), None), &[(x1, 1)])
        .expect("r0");
    let m1 = b1.build().expect("m1");
    let mut p1 = Partition::logical(1, 1).expect("p1");
    let _ = p1
        .swap(
            Position::new(0),
            Col::structural(x1),
            NonbasicStatus::AtLower,
        )
        .expect("swap");
    let mut c1 = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ct1 = run_control_unbounded(&mut c1);
    let cert1 = BasisRhs::solve_unbounded(WorkingView::from_model(&m1), &p1, None, &mut ct1)
        .expect("ok1")
        .expect("cert1");
    cert1.verify_against(&m1).expect("verify1");

    // Case 2: AtUpper logical with lower == -inf (min x s.t. x <= 0).
    let mut b2 = Model::builder().with_sense(ObjSense::Minimize);
    let x2 = b2.add_var(iv(None, None), 1).expect("x2");
    let _ = b2
        .add_row_with_entries(iv(None, Some(0)), &[(x2, 1)])
        .expect("r0");
    let m2 = b2.build().expect("m2");
    let mut p2 = Partition::logical(1, 1).expect("p2");
    let _ = p2
        .swap(
            Position::new(0),
            Col::structural(x2),
            NonbasicStatus::AtUpper,
        )
        .expect("swap");
    let mut c2 = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ct2 = run_control_unbounded(&mut c2);
    let cert2 = BasisRhs::solve_unbounded(WorkingView::from_model(&m2), &p2, None, &mut ct2)
        .expect("ok2")
        .expect("cert2");
    cert2.verify_against(&m2).expect("verify2");

    // Case 3: Free logical (min -x s.t. free row x).
    let mut b3 = Model::builder().with_sense(ObjSense::Minimize);
    let x3 = b3.add_var(iv(None, None), -1).expect("x3");
    let _ = b3
        .add_row_with_entries(iv(None, None), &[(x3, 1)])
        .expect("r0");
    let m3 = b3.build().expect("m3");
    let mut p3 = Partition::logical(1, 1).expect("p3");
    let _ = p3
        .swap(Position::new(0), Col::structural(x3), NonbasicStatus::Free)
        .expect("swap");
    let mut c3 = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ct3 = run_control_unbounded(&mut c3);
    let cert3 = BasisRhs::solve_unbounded(WorkingView::from_model(&m3), &p3, None, &mut ct3)
        .expect("ok3")
        .expect("cert3");
    cert3.verify_against(&m3).expect("verify3");
}

#[test]
fn edge1_zero_row_unbounded_lp_with_bound_above_2_53_certifies() {
    let huge = (1_i64 << 55) + 1;
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let _x = b.add_var(iv(Some(huge), None), -1).expect("x");
    let model = b.build().expect("model");
    let policy = Policy::new()
        .with_presolve(PresolveMode::Off)
        .with_scaling(ScalingMode::Off)
        .with_method(Method::Dual);
    let mut clk = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clk);
    let out = solve(&model, &policy, &Execution::Inline, &mut ctrl).expect("solve");
    match out {
        LpOutcome::Unbounded(cert) => cert.verify_against(&model).expect("verify unb"),
        LpOutcome::DualInfeasible(cert) => cert.verify_against(&model).expect("verify df"),
        other @ (LpOutcome::Optimal(_) | LpOutcome::Infeasible(_) | LpOutcome::Stopped { .. }) => {
            panic!("expected Unbounded/DualInfeasible, got {other:?}");
        }
    }
}

#[test]
fn certifier_empty_rows_unbounded_uses_working_view() {
    // Base model: min -x, x >= 0 (unbounded in base model).
    // Active overlay tightens x <= 10, so ray hint (+1) is INVALID against WorkingView.
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let x = b.add_var(iv(Some(0), None), -1).expect("x");
    let model = b.build().expect("model");
    let mut overlay = BoundOverlay::from_model(&model).expect("overlay");
    let _ = overlay
        .tighten(
            Col::structural(x),
            BoundSide::Upper,
            Endpoint::Finite(10),
            model.var_bounds(x).expect("vb"),
        )
        .expect("tighten");
    let view = WorkingView::from_parts(&model, Some(&overlay), None);
    let scaling = Scaling::identity(model.var_count(), model.row_count()).expect("sc");
    let part = Partition::logical(1, 0).expect("part");
    let primal: IndexVec<Col, f64> = IndexVec::constant(1, 0.0);
    let dual: IndexVec<LpRow, f64> = IndexVec::new();
    let certifier = Certifier::new(
        view,
        &scaling,
        CertInput {
            partition: &part,
            primal: &primal,
            dual: &dual,
        },
    );
    let mut clk = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clk);
    let res = certifier
        .certify(
            EngineOutcome::DualInfeasible {
                ray_hint: RayHint::try_new(vec![(x, 1.0)]),
            },
            &mut ctrl,
        )
        .expect("certify");
    assert!(
        matches!(res, CertResolution::DualInfeasibleUncertified),
        "must reject ray that violates tightened WorkingView upper bound"
    );
}

#[test]
fn certifier_ray_only_handles_barrier_infeasible_and_unbounded() {
    // Infeasible LP: x <= 1, x >= 3, x >= 0.
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let x = b.add_var(iv(Some(0), None), 1).expect("x");
    let r0 = b
        .add_row_with_entries(iv(None, Some(1)), &[(x, 1)])
        .expect("r0");
    let r1 = b
        .add_row_with_entries(iv(Some(3), None), &[(x, 1)])
        .expect("r1");
    let inf_model = b.build().expect("inf");
    let inf_view = WorkingView::from_model(&inf_model);
    let inf_sc = Scaling::identity(inf_model.var_count(), inf_model.row_count()).expect("sc");
    let inf_cert = Certifier::ray_only(inf_view, &inf_sc);
    let mut clk = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clk);

    // Valid Farkas ray verifies without any simplex basis/iterate.
    let ok = inf_cert
        .certify(
            EngineOutcome::PrimalInfeasible {
                ray_hint: RayHint::try_new(vec![(r0, -1.0), (r1, 1.0)]),
            },
            &mut ctrl,
        )
        .expect("certify ok");
    match ok {
        CertResolution::Done(LpOutcome::Infeasible(cert)) => {
            cert.verify_against(&inf_model).expect("verify farkas");
        }
        CertResolution::Done(
            LpOutcome::Optimal(_)
            | LpOutcome::Unbounded(_)
            | LpOutcome::DualInfeasible(_)
            | LpOutcome::Stopped { .. },
        )
        | CertResolution::OptimalCertFailed
        | CertResolution::DualInfeasibleUncertified
        | CertResolution::Breakdown(_)
        | CertResolution::ExactOverflow => {
            panic!("expected certified Infeasible from ray_only");
        }
    }

    // Missing hint returns Breakdown(Certification) cleanly instead of probing stale state.
    let missing = inf_cert
        .certify(
            EngineOutcome::PrimalInfeasible { ray_hint: None },
            &mut ctrl,
        )
        .expect("missing");
    assert!(matches!(
        missing,
        CertResolution::Breakdown(Stage::Certification)
    ));

    // Dual-infeasible ray-only verifies improving recession ray on unbounded LP.
    let mut bu = Model::builder().with_sense(ObjSense::Minimize);
    let ux = bu.add_var(iv(Some(0), None), -1).expect("ux");
    let _ = bu
        .add_row_with_entries(iv(Some(0), None), &[(ux, 1)])
        .expect("ur0");
    let unb_model = bu.build().expect("unb");
    let unb_view = WorkingView::from_model(&unb_model);
    let unb_sc = Scaling::identity(unb_model.var_count(), unb_model.row_count()).expect("sc");
    let unb_cert = Certifier::ray_only(unb_view, &unb_sc);
    let df_ok = unb_cert
        .certify(
            EngineOutcome::DualInfeasible {
                ray_hint: RayHint::try_new(vec![(ux, 1.0)]),
            },
            &mut ctrl,
        )
        .expect("df ok");
    match df_ok {
        CertResolution::Done(LpOutcome::DualInfeasible(cert)) => {
            cert.verify_against(&unb_model).expect("verify df");
        }
        CertResolution::Done(
            LpOutcome::Optimal(_)
            | LpOutcome::Infeasible(_)
            | LpOutcome::Unbounded(_)
            | LpOutcome::Stopped { .. },
        )
        | CertResolution::OptimalCertFailed
        | CertResolution::DualInfeasibleUncertified
        | CertResolution::Breakdown(_)
        | CertResolution::ExactOverflow => {
            panic!("expected certified DualInfeasible from ray_only");
        }
    }

    let df_missing = unb_cert
        .certify(EngineOutcome::DualInfeasible { ray_hint: None }, &mut ctrl)
        .expect("df missing");
    assert!(matches!(
        df_missing,
        CertResolution::DualInfeasibleUncertified
    ));
}
