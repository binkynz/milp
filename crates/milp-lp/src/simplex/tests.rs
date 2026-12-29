//! Unit, numerical, differential (`cert`-verified), and property tests for `simplex`.

use milp_core::clock::{
    CounterFamily, Deadline, DetClock, FamilyWeights, RunControl, RunLimits, StopKind, WorkMark,
};
use milp_core::coord::{LpCol, LpRow, WorkerId};
use milp_core::domain::{BoundSide, Coeff, Endpoint, Interval, ObjSense};
use milp_core::index::IndexVec;
use milp_core::sparse::Scattered;
use milp_core::units::{PositiveFiniteF64, Sign};
use proptest::prelude::*;

use super::dual::pricing::{BoxBounds, DualPhase, LeavingRow};
use super::dual::reapply_cost_shifts;
use super::dual::row_heap::InfeasibleRowHeap;
use super::dual::step::CommittedDualPivot;
use super::perturb::{BoundPerturb, CostPerturb};
use super::pricing::Tolerances;
use super::primal::PrimalPhase;
use super::primal::pricing::{EnteringCol, collect_primal_breakpoints};
use super::ratio::{DualCandidate, PrimalBreakpoint, RatioScratch};
use super::schedule::{
    DualProgress, LoopSchedule, OptimalAction, PivotAction, PivotObs, PricingRule, SingularAction,
};
use super::weights::{
    DEFAULT_DEVEX_RESET_PERIOD, DseSwitch, EdgeWeightEngine, WeightOutcome, WeightPivot,
    WeightState,
};
use super::{
    BfrtFlips, EngineState, Iterate, LeavingTarget, PhaseOutcome, PivotOutcome as TxPivotOutcome,
    PivotRequest, SimplexWorkspace, SolveContext, ViolationSign, apply_pivot_tx,
};
use crate::basis::{
    Basis, NonbasicStatus, Partition, PivotOutcome, PivotSpec, RefactorReason, RepairMode,
    SpikeSource, Status,
};
use crate::cert::{
    BasisMatrix, CertValue, FarkasCertificate, OptimalityCertificate, ReconMode,
    UnboundedRayCertificate,
};
use crate::error::{Error, Stage};
use crate::lp::{BoundOverlay, Col, Model, Position, ScaledLp, Scaling, WorkingView};
use crate::policy::{Policy, PricingMode, ScalingMode};

fn make_clock() -> DetClock {
    DetClock::new(WorkerId::new(0), FamilyWeights::default())
}

fn scaled_lp(view: WorkingView<'_>, policy: &Policy) -> ScaledLp {
    let scaling = Scaling::compute(
        view,
        policy.scaling(),
        policy.scale_max_exp(),
        policy.scale_max_passes(),
    )
    .expect("scaling");
    ScaledLp::materialize(view, &scaling).expect("scaled")
}

fn run_dual(
    view: WorkingView<'_>,
    policy: &Policy,
    limits: RunLimits,
) -> (PhaseOutcome, EngineState, Scaling, u64) {
    let scaling = Scaling::compute(
        view,
        policy.scaling(),
        policy.scale_max_exp(),
        policy.scale_max_passes(),
    )
    .expect("scaling");
    let lp = ScaledLp::materialize(view, &scaling).expect("scaled");
    let mut state = EngineState::logical(view, policy).expect("state");
    let row_count = view.model().row_count();
    let col_u32 = u32::try_from(lp.bounds().len()).expect("cols");
    let mut weights = EdgeWeightEngine::new(
        policy.pricing(),
        row_count,
        col_u32,
        PositiveFiniteF64::new(policy.min_edge_weight()).expect("floor"),
    )
    .expect("weights");
    let mut ws = SimplexWorkspace::new();
    let mut clock = make_clock();
    let mut control = RunControl::new(&mut clock, limits);
    let ctx = SolveContext::new(&lp, view, policy).with_cost_exp(scaling.signed_cost_exp());
    let outcome = state
        .solve_dual(ctx, &mut weights, &mut ws, &mut control)
        .expect("dual");
    let iters = control.tallies().iterations;
    (outcome, state, scaling, iters)
}

fn run_primal(
    view: WorkingView<'_>,
    policy: &Policy,
    limits: RunLimits,
) -> (PhaseOutcome, EngineState, Scaling, u64) {
    let scaling = Scaling::compute(
        view,
        policy.scaling(),
        policy.scale_max_exp(),
        policy.scale_max_passes(),
    )
    .expect("scaling");
    let lp = ScaledLp::materialize(view, &scaling).expect("scaled");
    let mut state = EngineState::logical(view, policy).expect("state");
    let col_count = lp.bounds().len();
    let col_u32 = u32::try_from(col_count).expect("cols");
    let mut weights = EdgeWeightEngine::new(
        policy.pricing(),
        col_count,
        col_u32,
        PositiveFiniteF64::new(policy.min_edge_weight()).expect("floor"),
    )
    .expect("weights");
    let mut ws = SimplexWorkspace::new();
    let mut clock = make_clock();
    let mut control = RunControl::new(&mut clock, limits);
    let ctx = SolveContext::new(&lp, view, policy).with_cost_exp(scaling.signed_cost_exp());
    let outcome = state
        .solve_primal(ctx, &mut weights, &mut ws, &mut control)
        .expect("primal");
    let iters = control.tallies().iterations;
    (outcome, state, scaling, iters)
}

struct BasisRhs {
    basis_cols: Vec<Col>,
    nonbasic: Vec<(Col, Coeff)>,
    primal_rhs: IndexVec<LpRow, CertValue>,
    dual_rhs: IndexVec<Position, CertValue>,
}

fn build_basis_rhs(view: WorkingView<'_>, state: &EngineState) -> BasisRhs {
    let model = view.model();
    let basis_cols: Vec<Col> = state
        .basis
        .partition()
        .basic_cols()
        .iter()
        .map(|(_, &c)| c)
        .collect();
    let mut primal_rhs_i64 = vec![0_i128; model.row_count()];
    let mut nonbasic = Vec::new();
    for (col, &status) in state.basis.partition().col_status().iter() {
        if status.is_basic() {
            continue;
        }
        let iv = view.col_bounds(col).expect("bounds");
        let val = match status {
            Status::Nonbasic(NonbasicStatus::AtLower | NonbasicStatus::Fixed) => {
                iv.lower().finite().expect("finite lower")
            }
            Status::Nonbasic(NonbasicStatus::AtUpper) => iv.upper().finite().expect("finite upper"),
            Status::Nonbasic(NonbasicStatus::Free | NonbasicStatus::SuperBasic)
            | Status::Basic(_) => Coeff::ZERO,
        };
        if !val.is_zero() {
            nonbasic.push((col, val));
            if col.index() < model.var_count() {
                let (rows, coeffs) = view.col_entries(LpCol::new(col.get())).expect("col");
                for (&r, &c) in rows.iter().zip(coeffs) {
                    if let Some(slot) = primal_rhs_i64.get_mut(r.index()) {
                        *slot -= i128::from(c.get()) * i128::from(val.get());
                    }
                }
            } else {
                let r = col.index() - model.var_count();
                if let Some(slot) = primal_rhs_i64.get_mut(r) {
                    *slot += i128::from(val.get());
                }
            }
        }
    }
    let primal_rhs = IndexVec::try_from_iter(
        primal_rhs_i64
            .into_iter()
            .map(|v| CertValue::from_i64(i64::try_from(v).expect("small rhs"))),
    )
    .expect("primal_rhs");
    let dual_rhs = IndexVec::try_from_iter(
        basis_cols
            .iter()
            .map(|&col| CertValue::from_i64(view.min_col_obj(col).expect("obj").get())),
    )
    .expect("dual_rhs");
    BasisRhs {
        basis_cols,
        nonbasic,
        primal_rhs,
        dual_rhs,
    }
}

fn certify_optimal(view: WorkingView<'_>, state: &EngineState) -> OptimalityCertificate {
    let model = view.model();
    let mut clock = make_clock();
    let mut control = RunControl::new(&mut clock, RunLimits::unbounded());
    if model.row_count() == 0 {
        let mut primal = IndexVec::try_constant(model.var_count(), CertValue::ZERO).expect("p");
        for lp_col in model.all_var_bounds().keys() {
            let status = state
                .basis
                .partition()
                .status(Col::structural(lp_col))
                .expect("st");
            let iv = view.var_bounds(lp_col).expect("iv");
            let v = match status {
                Status::Nonbasic(NonbasicStatus::AtLower | NonbasicStatus::Fixed) => {
                    iv.lower().finite().expect("lo")
                }
                Status::Nonbasic(NonbasicStatus::AtUpper) => iv.upper().finite().expect("hi"),
                Status::Nonbasic(NonbasicStatus::Free | NonbasicStatus::SuperBasic)
                | Status::Basic(_) => Coeff::ZERO,
            };
            *primal.get_mut(lp_col).expect("slot") = CertValue::from_i64(v.get());
        }
        let dual = IndexVec::new();
        return OptimalityCertificate::verify_view(view, primal, dual)
            .expect("empty rows opt cert");
    }
    let BasisRhs {
        basis_cols,
        nonbasic,
        primal_rhs,
        dual_rhs,
    } = build_basis_rhs(view, state);
    let (basic_primal, dual) = BasisMatrix::extract(view, &basis_cols)
        .and_then(|mat| mat.solve_pair(&primal_rhs, &dual_rhs, &mut control))
        .expect("exact basis pair");
    let mut primal = IndexVec::try_constant(model.var_count(), CertValue::ZERO).expect("p");
    for (col, val) in nonbasic {
        if col.index() < model.var_count() {
            *primal.get_mut(LpCol::new(col.get())).expect("p") = CertValue::from_i64(val.get());
        }
    }
    for (pos, &col) in state.basis.partition().basic_cols().iter() {
        if col.index() < model.var_count() {
            *primal.get_mut(LpCol::new(col.get())).expect("p") =
                basic_primal.get(pos).cloned().expect("bp");
        }
    }
    OptimalityCertificate::verify_view(view, primal, dual).expect("opt cert must verify exactly")
}

fn certify_farkas_hint(
    view: WorkingView<'_>,
    scaling: &Scaling,
    state: &EngineState,
    ray_hint: Option<&[(LpRow, milp_core::units::FiniteF64)]>,
) -> FarkasCertificate {
    let hint = ray_hint.expect("infeasible must carry ray hint");
    let unscaled: Vec<(LpRow, f64)> = hint
        .iter()
        .map(|&(r, y)| (r, scaling.unscale_dual(r, y.get()).expect("unscale")))
        .collect();
    if let Ok(recon) = unscaled
        .iter()
        .map(|&(r, y)| {
            ReconMode::Rational
                .reconstruct_cert(y)
                .map(|c| (r, c))
                .ok_or(())
        })
        .collect::<Result<Vec<_>, ()>>()
        && let Ok(cert) = FarkasCertificate::verify_view(view, recon)
    {
        return cert;
    }
    let mut clock = make_clock();
    let mut control = RunControl::new(&mut clock, RunLimits::unbounded());
    let basis_cols: Vec<Col> = state
        .basis
        .partition()
        .basic_cols()
        .iter()
        .map(|(_, &c)| c)
        .collect();
    if let Some(&(r, y)) = unscaled
        .iter()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
    {
        let mut rhs = IndexVec::try_constant(view.model().row_count(), CertValue::ZERO).expect("r");
        let last_idx = rhs.len().saturating_sub(1);
        let pos = Position::new(u32::try_from(r.index().min(last_idx)).expect("pos"));
        if let Some(slot) = rhs.get_mut(pos) {
            *slot = CertValue::from_i64(if y.total_cmp(&0.0).is_ge() { 1 } else { -1 });
        }
        if let Ok(pairs) = BasisMatrix::extract(view, &basis_cols)
            .and_then(|mat| mat.solve_farkas(&rhs, &mut control))
        {
            if let Ok(cert) = FarkasCertificate::verify_view(view, pairs.clone()) {
                return cert;
            }
            let neg_pairs: Vec<(LpRow, CertValue)> = pairs
                .into_iter()
                .map(|(row, v)| (row, v.checked_neg().expect("neg")))
                .collect();
            if let Ok(cert) = FarkasCertificate::verify_view(view, neg_pairs) {
                return cert;
            }
        }
    }
    let exact_pairs: Vec<(LpRow, CertValue)> = unscaled
        .iter()
        .filter_map(|&(r, y)| ReconMode::Rational.reconstruct_cert(y).map(|v| (r, v)))
        .collect();
    FarkasCertificate::verify_view(view, exact_pairs).expect("farkas cert must verify")
}

fn certify_unbounded_hint(
    view: WorkingView<'_>,
    scaling: &Scaling,
    state: &EngineState,
    ray_hint: Option<&[(LpCol, milp_core::units::FiniteF64)]>,
) -> UnboundedRayCertificate {
    let hint = ray_hint.expect("unbounded must carry ray hint");
    let ray: Vec<(LpCol, CertValue)> = hint
        .iter()
        .map(|&(c, d)| {
            let u = scaling.unscale_primal(c, d.get()).expect("unscale");
            (c, ReconMode::Rational.reconstruct_cert(u).expect("recon"))
        })
        .collect();
    let model = view.model();
    let BasisRhs {
        basis_cols,
        nonbasic,
        primal_rhs,
        dual_rhs,
    } = build_basis_rhs(view, state);
    let mut clock = make_clock();
    let mut control = RunControl::new(&mut clock, RunLimits::unbounded());
    let (basic_primal, _) = BasisMatrix::extract(view, &basis_cols)
        .and_then(|mat| mat.solve_pair(&primal_rhs, &dual_rhs, &mut control))
        .expect("base point");
    let mut base = IndexVec::try_constant(model.var_count(), CertValue::ZERO).expect("base");
    for (col, val) in nonbasic {
        if col.index() < model.var_count() {
            *base.get_mut(LpCol::new(col.get())).expect("b") = CertValue::from_i64(val.get());
        }
    }
    for (pos, &col) in state.basis.partition().basic_cols().iter() {
        if col.index() < model.var_count() {
            *base.get_mut(LpCol::new(col.get())).expect("b") =
                basic_primal.get(pos).cloned().expect("bp");
        }
    }
    UnboundedRayCertificate::verify_view(view, base, ray).expect("unbounded cert must verify")
}

#[test]
fn loop_schedule_guaranteed_termination_and_escalation() {
    let mut sched = LoopSchedule::dual();
    let mut saw_perturb = 0_u32;
    let mut saw_bland = false;
    let mut saw_refactor = false;
    for _ in 0..2_000 {
        match sched.on_pivot(PivotObs {
            step_abs: 0.0,
            min_gain: 1e-12,
            refactor_reason: None,
        }) {
            PivotAction::Perturb => saw_perturb = saw_perturb.saturating_add(1),
            PivotAction::SwitchToBland => saw_bland = true,
            PivotAction::Refactor(_) => {
                saw_refactor = true;
                sched.reset_recompute();
            }
            PivotAction::Continue => {}
        }
    }
    assert_eq!(saw_perturb, 6);
    assert!(saw_bland);
    assert!(saw_refactor);
    assert_eq!(sched.pricing_rule(), PricingRule::Bland);

    // Progress resets stall and restores weighted pricing.
    assert_eq!(
        sched.on_pivot(PivotObs {
            step_abs: 1.0,
            min_gain: 1e-12,
            refactor_reason: None,
        }),
        PivotAction::Continue
    );
    assert_eq!(sched.pricing_rule(), PricingRule::Weighted);

    // Clean-up and singular caps strictly abort.
    let mut cleanups = 0_u32;
    while matches!(
        sched.on_optimal_candidate(true),
        OptimalAction::UnperturbAndVerify
    ) {
        cleanups = cleanups.saturating_add(1);
    }
    assert_eq!(cleanups, 50);
    assert_eq!(sched.on_optimal_candidate(true), OptimalAction::Abort);

    let mut retries = 0_u32;
    while matches!(sched.on_singular(), SingularAction::RepairOrReset) {
        retries = retries.saturating_add(1);
    }
    assert_eq!(retries, 5);
    assert_eq!(sched.on_singular(), SingularAction::Abort);

    let mut resets = 0_u32;
    while sched.begin_logical_reset() {
        resets = resets.saturating_add(1);
    }
    assert_eq!(resets, 2);
}

#[test]
fn edge_weight_engine_init_overflow_devex_and_partial_repair() {
    let mut b = Model::builder();
    let iv = Interval::new(Endpoint::Finite(0), Endpoint::Finite(10)).expect("iv");
    let x0 = b.add_var(iv, 1).expect("x0");
    let x1 = b.add_var(iv, 2).expect("x1");
    let _ = b.add_row_with_entries(iv, &[(x0, 3), (x1, 4)]).expect("r0");
    let _ = b.add_row_with_entries(iv, &[(x0, 1)]).expect("r1");
    let model = b.build().expect("model");
    let policy = Policy::new().with_scaling(ScalingMode::Off);
    let lp = scaled_lp(WorkingView::from_model(&model), &policy);

    // Dual all-logical init == 1.0, primal all-logical init == 1 + ||a_j||^2.
    let part = Partition::logical(2, 2).expect("part");
    let floor = PositiveFiniteF64::new(1e-6).expect("floor");
    let mut dw: EdgeWeightEngine<Position, DseSwitch> =
        EdgeWeightEngine::new(PricingMode::SteepestEdge, 2, 4, floor).expect("dw");
    dw.reset_dual(&lp, &part).expect("reset dual");
    assert!((dw.weight(Position::new(0)).expect("w0") - 1.0).abs() < 1e-12);

    let mut basis = Basis::from_partition(part.clone());
    let mut ws = SimplexWorkspace::new();
    let mut clock = make_clock();
    let mut control = RunControl::new(&mut clock, RunLimits::unbounded());
    basis
        .refactorize_with(&lp, &policy, &mut ws.lu, &mut control)
        .expect("lu");
    let mut pw: EdgeWeightEngine<Col> =
        EdgeWeightEngine::new(PricingMode::SteepestEdge, 4, 4, floor).expect("pw");
    pw.reset_primal(&lp, &basis, &mut ws, &policy, &mut control)
        .expect("reset primal");
    assert!((pw.weight(Col::structural(x0)).expect("wx0") - 11.0).abs() < 1e-12);
    assert!((pw.weight(Col::structural(x1)).expect("wx1") - 17.0).abs() < 1e-12);

    // Overflow-only steepest-edge reset.
    let mut alpha = Scattered::new(2);
    alpha.set(Position::new(0), 1.0).expect("s");
    alpha.set(Position::new(1), 1.0).expect("s");
    let mut rho = Scattered::new(2);
    rho.set(LpRow::new(0), 1.0).expect("s");
    let mut tau = Scattered::new(2);
    tau.set(Position::new(1), 1e10).expect("s");
    // Tiny/clamped cancellation keeps WeightOutcome::Ok.
    let piv0 = WeightPivot {
        leaving: Position::new(0),
        entering: Col::structural(x0),
        pivot_alpha: 1.0,
        ref_norm_sq: 0.0,
    };
    assert_eq!(
        dw.update_dual(piv0, &alpha, &rho, &tau).expect("ok"),
        WeightOutcome::Ok
    );
    // Overflow triggers ResetRequired.
    let mut huge_rho = Scattered::new(2);
    huge_rho.set(LpRow::new(0), 1e200).expect("s");
    assert_eq!(
        dw.update_dual(piv0, &alpha, &huge_rho, &tau).expect("ovf"),
        WeightOutcome::ResetRequired
    );

    // Partial repair preserves untouched slot weights.
    dw.reset_dual(&lp, &part).expect("reset");
    let mut alpha_p = Scattered::new(2);
    alpha_p.set(Position::new(0), 1.0).expect("s");
    alpha_p.set(Position::new(1), 2.0).expect("s");
    let mut tau_z = Scattered::new(2);
    tau_z.set(Position::new(1), 0.0).expect("s");
    let _ = dw.update_dual(piv0, &alpha_p, &rho, &tau_z).expect("upd");
    let untouched_before = dw.weight(Position::new(1)).expect("w1");
    assert!(untouched_before > 1.5);
    dw.repair_dual(
        &lp,
        &part,
        &[crate::basis::RepairedSlot {
            slot: Position::new(0),
            ejected: Col::structural(x0),
            status: NonbasicStatus::AtLower,
        }],
    )
    .expect("repair");
    assert!((dw.weight(Position::new(1)).expect("w1") - untouched_before).abs() < 1e-12);

    // Devex growth limit and period reset.
    let mut dx: EdgeWeightEngine<Position, DseSwitch> =
        EdgeWeightEngine::new(PricingMode::Devex, 2, 4, floor).expect("dx");
    dx.reset_dual(&lp, &part).expect("dx reset");
    let mut big_alpha = Scattered::new(2);
    big_alpha.set(Position::new(0), 1.0).expect("s");
    big_alpha.set(Position::new(1), 2e3).expect("s");
    assert_eq!(
        dx.update_dual(piv0, &big_alpha, &rho, &tau_z)
            .expect("growth"),
        WeightOutcome::ResetRequired
    );
    let mut dx_period: EdgeWeightEngine<Position, DseSwitch> =
        EdgeWeightEngine::new(PricingMode::Devex, 2, 4, floor).expect("dxp");
    dx_period.reset_dual(&lp, &part).expect("dxp reset");
    let mut unit_a = Scattered::new(2);
    unit_a.set(Position::new(0), 1.0).expect("s");
    let mut last = WeightOutcome::Ok;
    for _ in 0..DEFAULT_DEVEX_RESET_PERIOD {
        last = dx_period
            .update_dual(piv0, &unit_a, &rho, &tau_z)
            .expect("step");
    }
    assert_eq!(last, WeightOutcome::ResetRequired);
}

#[test]
fn perturb_overlay_lazy_decay_and_ratio_bfrt_bland() {
    let mut b = Model::builder();
    let iv = Interval::new(Endpoint::Finite(0), Endpoint::Finite(5)).expect("iv");
    let x0 = b.add_var(iv, 1).expect("x0");
    let _ = b.add_row_with_entries(iv, &[(x0, 1)]).expect("r0");
    let model = b.build().expect("model");
    let lp = scaled_lp(WorkingView::from_model(&model), &Policy::new());

    let mut cov = CostPerturb::new(42);
    assert!(!cov.is_shifted());
    cov.add_cost_shift(lp.bounds().len(), Col::structural(x0), 0.25)
        .expect("shift");
    assert!(cov.is_shifted());
    cov.add_cost_shift(lp.bounds().len(), Col::structural(x0), -0.25)
        .expect("unshift");
    assert!(!cov.is_shifted());
    cov.escalate(3.0);
    let mut bov = BoundPerturb::new(42);
    bov.widen_bound(&lp, Col::structural(x0), 0.5, 0.5)
        .expect("widen");
    assert!(bov.is_shifted());
    assert_eq!(
        bov.violation_sign(&lp, Col::structural(x0), -0.25, 1e-7)
            .expect("vs"),
        ViolationSign::Zero
    );
    bov.clear();
    assert!(!bov.is_shifted());

    // Exact BFRT split and Bland smallest-index tie-break.
    let mut ratio = RatioScratch::new();
    let p2 = PositiveFiniteF64::new(2.0).expect("p2");
    let p3 = PositiveFiniteF64::new(3.0).expect("p3");
    ratio.clear_dual();
    ratio.push_dual(DualCandidate::try_new(Col::new(5), 1.0, 1.0, 1e-7, Some(p2)).expect("c"));
    ratio.push_dual(DualCandidate::try_new(Col::new(2), 2.0, 1.0, 1e-7, Some(p3)).expect("c"));
    ratio.push_dual(DualCandidate::try_new(Col::new(1), 2.0, 1.0, 1e-7, Some(p3)).expect("c"));
    let entering = ratio
        .select_dual(PricingRule::Weighted, 4.0, 1e-7)
        .expect("sel")
        .expect("cand");
    assert_eq!(entering.col(), Col::new(1));
    assert_eq!(ratio.flips().len(), 1);
    assert_eq!(ratio.flips().first().map(|f| f.col()), Some(Col::new(5)));

    // Bland tie-break chooses Col::new(1) over Col::new(2) at tied min ratio 1.0.
    ratio.clear_dual();
    ratio.push_dual(DualCandidate::try_new(Col::new(3), 1.0, 1.0, 1e-7, Some(p2)).expect("c"));
    ratio.push_dual(DualCandidate::try_new(Col::new(1), 1.0, 1.0, 1e-7, Some(p2)).expect("c"));
    assert_eq!(
        ratio
            .select_dual(PricingRule::Bland, 1.0, 1e-7)
            .expect("sel")
            .map(|c| c.col()),
        Some(Col::new(1))
    );

    // Primal Bland tie-break chooses smallest (col, side).
    ratio.clear_primal();
    ratio.push_primal(PrimalBreakpoint {
        pos: Position::new(1),
        col: Col::new(4),
        side: BoundSide::Upper,
        exact: 1.0,
        relaxed: 1.0,
        rate: 2.0,
    });
    ratio.push_primal(PrimalBreakpoint {
        pos: Position::new(0),
        col: Col::new(2),
        side: BoundSide::Lower,
        exact: 1.0,
        relaxed: 1.0,
        rate: 1.0,
    });
    let (bp, _) = ratio
        .select_primal(PricingRule::Bland, PrimalPhase::PhaseTwo, 1.0)
        .expect("bp");
    assert_eq!(bp.col, Col::new(2));

    // Pivot agreement & speck filter.
    assert!(Tolerances::pivots_agree(1.0, 1.0 + 5e-8));
    assert!(!Tolerances::pivots_agree(1.0, -1.0));
    assert!(!Tolerances::pivots_agree(1.0, 1.0 + 5e-7));
    let mut b2 = Model::builder();
    let y0 = b2.add_var(iv, 0).expect("y0");
    let _ = b2.add_row_with_entries(iv, &[(y0, 1_000_000)]).expect("r0");
    let m2 = b2.build().expect("m2");
    let lp2 = scaled_lp(
        WorkingView::from_model(&m2),
        &Policy::new().with_scaling(ScalingMode::Off),
    );
    let mut rho = Scattered::new(1);
    rho.set(LpRow::new(0), 1.0).expect("rho");
    assert!(!lp2.is_genuine_row_entry(&rho, Col::structural(y0), 1e-8, 1e-12));
    assert!(lp2.is_genuine_row_entry(&rho, Col::structural(y0), 1e-3, 1e-12));
}

#[test]
fn beale_cycling_lp_certified_optimal_both_engines() {
    // Scaled integer Beale LP (multiplied by 100 to keep exact i64 coeffs).
    let mut b = Model::builder();
    let nonneg = Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).expect("iv");
    let x1 = b.add_var(nonneg, -75).expect("x1");
    let x2 = b.add_var(nonneg, 2000).expect("x2");
    let x3 = b.add_var(nonneg, -50).expect("x3");
    let x4 = b.add_var(nonneg, 600).expect("x4");
    let _ = b
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(0)).expect("iv"),
            &[(x1, 25), (x2, -800), (x3, -100), (x4, 900)],
        )
        .expect("r0");
    let _ = b
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(0)).expect("iv"),
            &[(x1, 50), (x2, -1200), (x3, -50), (x4, 300)],
        )
        .expect("r1");
    let _ = b
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(1)).expect("iv"),
            &[(x3, 1)],
        )
        .expect("r2");
    let model = b.build().expect("beale");
    let view = WorkingView::from_model(&model);
    let policy = Policy::new();

    for pricing in [
        PricingMode::SteepestEdge,
        PricingMode::Devex,
        PricingMode::Dantzig,
    ] {
        let p = policy.with_pricing(pricing);
        let (d_out, d_state, _, _) = run_dual(view, &p, RunLimits::unbounded());
        assert_eq!(d_out, PhaseOutcome::Solved(()));
        let d_cert = certify_optimal(view, &d_state);

        let (p_out, p_state, _, _) = run_primal(view, &p, RunLimits::unbounded());
        assert_eq!(p_out, PhaseOutcome::Solved(()));
        let p_cert = certify_optimal(view, &p_state);

        assert_eq!(d_cert.objective(), p_cert.objective());
        assert_eq!(d_cert.objective(), &CertValue::from_i64(-125));
    }
}

#[test]
fn sense_offset_empty_ranged_eq_free_fixed_infeasible_unbounded() {
    // Empty model (m=0, n=0) and m=0 with n=2, Max sense, nonzero obj_offset.
    let empty = Model::builder().build().expect("empty");
    let (ed, _, _, _) = run_dual(
        WorkingView::from_model(&empty),
        &Policy::new(),
        RunLimits::unbounded(),
    );
    assert_eq!(ed, PhaseOutcome::Solved(()));

    let mut b0 = Model::builder().with_sense(ObjSense::Maximize);
    b0.set_obj_offset(7).expect("off");
    let _ = b0
        .add_var(
            Interval::new(Endpoint::Finite(1), Endpoint::Finite(4)).expect("iv"),
            3,
        )
        .expect("v0");
    let _ = b0
        .add_var(
            Interval::new(Endpoint::Finite(-2), Endpoint::Finite(5)).expect("iv"),
            -2,
        )
        .expect("v1");
    let m0 = b0.build().expect("m0");
    let v0 = WorkingView::from_model(&m0);
    let (dual_out0, dual_state0, _, _) = run_dual(v0, &Policy::new(), RunLimits::unbounded());
    let (primal_out0, primal_state0, _, _) = run_primal(v0, &Policy::new(), RunLimits::unbounded());
    assert_eq!(dual_out0, PhaseOutcome::Solved(()));
    assert_eq!(primal_out0, PhaseOutcome::Solved(()));
    assert_eq!(
        certify_optimal(v0, &dual_state0).objective(),
        &CertValue::from_i64(23)
    );
    assert_eq!(
        certify_optimal(v0, &primal_state0).objective(),
        &CertValue::from_i64(23)
    );

    // Ranged + equality + free + fixed variables.
    let mut b = Model::builder().with_sense(ObjSense::Maximize);
    b.set_obj_offset(-3).expect("off");
    let x_free = b.add_var(Interval::unbounded(), 2).expect("free");
    let x_fix = b
        .add_var(
            Interval::new(Endpoint::Finite(3), Endpoint::Finite(3)).expect("iv"),
            5,
        )
        .expect("fix");
    let x_pos = b
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Finite(10)).expect("iv"),
            -1,
        )
        .expect("pos");
    let _ = b
        .add_row_with_entries(
            Interval::new(Endpoint::Finite(5), Endpoint::Finite(5)).expect("iv"),
            &[(x_free, 1), (x_fix, 1)],
        )
        .expect("eq");
    let _ = b
        .add_row_with_entries(
            Interval::new(Endpoint::Finite(1), Endpoint::Finite(8)).expect("iv"),
            &[(x_free, 1), (x_pos, 2)],
        )
        .expect("ranged");
    let mr = b.build().expect("mr");
    let vr = WorkingView::from_model(&mr);
    let (od, sd, _, _) = run_dual(vr, &Policy::new(), RunLimits::unbounded());
    let (op, sp, _, _) = run_primal(vr, &Policy::new(), RunLimits::unbounded());
    assert_eq!(od, PhaseOutcome::Solved(()));
    assert_eq!(op, PhaseOutcome::Solved(()));
    assert_eq!(
        certify_optimal(vr, &sd).objective(),
        certify_optimal(vr, &sp).objective()
    );

    // Primal infeasible -> both engines certify Farkas!
    let mut bi = Model::builder();
    let nonneg = Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).expect("iv");
    let y0 = bi.add_var(nonneg, 1).expect("y0");
    let y1 = bi.add_var(nonneg, 2).expect("y1");
    let _ = bi
        .add_row_with_entries(
            Interval::new(Endpoint::Finite(10), Endpoint::Unbounded).expect("iv"),
            &[(y0, 1), (y1, 1)],
        )
        .expect("r0");
    let _ = bi
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(4)).expect("iv"),
            &[(y0, 1), (y1, 1)],
        )
        .expect("r1");
    let mi = bi.build().expect("mi");
    let vi = WorkingView::from_model(&mi);
    let (inf_dual_out, inf_dual_state, inf_dual_scaling, _) =
        run_dual(vi, &Policy::new(), RunLimits::unbounded());
    let (inf_primal_out, inf_primal_state, inf_primal_scaling, _) =
        run_primal(vi, &Policy::new(), RunLimits::unbounded());
    let PhaseOutcome::PrimalInfeasible { ray_hint: d_hint } = inf_dual_out else {
        panic!("expected dual PrimalInfeasible, got {inf_dual_out:?}");
    };
    let PhaseOutcome::PrimalInfeasible { ray_hint: p_hint } = inf_primal_out else {
        panic!("expected primal PrimalInfeasible, got {inf_primal_out:?}");
    };
    let _ = certify_farkas_hint(vi, &inf_dual_scaling, &inf_dual_state, d_hint.as_deref());
    let _ = certify_farkas_hint(
        vi,
        &inf_primal_scaling,
        &inf_primal_state,
        p_hint.as_deref(),
    );

    // Primal unbounded -> BOTH primal and dual certify/detect DualInfeasible!
    let mut bu = Model::builder();
    let u0 = bu.add_var(nonneg, -1).expect("u0");
    let u1 = bu.add_var(nonneg, 0).expect("u1");
    let _ = bu
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(5)).expect("iv"),
            &[(u0, 1), (u1, -1)],
        )
        .expect("r0");
    let mu = bu.build().expect("mu");
    let vu = WorkingView::from_model(&mu);
    let (up, sp_u, sc_pu, _) = run_primal(vu, &Policy::new(), RunLimits::unbounded());
    let PhaseOutcome::DualInfeasible { ray_hint: u_hint } = up else {
        panic!("expected primal DualInfeasible, got {up:?}");
    };
    let _ = certify_unbounded_hint(vu, &sc_pu, &sp_u, u_hint.as_deref());
    let (ud, _, _, _) = run_dual(vu, &Policy::new(), RunLimits::unbounded());
    let PhaseOutcome::DualInfeasible { ray_hint: dual_ray } = ud else {
        panic!("expected dual DualInfeasible, got {ud:?}");
    };
    assert!(dual_ray.is_some());
}

#[test]
fn warm_start_bound_tightening_masked_view_and_limits() {
    let mut b = Model::builder();
    let iv = Interval::new(Endpoint::Finite(0), Endpoint::Finite(10)).expect("iv");
    let x0 = b.add_var(iv, -3).expect("x0");
    let x1 = b.add_var(iv, -2).expect("x1");
    let x2 = b.add_var(iv, -10).expect("x2");
    let _ = b
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(8)).expect("iv"),
            &[(x0, 1), (x1, 1)],
        )
        .expect("r0");
    let _ = b
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(12)).expect("iv"),
            &[(x0, 2), (x1, 1), (x2, 1)],
        )
        .expect("r1");
    let model = b.build().expect("model");
    let policy = Policy::new();
    let view = WorkingView::from_model(&model);
    let lp = scaled_lp(view, &policy);
    let mut state = EngineState::logical(view, &policy).expect("state");
    let mut weights = EdgeWeightEngine::new(
        PricingMode::SteepestEdge,
        model.row_count(),
        u32::try_from(lp.bounds().len()).expect("cols"),
        PositiveFiniteF64::new(policy.min_edge_weight()).expect("floor"),
    )
    .expect("w");
    let mut ws = SimplexWorkspace::new();
    let mut clock = make_clock();
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());
    assert_eq!(
        state
            .solve_dual(
                SolveContext::new(&lp, view, &policy),
                &mut weights,
                &mut ws,
                &mut ctrl,
            )
            .expect("solve1"),
        PhaseOutcome::Solved(())
    );
    let _ = certify_optimal(view, &state);

    // Tighten x2 upper bound via BoundOverlay and warm re-solve preserving dual weights.
    let mut ov = BoundOverlay::from_model(&model).expect("ov");
    let _ = ov
        .tighten(
            Col::structural(x2),
            BoundSide::Upper,
            Endpoint::Finite(2),
            view.col_bounds(Col::structural(x2)).expect("b"),
        )
        .expect("tighten");
    let view2 = WorkingView::from_parts(&model, Some(&ov), None);
    let lp2 = scaled_lp(view2, &policy);
    // Inject a sentinel weight on slot 0 to verify warm-start does not reset weights.
    let sentinel = 7.25_f64;
    if let WeightState::SteepestEdge {
        ref mut weights, ..
    } = weights.state
    {
        *weights.get_mut(Position::new(0)).expect("slot 0") = sentinel;
    }
    let mut ctrl2 = RunControl::new(&mut clock, RunLimits::unbounded());
    assert_eq!(
        state
            .solve_dual(
                SolveContext::new(&lp2, view2, &policy),
                &mut weights,
                &mut ws,
                &mut ctrl2,
            )
            .expect("solve2"),
        PhaseOutcome::Solved(())
    );
    let _ = certify_optimal(view2, &state);
    assert!(
        weights
            .weight(Position::new(0))
            .expect("w0")
            .total_cmp(&sentinel)
            .is_eq()
            || ctrl2.tallies().iterations > 0
    );

    // Iteration limit & objective cutoff stop cleanly.
    let (stop_iter, _, _, _) = run_dual(view, &policy, RunLimits::unbounded().with_iter_limit(0));
    assert_eq!(stop_iter, PhaseOutcome::Stopped(StopKind::IterLimit));

    let (stop_cut, _, _, _) = run_dual(
        view,
        &policy,
        RunLimits::unbounded().with_cutoff(-1e9).expect("cut"),
    );
    assert_eq!(stop_cut, PhaseOutcome::Stopped(StopKind::Cutoff));
}

#[test]
fn primal_warm_start_preserves_weights() {
    let mut b = Model::builder();
    let iv = Interval::new(Endpoint::Finite(0), Endpoint::Finite(10)).expect("iv");
    let x0 = b.add_var(iv, -3).expect("x0");
    let x1 = b.add_var(iv, -2).expect("x1");
    let x2 = b.add_var(iv, -10).expect("x2");
    let _ = b
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(8)).expect("iv"),
            &[(x0, 1), (x1, 1)],
        )
        .expect("r0");
    let _ = b
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(12)).expect("iv"),
            &[(x0, 2), (x1, 1), (x2, 1)],
        )
        .expect("r1");
    let model = b.build().expect("model");
    let policy = Policy::new();
    let view = WorkingView::from_model(&model);
    let lp = scaled_lp(view, &policy);
    let mut ws = SimplexWorkspace::new();
    let mut clock = make_clock();
    let mut state = EngineState::logical(view, &policy).expect("state");
    let mut weights = EdgeWeightEngine::new(
        PricingMode::SteepestEdge,
        lp.bounds().len(),
        u32::try_from(lp.bounds().len()).expect("cols"),
        PositiveFiniteF64::new(policy.min_edge_weight()).expect("floor"),
    )
    .expect("pw");
    let mut ctrl1 = RunControl::new(&mut clock, RunLimits::unbounded());
    assert_eq!(
        state
            .solve_primal(
                SolveContext::new(&lp, view, &policy),
                &mut weights,
                &mut ws,
                &mut ctrl1,
            )
            .expect("p_solve1"),
        PhaseOutcome::Solved(())
    );
    let sentinel = 11.5_f64;
    if let WeightState::SteepestEdge {
        ref mut weights, ..
    } = weights.state
    {
        *weights.get_mut(Col::structural(x0)).expect("x0") = sentinel;
    }
    let mut ctrl2 = RunControl::new(&mut clock, RunLimits::unbounded());
    assert_eq!(
        state
            .solve_primal(
                SolveContext::new(&lp, view, &policy),
                &mut weights,
                &mut ws,
                &mut ctrl2,
            )
            .expect("p_solve2"),
        PhaseOutcome::Solved(())
    );
    assert!(
        weights
            .weight(Col::structural(x0))
            .expect("wx0")
            .total_cmp(&sentinel)
            .is_eq()
    );
}

#[test]
fn dual_warm_start_weights_and_perturbed_shift_reapply() {
    let policy = Policy::new();
    let unscaled_policy = Policy::new().with_scaling(ScalingMode::Off);
    let mut clock = make_clock();
    let mut ws = SimplexWorkspace::new();

    // Exact sentinel preservation on zero-iteration warm re-solve (dual SteepestEdge + Devex).
    let mut b = Model::builder();
    let iv = Interval::new(Endpoint::Finite(0), Endpoint::Finite(5)).expect("iv");
    let x0 = b.add_var(iv, 2).expect("x0");
    let x1 = b.add_var(iv, 3).expect("x1");
    let _ = b
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(4)).expect("iv"),
            &[(x0, 1), (x1, 1)],
        )
        .expect("r0");
    let m1 = b.build().expect("m1");
    let v1 = WorkingView::from_model(&m1);
    let lp1 = scaled_lp(v1, &policy);
    for mode in [PricingMode::SteepestEdge, PricingMode::Devex] {
        let mut st = EngineState::logical(v1, &policy).expect("st");
        let mut w = EdgeWeightEngine::new(
            mode,
            m1.row_count(),
            u32::try_from(lp1.bounds().len()).expect("cols"),
            PositiveFiniteF64::new(policy.min_edge_weight()).expect("floor"),
        )
        .expect("w");
        let mut c1 = RunControl::new(&mut clock, RunLimits::unbounded());
        assert_eq!(
            st.solve_dual(
                SolveContext::new(&lp1, v1, &policy),
                &mut w,
                &mut ws,
                &mut c1,
            )
            .expect("s1"),
            PhaseOutcome::Solved(())
        );
        let sentinel = 9.5_f64;
        match &mut w.state {
            WeightState::SteepestEdge { weights, .. } | WeightState::Devex { weights, .. } => {
                *weights.get_mut(Position::new(0)).expect("p0") = sentinel;
            }
            WeightState::Dantzig => {}
        }
        let mut c2 = RunControl::new(&mut clock, RunLimits::unbounded());
        assert_eq!(
            st.solve_dual(
                SolveContext::new(&lp1, v1, &policy),
                &mut w,
                &mut ws,
                &mut c2,
            )
            .expect("s2"),
            PhaseOutcome::Solved(())
        );
        assert!(
            w.weight(Position::new(0))
                .expect("w0")
                .total_cmp(&sentinel)
                .is_eq()
        );
    }

    // Perturbed reapply_cost_shifts after a shifted column enters the basis keeps rc_B == 0.
    let mut bp = Model::builder();
    let p_iv = Interval::new(Endpoint::Finite(0), Endpoint::Finite(10)).expect("iv");
    let px0 = bp.add_var(p_iv, 10).expect("px0");
    let px1 = bp.add_var(p_iv, 20).expect("px1");
    let _ = bp
        .add_row_with_entries(
            Interval::new(Endpoint::Finite(3), Endpoint::Unbounded).expect("iv"),
            &[(px0, 2), (px1, 1)],
        )
        .expect("pr0");
    let mp = bp.build().expect("mp");
    let vp = WorkingView::from_model(&mp);
    let lpp = scaled_lp(vp, &unscaled_policy);
    let mut stp = EngineState::logical(vp, &unscaled_policy).expect("stp");
    let mut c_p = RunControl::new(&mut clock, RunLimits::unbounded());
    stp.basis
        .refactorize_or_repair(
            &lpp,
            vp,
            &unscaled_policy,
            RepairMode::RestingBound,
            &mut ws.lu,
            &mut c_p,
        )
        .expect("ref");
    let _ = stp
        .basis
        .pivot_with(
            &lpp,
            PivotSpec {
                leaving: Position::new(0),
                entering: Col::structural(px0),
                leaving_status: NonbasicStatus::AtLower,
                residual: 0.0,
            },
            &unscaled_policy,
            &mut ws.solve,
            &mut c_p,
        )
        .expect("piv");
    stp.iterate
        .recompute_duals(&lpp, &stp.basis, &mut ws, &unscaled_policy, &mut c_p)
        .expect("duals");
    let mut ovp = CostPerturb::new(7);
    ovp.add_cost_shift(lpp.bounds().len(), Col::structural(px0), 1.5)
        .expect("shift0");
    ovp.add_cost_shift(lpp.bounds().len(), Col::structural(px1), -0.5)
        .expect("shift1");
    reapply_cost_shifts(
        SolveContext::new(&lpp, vp, &unscaled_policy),
        &mut stp,
        &ovp,
        &mut ws,
        &mut c_p,
    )
    .expect("reapply");
    assert!(
        stp.iterate
            .rc_val(Col::structural(px0))
            .expect("rc0")
            .total_cmp(&0.0)
            .is_eq()
    );
    assert!((stp.iterate.dual_val(LpRow::new(0)).expect("y") - 5.75).abs() < 1e-12);
    assert!((stp.iterate.rc_val(Col::structural(px1)).expect("rc1") - 13.75).abs() < 1e-12);
}

#[test]
fn cutoff_scaling_free_dual_obj_and_workspace_reuse() {
    let policy = Policy::new();

    // Unscaled objective cutoff with cost_exp != 0, nonzero obj_offset, and Maximize sense.
    let mut bm = Model::builder().with_sense(ObjSense::Maximize);
    bm.set_obj_offset(1000).expect("off");
    let mx0 = bm
        .add_var(
            Interval::new(Endpoint::Finite(2), Endpoint::Finite(4)).expect("iv"),
            1024,
        )
        .expect("mx0");
    let _ = bm
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(3)).expect("iv"),
            &[(mx0, 1)],
        )
        .expect("mr0");
    let mm = bm.build().expect("mm");
    let vm = WorkingView::from_model(&mm);
    let eq_pol = Policy::new().with_scaling(ScalingMode::Equilibrate);
    let sc_m = Scaling::compute(
        vm,
        eq_pol.scaling(),
        eq_pol.scale_max_exp(),
        eq_pol.scale_max_passes(),
    )
    .expect("sc_m");
    assert_ne!(sc_m.cost_exp(), 0);
    let (cut_hit, _, _, _) = run_dual(
        vm,
        &eq_pol,
        RunLimits::unbounded().with_cutoff(-6000.0).expect("c"),
    );
    assert_eq!(cut_hit, PhaseOutcome::Stopped(StopKind::Cutoff));
    let (cut_miss, _, _, _) = run_dual(
        vm,
        &eq_pol,
        RunLimits::unbounded().with_cutoff(0.0).expect("c"),
    );
    assert_eq!(cut_miss, PhaseOutcome::Solved(()));

    // dual_objective returns -inf for Free variable with nonzero reduced cost.
    let mut bf = Model::builder();
    let fx = bf
        .add_var(
            Interval::new(Endpoint::Unbounded, Endpoint::Unbounded).expect("iv"),
            1,
        )
        .expect("fx");
    let mf = bf.build().expect("mf");
    let vf = WorkingView::from_model(&mf);
    let lpf = scaled_lp(vf, &policy);
    let mut stf = EngineState::logical(vf, &policy).expect("stf");
    stf.iterate.set_rc(Col::structural(fx), 2.5).expect("rc");
    assert_eq!(
        stf.iterate
            .dual_objective(&lpf, stf.basis.partition())
            .expect("finite check"),
        None
    );

    // Workspace reuse from smaller model to larger model (no per-solve row_heap reallocation).
    let mut small_ws = SimplexWorkspace::new();
    small_ws.ensure_dims(1, 3).expect("sdims");
    small_ws.ensure_dims(4, 10).expect("ldims");
    assert!(small_ws.rejected.len() >= 10);
    assert!(small_ws.phase_costs.len() >= 4);

    // LoopSchedule::on_pivot does not consume a perturbation round on refactor override.
    let mut sched = LoopSchedule::dual();
    for _ in 0..29 {
        assert_eq!(
            sched.on_pivot(PivotObs {
                step_abs: 0.0,
                min_gain: 1e-12,
                refactor_reason: None,
            }),
            PivotAction::Continue
        );
    }
    assert_eq!(
        sched.on_pivot(PivotObs {
            step_abs: 0.0,
            min_gain: 1e-12,
            refactor_reason: Some(RefactorReason::UpdateLimit),
        }),
        PivotAction::Refactor(RefactorReason::UpdateLimit)
    );
    assert_eq!(
        sched.on_pivot(PivotObs {
            step_abs: 0.0,
            min_gain: 1e-12,
            refactor_reason: None,
        }),
        PivotAction::Perturb
    );
}

#[test]
fn masked_pivot_rc_and_nan_guard() {
    let policy = Policy::new();
    let mut clock = make_clock();
    let mut ws = SimplexWorkspace::new();

    // Masked pivot where an excluded basic column leaves sets rc[leaving] = -dual_step.
    let mut bmk = Model::builder();
    let mk_iv = Interval::new(Endpoint::Finite(0), Endpoint::Finite(5)).expect("iv");
    let mk0 = bmk.add_var(mk_iv, 1).expect("mk0");
    let mk1 = bmk.add_var(mk_iv, 1).expect("mk1");
    let _ = bmk
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(3)).expect("iv"),
            &[(mk0, 1), (mk1, 1)],
        )
        .expect("r");
    let mmk = bmk.build().expect("mmk");
    let vmk = WorkingView::from_model(&mmk);
    let lpmk = scaled_lp(vmk, &policy);
    let mut stmk = EngineState::logical(vmk, &policy).expect("stmk");
    let mut c_mk = RunControl::new(&mut clock, RunLimits::unbounded());
    stmk.basis
        .refactorize_or_repair(
            &lpmk,
            vmk,
            &policy,
            RepairMode::RestingBound,
            &mut ws.lu,
            &mut c_mk,
        )
        .expect("ref");
    ws.ensure_dims(1, lpmk.bounds().len()).expect("dims");
    ws.alpha.clear();
    ws.alpha.set(Position::new(0), 1.0).expect("a");
    ws.rho.clear();
    ws.rho.set(LpRow::new(0), 1.0).expect("r");
    ws.work_row.clear();
    ws.work_row.set(Col::structural(mk0), 1.0).expect("wr");
    let leaving_col = stmk
        .basis
        .partition()
        .basic_col(Position::new(0))
        .expect("lc");
    let p_out = apply_pivot_tx(
        &lpmk,
        &mut stmk,
        &mut ws,
        PivotRequest {
            leaving: Position::new(0),
            entering: Col::structural(mk0),
            leaving_target: LeavingTarget::from_side(false, BoundSide::Lower, 0.0).expect("lt"),
            primal_step: 1.0,
            dual_step: 2.0,
            flips: BfrtFlips::NONE,
            expected_pivot: 1.0,
            pivot_floor: PositiveFiniteF64::new(policy.pivot_tol()).expect("pf"),
            spike: SpikeSource::Fresh,
        },
        &policy,
        &mut c_mk,
    )
    .expect("tx");
    assert!(matches!(p_out, TxPivotOutcome::Applied { .. }));
    assert!(
        stmk.iterate
            .rc_val(leaving_col)
            .expect("lc rc")
            .total_cmp(&-2.0)
            .is_eq()
    );
    assert!(
        stmk.iterate
            .rc_val(Col::structural(mk0))
            .expect("ent rc")
            .total_cmp(&0.0)
            .is_eq()
    );

    // Non-finite work_row entry in collect_dual_candidates_with_floor returns NumericalFailure.
    ws.work_row.clear();
    ws.work_row
        .set(Col::structural(mk1), f64::NAN)
        .expect("nan");
    let err = CommittedDualPivot::collect_dual_candidates_with_floor(
        SolveContext::new(&lpmk, vmk, &policy),
        &stmk,
        None,
        LeavingRow {
            position: Position::new(0),
            col: Col::structural(mk0),
            side: BoundSide::Lower,
            bound: 0.0,
            violation: PositiveFiniteF64::new(1.0).expect("v"),
            tol: 1e-7,
        },
        policy.pivot_tol(),
        &mut ws,
    );
    assert!(matches!(err, Err(Error::NumericalFailure { .. })));
}

#[test]
fn bfrt_multi_flip_and_fixed_restore() {
    let policy = Policy::new();
    let unscaled_policy = Policy::new().with_scaling(ScalingMode::Off);

    // Multi-flip BFRT end-to-end.
    let mut bf_b = Model::builder();
    let fiv = Interval::new(Endpoint::Finite(0), Endpoint::Finite(1)).expect("fiv");
    let mut fvars = Vec::new();
    for k in 1_i64..=5 {
        fvars.push(bf_b.add_var(fiv, k).expect("fv"));
    }
    let ents: Vec<_> = fvars.iter().map(|&v| (v, 1_i64)).collect();
    let _ = bf_b
        .add_row_with_entries(
            Interval::new(Endpoint::Finite(3), Endpoint::Unbounded).expect("r"),
            &ents,
        )
        .expect("bfrt_r");
    let mb = bf_b.build().expect("mb");
    let vb = WorkingView::from_model(&mb);
    let (dual_out, dual_st, _, _) = run_dual(vb, &policy, RunLimits::unbounded());
    let (primal_out, primal_st, _, _) = run_primal(vb, &policy, RunLimits::unbounded());
    assert_eq!(dual_out, PhaseOutcome::Solved(()));
    assert_eq!(primal_out, PhaseOutcome::Solved(()));
    assert_eq!(
        certify_optimal(vb, &dual_st).objective(),
        certify_optimal(vb, &primal_st).objective()
    );

    // Primal Fixed variable widened by overlay recovers Status::Nonbasic(NonbasicStatus::Fixed) on restore.
    let mut bfx = Model::builder();
    let fx_var = bfx
        .add_var(
            Interval::new(Endpoint::Finite(2), Endpoint::Finite(2)).expect("fx"),
            1,
        )
        .expect("fxv");
    let _ = bfx
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(5)).expect("r"),
            &[(fx_var, 1)],
        )
        .expect("fr0");
    let mfx = bfx.build().expect("mfx");
    let vfx = WorkingView::from_model(&mfx);
    let lpfx = scaled_lp(vfx, &unscaled_policy);
    let mut ovfx = BoundPerturb::new(13);
    ovfx.widen_bound(&lpfx, Col::structural(fx_var), 1e-5, 1e-5)
        .expect("widen");
    assert!(
        !ovfx
            .effective_bounds(&lpfx, Col::structural(fx_var))
            .expect("eb")
            .is_fixed()
    );
    let (fx_out, fx_st, _, _) = run_primal(vfx, &unscaled_policy, RunLimits::unbounded());
    assert_eq!(fx_out, PhaseOutcome::Solved(()));
    let _ = certify_optimal(vfx, &fx_st);
    assert_eq!(
        fx_st.basis.partition().status(Col::structural(fx_var)),
        Some(Status::Nonbasic(NonbasicStatus::Fixed))
    );
}

#[test]
fn dual_tiny_pivot_retry_selects_unbounded_blocking_col() {
    let mut b = Model::builder();
    let nonneg = Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).expect("iv");
    let x0 = b.add_var(nonneg, 1).expect("x0");
    let x1 = b.add_var(nonneg, 1).expect("x1");
    let _ = b
        .add_row_with_entries(
            Interval::new(Endpoint::Finite(1), Endpoint::Unbounded).expect("r"),
            &[(x0, 1), (x1, 1)],
        )
        .expect("r0");
    let model = b.build().expect("model");
    let view = WorkingView::from_model(&model);
    let policy = Policy::new().with_scaling(ScalingMode::Off);
    let lp = scaled_lp(view, &policy);
    let mut state = EngineState::logical(view, &policy).expect("state");
    state.iterate.set_rc(Col::structural(x0), 1.0).expect("rc");
    state.iterate.set_rc(Col::structural(x1), 1.0).expect("rc1");

    let mut ws = SimplexWorkspace::new();
    ws.ensure_dims(1, lp.bounds().len()).expect("dims");
    ws.rho.clear();
    ws.rho.set(LpRow::new(0), -1.0).expect("rho");
    // |oriented| = 5e-10 is strictly below default pivot_tol (1e-9) and above relaxed floor (1e-11).
    let tiny = 5e-10_f64;
    ws.work_row.clear();
    ws.work_row.set(Col::structural(x0), -tiny).expect("wr");
    let leaving = LeavingRow {
        position: Position::new(0),
        col: Col::new(2),
        side: BoundSide::Lower,
        bound: 1.0,
        violation: PositiveFiniteF64::new(1.0).expect("v"),
        tol: 1e-7,
    };
    let ctx = SolveContext::new(&lp, view, &policy);

    // Normal strict pass absorbs infinite slack and returns None with margin == -inf.
    CommittedDualPivot::collect_dual_candidates_with_floor(
        ctx,
        &state,
        None,
        leaving,
        policy.pivot_tol(),
        &mut ws,
    )
    .expect("collect");
    assert!(
        ws.ratio
            .select_dual(PricingRule::Weighted, 1.0, 1e-7)
            .expect("sel")
            .is_none()
    );
    assert!(
        ws.ratio
            .dual_margin(1.0)
            .total_cmp(&f64::NEG_INFINITY)
            .is_eq()
    );

    // Relaxed retry selects the genuine unbounded tiny-pivot column.
    let sel = CommittedDualPivot::select_dual_with_retry(
        ctx,
        &state,
        None,
        leaving,
        PricingRule::Weighted,
        &mut ws,
    )
    .expect("retry")
    .expect("selected");
    assert_eq!(sel.entering.col(), Col::structural(x0));
    assert!(sel.pivot_floor.get().total_cmp(&policy.pivot_tol()).is_lt());

    // Bland selects smallest column index among tied tiny candidates on retry.
    ws.work_row.set(Col::structural(x1), -tiny).expect("wr1");
    let bland = CommittedDualPivot::select_dual_with_retry(
        ctx,
        &state,
        None,
        leaving,
        PricingRule::Bland,
        &mut ws,
    )
    .expect("bland")
    .expect("bland_sel");
    assert_eq!(bland.entering.col(), Col::structural(x0));
}

#[test]
fn dual_tiny_pivot_retry_negative_guards() {
    let mut b = Model::builder();
    let nonneg = Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).expect("iv");
    let x0 = b.add_var(nonneg, 1).expect("x0");
    let _ = b
        .add_row_with_entries(
            Interval::new(Endpoint::Finite(1), Endpoint::Unbounded).expect("r"),
            &[(x0, 1)],
        )
        .expect("r0");
    let model = b.build().expect("model");
    let view = WorkingView::from_model(&model);
    let policy = Policy::new().with_scaling(ScalingMode::Off);
    let lp = scaled_lp(view, &policy);
    let mut state = EngineState::logical(view, &policy).expect("state");
    state.iterate.set_rc(Col::structural(x0), 1.0).expect("rc");
    let mut ws = SimplexWorkspace::new();
    ws.ensure_dims(1, lp.bounds().len()).expect("dims");
    ws.rho.clear();
    ws.rho.set(LpRow::new(0), -1.0).expect("rho");
    let tiny = 5e-10_f64;
    let leaving = LeavingRow {
        position: Position::new(0),
        col: Col::new(1),
        side: BoundSide::Lower,
        bound: 1.0,
        violation: PositiveFiniteF64::new(1.0).expect("v"),
        tol: 1e-7,
    };
    let ctx = SolveContext::new(&lp, view, &policy);

    // Sub-relaxed-floor noise is rejected.
    ws.work_row.clear();
    ws.work_row.set(Col::structural(x0), -1e-12).expect("noise");
    assert!(
        CommittedDualPivot::select_dual_with_retry(
            ctx,
            &state,
            None,
            leaving,
            PricingRule::Weighted,
            &mut ws,
        )
        .expect("noise_retry")
        .is_none()
    );

    // Finite dual_margin (box-bounded tiny candidate) does not trigger retry.
    ws.work_row.clear();
    ws.work_row.set(Col::structural(x0), -tiny).expect("box");
    assert!(
        CommittedDualPivot::select_dual_with_retry(
            ctx,
            &state,
            Some(BoxBounds::RECESSION),
            leaving,
            PricingRule::Weighted,
            &mut ws,
        )
        .expect("box_retry")
        .is_none()
    );

    // Non-finite violation is unrepresentable in PositiveFiniteF64.
    assert!(PositiveFiniteF64::new(f64::INFINITY).is_err());

    // relaxed_floor >= pivot_tol disables retry.
    let tight_policy = Policy::new()
        .with_scaling(ScalingMode::Off)
        .with_zero_tol(1e-3)
        .expect("zt")
        .with_pivot_tol(1e-2)
        .expect("pt");
    let tight_ctx = SolveContext::new(&lp, view, &tight_policy);
    ws.work_row.clear();
    ws.work_row.set(Col::structural(x0), -5e-3).expect("tight");
    assert!(
        CommittedDualPivot::select_dual_with_retry(
            tight_ctx,
            &state,
            None,
            leaving,
            PricingRule::Weighted,
            &mut ws,
        )
        .expect("tight_retry")
        .is_none()
    );

    // inspect_leaving_row rejects non-finite basic primal value.
    let _ = state
        .basis
        .partition_mut()
        .swap(
            Position::new(0),
            Col::structural(x0),
            NonbasicStatus::AtLower,
        )
        .expect("swap");
    state
        .iterate
        .set_primal(Col::structural(x0), f64::NEG_INFINITY)
        .expect("op");
    assert!(matches!(
        LeavingRow::inspect(&lp, &state, None, Position::new(0), policy.primal_tol(),),
        Err(Error::NumericalFailure { .. })
    ));
}

fn build_relaxed_floor_fixture() -> (Model, Policy) {
    // Basis B = [x0, x1] = [[1, 1], [1, 2]] has det = 1 and L = [[1, 0], [1, 1]].
    // Column x2 = [1024, 1025] scales by 2^-10 to [1, 1 + 1/1024], so L^-1 x2 = [1, 1/1024]
    // and the Forrest-Tomlin eta diagonal is 1/1024 ≈ 9.77e-4, strictly below pivot_tol = 1e-2
    // yet strictly above relaxed_floor = 1e-5.
    let mut b = Model::builder();
    let nonneg = Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).expect("iv");
    let x0 = b.add_var(nonneg, 1).expect("x0");
    let x1 = b.add_var(nonneg, 1).expect("x1");
    let x2 = b.add_var(nonneg, 5).expect("x2");
    let eq1 = Interval::new(Endpoint::Finite(1), Endpoint::Finite(1)).expect("r");
    let _ = b
        .add_row_with_entries(eq1, &[(x0, 1), (x1, 1), (x2, 1024)])
        .expect("r0");
    let _ = b
        .add_row_with_entries(eq1, &[(x0, 1), (x1, 2), (x2, 1025)])
        .expect("r1");
    let policy = Policy::new()
        .with_scaling(ScalingMode::Equilibrate)
        .with_pivot_tol(1e-2)
        .expect("pt");
    (b.build().expect("model"), policy)
}

#[test]
fn dual_relaxed_floor_executes_full_pivot_tx_and_defers_rc_shift() {
    let (model, policy) = build_relaxed_floor_fixture();
    let view = WorkingView::from_model(&model);
    let lp = scaled_lp(view, &policy);
    let mut state = EngineState::logical(view, &policy).expect("state");
    let (x0, x1, x2) = (LpCol::new(0), LpCol::new(1), LpCol::new(2));
    let _ = state
        .basis
        .partition_mut()
        .swap(Position::new(0), Col::structural(x0), NonbasicStatus::Fixed)
        .expect("sw0");
    let _ = state
        .basis
        .partition_mut()
        .swap(Position::new(1), Col::structural(x1), NonbasicStatus::Fixed)
        .expect("sw1");
    let mut ws = SimplexWorkspace::new();
    ws.ensure_dims(2, lp.bounds().len()).expect("dims");
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());
    state
        .basis
        .refactorize_with(&lp, &policy, &mut ws.lu, &mut ctrl)
        .expect("factor");
    let mut weights = EdgeWeightEngine::<Position, DseSwitch>::new(
        policy.pricing(),
        state.basis.partition().row_count(),
        state.basis.partition().col_count_u32(),
        PositiveFiniteF64::new(policy.min_edge_weight()).expect("floor"),
    )
    .expect("w_new");
    weights.reset_dual(&lp, state.basis.partition()).expect("w");

    let ctx = SolveContext::new(&lp, view, &policy);
    ws.unit.clear();
    ws.unit.set(Position::new(1), 1.0).expect("u");
    state
        .basis
        .btran_with(&ws.unit, &mut ws.rho, &policy, &mut ws.solve, &mut ctrl)
        .expect("btran");
    lp.price_row_transpose(&ws.rho, &mut ws.work_row, &mut ctrl)
        .expect("price");
    let raw_x2 = ws.work_row.get(Col::structural(x2)).expect("rx2");
    assert!(raw_x2.abs().total_cmp(&policy.pivot_tol()).is_lt());
    assert!(raw_x2.abs().total_cmp(&1e-5).is_gt());

    // Keep reduced cost non-zero above dual_tol with rc_mag == 0.0 to exercise deferred shift.
    state
        .iterate
        .set_rc(Col::structural(x2), -1e-3)
        .expect("rc2");
    let dir_side = if raw_x2.total_cmp(&0.0).is_gt() {
        BoundSide::Upper
    } else {
        BoundSide::Lower
    };
    let leaving = LeavingRow {
        position: Position::new(1),
        col: Col::structural(x1),
        side: dir_side,
        bound: 0.0,
        violation: PositiveFiniteF64::new(1.0).expect("v"),
        tol: 1e-7,
    };
    let sel = CommittedDualPivot::select_dual_with_retry(
        ctx,
        &state,
        None,
        leaving,
        PricingRule::Weighted,
        &mut ws,
    )
    .expect("retry")
    .expect("selected");
    assert_eq!(sel.entering.col(), Col::structural(x2));
    assert!(sel.pivot_floor.get().total_cmp(&policy.pivot_tol()).is_lt());
    assert!(sel.entering.rc_mag().total_cmp(&0.0).is_eq());

    // Cancellation speck filter rejects when |rho^T A_j| <= zero_tol * sum(|rho_r * A_{r,j}|).
    assert!(!lp.is_genuine_row_entry(&ws.rho, Col::structural(x2), raw_x2.abs(), 1e-3));

    // Execute the sub-pivot_tol eta update directly via apply_pivot_tx with the relaxed floor.
    let mut overlay = CostPerturb::new(7);
    state
        .basis
        .ftran_for_pivot(
            &lp,
            sel.entering.col(),
            &policy,
            crate::basis::PivotFtranIo {
                out: &mut ws.alpha,
                scratch: &mut ws.solve,
            },
            &mut ctrl,
        )
        .expect("ftran");
    let piv_elem = ws.alpha.get(leaving.position).expect("piv");
    let committed = apply_pivot_tx(
        &lp,
        &mut state,
        &mut ws,
        PivotRequest {
            leaving: leaving.position,
            entering: sel.entering.col(),
            leaving_target: LeavingTarget::from_side(false, leaving.side, leaving.bound)
                .expect("lt"),
            primal_step: leaving.excess() / piv_elem,
            dual_step: 0.0,
            flips: BfrtFlips::NONE,
            expected_pivot: raw_x2,
            pivot_floor: sel.pivot_floor,
            spike: SpikeSource::CachedIfMatching,
        },
        &policy,
        &mut ctrl,
    )
    .expect("commit_ok");
    let TxPivotOutcome::Applied { delta, .. } = committed else {
        panic!("expected Applied");
    };
    overlay
        .add_cost_shift(
            state.basis.partition().col_count(),
            sel.entering.col(),
            1e-3,
        )
        .expect("shift");
    assert!(
        delta
            .pivot_elem
            .abs()
            .total_cmp(&policy.pivot_tol())
            .is_lt()
    );
    assert!(overlay.is_shifted());
    assert_eq!(
        state.basis.partition().basic_col(Position::new(1)),
        Some(Col::structural(x2))
    );
    Basis::extract_col_scaled(&lp, Col::structural(x2), &mut ws.work_col).expect("ext");
    state
        .basis
        .ftran_with(
            &ws.work_col,
            &mut ws.alpha,
            &policy,
            &mut ws.solve,
            &mut ctrl,
        )
        .expect("ftran_after_relaxed");
    let e_slot = ws.alpha.get(Position::new(1)).expect("e_slot");
    assert!((e_slot - 1.0).abs().total_cmp(&1e-9).is_lt());

    // End-to-end solve_dual certifies Optimal on the same model under default policy.
    let (out, solved, _, _) = run_dual(view, &Policy::new(), RunLimits::unbounded());
    assert_eq!(out, PhaseOutcome::Solved(()));
    let _ = certify_optimal(view, &solved);
}

#[test]
fn normalize_nonbasic_statuses_clamps_all_interval_shapes() {
    let mut b = Model::builder();
    let v_free = b
        .add_var(
            Interval::new(Endpoint::Unbounded, Endpoint::Unbounded).expect("fr"),
            0,
        )
        .expect("v_free");
    let v_lo = b
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).expect("lo"),
            0,
        )
        .expect("v_lo");
    let v_hi = b
        .add_var(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(5)).expect("hi"),
            0,
        )
        .expect("v_hi");
    let v_box = b
        .add_var(
            Interval::new(Endpoint::Finite(1), Endpoint::Finite(4)).expect("bx"),
            0,
        )
        .expect("v_box");
    let v_fix = b
        .add_var(
            Interval::new(Endpoint::Finite(2), Endpoint::Finite(2)).expect("fx"),
            0,
        )
        .expect("v_fix");
    let _ = b
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(10)).expect("r"),
            &[(v_free, 1)],
        )
        .expect("r0");
    let model = b.build().expect("m");
    let view = WorkingView::from_model(&model);
    let policy = Policy::new().with_scaling(ScalingMode::Off);
    let lp = scaled_lp(view, &policy);
    let mut state = EngineState::logical(view, &policy).expect("st");

    // Simulate invalid Phase-I exit statuses across every interval shape.
    state
        .basis
        .set_nonbasic_status(Col::structural(v_free), NonbasicStatus::AtUpper)
        .expect("s0");
    state
        .basis
        .set_nonbasic_status(Col::structural(v_lo), NonbasicStatus::AtUpper)
        .expect("s1");
    state
        .basis
        .set_nonbasic_status(Col::structural(v_hi), NonbasicStatus::AtLower)
        .expect("s2");
    state
        .basis
        .set_nonbasic_status(Col::structural(v_box), NonbasicStatus::Fixed)
        .expect("s3");
    state
        .basis
        .set_nonbasic_status(Col::structural(v_fix), NonbasicStatus::Free)
        .expect("s4");
    DualPhase::normalize_nonbasic_statuses(&lp, &mut state).expect("norm");

    assert_eq!(
        state.basis.partition().status(Col::structural(v_free)),
        Some(Status::Nonbasic(NonbasicStatus::Free))
    );
    assert_eq!(
        state.basis.partition().status(Col::structural(v_lo)),
        Some(Status::Nonbasic(NonbasicStatus::AtLower))
    );
    assert_eq!(
        state.basis.partition().status(Col::structural(v_hi)),
        Some(Status::Nonbasic(NonbasicStatus::AtUpper))
    );
    assert_eq!(
        state.basis.partition().status(Col::structural(v_box)),
        Some(Status::Nonbasic(NonbasicStatus::AtLower))
    );
    assert_eq!(
        state.basis.partition().status(Col::structural(v_fix)),
        Some(Status::Nonbasic(NonbasicStatus::Fixed))
    );

    // Also clamp SuperBasic on bounded/one-sided/free columns and preserve valid AtUpper on box.
    state
        .basis
        .set_nonbasic_status(Col::structural(v_box), NonbasicStatus::AtUpper)
        .expect("s3u");
    state
        .basis
        .set_nonbasic_status(Col::structural(v_lo), NonbasicStatus::SuperBasic)
        .expect("s1s");
    state
        .basis
        .set_nonbasic_status(Col::structural(v_hi), NonbasicStatus::SuperBasic)
        .expect("s2s");
    state
        .basis
        .set_nonbasic_status(Col::structural(v_free), NonbasicStatus::SuperBasic)
        .expect("s0s");
    DualPhase::normalize_nonbasic_statuses(&lp, &mut state).expect("norm2");

    assert_eq!(
        state.basis.partition().status(Col::structural(v_box)),
        Some(Status::Nonbasic(NonbasicStatus::AtUpper))
    );
    assert_eq!(
        state.basis.partition().status(Col::structural(v_lo)),
        Some(Status::Nonbasic(NonbasicStatus::AtLower))
    );
    assert_eq!(
        state.basis.partition().status(Col::structural(v_hi)),
        Some(Status::Nonbasic(NonbasicStatus::AtUpper))
    );
    assert_eq!(
        state.basis.partition().status(Col::structural(v_free)),
        Some(Status::Nonbasic(NonbasicStatus::Free))
    );
}

#[test]
fn dual_long_step_tie_break_bfrt_monotonicity_and_ulp_head() {
    use super::ratio::{DualCandidate, RatioScratch};

    // Deterministic tie-breaking: at equal ratio, Weighted picks largest |oriented|; Bland picks smallest col.
    let mut ratio = RatioScratch::new();
    let p2 = PositiveFiniteF64::new(2.0).expect("p2");
    ratio.clear_dual();
    ratio.push_dual(DualCandidate::try_new(Col::new(0), 2.0, 1.0, 1e-7, None).expect("c"));
    ratio.push_dual(DualCandidate::try_new(Col::new(1), 4.0, 2.0, 1e-7, None).expect("c"));
    let w = ratio
        .select_dual(PricingRule::Weighted, 1.0, 1e-7)
        .expect("w_ok")
        .expect("w_some");
    assert_eq!(w.col(), Col::new(1));
    let b = ratio
        .select_dual(PricingRule::Bland, 1.0, 1e-7)
        .expect("b_ok")
        .expect("b_some");
    assert_eq!(b.col(), Col::new(0));

    // BFRT monotonicity: flips accumulate in increasing ratio order until slope <= primal_tol.
    ratio.clear_dual();
    ratio.push_dual(DualCandidate::try_new(Col::new(2), 3.0, 1.0, 1e-9, None).expect("c"));
    ratio.push_dual(DualCandidate::try_new(Col::new(0), 1.0, 1.0, 1e-9, Some(p2)).expect("c"));
    ratio.push_dual(DualCandidate::try_new(Col::new(1), 2.0, 1.0, 1e-9, Some(p2)).expect("c"));
    let entering = ratio
        .select_dual(PricingRule::Weighted, 3.0, 1e-7)
        .expect("bfrt_ok")
        .expect("bfrt_some");
    assert_eq!(entering.col(), Col::new(1));
    assert_eq!(ratio.flips().len(), 1);
    assert_eq!(ratio.flips().first().map(|f| f.col()), Some(Col::new(0)));

    // 1-ULP rounding edge case where relaxed_floor < ratio(): head is still consumed from slope.
    ratio.clear_dual();
    let mut head = DualCandidate::try_new(Col::new(0), 1.0, 1.0, 0.0, Some(p2)).expect("c");
    head.set_relaxed_floor(1.0 - 1e-15);
    ratio.push_dual(head);
    ratio.push_dual(
        DualCandidate::try_new(Col::new(1), 1.0 + 1e-14, 1.0, 0.0, Some(p2)).expect("c"),
    );
    let ulp = ratio
        .select_dual(PricingRule::Weighted, 3.0, 1e-7)
        .expect("ulp_ok")
        .expect("ulp_some");
    assert_eq!(ulp.col(), Col::new(1));
    assert_eq!(ratio.flips().len(), 1);
    assert_eq!(ratio.flips().first().map(|f| f.col()), Some(Col::new(0)));
}

proptest! {
    #[test]
    fn proptest_dual_and_primal_agree_with_exact_cert(
        n in 2usize..7,
        m in 1usize..6,
        costs in prop::collection::vec(-10i64..=10, 7),
        rhs in prop::collection::vec(1i64..=20, 6),
        mat in prop::collection::vec(0i64..=5, 42),
    ) {
        let mut b = Model::builder();
        let iv = Interval::new(Endpoint::Finite(0), Endpoint::Finite(15)).expect("iv");
        let mut vars = Vec::with_capacity(n);
        for j in 0..n {
            let c = costs.get(j).copied().unwrap_or(0);
            vars.push(b.add_var(iv, c).expect("var"));
        }
        for i in 0..m {
            let mut entries = Vec::new();
            for j in 0..n {
                let a = mat.get(i * 7 + j).copied().unwrap_or(0);
                if a != 0 {
                    entries.push((vars.get(j).copied().expect("v"), a));
                }
            }
            let r = rhs.get(i).copied().unwrap_or(10);
            let _ = b
                .add_row_with_entries(
                    Interval::new(Endpoint::Unbounded, Endpoint::Finite(r)).expect("iv"),
                    &entries,
                )
                .expect("row");
        }
        let model = b.build().expect("model");
        let view = WorkingView::from_model(&model);
        let policy = Policy::new();
        let (d_out, d_state, _, _) = run_dual(view, &policy, RunLimits::unbounded());
        let (p_out, p_state, _, _) = run_primal(view, &policy, RunLimits::unbounded());
        prop_assert_eq!(d_out, PhaseOutcome::Solved(()));
        prop_assert_eq!(p_out, PhaseOutcome::Solved(()));
        let d_cert = certify_optimal(view, &d_state);
        let p_cert = certify_optimal(view, &p_state);
        prop_assert_eq!(d_cert.objective(), p_cert.objective());
    }
}

#[test]
fn dual_cutoff_safety_rejects_dual_tol_violations() {
    let policy = Policy::new().with_scaling(ScalingMode::Off);

    // Slight dual_tol violation on unbounded column rejects safe_dual_lower_bound.
    let mut bu = Model::builder();
    let ux = bu
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).expect("iv"),
            0,
        )
        .expect("ux");
    let um = bu.build().expect("um");
    let unbounded_view = WorkingView::from_model(&um);
    let ulp = scaled_lp(unbounded_view, &policy);
    let mut ust = EngineState::logical(unbounded_view, &policy).expect("ust");
    ust.iterate.set_rc(Col::structural(ux), -1e-10).expect("rc"); // within dual_tol = 1e-9, violates unbounded upper side
    assert_eq!(
        ust.iterate
            .safe_dual_lower_bound(&ulp, ust.basis.partition(), policy.dual_tol()),
        None
    );

    // Large-range bounded column [0, 1e12] with rc = -1e-10 subtracts finite penalty -100.
    let mut bl = Model::builder();
    let lx = bl
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Finite(1_000_000_000_000)).expect("iv"),
            0,
        )
        .expect("lx");
    let lm = bl.build().expect("lm");
    let lview = WorkingView::from_model(&lm);
    let llp = scaled_lp(lview, &policy);
    let mut lst = EngineState::logical(lview, &policy).expect("lst");
    lst.iterate.set_rc(Col::structural(lx), -1e-10).expect("rc");
    let lb = lst
        .iterate
        .safe_dual_lower_bound(&llp, lst.basis.partition(), policy.dual_tol())
        .expect("finite lb");
    assert!(lb <= -99.9, "expected penalty subtracted, got lb={lb}");
}

#[test]
fn pivot_work_limit_keeps_basis_iterate_and_weights_consistent() {
    let mut b = Model::builder();
    let iv = Interval::new(Endpoint::Finite(0), Endpoint::Finite(10)).expect("iv");
    let x0 = b.add_var(iv, -3).expect("x0");
    let x1 = b.add_var(iv, -2).expect("x1");
    let _ = b
        .add_row_with_entries(
            Interval::new(Endpoint::Finite(2), Endpoint::Finite(6)).expect("iv"),
            &[(x0, 2), (x1, 1)],
        )
        .expect("r0");
    let _ = b
        .add_row_with_entries(
            Interval::new(Endpoint::Finite(1), Endpoint::Finite(6)).expect("iv"),
            &[(x0, 1), (x1, 2)],
        )
        .expect("r1");
    let model = b.build().expect("model");
    let view = WorkingView::from_model(&model);
    let policy = Policy::new();
    let lp = scaled_lp(view, &policy);
    let ctx = SolveContext::new(&lp, view, &policy);
    let col_u32 = u32::try_from(model.col_count()).expect("u32");

    let mut state = EngineState::logical(view, &policy).expect("state");
    let mut weights = EdgeWeightEngine::<Position, DseSwitch>::new(
        policy.pricing(),
        model.row_count(),
        col_u32,
        PositiveFiniteF64::new(policy.min_edge_weight()).expect("floor"),
    )
    .expect("weights");
    let mut ws = SimplexWorkspace::new();

    let mut clock = make_clock();
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());
    state
        .basis
        .refactorize_with(&lp, &policy, &mut ws.lu, &mut ctrl)
        .expect("lu");
    weights
        .reset_dual(&lp, state.basis.partition())
        .expect("reset");
    state
        .iterate
        .sync_all_nonbasic(&lp, state.basis.partition())
        .expect("sync");
    state
        .iterate
        .recompute_primal(&lp, &state.basis, &mut ws, &policy, &mut ctrl)
        .expect("primal");
    state
        .iterate
        .recompute_duals(&lp, &state.basis, &mut ws, &policy, &mut ctrl)
        .expect("duals");

    // Set budget so it is NOT reached before the pivot, but trips during CounterFamily::Update.
    let mut clock2 = make_clock();
    let upd_cost = u64::from(clock2.weights().rate(CounterFamily::Update));
    let before = clock2.now().get();
    let deadline = Deadline::at(WorkMark::new(before.saturating_add(upd_cost.max(1))));
    let mut ctrl2 = RunControl::new(
        &mut clock2,
        RunLimits::unbounded().with_budget_deadline(deadline),
    );
    let out = state
        .basis
        .pivot_with(
            &lp,
            PivotSpec {
                leaving: Position::new(0),
                entering: Col::structural(x0),
                leaving_status: NonbasicStatus::AtLower,
                residual: 0.0,
            },
            &policy,
            &mut ws.solve,
            &mut ctrl2,
        )
        .expect("pivot completes transactionally");
    assert_eq!(out, PivotOutcome::Applied);
    assert_eq!(ctrl2.check_stop(), Some(StopKind::WorkBudget));
    assert!(state.basis.partition().is_basic(Col::structural(x0)));

    // Full solve_dual stopped by a tight work budget leaves basis/iterate consistent & warm-starts.
    let mut st2 = EngineState::logical(view, &policy).expect("st2");
    let mut w2 = EdgeWeightEngine::<Position, DseSwitch>::new(
        policy.pricing(),
        model.row_count(),
        col_u32,
        PositiveFiniteF64::new(policy.min_edge_weight()).expect("floor"),
    )
    .expect("w2");
    let mut ws2 = SimplexWorkspace::new();
    let mut c_stop = make_clock();
    let mut ctrl_stop = RunControl::new(
        &mut c_stop,
        RunLimits::unbounded().with_budget_deadline(Deadline::at(WorkMark::new(150))),
    );
    let stopped = st2
        .solve_dual(ctx, &mut w2, &mut ws2, &mut ctrl_stop)
        .expect("dual");
    assert_eq!(stopped, PhaseOutcome::Stopped(StopKind::WorkBudget));
    st2.basis.partition().validate().expect("valid partition");
    let mut c_finish = make_clock();
    let mut ctrl_finish = RunControl::new(&mut c_finish, RunLimits::unbounded());
    let done = st2
        .solve_dual(ctx, &mut w2, &mut ws2, &mut ctrl_finish)
        .expect("warm");
    assert_eq!(done, PhaseOutcome::Solved(()));
}

#[test]
fn primal_small_blocking_entry_reports_breakdown_not_dual_infeasible() {
    // Equivalent to 1e-10 * x + y <= 1, x >= 0, 0 <= y <= 1, min -x starting from y basic
    // so FTRAN(A_x) = [1e-10] in (zero_tol, pivot_tol] with ScalingMode::Off.
    let mut b = Model::builder();
    let x = b
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).expect("iv"),
            -1,
        )
        .expect("x");
    let y = b
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Finite(1)).expect("iv"),
            0,
        )
        .expect("y");
    let _ = b
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(10_000_000_000)).expect("iv"),
            &[(x, 1), (y, 10_000_000_000)],
        )
        .expect("r0");
    let model = b.build().expect("model");
    let view = WorkingView::from_model(&model);
    let policy = Policy::new().with_scaling(ScalingMode::Off);
    let lp = scaled_lp(view, &policy);
    let mut state = EngineState::logical(view, &policy).expect("state");
    let _ = state
        .basis
        .partition_mut()
        .swap(
            Position::new(0),
            Col::structural(y),
            NonbasicStatus::AtUpper,
        )
        .expect("swap");
    let ctx = SolveContext::new(&lp, view, &policy);
    let col_u32 = u32::try_from(model.col_count()).expect("u32");
    let mut weights = EdgeWeightEngine::<Col>::new(
        policy.pricing(),
        model.col_count(),
        col_u32,
        PositiveFiniteF64::new(policy.min_edge_weight()).expect("floor"),
    )
    .expect("weights");
    let mut ws = SimplexWorkspace::new();
    let mut clock = make_clock();
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());
    let outcome = state
        .solve_primal(ctx, &mut weights, &mut ws, &mut ctrl)
        .expect("primal");
    assert_eq!(outcome, PhaseOutcome::Breakdown(Stage::Solve));

    // Also test collect_primal_breakpoints directly on 1e-10 * x <= 1, min -x, x >= 0.
    let mut b2 = Model::builder();
    let x2 = b2
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).expect("iv"),
            -1,
        )
        .expect("x2");
    let _ = b2
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(1)).expect("iv"),
            &[(x2, 1)],
        )
        .expect("r0");
    let m2 = b2.build().expect("m2");
    let v2 = WorkingView::from_model(&m2);
    let lp2 = scaled_lp(v2, &policy);
    let st2 = EngineState::logical(v2, &policy).expect("st2");
    let mut ws2 = SimplexWorkspace::new();
    ws2.ensure_dims(1, 2).expect("dims");
    ws2.alpha.set(Position::new(0), -1e-10).expect("small");
    let overlay = BoundPerturb::new(0);
    let e2 = EnteringCol {
        col: Col::structural(LpCol::new(0)),
        sign: Sign::Pos,
        rc: -1.0,
    };
    let min_small_ratio =
        collect_primal_breakpoints(&lp2, &overlay, e2, f64::INFINITY, &policy, &st2, &mut ws2)
            .expect("collect")
            .expect("blocked");
    let expected = (1.0 + policy.primal_tol()) / 1e-10;
    assert!((min_small_ratio - expected).abs() <= 1e2);

    // Small blocking row (alpha_1 = -1e-10, u_1 = 1) must preempt a larger pivot (alpha_2 = -1, u_2 = 1e12)
    // for both infinite travel and finite travel = 1e11.
    let mut b3 = Model::builder();
    let x3 = b3
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).expect("iv"),
            -1,
        )
        .expect("x3");
    let _ = b3
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(1)).expect("iv"),
            &[(x3, 1)],
        )
        .expect("r0");
    let _ = b3
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(1_000_000_000_000)).expect("iv"),
            &[(x3, 1)],
        )
        .expect("r1");
    let m3 = b3.build().expect("m3");
    let v3 = WorkingView::from_model(&m3);
    let lp3 = scaled_lp(v3, &policy);
    let st3 = EngineState::logical(v3, &policy).expect("st3");
    let mut ws3 = SimplexWorkspace::new();
    ws3.ensure_dims(2, 3).expect("dims");
    ws3.alpha.set(Position::new(0), -1e-10).expect("small");
    ws3.alpha.set(Position::new(1), -1.0).expect("large");
    let ov3 = BoundPerturb::new(0);
    let entering = EnteringCol {
        col: Col::structural(x3),
        sign: Sign::Pos,
        rc: -1.0,
    };
    let min_inf =
        collect_primal_breakpoints(&lp3, &ov3, entering, f64::INFINITY, &policy, &st3, &mut ws3)
            .expect("inf step")
            .expect("blocked inf");
    let (bp_inf, _) = ws3
        .ratio
        .select_primal(PricingRule::Weighted, PrimalPhase::PhaseTwo, 1.0)
        .expect("bp_inf");
    assert!(min_inf.total_cmp(&bp_inf.exact).is_lt());
    let min_fin = collect_primal_breakpoints(&lp3, &ov3, entering, 1e11, &policy, &st3, &mut ws3)
        .expect("fin step")
        .expect("blocked fin");
    assert!(min_fin.total_cmp(&1e11).is_lt());
}

#[test]
fn empty_rows_cutoff_uses_safe_lower_bound_and_handles_cancellation() {
    let policy = Policy::new()
        .with_scaling(ScalingMode::Off)
        .with_dual_tol(1e-7)
        .expect("dtol");
    // Direct solve_dual / solve_primal on row_count == 0 with cost inside dual_tol and cutoff = 0.0:
    // must NOT falsely return StopKind::Cutoff on [0, 1e12] or [0, +inf).
    let loose_tol_policy = Policy::new()
        .with_scaling(ScalingMode::Off)
        .with_dual_tol(0.5)
        .expect("loose dtol");
    let mut b_fin = Model::builder();
    let _ = b_fin
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Finite(1_000_000_000_000)).expect("iv"),
            -1,
        )
        .expect("xf");
    let m_fin = b_fin.build().expect("m_fin");
    let (out_fin, _, _, _) = run_dual(
        WorkingView::from_model(&m_fin),
        &loose_tol_policy,
        RunLimits::unbounded().with_cutoff(0.0).expect("cut"),
    );
    assert_eq!(out_fin, PhaseOutcome::Solved(()));

    let mut b_inf = Model::builder();
    let _ = b_inf
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).expect("iv"),
            -1,
        )
        .expect("xi");
    let m_inf = b_inf.build().expect("m_inf");
    let (out_inf, _, _, _) = run_dual(
        WorkingView::from_model(&m_inf),
        &loose_tol_policy,
        RunLimits::unbounded().with_cutoff(0.0).expect("cut"),
    );
    assert_eq!(out_inf, PhaseOutcome::Solved(()));

    // Synthesize a scaled cost of -1e-8 (inside dual_tol = 1e-7) on [0, 1e12].
    let mut b2 = Model::builder();
    let x2 = b2
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Finite(1_000_000_000_000)).expect("iv"),
            -1,
        )
        .expect("x2");
    let m2 = b2.build().expect("m2");
    let v2 = WorkingView::from_model(&m2);
    let lp2 = ScaledLp::materialize(
        v2,
        &Scaling::identity(m2.var_count(), m2.row_count()).expect("no scale"),
    )
    .expect("lp2");
    let mut st2 = EngineState::logical(v2, &policy).expect("st2");
    st2.iterate.set_rc(Col::structural(x2), -1e-8).expect("rc");
    let lb2 = st2
        .iterate
        .safe_dual_lower_bound(&lp2, st2.basis.partition(), policy.dual_tol())
        .expect("finite");
    assert!(lb2 <= -9999.0, "expected <= -9999, got {lb2}");

    // Cancellation in c_j - (A^T y)_j where c_j = 1e8, a_1 = 1, y_1 = 1e8, a_2 = 1, y_2 = 1e-9.
    let mut bc = Model::builder();
    let xc = bc
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).expect("iv"),
            100_000_000,
        )
        .expect("xc");
    let r0 = bc
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(1)).expect("iv"),
            &[(xc, 1)],
        )
        .expect("r0");
    let r1 = bc
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(1)).expect("iv"),
            &[(xc, 1)],
        )
        .expect("r1");
    let mc = bc.build().expect("mc");
    let vc = WorkingView::from_model(&mc);
    let lpc = scaled_lp(vc, &policy);
    let mut stc = EngineState::logical(vc, &policy).expect("stc");
    stc.iterate.set_dual(r0, 1e8).expect("d0");
    stc.iterate.set_dual(r1, 1e-9).expect("d1");
    stc.iterate.set_rc(Col::structural(xc), 0.0).expect("rc");
    assert_eq!(
        stc.iterate
            .safe_dual_lower_bound(&lpc, stc.basis.partition(), f64::INFINITY),
        None
    );

    // Same cancellation on bounded [0, 1e12] subtracts conservative cancellation margin.
    let mut bcb = Model::builder();
    let xcb = bcb
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Finite(1_000_000_000_000)).expect("iv"),
            100_000_000,
        )
        .expect("xcb");
    let rb0 = bcb
        .add_row_with_entries(
            Interval::new(Endpoint::Finite(1), Endpoint::Finite(1)).expect("iv"),
            &[(xcb, 1)],
        )
        .expect("rb0");
    let rb1 = bcb
        .add_row_with_entries(
            Interval::new(Endpoint::Finite(1), Endpoint::Finite(1)).expect("iv"),
            &[(xcb, 1)],
        )
        .expect("rb1");
    let mcb = bcb.build().expect("mcb");
    let vcb = WorkingView::from_model(&mcb);
    let lpcb = scaled_lp(vcb, &policy);
    let mut stcb = EngineState::logical(vcb, &policy).expect("stcb");
    stcb.iterate.set_dual(rb0, 1e8).expect("d0");
    stcb.iterate.set_dual(rb1, 1e-9).expect("d1");
    stcb.iterate.set_rc(Col::structural(xcb), 0.0).expect("rc");
    let cancel_lb = stcb
        .iterate
        .safe_dual_lower_bound(&lpcb, stcb.basis.partition(), f64::INFINITY)
        .expect("finite cancel lb");
    assert!(
        cancel_lb <= -1e3,
        "expected cancel margin <= -1e3, got {cancel_lb}"
    );

    // unscale_safe_min_lower_bound preserves safety margin under huge min_obj_offset.
    let unscaled = Iterate::unscale_safe_min_lower_bound(
        -1e-10,
        crate::lp::SignedScaleExp::ZERO,
        1_000_000_000_000_000,
    )
    .expect("unscaled");
    assert!(unscaled < 1e15, "expected < 1e15, got {unscaled}");
}

#[test]
fn primal_reset_after_stopped_pivot_invalidates_weights() {
    let mut b = Model::builder();
    let iv = Interval::new(Endpoint::Finite(0), Endpoint::Finite(10)).expect("iv");
    let x0 = b.add_var(iv, -3).expect("x0");
    let x1 = b.add_var(iv, -2).expect("x1");
    let _ = b.add_row_with_entries(iv, &[(x0, 2), (x1, 1)]).expect("r0");
    let _ = b.add_row_with_entries(iv, &[(x0, 1), (x1, 2)]).expect("r1");
    let model = b.build().expect("model");
    let view = WorkingView::from_model(&model);
    let policy = Policy::new().with_scaling(ScalingMode::Off);
    let lp = scaled_lp(view, &policy);
    let ctx = SolveContext::new(&lp, view, &policy);
    let col_u32 = u32::try_from(model.col_count()).expect("col_u32");

    let mut st = EngineState::logical(view, &policy).expect("st");
    let mut pw = EdgeWeightEngine::<Col>::new(
        policy.pricing(),
        model.col_count(),
        col_u32,
        PositiveFiniteF64::new(policy.min_edge_weight()).expect("floor"),
    )
    .expect("pw");
    let mut ws = SimplexWorkspace::new();
    let mut c_prep = make_clock();
    let mut ctrl_prep = RunControl::new(&mut c_prep, RunLimits::unbounded());
    st.basis
        .refactorize_with(&lp, &policy, &mut ws.lu, &mut ctrl_prep)
        .expect("lu");
    pw.reset_primal(&lp, &st.basis, &mut ws, &policy, &mut ctrl_prep)
        .expect("init pw");
    assert!(!pw.needs_init(model.col_count(), col_u32));

    // Trigger a stop before calling finish_primal_weights with a huge ref_norm_sq so
    // WeightOutcome::ResetRequired fires on a stopped controller.
    let mut c_stop = make_clock();
    let mut ctrl_stop = RunControl::new(
        &mut c_stop,
        RunLimits::unbounded().with_budget_deadline(Deadline::at(WorkMark::new(0))),
    );
    assert!(ctrl_stop.check_stop().is_some());
    let pivot = WeightPivot {
        leaving: Col::structural(x0),
        entering: Col::structural(x1),
        pivot_alpha: 0.1,
        ref_norm_sq: 1e308,
    };
    let w_out = pw
        .update_primal(pivot, &ws.work_row, &ws.edge_dots)
        .expect("update");
    assert_eq!(w_out, WeightOutcome::ResetRequired);
    pw.invalidate();
    assert!(
        pw.needs_init(model.col_count(), col_u32),
        "weights must be marked uninitialized when reset occurs after stop"
    );

    // Warm-starting solve_primal after invalidation must succeed to optimality.
    let mut c_warm = make_clock();
    let mut ctrl_warm = RunControl::new(&mut c_warm, RunLimits::unbounded());
    let outcome = st
        .solve_primal(ctx, &mut pw, &mut ws, &mut ctrl_warm)
        .expect("warm");
    assert_eq!(outcome, PhaseOutcome::Solved(()));

    // Calling reset_primal directly on a non-logical freshly factored basis with a stopped
    // controller must still clear initialized even though ftran_with returns Err(LimitReached).
    let mut c_stop2 = make_clock();
    let mut ctrl_stop2 = RunControl::new(
        &mut c_stop2,
        RunLimits::unbounded().with_budget_deadline(Deadline::at(WorkMark::new(0))),
    );
    assert!(!pw.needs_init(model.col_count(), col_u32));
    let reset_err = pw.reset_primal(&lp, &st.basis, &mut ws, &policy, &mut ctrl_stop2);
    assert_eq!(reset_err, Err(Error::LimitReached(StopKind::WorkBudget)));
    assert!(pw.needs_init(model.col_count(), col_u32));
}

#[test]
fn dual_progress_rejects_subtol_and_flip_cycle() {
    let mut progress = DualProgress::default();
    let mut sched = LoopSchedule::dual();
    let rel_tol = 1e-12_f64;

    // Seed an oscillating dual objective near 1e9 with 4-cycle deltas matching a BFRT flip
    // cycle: sub-tolerance reduced-cost steps and non-improving oscillations must stall.
    assert!(
        progress
            .record_pivot(1.0e9, true, rel_tol)
            .total_cmp(&0.0)
            .is_gt()
    );
    let mut saw_perturb = false;
    let mut saw_bland = false;
    for step in 0..700_u32 {
        let (delta, rc_above_tol) = match step % 4 {
            0 => (4.0e-3, true),
            1 => (1.7e-2, false),
            2 => (-6.3e-2, true),
            _ => (4.2e-2, true),
        };
        let step_abs = progress.record_pivot(delta, rc_above_tol, rel_tol);
        match sched.on_pivot(PivotObs {
            step_abs,
            min_gain: rel_tol,
            refactor_reason: None,
        }) {
            PivotAction::Perturb => {
                saw_perturb = true;
                progress.reset();
                // Re-anchor at the same plateau after perturbation.
                let _ = progress.record_pivot(1.0e9, true, rel_tol);
            }
            PivotAction::SwitchToBland => {
                saw_bland = true;
                break;
            }
            PivotAction::Continue | PivotAction::Refactor(_) => {}
        }
    }
    assert!(saw_perturb, "oscillating dual cycle must trigger Perturb");
    assert!(saw_bland, "persistent dual cycle must escalate to Bland");

    // Verify sub-tolerance reduced-cost noise alone stalls even on a tiny positive delta.
    let mut quiet = DualProgress::default();
    assert!(
        quiet
            .record_pivot(0.0, false, rel_tol)
            .total_cmp(&0.0)
            .is_eq()
    );
    assert!(
        quiet
            .record_pivot(1.0e-8, false, rel_tol)
            .total_cmp(&0.0)
            .is_eq()
    );
}

#[test]
fn dual_unweighted_fallback_preserves_seed_in_heap() {
    let mut b = Model::builder();
    let iv = Interval::new(Endpoint::Finite(0), Endpoint::Finite(10)).expect("iv");
    let x0 = b.add_var(iv, 1).expect("x0");
    let x1 = b.add_var(iv, 1).expect("x1");
    let _ = b
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(1)).expect("r0"),
            &[(x0, 1)],
        )
        .expect("r0");
    let _ = b
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(1)).expect("r1"),
            &[(x1, 1)],
        )
        .expect("r1");
    let model = b.build().expect("model");
    let view = WorkingView::from_model(&model);
    let policy = Policy::new().with_scaling(ScalingMode::Off);
    let lp = scaled_lp(view, &policy);
    let mut state = EngineState::logical(view, &policy).expect("state");
    let s0 = Col::logical(2, LpRow::new(0)).expect("s0");
    let s1 = Col::logical(2, LpRow::new(1)).expect("s1");
    state.iterate.set_primal(s0, 1.0 + 1e-6).expect("p0");
    state.iterate.set_primal(s1, 1.0 + 1e-5).expect("p1");

    let mut weights: EdgeWeightEngine<Position, DseSwitch> = EdgeWeightEngine::new(
        PricingMode::SteepestEdge,
        2,
        4,
        PositiveFiniteF64::new(policy.min_edge_weight()).expect("floor"),
    )
    .expect("w");
    if let WeightState::SteepestEdge {
        ref mut weights, ..
    } = weights.state
    {
        // Huge weights push both rows below score <= 1.0 so select_unweighted_fallback runs.
        *weights.get_mut(Position::new(0)).expect("w0") = 1e6;
        *weights.get_mut(Position::new(1)).expect("w1") = 1e9;
    }

    let mut heap = InfeasibleRowHeap::new();
    LeavingRow::enqueue_all_infeasible(&lp, &state, &weights, None, policy.primal_tol(), &mut heap)
        .expect("enqueue");
    assert_eq!(heap.entries().len(), 2);

    let mut clock = make_clock();
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());
    let picked = LeavingRow::select(
        &lp,
        &state,
        &weights,
        None,
        policy.primal_tol(),
        PricingRule::Weighted,
        &mut heap,
        &mut ctrl,
    )
    .expect("select")
    .expect("picked");
    assert_eq!(picked.position, Position::new(1));
    assert_eq!(
        heap.entries().len(),
        2,
        "fallback scan must reinsert seed row instead of dropping it"
    );
}

#[test]
fn dual_phase1_stopped_resyncs_nonbasic_primals() {
    let mut b = Model::builder();
    let free = Interval::new(Endpoint::Unbounded, Endpoint::Unbounded).expect("free");
    let x0 = b.add_var(free, 1).expect("x0");
    let x1 = b.add_var(free, -1).expect("x1");
    let _ = b
        .add_row_with_entries(
            Interval::new(Endpoint::Finite(1), Endpoint::Finite(5)).expect("r0"),
            &[(x0, 1), (x1, 1)],
        )
        .expect("r0");
    let model = b.build().expect("model");
    let view = WorkingView::from_model(&model);
    let policy = Policy::new().with_scaling(ScalingMode::Off);
    let (out, state, _, _) = run_dual(view, &policy, RunLimits::unbounded().with_iter_limit(0));
    assert_eq!(out, PhaseOutcome::Stopped(StopKind::IterLimit));
    for (col, &status) in state.basis.partition().col_status().iter() {
        if let Some(nb) = status.as_nonbasic() {
            let x = state.iterate.primal_val_checked(col).expect("x");
            match nb {
                NonbasicStatus::Free => {
                    assert!(
                        x.total_cmp(&0.0).is_eq(),
                        "free nonbasic must not leak box bound: {x}"
                    );
                }
                NonbasicStatus::AtLower | NonbasicStatus::AtUpper | NonbasicStatus::Fixed => {
                    assert!(x.abs() < 500.0, "auxiliary box bound leaked: {x}");
                }
                NonbasicStatus::SuperBasic => {}
            }
        }
    }
}

#[test]
fn dual_unweighted_fallback_is_order_independent() {
    let mut b = Model::builder();
    let iv = Interval::new(Endpoint::Finite(0), Endpoint::Finite(10)).expect("iv");
    let x0 = b.add_var(iv, 1).expect("x0");
    let x1 = b.add_var(iv, 1).expect("x1");
    let _ = b
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(1)).expect("r0"),
            &[(x0, 1)],
        )
        .expect("r0");
    let _ = b
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(1)).expect("r1"),
            &[(x1, 1)],
        )
        .expect("r1");
    let model = b.build().expect("model");
    let view = WorkingView::from_model(&model);
    let policy = Policy::new().with_scaling(ScalingMode::Off);
    let lp = scaled_lp(view, &policy);
    let mut state = EngineState::logical(view, &policy).expect("state");
    let s0 = Col::logical(2, LpRow::new(0)).expect("s0");
    let s1 = Col::logical(2, LpRow::new(1)).expect("s1");
    // Equal infeasibility; equal huge weights (both score <= 1.0): tie must always pick smaller col.
    state.iterate.set_primal(s0, 1.0 + 1e-5).expect("p0");
    state.iterate.set_primal(s1, 1.0 + 1e-5).expect("p1");
    let mut weights: EdgeWeightEngine<Position, DseSwitch> = EdgeWeightEngine::new(
        PricingMode::SteepestEdge,
        2,
        4,
        PositiveFiniteF64::new(policy.min_edge_weight()).expect("floor"),
    )
    .expect("w");
    if let WeightState::SteepestEdge {
        ref mut weights, ..
    } = weights.state
    {
        *weights.get_mut(Position::new(0)).expect("w0") = 1e9;
        *weights.get_mut(Position::new(1)).expect("w1") = 1e9;
    }
    let mut heap = InfeasibleRowHeap::new();
    LeavingRow::enqueue_all_infeasible(&lp, &state, &weights, None, policy.primal_tol(), &mut heap)
        .expect("enqueue");
    let mut clock = make_clock();
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());
    let picked = LeavingRow::select(
        &lp,
        &state,
        &weights,
        None,
        policy.primal_tol(),
        PricingRule::Weighted,
        &mut heap,
        &mut ctrl,
    )
    .expect("sel")
    .expect("row");
    assert_eq!(picked.col, s0);
}
