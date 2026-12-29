//! End-to-end MIP-consumer contract test exercising warm `Session` operations:
//! root solve, `TableauView` GMI cut derivation, `add_row` warm dual re-solve,
//! `fork`, `mark`/`tighten_col`/`probe_dual`/`undo`, `basis_snapshot`/`restore_basis`,
//! objective `cutoff` early-prune with valid dual bound, and exact Farkas proof on
//! infeasible branching.

use milp_core::clock::{DetClock, FamilyWeights};
use milp_core::coord::WorkerId;
use milp_core::domain::{BoundSide, Endpoint, Interval, ObjSense};
use milp_core::exec::Execution;
use milp_core::sparse::Scattered;
use milp_simplex::basis::SolveScratch;
use milp_simplex::cert::CertValue;
use milp_simplex::lp::{Model, WorkingView};
use milp_simplex::types::{
    BoundError, Col, EngineKind, Error, LpCol, LpRow, Policy, RunControl, RunLimits, ScalingMode,
    StopKind,
};
use milp_simplex::{LpOutcome, Session};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

fn iv(lo: Option<i64>, hi: Option<i64>) -> Result<Interval<i64>, Error> {
    let l = lo.map_or(Endpoint::Unbounded, Endpoint::Finite);
    let h = hi.map_or(Endpoint::Unbounded, Endpoint::Finite);
    Interval::new(l, h).map_err(|_| Error::InvalidBound(BoundError::Inverted))
}

fn root_model() -> Result<(Model, LpCol, LpCol), Error> {
    // min -x - y  s.t. 2x + y <= 4, x + 2y <= 4, x, y >= 0
    // Fractional optimum: x = 4/3, y = 4/3, obj = -8/3.
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let x = b.add_var(iv(Some(0), None)?, -1)?;
    let y = b.add_var(iv(Some(0), None)?, -1)?;
    let _ = b.add_row_with_entries(iv(None, Some(4))?, &[(x, 2), (y, 1)])?;
    let _ = b.add_row_with_entries(iv(None, Some(4))?, &[(x, 1), (y, 2)])?;
    Ok((b.build()?, x, y))
}

#[test]
fn mip_consumer_full_contract() -> TestResult {
    let (model, x, y) = root_model()?;
    let policy = Policy::new()
        .with_scaling(ScalingMode::Off)
        .with_engine(EngineKind::Dual);
    let mut session = Session::new(model.clone(), policy)?;
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());

    // 1. Root LP solve: exact fractional optimum -8/3.
    let root_obj = CertValue::from_i64(-8)
        .checked_div(&CertValue::from_i64(3))
        .ok_or(Error::ExactOverflow)?;
    let root_out = session.solve(&Execution::Inline, &mut ctrl)?;
    let LpOutcome::Optimal(cert) = root_out else {
        panic!("expected Optimal at root, got {root_out:?}");
    };
    cert.verify_against(WorkingView::from_model(&model))?;
    assert_eq!(cert.objective(), &root_obj);

    // 2. Extract tableau row for basic variable `x` via TableauView and verify GMI cut derivation.
    let view = session.tableau_view();
    assert!((view.unscaled_primal(x)? - 4.0 / 3.0).abs() < 1e-6);
    assert!((view.unscaled_primal(y)? - 4.0 / 3.0).abs() < 1e-6);
    assert!((view.unscaled_dual(LpRow::new(0))? + 1.0 / 3.0).abs() < 1e-6);

    let x_pos = view
        .basis_header()
        .iter()
        .find_map(|(pos, &col)| (col == Col::new(x.get())).then_some(pos))
        .ok_or(Error::DimensionMismatch)?;
    let mut row_out = Scattered::new(4);
    let mut scratch = SolveScratch::new();
    let mut tab_clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut tab_ctrl = RunControl::new(&mut tab_clock, RunLimits::unbounded());
    view.extract_tableau_row(x_pos, &mut row_out, &mut scratch, &mut tab_ctrl)?;
    assert_eq!(row_out.touched_count(), 2);

    // From x + (2/3) u0 - (1/3) u1 = 4/3 with f0 = 1/3, the GMI cut is u0 + u1 >= 2,
    // which simplifies in original variables to x + y <= 2.
    let s0 = Col::new(2);
    let s1 = Col::new(3);
    let a0 = row_out.get(s0).ok_or(Error::DimensionMismatch)?;
    let a1 = row_out.get(s1).ok_or(Error::DimensionMismatch)?;
    assert!((a0.abs() - 2.0 / 3.0).abs() < 1e-6, "unexpected a0={a0}");
    assert!((a1.abs() - 1.0 / 3.0).abs() < 1e-6, "unexpected a1={a1}");

    // 3. Fork root session BEFORE adding cuts so we can test branching on the root relaxation.
    let mut branch_fork = session.fork();

    // Add GMI cut x + y <= 2 to parent and warm dual re-solve -> exact tighter optimum -2.
    let _cut_id = session.add_row(iv(None, Some(2))?, &[(x, 1), (y, 1)])?;
    assert_eq!(session.active_cut_count(), 1);
    let cut_out = session.solve(&Execution::Inline, &mut ctrl)?;
    let LpOutcome::Optimal(cut_cert) = cut_out else {
        panic!("expected Optimal after adding cut, got {cut_out:?}");
    };
    let mut cut_builder = Model::builder().with_sense(ObjSense::Minimize);
    let cx = cut_builder.add_var(iv(Some(0), None)?, -1)?;
    let cy = cut_builder.add_var(iv(Some(0), None)?, -1)?;
    let _ = cut_builder.add_row_with_entries(iv(None, Some(4))?, &[(cx, 2), (cy, 1)])?;
    let _ = cut_builder.add_row_with_entries(iv(None, Some(4))?, &[(cx, 1), (cy, 2)])?;
    let _ = cut_builder.add_row_with_entries(iv(None, Some(2))?, &[(cx, 1), (cy, 1)])?;
    let cut_model = cut_builder.build()?;
    cut_cert.verify_against(WorkingView::from_model(&cut_model))?;
    assert_eq!(cut_cert.objective(), &CertValue::from_i64(-2));

    // 4. Confirm branch_fork was completely unaffected by parent's cut row.
    assert_eq!(branch_fork.active_cut_count(), 0);
    let fork_root = branch_fork.solve(&Execution::Inline, &mut ctrl)?;
    assert_eq!(fork_root.objective(), Some(&root_obj));

    // 5. On fork: mark -> tighten_col (branch down) -> probe_dual -> undo -> branch up -> probe_dual -> undo.
    let snap = branch_fork.basis_snapshot();
    let m = branch_fork.mark();

    assert!(branch_fork.tighten_col(x, BoundSide::Upper, Endpoint::Finite(1))?);
    let down_probe = branch_fork.probe_dual(&mut ctrl)?;
    let down_expected = CertValue::from_i64(-5)
        .checked_div(&CertValue::from_i64(2))
        .ok_or(Error::ExactOverflow)?;
    assert_eq!(down_probe.objective(), Some(&down_expected));
    assert_eq!(branch_fork.basis_snapshot(), snap);
    branch_fork.undo(m);

    assert!(branch_fork.tighten_col(x, BoundSide::Lower, Endpoint::Finite(2))?);
    let up_probe = branch_fork.probe_dual(&mut ctrl)?;
    assert_eq!(up_probe.objective(), Some(&CertValue::from_i64(-2)));
    assert_eq!(branch_fork.basis_snapshot(), snap);
    branch_fork.undo(m);

    // Confirm tableau_view remains immediately usable after probe_dual without restore_basis.
    let mut post_probe_row = Scattered::new(4);
    let post_view = branch_fork.tableau_view();
    assert!((post_view.unscaled_primal(x)? - 4.0 / 3.0).abs() < 1e-6);
    post_view.extract_tableau_row(x_pos, &mut post_probe_row, &mut scratch, &mut tab_ctrl)?;
    assert_eq!(post_probe_row.touched_count(), 2);

    // 6. Restore saved basis snapshot and confirm root objective is unchanged.
    branch_fork.restore_basis(&snap)?;
    let restored_out = branch_fork.solve(&Execution::Inline, &mut ctrl)?;
    assert_eq!(restored_out.objective(), Some(&root_obj));

    // 7. Objective cutoff early-prune with valid dual bound.
    let mut cutoff_fork = branch_fork.fork();
    let mut clock_cut = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let limits = RunLimits::unbounded().with_cutoff(-3.0)?;
    let mut ctrl_cut = RunControl::new(&mut clock_cut, limits);
    let cut_res = cutoff_fork.solve(&Execution::Inline, &mut ctrl_cut)?;
    match cut_res {
        LpOutcome::Stopped {
            kind: StopKind::Cutoff,
            dual_bound,
            ..
        } => {
            if let Some(db) = dual_bound {
                assert!(db <= root_obj, "invalid dual bound {db} > {root_obj}");
            }
        }
        LpOutcome::Optimal(cert) => assert_eq!(cert.objective(), &root_obj),
        LpOutcome::Infeasible(_)
        | LpOutcome::Unbounded(_)
        | LpOutcome::DualInfeasible
        | LpOutcome::Stopped { .. } => {
            panic!("expected Stopped(Cutoff) or Optimal, got {cut_res:?}");
        }
    }

    // 8. Branch past feasibility (x >= 2 and y >= 2 violates 2x + y <= 4) -> exact Farkas proof.
    let _ = branch_fork.tighten_col(x, BoundSide::Lower, Endpoint::Finite(2))?;
    let _ = branch_fork.tighten_col(y, BoundSide::Lower, Endpoint::Finite(2))?;
    let inf_out = branch_fork.solve(&Execution::Inline, &mut ctrl)?;
    let LpOutcome::Infeasible(cert) = inf_out else {
        panic!("expected Infeasible with FarkasCertificate, got {inf_out:?}");
    };
    let mut inf_builder = Model::builder().with_sense(ObjSense::Minimize);
    let ix = inf_builder.add_var(iv(Some(2), None)?, -1)?;
    let iy = inf_builder.add_var(iv(Some(2), None)?, -1)?;
    let _ = inf_builder.add_row_with_entries(iv(None, Some(4))?, &[(ix, 2), (iy, 1)])?;
    let _ = inf_builder.add_row_with_entries(iv(None, Some(4))?, &[(ix, 1), (iy, 2)])?;
    let inf_model = inf_builder.build()?;
    cert.verify_against(WorkingView::from_model(&inf_model))?;
    assert!(cert.margin().is_positive());
    Ok(())
}

#[test]
fn compact_rows_handles_reuse_without_intervening_solve() -> TestResult {
    let (model, x, y) = root_model()?;
    let policy = Policy::new()
        .with_scaling(ScalingMode::Off)
        .with_engine(EngineKind::Dual);
    let mut session = Session::new(model, policy)?;
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());

    // Add c0: x + y <= 2 (tightens optimum from -8/3 to -2) and solve so it is materialized.
    let c0 = session.add_row(iv(None, Some(2))?, &[(x, 1), (y, 1)])?;
    let out0 = session.solve(&Execution::Inline, &mut ctrl)?;
    assert_eq!(out0.objective(), Some(&CertValue::from_i64(-2)));

    // Deactivate c0 and compact WITHOUT an intervening solve, then add c1 with a fresh monotonic CutId.
    assert!(session.deactivate_row(c0)?);
    assert!(session.compact_rows().is_empty());
    let c1 = session.add_row(iv(None, Some(1))?, &[(x, 1), (y, 1)])?;
    assert!(c1 > c0);

    // c1 (x + y <= 1) yields exact optimum -1, NOT stale c0 (-2).
    let out1 = session.solve(&Execution::Inline, &mut ctrl)?;
    assert_eq!(out1.objective(), Some(&CertValue::from_i64(-1)));
    Ok(())
}

#[test]
fn compact_rows_prevents_duplicate_cut_id_collision() -> TestResult {
    let (model, x, y) = root_model()?;
    let policy = Policy::new()
        .with_scaling(ScalingMode::Off)
        .with_engine(EngineKind::Dual);
    let mut session = Session::new(model, policy)?;
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());

    // Materialize c0 (x <= 10, inactive constraint) and c1 (x + y <= 2, opt = -2).
    let c0 = session.add_row(iv(None, Some(10))?, &[(x, 1)])?;
    let c1 = session.add_row(iv(None, Some(2))?, &[(x, 1), (y, 1)])?;
    let out0 = session.solve(&Execution::Inline, &mut ctrl)?;
    assert_eq!(out0.objective(), Some(&CertValue::from_i64(-2)));

    // Deactivate c0 and compact: surviving c1 retains its monotonic CutId without recycling c0.
    assert!(session.deactivate_row(c0)?);
    let remap = session.compact_rows();
    assert_eq!(remap, vec![(c1, c1)]);

    // Solve without adding more rows: surviving c1 must remain enforced (opt = -2).
    let out1 = session.solve(&Execution::Inline, &mut ctrl)?;
    assert_eq!(out1.objective(), Some(&CertValue::from_i64(-2)));

    // Add c2 (x + y <= 1, opt = -1) with a strictly increasing CutId and verify alignment.
    let c2 = session.add_row(iv(None, Some(1))?, &[(x, 1), (y, 1)])?;
    assert!(c2 > c1);
    let out2 = session.solve(&Execution::Inline, &mut ctrl)?;
    assert_eq!(out2.objective(), Some(&CertValue::from_i64(-1)));

    // Add c3 (x <= 10, inactive) then deactivate middle row (c2) and compact.
    let c3 = session.add_row(iv(None, Some(10))?, &[(x, 1)])?;
    assert!(c3 > c2);
    let out_pre = session.solve(&Execution::Inline, &mut ctrl)?;
    assert_eq!(out_pre.objective(), Some(&CertValue::from_i64(-1)));
    assert!(session.deactivate_row(c2)?);
    let mid_remap = session.compact_rows();
    assert_eq!(mid_remap, vec![(c1, c1), (c3, c3)]);

    // Surviving c1 (x + y <= 2) and c3 (x <= 10) yield exact optimum -2.
    let out_mid = session.solve(&Execution::Inline, &mut ctrl)?;
    assert_eq!(out_mid.objective(), Some(&CertValue::from_i64(-2)));
    Ok(())
}
