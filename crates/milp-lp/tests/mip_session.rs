//! End-to-end MIP-consumer contract test exercising warm `Session` operations:
//! root solve, `TableauView` GMI cut derivation, `add_row` warm dual re-solve,
//! `fork`, `mark`/`tighten_col`/`probe_dual`/`undo`, `basis_snapshot`/`restore_basis`,
//! objective `cutoff` early-prune with valid dual bound, and exact Farkas proof on
//! infeasible branching.

use milp_core::clock::{DetClock, FamilyWeights};
use milp_core::coord::WorkerId;
use milp_core::domain::{BoundSide, Endpoint, Interval, ObjSense};
use milp_core::exec::Execution;
use milp_lp::{
    BoundError, CertValue, Col, CutRow, Error, ExecutedEngine, LpCol, LpOutcome, LpRow,
    LpRowSource, Method, Model, Policy, ProbeBound, ProbeScratch, RunControl, RunLimits,
    ScalingMode, Session, SimplexWorkspace, StopKind,
};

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
        .with_method(Method::Dual);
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
    cert.verify_against(&model)?;
    assert_eq!(cert.objective(), &root_obj);

    // 2. Extract tableau row for basic variable `x` via Session::extract_tableau_row and verify GMI cut derivation.
    let x_pos = {
        let view = session.tableau_view()?;
        assert!((view.unscaled_primal(x)? - 4.0 / 3.0).abs() < 1e-6);
        assert!((view.unscaled_primal(y)? - 4.0 / 3.0).abs() < 1e-6);
        assert!((view.unscaled_dual(LpRow::new(0))? + 1.0 / 3.0).abs() < 1e-6);
        view.basis_header()
            .iter()
            .find_map(|(pos, &col)| (col == Col::structural(x)).then_some(pos))
            .ok_or(Error::DimensionMismatch)?
    };
    let mut tab_clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut tab_ctrl = RunControl::new(&mut tab_clock, RunLimits::unbounded());
    let row_out = session.extract_tableau_row(x_pos, &mut tab_ctrl)?;
    assert_eq!(row_out.len(), 2);

    // From x + (2/3) u0 - (1/3) u1 = 4/3 with f0 = 1/3, the GMI cut is u0 + u1 >= 2,
    // which simplifies in original variables to x + y <= 2.
    let s0 = Col::logical(2, LpRow::new(0))?;
    let s1 = Col::logical(2, LpRow::new(1))?;
    let a0 = row_out
        .iter()
        .find_map(|&(c, v)| (c == s0).then_some(v))
        .ok_or(Error::DimensionMismatch)?;
    let a1 = row_out
        .iter()
        .find_map(|&(c, v)| (c == s1).then_some(v))
        .ok_or(Error::DimensionMismatch)?;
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
    cut_cert.verify_against(&cut_model)?;
    assert_eq!(cut_cert.objective(), &CertValue::from_i64(-2));

    // 4. Confirm branch_fork was completely unaffected by parent's cut row.
    assert_eq!(branch_fork.active_cut_count(), 0);
    let fork_root = branch_fork.solve(&Execution::Inline, &mut ctrl)?;
    assert_eq!(fork_root.objective(), Some(&root_obj));

    // 5. On fork: mark -> tighten_col (branch down) -> probe_dual -> undo -> branch up -> probe_dual -> undo.
    let snap = branch_fork.basis_snapshot()?;
    let m = branch_fork.mark();

    assert!(branch_fork.tighten_col(x, BoundSide::Upper, Endpoint::Finite(1))?);
    let down_probe = branch_fork.probe_dual(&mut ctrl)?;
    let down_expected = CertValue::from_i64(-5)
        .checked_div(&CertValue::from_i64(2))
        .ok_or(Error::ExactOverflow)?;
    assert_eq!(down_probe.objective(), Some(&down_expected));
    assert_eq!(branch_fork.basis_snapshot()?, snap);
    branch_fork.undo(m);

    assert!(branch_fork.tighten_col(x, BoundSide::Lower, Endpoint::Finite(2))?);
    let up_probe = branch_fork.probe_dual(&mut ctrl)?;
    assert_eq!(up_probe.objective(), Some(&CertValue::from_i64(-2)));
    assert_eq!(branch_fork.basis_snapshot()?, snap);
    branch_fork.undo(m);

    // Confirm tableau_view and extract_tableau_row remain immediately usable after probe_dual.
    assert!((branch_fork.tableau_view()?.unscaled_primal(x)? - 4.0 / 3.0).abs() < 1e-6);
    let post_probe_row = branch_fork.extract_tableau_row(x_pos, &mut tab_ctrl)?;
    assert_eq!(post_probe_row.len(), 2);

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
        | LpOutcome::DualInfeasible(_)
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
    cert.verify_against(&inf_model)?;
    assert!(cert.margin().is_positive());
    Ok(())
}

#[test]
fn compact_rows_handles_reuse_without_intervening_solve() -> TestResult {
    let (model, x, y) = root_model()?;
    let policy = Policy::new()
        .with_scaling(ScalingMode::Off)
        .with_method(Method::Dual);
    let mut session = Session::new(model, policy)?;
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());

    // Add c0: x + y <= 2 (tightens optimum from -8/3 to -2) and solve so it is materialized.
    let c0 = session.add_row(iv(None, Some(2))?, &[(x, 1), (y, 1)])?;
    let out0 = session.solve(&Execution::Inline, &mut ctrl)?;
    assert_eq!(out0.objective(), Some(&CertValue::from_i64(-2)));

    // Deactivate c0 and compact WITHOUT an intervening solve, then add c1 with a fresh monotonic CutId.
    assert!(session.deactivate_row(c0)?);
    assert_eq!(session.compact_rows(), 1);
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
        .with_method(Method::Dual);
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
    let removed = session.compact_rows();
    assert_eq!(removed, 1);
    assert_eq!(session.active_cuts(), vec![(LpRow::new(2), c1)]);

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
    let mid_removed = session.compact_rows();
    assert_eq!(mid_removed, 1);
    assert_eq!(
        session.active_cuts(),
        vec![(LpRow::new(2), c1), (LpRow::new(3), c3)]
    );

    // Surviving c1 (x + y <= 2) and c3 (x <= 10) yield exact optimum -2.
    let out_mid = session.solve(&Execution::Inline, &mut ctrl)?;
    assert_eq!(out_mid.objective(), Some(&CertValue::from_i64(-2)));
    Ok(())
}

#[test]
fn mip_composability_batches_probes_and_overrides() -> TestResult {
    let (model, x, y) = root_model()?;
    let policy = Policy::new()
        .with_scaling(ScalingMode::Equilibrate)
        .with_method(Method::Dual);
    let mut session = Session::new(model, policy)?;
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());
    let mut ws = SimplexWorkspace::new();

    // solve_with_workspace + last_stats
    let out = session.solve_with_workspace(&Execution::Inline, &mut ws, &mut ctrl)?;
    assert!(matches!(out, LpOutcome::Optimal(_)));
    let stats = session.last_stats();
    assert_eq!(stats.engine, Some(ExecutedEngine::Dual));
    assert!(stats.work.get() > 0);

    // Batched add_rows + active_cuts + TableauView::row_source + O(cut_nnz) scaling
    let cut_a = [(x, 1_i64), (y, 1_i64)];
    let cut_b = [(x, 1_i64)];
    let ids = session.add_rows(&[
        CutRow {
            bounds: iv(None, Some(2))?,
            entries: &cut_a,
        },
        CutRow {
            bounds: iv(None, Some(10))?,
            entries: &cut_b,
        },
    ])?;
    let &[id0, id1] = ids.as_slice() else {
        panic!("expected 2 cut ids, got {ids:?}");
    };
    let out_cut = session.solve_with_workspace(&Execution::Inline, &mut ws, &mut ctrl)?;
    assert_eq!(out_cut.objective(), Some(&CertValue::from_i64(-2)));
    assert_eq!(
        session.active_cuts(),
        vec![(LpRow::new(2), id0), (LpRow::new(3), id1)]
    );
    let (x_pos, exact_row) = {
        let tv = session.tableau_view()?;
        assert_eq!(
            tv.row_source(LpRow::new(0)),
            Some(LpRowSource::Base(LpRow::new(0)))
        );
        assert_eq!(tv.row_source(LpRow::new(2)), Some(LpRowSource::Cut(id0)));
        assert_eq!(tv.row_source(LpRow::new(3)), Some(LpRowSource::Cut(id1)));

        // Exact tableau row extraction matches floating-point extract_tableau_row
        let x_pos = tv
            .basis_header()
            .iter()
            .find_map(|(pos, &col)| (col == Col::structural(x)).then_some(pos))
            .ok_or(Error::DimensionMismatch)?;
        let exact_row = tv.extract_exact_tableau_row(x_pos, &mut ctrl)?;
        (x_pos, exact_row)
    };
    assert!(!exact_row.is_empty());
    let fp_row = session.extract_tableau_row(x_pos, &mut ctrl)?;
    let tol = CertValue::from_i64(1)
        .checked_div(&CertValue::from_i64(1_000_000))
        .ok_or(Error::ExactOverflow)?;
    for (col, exact_val) in &exact_row {
        let fp_val = fp_row
            .iter()
            .find_map(|&(c, v)| (c == *col).then_some(v))
            .ok_or(Error::DimensionMismatch)?;
        if let Some(fp_exact) =
            milp_exact::value::Value::from_f64(fp_val).map(CertValue::from_value)
        {
            let diff = exact_val
                .checked_sub(&fp_exact)
                .ok_or(Error::ExactOverflow)?;
            let abs_diff = if diff < CertValue::from_i64(0) {
                diff.checked_neg().ok_or(Error::ExactOverflow)?
            } else {
                diff
            };
            assert!(abs_diff < tol, "exact={exact_val:?}, fp={fp_val}");
        }
    }

    // Reusable ProbeScratch + probe_dual_bound + probe_dual_exact
    let snap = session.basis_snapshot()?;
    let mark = session.mark();
    let mut pscratch = ProbeScratch::new();
    assert!(session.tighten_col(x, BoundSide::Upper, Endpoint::Finite(1))?);
    let fast_probe = session.probe_dual_bound(&mut pscratch, &mut ctrl)?;
    match fast_probe {
        ProbeBound::DualBound(b) => assert!((b.get() - (-2.0)).abs() < 1e-5, "b={b:?}"),
        other @ (ProbeBound::Infeasible | ProbeBound::DualInfeasible | ProbeBound::Stopped(_)) => {
            panic!("expected DualBound, got {other:?}")
        }
    }
    assert_eq!(session.basis_snapshot()?, snap);
    let exact_probe = session.probe_dual_exact(&mut pscratch, &mut ctrl)?;
    assert_eq!(exact_probe.objective(), Some(&CertValue::from_i64(-2)));
    assert_eq!(session.basis_snapshot()?, snap);
    session.undo(mark);

    // Batched deactivate_rows
    assert_eq!(session.deactivate_rows(&ids)?, 2);
    assert_eq!(session.active_cut_count(), 0);
    let out_restored = session.solve(&Execution::Inline, &mut ctrl)?;
    let root_obj = CertValue::from_i64(-8)
        .checked_div(&CertValue::from_i64(3))
        .ok_or(Error::ExactOverflow)?;
    assert_eq!(out_restored.objective(), Some(&root_obj));

    // Objective override and clear
    session.set_objective_override(&[0, -1])?;
    let out_ov = session.solve(&Execution::Inline, &mut ctrl)?;
    assert_eq!(out_ov.objective(), Some(&CertValue::from_i64(-2)));
    session.clear_objective_override();
    let out_back = session.solve(&Execution::Inline, &mut ctrl)?;
    assert_eq!(out_back.objective(), Some(&root_obj));
    Ok(())
}

#[cfg(feature = "bigint")]
#[test]
fn bigint_proof_bridge_conversions() -> TestResult {
    use milp_core::coord::{OrigCol, OrigRow};
    use milp_core::domain::VarKind;
    use milp_core::problem::{Builder, Column, Constraint, ConstraintKind, Objective};
    use milp_core::row_origin::RowRef;
    use milp_exact::Rational;

    let make_prob = |cols: &[Interval<i64>],
                     rows: &[(ConstraintKind, Vec<(OrigCol, i64)>)],
                     costs: Vec<(OrigCol, i64)>|
     -> TestResult<milp_core::problem::Problem> {
        let mut pb = Builder::new("bridge");
        for (i, &bounds) in cols.iter().enumerate() {
            pb.add_col(Column {
                name: format!("x{i}"),
                kind: VarKind::Continuous,
                bounds,
            })?;
        }
        for (i, (kind, terms)) in rows.iter().enumerate() {
            pb.add_row(Constraint {
                name: format!("r{i}"),
                origin: RowRef::Original(OrigRow::new(u32::try_from(i)?)),
                kind: *kind,
                terms: terms.clone(),
            })?;
        }
        pb.add_objective(Objective {
            name: "obj".to_owned(),
            sense: ObjSense::Minimize,
            offset: Rational::from(0_i64),
            terms: costs,
        })?;
        Ok(pb.build()?)
    };

    let policy = Policy::new()
        .with_scaling(ScalingMode::Equilibrate)
        .with_method(Method::Dual);
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());

    let (model, _, _) = root_model()?;
    let problem = make_prob(
        &[iv(Some(0), None)?, iv(Some(0), None)?],
        &[
            (
                ConstraintKind::Le(4),
                vec![(OrigCol::new(0), 2), (OrigCol::new(1), 1)],
            ),
            (
                ConstraintKind::Le(4),
                vec![(OrigCol::new(0), 1), (OrigCol::new(1), 2)],
            ),
        ],
        vec![(OrigCol::new(0), -1), (OrigCol::new(1), -1)],
    )?;
    let opt_out = milp_lp::solve(&model, &policy, &Execution::Inline, &mut ctrl)?;
    if let LpOutcome::Optimal(cert) = opt_out {
        let db = cert
            .to_core_dual_bound(0, ObjSense::Minimize, |r| Some(OrigRow::new(r.get())))?
            .expect("mapped dual bound");
        assert_eq!(db.verify(&problem)?, db.bound().clone());
    } else {
        panic!("expected Optimal");
    }

    let mut inf_b = Model::builder().with_sense(ObjSense::Minimize);
    let ix = inf_b.add_var(iv(Some(0), Some(1))?, 0)?;
    let _ = inf_b.add_row_with_entries(iv(Some(5), Some(6))?, &[(ix, 1)])?;
    let inf_model = inf_b.build()?;
    let inf_prob = make_prob(
        &[iv(Some(0), Some(1))?],
        &[(
            ConstraintKind::Range { lower: 5, upper: 6 },
            vec![(OrigCol::new(0), 1)],
        )],
        vec![],
    )?;
    let inf_out = milp_lp::solve(&inf_model, &policy, &Execution::Inline, &mut ctrl)?;
    let LpOutcome::Infeasible(fcert) = inf_out else {
        panic!("expected Infeasible, got {inf_out:?}");
    };
    let core_farkas = fcert
        .to_core_farkas(|r| Some(OrigRow::new(r.get())))?
        .expect("mapped farkas");
    assert!(core_farkas.verify(&inf_prob)?.is_positive());

    let mut unb_b = Model::builder().with_sense(ObjSense::Minimize);
    let ux = unb_b.add_var(iv(Some(0), None)?, -1)?;
    let _ = unb_b.add_row_with_entries(iv(Some(0), None)?, &[(ux, 1)])?;
    let unb_model = unb_b.build()?;
    let unb_prob = make_prob(
        &[iv(Some(0), None)?],
        &[(ConstraintKind::Ge(0), vec![(OrigCol::new(0), 1)])],
        vec![(OrigCol::new(0), -1)],
    )?;
    let unb_out = milp_lp::solve(&unb_model, &policy, &Execution::Inline, &mut ctrl)?;
    let LpOutcome::Unbounded(rcert) = unb_out else {
        panic!("expected Unbounded, got {unb_out:?}");
    };
    let core_ray = rcert
        .to_core_ray(|c| Some(OrigCol::new(c.get())))?
        .expect("mapped ray");
    assert!(core_ray.slope(&unb_prob, 0)?.is_negative());
    Ok(())
}
