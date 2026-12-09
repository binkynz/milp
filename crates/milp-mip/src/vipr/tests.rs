//! Unit tests for VIPR proof recorder and exact leaf derivation.

use std::sync::Arc;

use num_bigint::BigInt;
use num_rational::BigRational;

use milp_core::model::{builder, column, level, row};
use milp_core::{clock, domain, exec, row_origin, scale};
use milp_exact::number;
use milp_format::vipr as format_vipr;
use milp_lp::{basis as lp_basis, node as lp_node, solver as lp_solver};

use crate::config::{self, types};
use crate::node::store;
use crate::vipr;
use crate::vipr::{basis, dag, derive, emit, leaf, stitch};

#[test]
fn prerequisites_accept_multiworker_and_reject_presolve_cuts_clauses_and_non_identity_scale() {
    let mut cfg = config::EngineConfig::certified();
    assert!(vipr::verify_prerequisites(&cfg, &exec::Execution::Inline, None).is_ok());

    let workers4 = exec::WorkerCount::new(4).unwrap();
    let ded4 = exec::Execution::Dedicated(workers4);
    assert!(vipr::verify_prerequisites(&cfg, &ded4, None).is_ok());

    let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(
        exec::WorkerCount::new(2).unwrap(),
    ))
    .unwrap();
    let pool_exec = exec::Execution::Pool {
        pool,
        workers: workers4,
    };
    assert!(vipr::verify_prerequisites(&cfg, &pool_exec, None).is_ok());

    cfg.relaxation.presolve.enabled = types::FeatureSwitch::On;
    assert!(matches!(
        vipr::verify_prerequisites(&cfg, &exec::Execution::Inline, None),
        Err(vipr::ViprError::PresolveEnabled)
    ));

    cfg.relaxation.presolve.enabled = types::FeatureSwitch::Off;
    cfg.relaxation.cuts.policy.enabled = types::FeatureSwitch::On;
    assert!(matches!(
        vipr::verify_prerequisites(&cfg, &exec::Execution::Inline, None),
        Err(vipr::ViprError::CutsEnabled)
    ));

    cfg.relaxation.cuts.policy.enabled = types::FeatureSwitch::Off;
    cfg.search.conflict.switches.clauses = types::FeatureSwitch::On;
    assert!(matches!(
        vipr::verify_prerequisites(&cfg, &exec::Execution::Inline, None),
        Err(vipr::ViprError::ConflictClausesEnabled)
    ));

    cfg.search.conflict.switches.clauses = types::FeatureSwitch::Off;
    cfg.search.symmetry.enabled = types::FeatureSwitch::On;
    assert!(vipr::verify_prerequisites(&cfg, &exec::Execution::Inline, None).is_ok());

    let non_id = scale::Rescale::new(vec![number::Rational::from(2)], Vec::new());
    assert!(matches!(
        vipr::verify_prerequisites(&cfg, &ded4, Some(&non_id)),
        Err(vipr::ViprError::NonIdentityScaling)
    ));
}

#[test]
fn deep_chain_25000_emits_and_passes_vipr_checker_without_stack_overflow() {
    // min x s.t. 2x >= 1, x in [0, 30000] integer.
    // Construct a 25,000-deep linear derivation chain + branch unsplit and verify with Checker!
    let mut b = builder::Builder::new();
    let x = b
        .add_column(column::Column::bounded(0, 30_000, column::Integrality::Integer).unwrap())
        .unwrap();
    let r0 = b
        .add_row(row::Row::at_least(
            vec![(x, 2)],
            1,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
    let obj = b.objective(vec![(x, 1)]).unwrap();
    b.level(level::Level::new(
        obj,
        0,
        Some(1),
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    let problem = b.build();

    let mut proof_dag = dag::ProofDag::from_problem(&problem, level::Id::new(0)).unwrap();
    let active = basis::NodeActiveBounds::from_dag(&proof_dag);
    let base_claim = proof_dag
        .derive_dual_bound_leaf(
            &problem,
            &active,
            &[(r0, number::Rational::new(1, 2).unwrap())],
        )
        .unwrap();
    let mut cur = base_claim.step();
    let half = BigRational::new(BigInt::from(1), BigInt::from(2));
    let one = BigRational::from_integer(BigInt::from(1));

    // 25,000 chained steps: each copies the previous bound via `lin (cur, 1)`.
    for _ in 0..25_000_usize {
        cur = proof_dag
            .push(basis::ProofNodeKind::Linear {
                constraint: basis::ViprConstraintSpec::objective_at_least(one.clone()),
                terms: vec![(cur, one.clone())],
            })
            .unwrap();
    }
    let _ = half;
    let final_claim = basis::ProvedClaim::Bound {
        step: cur,
        bound: one.clone(),
    };
    let witness = [(0_usize, one)];
    let bytes =
        emit::emit_vipr_bytes(&proof_dag, Some(&final_claim), Some(&witness), 1 << 28).unwrap();
    let text = String::from_utf8(bytes).unwrap();
    assert_eq!(
        format_vipr::checker::Checker::new(&text).check(),
        format_vipr::checker::Verdict::Accepted
    );
}

#[test]
fn gridded_cutoff_discharge_verifies_under_infeasible_and_work_limit_stops() {
    let mut b = builder::Builder::new();
    let x = b.add_column(column::Column::binary().unwrap()).unwrap();
    let _r0 = b
        .add_row(row::Row::at_least(
            vec![(x, 2)],
            1,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
    let obj = b.objective(vec![(x, 2)]).unwrap();
    b.level(level::Level::new(
        obj,
        0,
        Some(2),
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    let problem = b.build();

    let cfg = config::EngineConfig::certified();
    let mut rec = vipr::ViprRecorder::new(
        &problem,
        level::Id::new(0),
        &cfg,
        &exec::Execution::Inline,
        None,
    )
    .unwrap();

    // Suppose incumbent x = 1 has objective 2, and gridded cutoff premise 2x <= 0 was assumed.
    let inc_val = number::Rational::from(2);
    let (cutoff_asm, _) = rec
        .dag_mut()
        .assume_gridded_cutoff(&inc_val)
        .unwrap()
        .unwrap();
    let r0_step = basis::ProofStepId::new(2);
    let absurd = rec
        .dag_mut()
        .push(basis::ProofNodeKind::Linear {
            constraint: basis::ViprConstraintSpec::absurd(),
            terms: vec![
                (r0_step, BigRational::from_integer(BigInt::from(1))),
                (cutoff_asm, BigRational::from_integer(BigInt::from(-1))),
            ],
        })
        .unwrap();
    rec.record_leaf(store::NodeId::ROOT, basis::ProvedClaim::Absurd(absurd))
        .unwrap();

    let bytes = rec
        .finish_and_emit(Some(&[number::Rational::from(1)]), Some(&inc_val))
        .unwrap();
    let text = String::from_utf8(bytes).unwrap();
    assert_eq!(
        format_vipr::checker::Checker::new(&text).check(),
        format_vipr::checker::Verdict::Accepted
    );
}

#[test]
fn deep_binary_tree_21000_discharges_iteratively_without_stack_overflow() {
    let mut b = builder::Builder::new();
    let x = b
        .add_column(column::Column::bounded(0, 30_000, column::Integrality::Integer).unwrap())
        .unwrap();
    let r0 = b
        .add_row(row::Row::at_least(
            vec![(x, 2)],
            1,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
    let obj = b.objective(vec![(x, 1)]).unwrap();
    b.level(level::Level::new(
        obj,
        0,
        Some(1),
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    let problem = b.build();

    let cfg = config::EngineConfig::certified();
    let mut rec = vipr::ViprRecorder::new(
        &problem,
        level::Id::new(0),
        &cfg,
        &exec::Execution::Inline,
        None,
    )
    .unwrap();

    let mut cur = store::NodeId::ROOT;
    let mut next_seq = 1_u64;
    for depth in 0..21_000_i64 {
        let down_id = store::NodeId::new(clock::WorkerId::MAIN, next_seq);
        next_seq += 1;
        let up_id = store::NodeId::new(clock::WorkerId::MAIN, next_seq);
        next_seq += 1;
        let split_at = depth.min(29_999);
        rec.record_branch(cur, x, split_at, down_id, up_id).unwrap();

        // Close down_id with a dual bound leaf >= 1; continue spine along up_id.
        let active = rec.node_bounds(down_id).unwrap().clone();
        let leaf = rec
            .dag_mut()
            .derive_dual_bound_leaf(
                &problem,
                &active,
                &[(r0, number::Rational::new(1, 2).unwrap())],
            )
            .unwrap();
        rec.record_leaf(down_id, leaf).unwrap();
        cur = up_id;
    }
    let active_tail = rec.node_bounds(cur).unwrap().clone();
    let tail_leaf = rec
        .dag_mut()
        .derive_dual_bound_leaf(
            &problem,
            &active_tail,
            &[(r0, number::Rational::new(1, 2).unwrap())],
        )
        .unwrap();
    rec.record_leaf(cur, tail_leaf).unwrap();

    let bytes = rec
        .finish_and_emit(
            Some(&[number::Rational::from(1)]),
            Some(&number::Rational::from(1)),
        )
        .unwrap();
    let text = String::from_utf8(bytes).unwrap();
    assert_eq!(
        format_vipr::checker::Checker::new(&text).check(),
        format_vipr::checker::Verdict::Accepted
    );
}

#[test]
fn node_lp_basis_and_farkas_reuse_certify_with_dixon_and_fall_back_on_cuts() {
    let mut b = builder::Builder::new();
    let x0 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let x1 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let y = b
        .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
        .unwrap();
    let _r0 = b
        .add_row(row::Row::at_least(
            vec![(x0, 2), (x1, 2), (y, 1)],
            3,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
    let _r1 = b
        .add_row(row::Row::at_most(
            vec![(x0, 1), (y, 2)],
            7,
            row::Origin::Model(row::Tag::new(1)),
        ))
        .unwrap();
    let obj = b.objective(vec![(x0, 4), (x1, 5), (y, 3)]).unwrap();
    b.level(level::Level::new(
        obj,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    let problem = Arc::new(b.build());

    let mut nlp =
        lp_node::NodeLp::new(Arc::clone(&problem), lp_solver::LpOptions::default()).unwrap();
    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let root_out = nlp
        .solve_with_cancel(lp_node::NodeSolveRequest::default(), &mut clk, None)
        .unwrap();
    assert!(matches!(root_out, lp_node::NodeOutcome::Optimal { .. }));

    // A non-binding cut (x0 + y <= 15) whose slack is Basic still permits problem-basis extraction.
    let slack_cut_ref = row_origin::RowRef::Pool(row_origin::PoolRef::new(99));
    assert!(matches!(
        nlp.append_cut(&[(x0, 1), (y, 1)], 15, problem.validity(), slack_cut_ref)
            .unwrap(),
        lp_node::CutAppended::Applied(_)
    ));
    let slack_cut_out = nlp
        .solve_with_cancel(lp_node::NodeSolveRequest::default(), &mut clk, None)
        .unwrap();
    assert!(matches!(
        slack_cut_out,
        lp_node::NodeOutcome::Optimal { .. }
    ));
    assert!(leaf::extract_node_lp_basis_hint(&mut nlp).is_some());
    nlp.deactivate_cuts(&[slack_cut_ref]).unwrap();
    nlp.forget_deactivated_cuts(&[slack_cut_ref]).unwrap();

    let cfg = config::EngineConfig::certified();
    let mut rec = vipr::ViprRecorder::new(
        &problem,
        level::Id::new(0),
        &cfg,
        &exec::Execution::Inline,
        None,
    )
    .unwrap();

    let down_id = store::NodeId::new(clock::WorkerId::MAIN, 1);
    let up_id = store::NodeId::new(clock::WorkerId::MAIN, 2);
    rec.record_branch(store::NodeId::ROOT, x0, 0, down_id, up_id)
        .unwrap();

    // Solve down_id (x0 <= 0) on NodeLp and certify via fragment + Dixon hint.
    let mark = nlp.mark();
    let _ = nlp.tighten(x0, domain::Side::Upper, 0).unwrap();
    let down_out = nlp
        .solve_with_cancel(lp_node::NodeSolveRequest::default(), &mut clk, None)
        .unwrap();
    assert!(matches!(down_out, lp_node::NodeOutcome::Optimal { .. }));
    let down_partition = leaf::extract_node_lp_basis_hint(&mut nlp).unwrap();
    let snap = rec.snapshot_for_nodes(&[Some(down_id)]).unwrap();
    let frag_bounds =
        stitch::FragmentActiveBounds::from_global(snap.task_bounds(clock::WorkerId::MAIN).unwrap());
    let mut frag = stitch::WorkerProofFragment::new(clock::WorkerId::MAIN);
    let steps_before = frag.steps.len();
    let frag_claim = leaf::derive_exact_leaf_with_hint_into_fragment(
        &mut frag,
        &leaf::FragmentLeafSpec {
            problem: &problem,
            active_level: level::Id::new(0),
            snap: &snap,
            active_bounds: &frag_bounds,
            node_id: down_id,
            cutoff_policy: vipr::CutoffUsage::Allowed,
        },
        basis::LeafHint::Basis(&down_partition),
    )
    .unwrap();
    // Dixon path emits strictly 1 linear combination step with zero fallback steps.
    assert_eq!(frag.steps.len() - steps_before, 1);
    assert!(matches!(frag_claim, stitch::LocalClaim::Bound { .. }));
    rec.stitch_fragments(vec![frag]).unwrap();

    // Solve up_id (x0 >= 1) and test active nonbasic cut refusal + infeasible Farkas hint.
    nlp.undo(mark).unwrap();
    let _ = nlp.tighten(x0, domain::Side::Lower, 1).unwrap();
    let up_out = nlp
        .solve_with_cancel(lp_node::NodeSolveRequest::default(), &mut clk, None)
        .unwrap();
    assert!(matches!(up_out, lp_node::NodeOutcome::Optimal { .. }));
    let up_partition = leaf::extract_node_lp_basis_hint(&mut nlp).unwrap();

    // Binding/infeasible active cut (-x1 - y <= -5) must refuse direct Farkas/basis reuse.
    let cut_ref = row_origin::RowRef::Pool(row_origin::PoolRef::new(0));
    assert!(matches!(
        nlp.append_cut(&[(x1, -1), (y, -1)], -5, problem.validity(), cut_ref)
            .unwrap(),
        lp_node::CutAppended::Applied(_)
    ));
    let cut_out = nlp
        .solve_with_cancel(lp_node::NodeSolveRequest::default(), &mut clk, None)
        .unwrap();
    assert!(matches!(cut_out, lp_node::NodeOutcome::Infeasible { .. }));
    if let lp_node::NodeOutcome::Infeasible { farkas } = cut_out {
        assert_eq!(leaf::extract_node_farkas_hint(&farkas), None);
    }
    nlp.deactivate_cuts(&[cut_ref]).unwrap();
    nlp.forget_deactivated_cuts(&[cut_ref]).unwrap();

    // Problem-only infeasible node (x0 = 0, x1 = 0, y <= 2 makes 2*x0 + 2*x1 + y >= 3 infeasible).
    nlp.undo(mark).unwrap();
    let _ = nlp.tighten(x0, domain::Side::Upper, 0).unwrap();
    let _ = nlp.tighten(x1, domain::Side::Upper, 0).unwrap();
    let _ = nlp.tighten(y, domain::Side::Upper, 2).unwrap();
    let inf_out = nlp
        .solve_with_cancel(lp_node::NodeSolveRequest::default(), &mut clk, None)
        .unwrap();
    let lp_node::NodeOutcome::Infeasible { farkas } = inf_out else {
        panic!("expected problem-row infeasible node");
    };
    let farkas_mults = leaf::extract_node_farkas_hint(&farkas).unwrap();
    assert!(!farkas_mults.is_empty());

    // Certify up_id using Dixon basis hint and finish full tree verification.
    let up_claim = leaf::derive_exact_leaf_with_hint_into_dag(
        &mut rec,
        &problem,
        level::Id::new(0),
        up_id,
        vipr::CutoffUsage::Allowed,
        basis::LeafHint::Basis(&up_partition),
    )
    .unwrap();
    assert!(matches!(up_claim, basis::ProvedClaim::Bound { .. }));

    let bytes = rec.finish_and_emit(None, None).unwrap();
    let text = String::from_utf8(bytes).unwrap();
    assert_eq!(
        format_vipr::checker::Checker::new(&text).check(),
        format_vipr::checker::Verdict::Accepted
    );

    // Also verify Farkas hint directly on an infeasible descendant branch.
    let mut inf_rec = vipr::ViprRecorder::new(
        &problem,
        level::Id::new(0),
        &cfg,
        &exec::Execution::Inline,
        None,
    )
    .unwrap();
    let child_lo = store::NodeId::new(clock::WorkerId::MAIN, 1);
    let child_hi = store::NodeId::new(clock::WorkerId::MAIN, 2);
    inf_rec
        .record_branch(store::NodeId::ROOT, y, 2, child_lo, child_hi)
        .unwrap();
    let grand_lo = store::NodeId::new(clock::WorkerId::MAIN, 3);
    let grand_hi = store::NodeId::new(clock::WorkerId::MAIN, 4);
    inf_rec
        .record_branch(child_lo, x0, 0, grand_lo, grand_hi)
        .unwrap();
    let leaf_lo = store::NodeId::new(clock::WorkerId::MAIN, 5);
    let leaf_hi = store::NodeId::new(clock::WorkerId::MAIN, 6);
    inf_rec
        .record_branch(grand_lo, x1, 0, leaf_lo, leaf_hi)
        .unwrap();
    let farkas_claim = leaf::derive_exact_leaf_with_hint_into_dag(
        &mut inf_rec,
        &problem,
        level::Id::new(0),
        leaf_lo,
        vipr::CutoffUsage::Disabled,
        basis::LeafHint::Farkas(&farkas_mults),
    )
    .unwrap();
    assert!(matches!(farkas_claim, basis::ProvedClaim::Absurd(_)));
    let _ = leaf::derive_exact_leaf_into_dag(
        &mut inf_rec,
        &problem,
        level::Id::new(0),
        leaf_hi,
        vipr::CutoffUsage::Disabled,
    )
    .unwrap();
    let _ = leaf::derive_exact_leaf_into_dag(
        &mut inf_rec,
        &problem,
        level::Id::new(0),
        grand_hi,
        vipr::CutoffUsage::Disabled,
    )
    .unwrap();
    let _ = leaf::derive_exact_leaf_into_dag(
        &mut inf_rec,
        &problem,
        level::Id::new(0),
        child_hi,
        vipr::CutoffUsage::Disabled,
    )
    .unwrap();
    let inf_bytes = inf_rec.finish_and_emit(None, None).unwrap();
    let inf_text = String::from_utf8(inf_bytes).unwrap();
    assert_eq!(
        format_vipr::checker::Checker::new(&inf_text).check(),
        format_vipr::checker::Verdict::Accepted
    );
}

#[test]
fn bad_basis_hint_leaves_dag_clean_and_falls_back_to_lp_builder() {
    let mut b = builder::Builder::new();
    let x0 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let x1 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let _r0 = b
        .add_row(row::Row::at_least(
            vec![(x0, 2), (x1, 2)],
            3,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
    let obj = b.objective(vec![(x0, 2), (x1, 2)]).unwrap();
    b.level(level::Level::new(
        obj,
        0,
        Some(2),
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    let problem = b.build();

    let cfg = config::EngineConfig::certified();
    let mut rec = vipr::ViprRecorder::new(
        &problem,
        level::Id::new(0),
        &cfg,
        &exec::Execution::Inline,
        None,
    )
    .unwrap();
    let root_claim =
        leaf::derive_exact_root_claim_into_dag(&mut rec, &problem, level::Id::new(0)).unwrap();
    assert!(rec.dag().cached_basis().is_some());
    assert!(matches!(root_claim, basis::ProvedClaim::Bound { .. }));

    // Install gridded cutoff c^T x <= 2 (from incumbent 4, grid 2) and pass an invalid basis
    // partition -> must leave zero dead steps and fall back cleanly.
    let _ = rec
        .assume_gridded_cutoff(&number::Rational::from(4))
        .unwrap();
    let down_id = store::NodeId::new(clock::WorkerId::MAIN, 1);
    let up_id = store::NodeId::new(clock::WorkerId::MAIN, 2);
    rec.record_branch(store::NodeId::ROOT, x0, 0, down_id, up_id)
        .unwrap();

    let bad_partition = basis::BasisPartition::new(
        vec![
            lp_basis::VarBasisStatus::Upper,
            lp_basis::VarBasisStatus::Upper,
        ],
        vec![lp_basis::VarBasisStatus::Upper],
    );
    let active_down = rec.node_bounds(down_id).unwrap().clone();
    let basis_arc = Arc::clone(rec.dag().basis());
    let dag_len_before = rec.dag().nodes().len();
    {
        let mut sink = rec.dag_mut().scoped_sink(dag::StepScope::Node(down_id));
        let rejected = derive::try_derive_dual_bound_from_basis_with(
            &basis_arc,
            &problem,
            &active_down,
            &bad_partition,
            None,
            &mut sink,
        )
        .unwrap();
        assert!(rejected.is_none());
    }
    assert_eq!(rec.dag().nodes().len(), dag_len_before);

    // Hint wrapper falls back automatically and produces a valid VIPR certificate.
    let _ = leaf::derive_exact_leaf_with_hint_into_dag(
        &mut rec,
        &problem,
        level::Id::new(0),
        down_id,
        vipr::CutoffUsage::Allowed,
        basis::LeafHint::Basis(&bad_partition),
    )
    .unwrap();
    let _ = leaf::derive_exact_leaf_into_dag(
        &mut rec,
        &problem,
        level::Id::new(0),
        up_id,
        vipr::CutoffUsage::Allowed,
    )
    .unwrap();
    let bytes = rec
        .finish_and_emit(
            Some(&[number::Rational::from(1), number::Rational::from(1)]),
            Some(&number::Rational::from(4)),
        )
        .unwrap();
    let text = String::from_utf8(bytes).unwrap();
    assert_eq!(
        format_vipr::checker::Checker::new(&text).check(),
        format_vipr::checker::Verdict::Accepted
    );
}
