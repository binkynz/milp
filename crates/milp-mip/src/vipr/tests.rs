//! Unit tests for VIPR proof recorder and exact leaf derivation.

use num_bigint::BigInt;
use num_rational::BigRational;

use milp_core::model::{builder, column, level, row};
use milp_core::{clock, exec, scale};
use milp_exact::number;
use milp_format::vipr as format_vipr;

use crate::config::{self, types};
use crate::node::store;
use crate::vipr;
use crate::vipr::{basis, dag, emit};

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
