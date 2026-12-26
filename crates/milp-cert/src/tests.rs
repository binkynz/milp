//! Unit tests for exact VIPR 1.0 proof DAG construction, soundness invariants, memory caps,
//! bounded basis dual solves, and fragment stitching.

use std::collections::BTreeMap;
use std::sync::Arc;

use milp_core::problem::{builder, column, constraint, objective, scalar};
use milp_core::space::{node as space_node, validity};
use milp_core::{clock, domain, raw, scale};
use milp_exact::number;
use milp_format::vipr as format_vipr;
use milp_model::kernel::{cut, cut_proof};
use milp_model::lp_bridge::basis as lp_basis;
use milp_model::policy;

use crate::{self as cert, basis, dag, derive, derive_cut, emit, leaf, stitch};

mod hardening;
mod remap_stitch;

fn vipr_policy() -> policy::MipPolicy {
    let mut pol = policy::MipPolicy::default();
    pol.cert.mode = policy::CertifiedMode::Vipr;
    pol.kernel.conflict_clauses = policy::Switch::Off;
    pol
}

fn rat_i(n: i64) -> num_rational::BigRational {
    num_rational::BigRational::from_integer(num_bigint::BigInt::from(n))
}

fn core_rat(n: i128, d: i128) -> number::Rational {
    number::Rational::new(n, d).unwrap_or_else(|_| number::Rational::from(0))
}

fn assert_vipr_accepted(bytes: &[u8]) {
    let text = String::from_utf8(bytes.to_vec()).expect("valid utf-8 vipr");
    let verdict = format_vipr::checker::Checker::new(&text).check();
    assert_eq!(
        verdict,
        format_vipr::checker::Verdict::Accepted,
        "VIPR checker rejected proof:\n{text}"
    );
}

/// Builds `min x0 + x1 s.t. x0 + x1 >= 1, x0, x1 in {0, 1}`.
fn binary_cover_problem() -> (
    milp_core::problem::Problem,
    column::Id,
    column::Id,
    constraint::Id,
    objective::LevelId,
) {
    let mut b = builder::Builder::new();
    let x0 = b
        .add_var(
            scalar::Bounds::between(0_i64, 1_i64).expect("bounds"),
            column::Integrality::Integer,
        )
        .expect("x0");
    let x1 = b
        .add_var(
            scalar::Bounds::between(0_i64, 1_i64).expect("bounds"),
            column::Integrality::Integer,
        )
        .expect("x1");
    let c0 = b
        .add_linear(
            vec![(x0, 1_i64), (x1, 1_i64)],
            scalar::LinearRange::ge(1_i64),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("c0");
    let lvl = b
        .add_level(
            objective::Sense::Minimize,
            vec![(x0, 1_i64), (x1, 1_i64)],
            0_i64,
            objective::HoldRule::Exact,
        )
        .expect("lvl");
    let prob = b.build().expect("build");
    (prob, x0, x1, c0, lvl)
}

/// Builds `min x0 + x1 s.t. x0 + x1 >= 2, x0 + x1 <= 1, x0, x1 in {0, 1}` (LP infeasible).
fn simple_infeasible_box_problem() -> (
    milp_core::problem::Problem,
    column::Id,
    constraint::Id,
    constraint::Id,
    objective::LevelId,
) {
    let mut b = builder::Builder::new();
    let x0 = b
        .add_var(
            scalar::Bounds::between(0_i64, 1_i64).expect("bounds"),
            column::Integrality::Integer,
        )
        .expect("x0");
    let x1 = b
        .add_var(
            scalar::Bounds::between(0_i64, 1_i64).expect("bounds"),
            column::Integrality::Integer,
        )
        .expect("x1");
    let c0 = b
        .add_linear(
            vec![(x0, 1_i64), (x1, 1_i64)],
            scalar::LinearRange::ge(2_i64),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("c0");
    let c1 = b
        .add_linear(
            vec![(x0, 1_i64), (x1, 1_i64)],
            scalar::LinearRange::le(1_i64),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .expect("c1");
    let lvl = b
        .add_level(
            objective::Sense::Minimize,
            vec![(x0, 1_i64), (x1, 1_i64)],
            0_i64,
            objective::HoldRule::Exact,
        )
        .expect("lvl");
    let prob = b.build().expect("build");
    (prob, x0, c0, c1, lvl)
}

fn global_combined_cut_proof(combined: cut_proof::CombinedProof) -> cut_proof::CutProof {
    cut_proof::CutProof::combined(validity::ValidityGuard::global(), combined)
}

#[test]
fn verify_prerequisites_checks_mode_conflict_clauses_and_scaling() {
    let mut pol = vipr_policy();
    assert_eq!(cert::verify_prerequisites(&pol, None, 1024), Ok(1024));
    assert_eq!(cert::verify_prerequisites(&pol, None, 0), Ok(1));

    let non_id = scale::Rescale::new(
        vec![core_rat(2, 1)],
        vec![scale::ObjectiveRescale::new(
            raw::RawSense::Minimize,
            core_rat(1, 1),
            core_rat(0, 1),
        )],
    );
    assert_eq!(
        cert::verify_prerequisites(&pol, Some(&non_id), 1024),
        Err(cert::ViprError::NonIdentityScaling)
    );

    pol.kernel.conflict_clauses = policy::Switch::On;
    assert_eq!(
        cert::verify_prerequisites(&pol, None, 1024),
        Err(cert::ViprError::ConflictClausesEnabled)
    );

    pol.cert.mode = policy::CertifiedMode::Off;
    assert_eq!(cert::verify_prerequisites(&pol, Some(&non_id), 1024), Ok(0));
}

#[test]
fn pick_row_axiom_selects_by_multiplier_sign() {
    let mut b = builder::Builder::new();
    let x0 = b
        .add_var(
            scalar::Bounds::between(0_i64, 10_i64).expect("bounds"),
            column::Integrality::Integer,
        )
        .expect("x0");
    let c0 = b
        .add_linear(
            vec![(x0, 1_i64)],
            scalar::LinearRange::between(2_i64, 8_i64).expect("range"),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("c0");
    let lvl = b
        .add_level(
            objective::Sense::Minimize,
            vec![(x0, 1_i64)],
            0_i64,
            objective::HoldRule::Exact,
        )
        .expect("lvl");
    let prob = b.build().expect("build");
    let d = dag::ProofDag::from_problem(&prob, lvl).expect("dag");

    let (_, lo_rhs) = d.basis().pick_row_axiom(c0.slot(), &rat_i(2)).expect("lo");
    assert_eq!(*lo_rhs, rat_i(2));
    let (_, hi_rhs) = d.basis().pick_row_axiom(c0.slot(), &rat_i(-3)).expect("hi");
    assert_eq!(*hi_rhs, rat_i(8));
}

#[test]
fn valid_branch_stitch_and_emit_passes_exact_checker() {
    let (prob, x0, x1, _c0, lvl) = binary_cover_problem();
    let pol = vipr_policy();
    let mut rec = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("recorder");
    let r_id = cert::root_node_id();
    let n_lo = space_node::NodeId::new(0, 1);
    let n_hi = space_node::NodeId::new(0, 2);

    rec.record_branch(r_id, x0, 0, n_lo, n_hi).expect("branch");
    let snap = rec
        .snapshot_for_nodes(&[
            (clock::WorkerId::new(0), Some(n_lo)),
            (clock::WorkerId::new(1), Some(n_hi)),
        ])
        .expect("snap");
    let lp_pol = pol.lp_bridge;
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, pol.execution.family_weights());

    let mut f0 = snap.start_builder(clock::WorkerId::new(0), Some(n_lo));
    let c0 = leaf::derive_exact_leaf_with_hint_into_fragment(
        &mut f0, &prob, n_lo, lvl, &lp_pol, None, &mut clk,
    )
    .expect("leaf0");
    f0.set_leaf_claim(n_lo, c0).expect("set claim 0");

    let mut f1 = snap.start_builder(clock::WorkerId::new(1), Some(n_hi));
    let c1 = leaf::derive_exact_leaf_with_hint_into_fragment(
        &mut f1, &prob, n_hi, lvl, &lp_pol, None, &mut clk,
    )
    .expect("leaf1");
    f1.set_leaf_claim(n_hi, c1).expect("set claim 1");

    rec.stitch_fragments(vec![f1.finish(), f0.finish()])
        .expect("stitch");

    let inc_vals = [core_rat(1, 1), core_rat(0, 1)];
    let inc_obj = core_rat(1, 1);
    let emitted = rec
        .finish_and_emit(Some(&inc_vals), Some(&inc_obj), None)
        .expect("emit");
    assert!(emitted.proven);
    assert_vipr_accepted(&emitted.bytes);
    let _ = x1;
}

#[test]
fn infeasible_farkas_and_crossed_bound_proofs_verify() {
    let (prob, x0, c0, c1, lvl) = simple_infeasible_box_problem();
    let pol = vipr_policy();
    let mut rec = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("recorder");
    let active = basis::NodeActiveBounds::from_dag(rec.dag());
    let claim = rec
        .dag_mut()
        .derive_farkas_leaf(
            &prob,
            &active,
            &[(c0, core_rat(1, 1)), (c1, core_rat(-1, 1))],
        )
        .expect("farkas");
    let emitted = rec.finish_and_emit(None, None, Some(&claim)).expect("emit");
    assert!(emitted.proven);
    assert_vipr_accepted(&emitted.bytes);

    // Crossed bounds: x0 >= 1 and x0 <= 0.
    let mut rec2 = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("recorder");
    let lo_asm = rec2
        .dag_mut()
        .assume_bound(x0, domain::Side::Lower, 1)
        .expect("lo asm");
    let hi_asm = rec2
        .dag_mut()
        .assume_bound(x0, domain::Side::Upper, 0)
        .expect("hi asm");
    let mut crossed = basis::NodeActiveBounds::from_dag(rec2.dag());
    crossed.tighten(x0.slot(), domain::Side::Lower, lo_asm, 1);
    crossed.tighten(x0.slot(), domain::Side::Upper, hi_asm, 0);
    let crossed_claim = rec2
        .dag_mut()
        .derive_crossed_bound_leaf(&crossed, x0.slot())
        .expect("crossed");
    assert!(matches!(crossed_claim, basis::ProvedClaim::Absurd(_)));

    // Unreachable row proof when x0 <= 0 makes x0 + x1 >= 2 (with x1 <= 1) impossible.
    let mut tightened = basis::NodeActiveBounds::from_dag(rec2.dag());
    tightened.tighten(x0.slot(), domain::Side::Upper, hi_asm, 0);
    let unreach = rec2
        .dag_mut()
        .derive_unreachable_row_leaf(&prob, &tightened, c0)
        .expect("unreachable row");
    assert!(matches!(unreach, basis::ProvedClaim::Absurd(_)));
}

#[test]
fn leaf_helpers_cache_basis_reuse_model_and_tag_scope_accurately() {
    let (prob, _x0, _x1, _c0, lvl) = binary_cover_problem();
    let pol = vipr_policy();
    let mut d = dag::ProofDag::from_problem(&prob, lvl).expect("dag");
    let active = basis::NodeActiveBounds::from_dag(&d);
    let cached_model = leaf::CachedLeafModel::from_problem(&prob).expect("cached model");
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, pol.execution.family_weights());

    // Without active cutoff premise, steps must be tagged Global and basis must be cached.
    let req = leaf::LeafDerivRequest {
        problem: &prob,
        active_level: lvl,
        lp_policy: &pol.lp_bridge,
        hint: None,
        cached_model: Some(&cached_model),
    };
    let claim = leaf::derive_exact_leaf_with_hint_cached_into_dag(&mut d, &active, &req, &mut clk)
        .expect("leaf");
    assert_eq!(d.step_scope(claim.step()), Some(dag::StepScope::Global));
    assert!(d.cached_basis().is_some());

    // With an active gridded cutoff premise, steps must be tagged Cutoff.
    d.assume_gridded_cutoff(&core_rat(2, 1))
        .expect("cutoff")
        .expect("gridded");
    let claim_cut = leaf::derive_exact_root_claim_cached_into_dag(
        &mut d,
        &prob,
        lvl,
        &pol.lp_bridge,
        None,
        Some(&cached_model),
        &mut clk,
    )
    .expect("root with cutoff");
    assert_eq!(d.step_scope(claim_cut.step()), Some(dag::StepScope::Cutoff));

    // Fresh DAG root claim using CachedLeafModel directly avoids rebuilding the model.
    assert_eq!(
        cached_model.kernel_model().columns().len(),
        prob.columns().len()
    );
    assert_eq!(
        cached_model.lowered_model().col_map.len(),
        prob.columns().len()
    );
    let mut fresh_dag = dag::ProofDag::from_problem(&prob, lvl).expect("fresh dag");
    let root_claim = leaf::derive_exact_root_claim_cached_into_dag(
        &mut fresh_dag,
        &prob,
        lvl,
        &pol.lp_bridge,
        None,
        Some(&cached_model),
        &mut clk,
    )
    .expect("cached root claim");
    assert_eq!(
        fresh_dag.step_scope(root_claim.step()),
        Some(dag::StepScope::Global)
    );
    assert!(fresh_dag.cached_basis().is_some());
    let bytes = emit::emit_vipr_bytes(&fresh_dag, Some(&root_claim), None, 1 << 20).expect("emit");
    assert_vipr_accepted(&bytes);
}

#[test]
fn proof_dag_record_cut_commits_scoped_step() {
    let (prob, x0, x1, c0, lvl) = binary_cover_problem();
    let mut d = dag::ProofDag::from_problem(&prob, lvl).expect("dag");
    let active = basis::NodeActiveBounds::from_dag(&d);

    let rp = cut_proof::RowPremise::problem(c0, domain::Side::Lower, 1, 1);
    let proof = global_combined_cut_proof(cut_proof::CombinedProof::new(
        vec![(rp, 1)],
        Vec::new(),
        1,
        cut_proof::RoundMode::Exact,
    ));
    let cut_obj = cut::Cut::new(
        cut::SeparatorSlot::Gomory,
        vec![(x0, -1), (x1, -1)],
        -1,
        proof,
    )
    .expect("cut");

    let step = d
        .record_cut(&cut_obj, &active, dag::StepScope::Global)
        .expect("record cut");
    assert_eq!(d.step_scope(step), Some(dag::StepScope::Global));
    assert!(matches!(
        d.get(step).map(|n| &n.kind),
        Some(basis::ProofNodeKind::Linear { .. })
    ));
}

#[test]
fn integer_disjunction_overflow_is_rejected() {
    let (prob, x0, _x1, _c0, lvl) = binary_cover_problem();
    let pol = vipr_policy();
    let mut d = dag::ProofDag::from_problem(&prob, lvl).expect("dag");
    let basis_arc = Arc::clone(d.basis());
    let active = basis::NodeActiveBounds::from_dag(&d);
    let empty_arm = cut_proof::SplitArm::new(1, vec![(cut_proof::SplitPremise::Assumed, 1)]);
    let err = derive_cut::derive_split_cut(
        &basis_arc,
        &active,
        &derive_cut::SplitCutSpec {
            origin_id: None,
            cut_terms: None,
            cut_upper: None,
            disjunction: &[(x0, 1)],
            floor: i128::MAX,
            arms: &[empty_arm.clone(), empty_arm],
        },
        &mut d,
    );
    assert_eq!(err, Err(cert::ViprError::CapacityOverflow));

    // FragmentBuilder::open_branch rejects i64::MAX overflow.
    let rec = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("recorder");
    let r_id = cert::root_node_id();
    let snap = rec
        .snapshot_for_nodes(&[(clock::WorkerId::new(0), Some(r_id))])
        .expect("snap");
    let mut frag = snap.start_builder(clock::WorkerId::new(0), Some(r_id));
    let n1 = space_node::NodeId::new(0, 1);
    let n2 = space_node::NodeId::new(0, 2);
    assert_eq!(
        frag.open_branch(r_id, x0.slot(), i64::MAX, n1, n2),
        Err(cert::ViprError::CapacityOverflow)
    );
}

#[test]
fn fragment_builder_rejects_invalid_branch_and_leaf_updates() {
    let (prob, x0, _x1, _c0, lvl) = binary_cover_problem();
    let pol = vipr_policy();
    let rec = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("recorder");
    let r_id = cert::root_node_id();
    let n1 = space_node::NodeId::new(0, 1);
    let n2 = space_node::NodeId::new(0, 2);
    let n3 = space_node::NodeId::new(0, 3);
    let snap = rec
        .snapshot_for_nodes(&[(clock::WorkerId::new(0), Some(r_id))])
        .expect("snap");

    // Duplicate and self-child branches are rejected.
    let mut frag = snap.start_builder(clock::WorkerId::new(0), Some(r_id));
    assert!(matches!(
        frag.open_branch(r_id, x0.slot(), 0, n1, n1),
        Err(cert::ViprError::ConflictingTreeUpdate(_))
    ));
    assert!(matches!(
        frag.open_branch(r_id, x0.slot(), 0, r_id, n2),
        Err(cert::ViprError::ConflictingTreeUpdate(_))
    ));
    assert!(matches!(
        frag.open_branch(r_id, x0.slot(), 0, n1, r_id),
        Err(cert::ViprError::ConflictingTreeUpdate(_))
    ));

    // Valid branch, then reject re-branching, existing child, and setting leaf claim on parent.
    frag.open_branch(r_id, x0.slot(), 0, n1, n2).expect("ok");
    assert!(matches!(
        frag.open_branch(r_id, x0.slot(), 0, n1, n3),
        Err(cert::ViprError::ConflictingTreeUpdate(_))
    ));
    assert!(matches!(
        frag.open_branch(r_id, x0.slot(), 0, n3, space_node::NodeId::new(0, 4)),
        Err(cert::ViprError::ConflictingTreeUpdate(_))
    ));
    let dummy_claim =
        stitch::FragProvedClaim::Absurd(stitch::FragStepRef::Global(basis::ProofStepId::new(0)));
    assert!(matches!(
        frag.set_leaf_claim(r_id, dummy_claim.clone()),
        Err(cert::ViprError::ConflictingTreeUpdate(_))
    ));

    // Setting a leaf claim twice or branching a closed leaf must fail.
    frag.set_leaf_claim(n1, dummy_claim.clone()).expect("leaf");
    assert!(matches!(
        frag.set_leaf_claim(n1, dummy_claim),
        Err(cert::ViprError::ConflictingTreeUpdate(_))
    ));
    assert!(matches!(
        frag.open_branch(n1, x0.slot(), 0, n3, space_node::NodeId::new(0, 4)),
        Err(cert::ViprError::ConflictingTreeUpdate(_))
    ));
}

#[test]
fn merge_fragment_tree_rejects_conflicts_with_accurate_error_variant() {
    let (prob, x0, _x1, _c0, lvl) = binary_cover_problem();
    let pol = vipr_policy();
    let r_id = cert::root_node_id();
    let n1 = space_node::NodeId::new(0, 1);
    let n2 = space_node::NodeId::new(0, 2);

    // 1. Duplicate worker fragment returns ConflictingTreeUpdate (not CyclicProofDag).
    {
        let mut rec = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("recorder");
        let snap = rec
            .snapshot_for_nodes(&[(clock::WorkerId::new(0), Some(r_id))])
            .expect("snap");
        let f_a = snap
            .start_builder(clock::WorkerId::new(0), Some(r_id))
            .finish();
        let f_b = snap
            .start_builder(clock::WorkerId::new(0), Some(r_id))
            .finish();
        assert!(matches!(
            rec.stitch_fragments(vec![f_a, f_b]),
            Err(cert::ViprError::ConflictingTreeUpdate(_))
        ));
    }

    // 2. Existing branched node + incoming leaf claim is rejected.
    {
        let mut rec = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("recorder");
        rec.record_branch(r_id, x0, 0, n1, n2).expect("branch");
        let snap = rec
            .snapshot_for_nodes(&[(clock::WorkerId::new(0), Some(r_id))])
            .expect("snap");
        let mut frag = snap.start_builder(clock::WorkerId::new(0), Some(r_id));
        frag.set_leaf_claim(
            r_id,
            stitch::FragProvedClaim::Absurd(stitch::FragStepRef::Global(basis::ProofStepId::new(
                0,
            ))),
        )
        .expect("local leaf");
        assert!(matches!(
            rec.stitch_fragments(vec![frag.finish()]),
            Err(cert::ViprError::ConflictingTreeUpdate(_))
        ));
    }

    // 3. Existing closed leaf + incoming branch children is rejected.
    {
        let mut rec = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("recorder");
        rec.record_leaf(r_id, basis::ProvedClaim::Absurd(basis::ProofStepId::new(0)))
            .expect("leaf");
        let snap = rec
            .snapshot_for_nodes(&[(clock::WorkerId::new(0), Some(r_id))])
            .expect("snap");
        let mut frag = snap.start_builder(clock::WorkerId::new(0), Some(r_id));
        frag.open_branch(r_id, x0.slot(), 0, n1, n2)
            .expect("local branch");
        assert!(matches!(
            rec.stitch_fragments(vec![frag.finish()]),
            Err(cert::ViprError::ConflictingTreeUpdate(_))
        ));
    }

    // 4. Conflicting active_bounds on an existing child node is rejected.
    {
        let mut rec = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("recorder");
        rec.record_branch(r_id, x0, 0, n1, n2).expect("branch");
        let snap = rec
            .snapshot_for_nodes(&[(clock::WorkerId::new(0), Some(r_id))])
            .expect("snap");
        // Build fragment with basis bounds for `n1` instead of tightened `x0 <= 0` bounds.
        let frag = snap
            .start_builder(clock::WorkerId::new(0), Some(n1))
            .finish();
        assert!(matches!(
            rec.stitch_fragments(vec![frag]),
            Err(cert::ViprError::ConflictingTreeUpdate(_))
        ));
    }
}

#[test]
fn split_cut_rejects_mismatched_column_premise_value() {
    let (prob, x0, _x1, _c0, lvl) = binary_cover_problem();
    let mut d = dag::ProofDag::from_problem(&prob, lvl).expect("dag");
    let basis_arc = Arc::clone(d.basis());
    let active = basis::NodeActiveBounds::from_dag(&d);

    // Column x0 has bounds [0, 1]; claiming upper bound 5 must fail instead of substituting 1.
    let bad_col = cut_proof::ColumnPremise::new(x0, domain::Side::Upper, 5);
    let arm0 = cut_proof::SplitArm::new(
        1,
        vec![
            (cut_proof::SplitPremise::Assumed, 1),
            (cut_proof::SplitPremise::Column(bad_col), 1),
        ],
    );
    let arm1 = cut_proof::SplitArm::new(1, vec![(cut_proof::SplitPremise::Assumed, 1)]);
    let err = derive_cut::derive_split_cut(
        &basis_arc,
        &active,
        &derive_cut::SplitCutSpec {
            origin_id: None,
            cut_terms: None,
            cut_upper: None,
            disjunction: &[(x0, 1)],
            floor: 0,
            arms: &[arm0, arm1],
        },
        &mut d,
    );
    assert_eq!(
        err,
        Err(cert::ViprError::MissingBoundAxiom { col: x0.slot() })
    );

    // Also test mismatched lower bound (-2 instead of 0).
    let bad_lo = cut_proof::ColumnPremise::new(x0, domain::Side::Lower, -2);
    let arm0_lo = cut_proof::SplitArm::new(
        1,
        vec![
            (cut_proof::SplitPremise::Assumed, 1),
            (cut_proof::SplitPremise::Column(bad_lo), 1),
        ],
    );
    let arm1_lo = cut_proof::SplitArm::new(1, vec![(cut_proof::SplitPremise::Assumed, 1)]);
    let err_lo = derive_cut::derive_split_cut(
        &basis_arc,
        &active,
        &derive_cut::SplitCutSpec {
            origin_id: None,
            cut_terms: None,
            cut_upper: None,
            disjunction: &[(x0, 1)],
            floor: 0,
            arms: &[arm0_lo, arm1_lo],
        },
        &mut d,
    );
    assert_eq!(
        err_lo,
        Err(cert::ViprError::MissingBoundAxiom { col: x0.slot() })
    );
}

#[test]
fn non_identity_proof_step_id_resolves_axiom_via_line_index() {
    let (prob, x0, x1, c0, lvl) = binary_cover_problem();
    let base_dag = dag::ProofDag::from_problem(&prob, lvl).expect("dag");
    let orig = base_dag.basis();

    // Shift every ProofStepId by +100 while keeping CON line_index unchanged (0..CON_COUNT).
    let shift = 100_u32;
    let remap_id = |id: basis::ProofStepId| basis::ProofStepId::new(id.get() + shift);
    let mut shifted_lines = BTreeMap::new();
    for (&id, &line_idx) in &orig.axioms.axiom_lines {
        shifted_lines.insert(remap_id(id), line_idx);
    }
    let shifted_basis = Arc::new(basis::ProblemBasis {
        header: orig.header.clone(),
        axioms: basis::ProblemAxioms {
            col_lower: orig
                .axioms
                .col_lower
                .iter()
                .map(|o| {
                    o.as_ref()
                        .map(|b| basis::ActiveBound::new(remap_id(b.step), b.value.clone()))
                })
                .collect(),
            col_upper: orig
                .axioms
                .col_upper
                .iter()
                .map(|o| {
                    o.as_ref()
                        .map(|b| basis::ActiveBound::new(remap_id(b.step), b.value.clone()))
                })
                .collect(),
            row_lower: orig
                .axioms
                .row_lower
                .iter()
                .map(|o| o.as_ref().map(|(s, r)| (remap_id(*s), r.clone())))
                .collect(),
            row_upper: orig
                .axioms
                .row_upper
                .iter()
                .map(|o| o.as_ref().map(|(s, r)| (remap_id(*s), r.clone())))
                .collect(),
            row_eq: orig
                .axioms
                .row_eq
                .iter()
                .map(|o| o.as_ref().map(|(s, r)| (remap_id(*s), r.clone())))
                .collect(),
            axiom_lines: shifted_lines,
        },
        objective: orig.objective.clone(),
    });
    let shifted_active = basis::NodeActiveBounds::from_basis(&shifted_basis);

    // Prepare a linear cut: -x0 - x1 <= -1 from c0 lower (x0 + x1 >= 1).
    let rp = cut_proof::RowPremise::problem(c0, domain::Side::Lower, 1, 1);
    let proof = global_combined_cut_proof(cut_proof::CombinedProof::new(
        vec![(rp, 1)],
        Vec::new(),
        1,
        cut_proof::RoundMode::Exact,
    ));
    let cut_obj = cut::Cut::new(
        cut::SeparatorSlot::Gomory,
        vec![(x0, -1), (x1, -1)],
        -1,
        proof,
    )
    .expect("cut");

    let mut sink_dag = dag::ProofDag::from_problem(&prob, lvl).expect("sink dag");
    let step = derive::derive_cut_with(&shifted_basis, &shifted_active, &cut_obj, &mut sink_dag)
        .expect("linear cut must resolve via axiom_lines");
    let node = sink_dag.get(step).expect("node");
    assert!(matches!(
        &node.kind,
        basis::ProofNodeKind::Linear { terms, .. }
            if terms.iter().any(|(dep, _)| dep.get() >= shift)
    ));

    // Also verify split cut resolves problem rows via axiom_lines with shifted ProofStepId.
    let arm0 = cut_proof::SplitArm::new(
        1,
        vec![
            (cut_proof::SplitPremise::Row(rp), 1),
            (cut_proof::SplitPremise::Assumed, 1),
        ],
    );
    let arm1 = cut_proof::SplitArm::new(1, vec![(cut_proof::SplitPremise::Row(rp), 1)]);
    // Both arms derive different terms unless matched; test row resolution with matching terms
    // using c0 on both arms (ignoring x0 assumption via weight 0 on arm0/arm1).
    let _ = arm0;
    let same_arm = cut_proof::SplitArm::new(1, vec![(cut_proof::SplitPremise::Row(rp), 1)]);
    let split_step = derive_cut::derive_split_cut(
        &shifted_basis,
        &shifted_active,
        &derive_cut::SplitCutSpec {
            origin_id: None,
            cut_terms: None,
            cut_upper: None,
            disjunction: &[(x0, 1)],
            floor: 0,
            arms: &[same_arm, arm1],
        },
        &mut sink_dag,
    )
    .expect("split cut must resolve via axiom_lines");
    assert!(matches!(
        sink_dag.get(split_step).map(|n| &n.kind),
        Some(basis::ProofNodeKind::Unsplit { .. })
    ));
}

#[test]
fn live_proof_cap_enforced_during_recording_and_emission() {
    let (prob, x0, _x1, _c0, lvl) = binary_cover_problem();
    let pol = vipr_policy();

    // Very small cap triggers ProofCapExceeded immediately on record_branch.
    let mut rec = cert::ViprRecorder::new(&prob, lvl, &pol, 100).expect("recorder");
    assert!(rec.live_bytes() > 0);
    let r_id = cert::root_node_id();
    let n1 = space_node::NodeId::new(0, 1);
    let n2 = space_node::NodeId::new(0, 2);
    assert_eq!(
        rec.record_branch(r_id, x0, 0, n1, n2),
        Err(cert::ViprError::ProofCapExceeded { cap: 100 })
    );

    // Single-pass CappedVec emitter enforces byte cap directly without double formatting.
    let d = dag::ProofDag::from_problem(&prob, lvl).expect("dag");
    assert_eq!(
        emit::emit_vipr_bytes(&d, None, None, 10),
        Err(cert::ViprError::ProofCapExceeded { cap: 10 })
    );
}

#[test]
fn bounded_basis_dual_solve_respects_step_limit_and_abort() {
    // Build a coupled 2x2 basis: min x0 + x1 s.t. x0 + x1 >= 1, x0 - x1 >= 0, x0, x1 in [0, 2].
    let mut b = builder::Builder::new();
    let x0 = b
        .add_var(
            scalar::Bounds::between(0_i64, 2_i64).expect("bounds"),
            column::Integrality::Integer,
        )
        .expect("x0");
    let x1 = b
        .add_var(
            scalar::Bounds::between(0_i64, 2_i64).expect("bounds"),
            column::Integrality::Integer,
        )
        .expect("x1");
    let c0 = b
        .add_linear(
            vec![(x0, 1_i64), (x1, 1_i64)],
            scalar::LinearRange::ge(1_i64),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("c0");
    let c1 = b
        .add_linear(
            vec![(x0, 1_i64), (x1, -1_i64)],
            scalar::LinearRange::ge(0_i64),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .expect("c1");
    let lvl = b
        .add_level(
            objective::Sense::Minimize,
            vec![(x0, 1_i64), (x1, 1_i64)],
            0_i64,
            objective::HoldRule::Exact,
        )
        .expect("lvl");
    let prob = b.build().expect("build");

    let mut d = dag::ProofDag::from_problem(&prob, lvl).expect("dag");
    let basis_arc = Arc::clone(d.basis());
    let active = basis::NodeActiveBounds::from_dag(&d);
    let partition = basis::BasisPartition::new(
        vec![lp_basis::BasisStatus::Basic, lp_basis::BasisStatus::Basic],
        vec![
            (c0, lp_basis::BasisStatus::Lower),
            (c1, lp_basis::BasisStatus::Lower),
        ],
    );

    // Step limit of 0 prevents Markowitz elimination on a coupled 2x2 basis and returns Ok(None).
    let zero_res = derive::try_derive_dual_bound_from_basis_bounded_with(
        &basis_arc, &prob, &active, &partition, 0, None, &mut d,
    )
    .expect("zero step limit");
    assert_eq!(zero_res, None);

    // Pre-cancelled abort token stops immediately and returns Ok(None).
    let abort = clock::CancelToken::new();
    abort.cancel();
    let abort_res = derive::try_derive_dual_bound_from_basis_bounded_with(
        &basis_arc,
        &prob,
        &active,
        &partition,
        1_000,
        Some(&abort),
        &mut d,
    )
    .expect("aborted");
    assert_eq!(abort_res, None);

    // Sufficient step limit derives exact objective lower bound c^T x >= 1.
    let ok_res = derive::try_derive_dual_bound_from_basis_bounded_with(
        &basis_arc, &prob, &active, &partition, 1_000, None, &mut d,
    )
    .expect("bounded solve")
    .expect("should solve 2x2 basis");
    assert_eq!(ok_res.1, rat_i(1));
}

#[test]
fn tree_update_conflicts_and_reparenting_are_rejected() {
    let (prob, x0, _x1, _c0, lvl) = binary_cover_problem();
    let pol = vipr_policy();
    let mut rec = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("recorder");
    let r_id = cert::root_node_id();
    let n1 = space_node::NodeId::new(0, 1);
    let n2 = space_node::NodeId::new(0, 2);
    let n3 = space_node::NodeId::new(0, 3);
    let missing = space_node::NodeId::new(0, 99);

    assert_eq!(
        rec.record_branch(r_id, x0, 0, n1, n1),
        Err(cert::ViprError::ConflictingTreeUpdate(
            "branch children must be distinct from each other and parent"
        ))
    );
    assert_eq!(
        rec.record_branch(missing, x0, 0, n1, n2),
        Err(cert::ViprError::UnknownReference)
    );
    rec.record_branch(r_id, x0, 0, n1, n2).expect("branch");
    assert_eq!(
        rec.record_branch(r_id, x0, 0, n3, space_node::NodeId::new(0, 4)),
        Err(cert::ViprError::ConflictingTreeUpdate(
            "parent node already has branch children or a leaf claim"
        ))
    );
    assert_eq!(
        rec.record_branch(n1, x0, 0, n2, n3),
        Err(cert::ViprError::ConflictingTreeUpdate(
            "branch child node already exists"
        ))
    );
    assert_eq!(
        rec.record_leaf(r_id, basis::ProvedClaim::Absurd(basis::ProofStepId::new(0))),
        Err(cert::ViprError::ConflictingTreeUpdate(
            "node already has branch children or a leaf claim"
        ))
    );
    assert_eq!(
        rec.record_leaf(
            missing,
            basis::ProvedClaim::Absurd(basis::ProofStepId::new(0))
        ),
        Err(cert::ViprError::UnknownReference)
    );

    // Fragment attempting to attach `n1` (already owned by `r_id`) as a child of `n2` must fail.
    let snap = rec
        .snapshot_for_nodes(&[(clock::WorkerId::new(0), Some(n2))])
        .expect("snap");
    let mut frag = snap.start_builder(clock::WorkerId::new(0), Some(n2));
    frag.open_branch(n2, x0.slot(), 0, n1, n3)
        .expect("open branch in fragment");
    assert!(matches!(
        rec.stitch_fragments(vec![frag.finish()]),
        Err(cert::ViprError::ConflictingTreeUpdate(_))
    ));
}

#[test]
fn stitch_fragments_matches_record_branch_byte_accounting() {
    let mut b = builder::Builder::new();
    let cols: Vec<_> = (0..64)
        .map(|_| {
            b.add_var(
                scalar::Bounds::between(0_i64, 1_i64).expect("bounds"),
                column::Integrality::Integer,
            )
            .expect("col")
        })
        .collect();
    let c0 = cols.first().copied().expect("col0");
    let lvl = b
        .add_level(
            objective::Sense::Minimize,
            vec![(c0, 1_i64)],
            0_i64,
            objective::HoldRule::Exact,
        )
        .expect("lvl");
    let prob = b.build().expect("build");
    let pol = vipr_policy();
    let r_id = cert::root_node_id();
    let n1 = space_node::NodeId::new(0, 1);
    let n2 = space_node::NodeId::new(0, 2);

    let mut rec_stitch = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("rec_stitch");
    let before_stitch = rec_stitch.live_bytes();
    let snap = rec_stitch
        .snapshot_for_nodes(&[(clock::WorkerId::new(0), Some(r_id))])
        .expect("snap");
    let mut frag = snap.start_builder(clock::WorkerId::new(0), Some(r_id));
    frag.open_branch(r_id, c0.slot(), 0, n1, n2)
        .expect("open branch");
    rec_stitch
        .stitch_fragments(vec![frag.finish()])
        .expect("stitch");
    let delta_stitch = rec_stitch.live_bytes().saturating_sub(before_stitch);

    let mut rec_direct = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("rec_direct");
    let before_direct = rec_direct.live_bytes();
    rec_direct
        .record_branch(r_id, c0, 0, n1, n2)
        .expect("record branch");
    let delta_direct = rec_direct.live_bytes().saturating_sub(before_direct);

    assert_eq!(delta_stitch, delta_direct);
}
