//! Unit tests for parallel proof fragment validation and remapping.

use num_bigint::BigInt;
use num_rational::BigRational;

use milp_core::model::{builder, column, level, problem, row};
use milp_core::{clock, exec};
use milp_exact::number;

use crate::config;
use crate::node::store;
use crate::vipr::{self, basis, stitch};

fn make_simple_binary_problem() -> (problem::MipProblem, column::Id) {
    let mut b = builder::Builder::new();
    let x = b.add_column(column::Column::binary().unwrap()).unwrap();
    let _r0 = b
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

    (b.build(), x)
}

fn make_recorder(problem: &problem::MipProblem) -> vipr::ViprRecorder {
    let cfg = config::EngineConfig::certified();
    vipr::ViprRecorder::new(
        problem,
        level::Id::new(0),
        &cfg,
        &exec::Execution::Inline,
        None,
    )
    .unwrap()
}

#[test]
fn stitch_rejects_global_step_referencing_node_local_or_cutoff_step() {
    let (problem, col) = make_simple_binary_problem();
    let mut rec = make_recorder(&problem);
    let cutoff_step = rec
        .assume_gridded_cutoff(&number::Rational::from(1))
        .unwrap()
        .unwrap()
        .0;

    // Global step referencing a prior-epoch Cutoff premise must be rejected.
    let mut frag_cutoff = stitch::WorkerProofFragment::new(clock::WorkerId::MAIN);
    let _ = frag_cutoff
        .push_step(
            stitch::StepOwner::Global,
            stitch::LocalNodeKind::Linear {
                constraint: basis::ViprConstraintSpec::objective_at_least(BigRational::from(
                    BigInt::from(0),
                )),
                terms: vec![(
                    stitch::StepRef::Global(cutoff_step),
                    BigRational::from(BigInt::from(1)),
                )],
            },
        )
        .unwrap();
    assert!(matches!(
        rec.stitch_fragments(vec![frag_cutoff]),
        Err(vipr::ViprError::UnknownReference)
    ));

    // Global step referencing a same-fragment Node-owned step must be rejected.
    let mut frag_local = stitch::WorkerProofFragment::new(clock::WorkerId::MAIN);
    let down_id = store::NodeId::new(clock::WorkerId::MAIN, 1);
    let up_id = store::NodeId::new(clock::WorkerId::MAIN, 2);
    let (down_asm, _) = frag_local
        .record_branch(store::NodeId::ROOT, col, 0, down_id, up_id)
        .unwrap();
    let _ = frag_local
        .push_step(
            stitch::StepOwner::Global,
            stitch::LocalNodeKind::Linear {
                constraint: basis::ViprConstraintSpec::absurd(),
                terms: vec![(
                    stitch::StepRef::Local(down_asm),
                    BigRational::from(BigInt::from(1)),
                )],
            },
        )
        .unwrap();
    assert!(matches!(
        rec.stitch_fragments(vec![frag_local]),
        Err(vipr::ViprError::UnknownReference)
    ));
}

#[test]
fn stitch_rejects_cross_sibling_prior_epoch_refs_and_allows_ancestor_refs() {
    let (problem, col) = make_simple_binary_problem();
    let mut rec = make_recorder(&problem);
    let down_id = store::NodeId::new(clock::WorkerId::MAIN, 1);
    let up_id = store::NodeId::new(clock::WorkerId::MAIN, 2);
    let grand_down = store::NodeId::new(clock::WorkerId::MAIN, 3);
    let grand_up = store::NodeId::new(clock::WorkerId::MAIN, 4);

    // Epoch 1: branch root -> (down_id, up_id), and derive a step owned by down_id.
    let mut frag1 = stitch::WorkerProofFragment::new(clock::WorkerId::MAIN);
    let (down_asm, _) = frag1
        .record_branch(store::NodeId::ROOT, col, 0, down_id, up_id)
        .unwrap();
    let down_step_local = frag1
        .push_step(
            stitch::StepOwner::Node(down_id),
            stitch::LocalNodeKind::Linear {
                constraint: basis::ViprConstraintSpec::objective_at_least(BigRational::from(
                    BigInt::from(0),
                )),
                terms: vec![(
                    stitch::StepRef::Local(down_asm),
                    BigRational::from(BigInt::from(1)),
                )],
            },
        )
        .unwrap();
    rec.stitch_fragments(vec![frag1]).unwrap();
    let down_step_global = basis::ProofStepId::new(
        rec.dag().committed_len().unwrap() - 1, // step pushed just before epoch end
    );
    let _ = down_step_local;

    // Epoch 2a: sibling up_id referencing down_id's prior-epoch step must be rejected.
    let mut frag_sibling = stitch::WorkerProofFragment::new(clock::WorkerId::MAIN);
    let _ = frag_sibling
        .push_step(
            stitch::StepOwner::Node(up_id),
            stitch::LocalNodeKind::Linear {
                constraint: basis::ViprConstraintSpec::objective_at_least(BigRational::from(
                    BigInt::from(0),
                )),
                terms: vec![(
                    stitch::StepRef::Global(down_step_global),
                    BigRational::from(BigInt::from(1)),
                )],
            },
        )
        .unwrap();
    assert!(matches!(
        rec.stitch_fragments(vec![frag_sibling]),
        Err(vipr::ViprError::UnknownReference)
    ));

    // Epoch 2b: child of down_id referencing ancestor down_id's prior-epoch step is allowed.
    let mut frag_desc = stitch::WorkerProofFragment::new(clock::WorkerId::MAIN);
    let _ = frag_desc
        .record_branch(down_id, col, 0, grand_down, grand_up)
        .unwrap();
    let child_step = frag_desc
        .push_step(
            stitch::StepOwner::Node(grand_down),
            stitch::LocalNodeKind::Linear {
                constraint: basis::ViprConstraintSpec::objective_at_least(BigRational::from(
                    BigInt::from(0),
                )),
                terms: vec![(
                    stitch::StepRef::Global(down_step_global),
                    BigRational::from(BigInt::from(1)),
                )],
            },
        )
        .unwrap();
    frag_desc.record_leaf(
        grand_down,
        stitch::LocalClaim::Bound {
            step: stitch::StepRef::Local(child_step),
            bound: BigRational::from(BigInt::from(0)),
        },
    );
    assert!(rec.stitch_fragments(vec![frag_desc]).is_ok());
}

#[test]
fn stitch_rejects_malformed_branch_and_leaf_claim_events() {
    let (problem, col) = make_simple_binary_problem();
    let mut rec = make_recorder(&problem);
    let down_id = store::NodeId::new(clock::WorkerId::MAIN, 1);
    let up_id = store::NodeId::new(clock::WorkerId::MAIN, 2);

    // Orphaned assumption without a Branch event must fail.
    let mut frag_orphan_asm = stitch::WorkerProofFragment::new(clock::WorkerId::MAIN);
    let _ = frag_orphan_asm
        .push_step(
            stitch::StepOwner::Node(store::NodeId::ROOT),
            stitch::LocalNodeKind::Assumption {
                constraint: basis::ViprConstraintSpec::absurd(),
            },
        )
        .unwrap();
    assert!(matches!(
        rec.stitch_fragments(vec![frag_orphan_asm]),
        Err(vipr::ViprError::UnknownReference)
    ));

    // Branch with swapped assumption owners must fail.
    let mut frag_bad_branch = stitch::WorkerProofFragment::new(clock::WorkerId::MAIN);
    let s0 = frag_bad_branch
        .push_step(
            stitch::StepOwner::Node(up_id),
            stitch::LocalNodeKind::Assumption {
                constraint: basis::ViprConstraintSpec::new(
                    basis::ViprSense::AtMost,
                    BigRational::from(BigInt::from(0)),
                    Some(vec![(col.slot(), BigRational::from(BigInt::from(1)))]),
                ),
            },
        )
        .unwrap();
    let s1 = frag_bad_branch
        .push_step(
            stitch::StepOwner::Node(down_id),
            stitch::LocalNodeKind::Assumption {
                constraint: basis::ViprConstraintSpec::new(
                    basis::ViprSense::AtLeast,
                    BigRational::from(BigInt::from(1)),
                    Some(vec![(col.slot(), BigRational::from(BigInt::from(1)))]),
                ),
            },
        )
        .unwrap();
    frag_bad_branch.events.push(stitch::FragmentEvent::Branch {
        parent_id: store::NodeId::ROOT,
        col,
        below: 0,
        down_id,
        down_asm: s0,
        up_id,
        up_asm: s1,
    });
    assert!(matches!(
        rec.stitch_fragments(vec![frag_bad_branch]),
        Err(vipr::ViprError::UnknownReference)
    ));

    // Valid branch followed by LeafClaim referencing sibling's step must fail.
    let mut frag_bad_claim = stitch::WorkerProofFragment::new(clock::WorkerId::MAIN);
    let (down_asm, _) = frag_bad_claim
        .record_branch(store::NodeId::ROOT, col, 0, down_id, up_id)
        .unwrap();
    let down_derived = frag_bad_claim
        .push_step(
            stitch::StepOwner::Node(down_id),
            stitch::LocalNodeKind::Linear {
                constraint: basis::ViprConstraintSpec::absurd(),
                terms: vec![(
                    stitch::StepRef::Local(down_asm),
                    BigRational::from(BigInt::from(1)),
                )],
            },
        )
        .unwrap();
    frag_bad_claim.record_leaf(
        up_id,
        stitch::LocalClaim::Absurd(stitch::StepRef::Local(down_derived)),
    );
    assert!(matches!(
        rec.stitch_fragments(vec![frag_bad_claim]),
        Err(vipr::ViprError::UnknownReference)
    ));
}
