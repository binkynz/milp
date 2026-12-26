//! Deterministic and SplitMix64-randomized DAG remap round-trip and cross-scope isolation tests.

use std::collections::BTreeMap;

use milp_core::space::{node as space_node, validity};
use milp_core::{clock, domain};
use milp_model::kernel::{cut, cut_proof};

use crate::basis::ProofSink as _;
use crate::{self as cert, basis, dag, emit, leaf, remap, stitch};

/// Local deterministic SplitMix64 generator (`milp-cert` has no dev-dependencies).
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = usize::try_from(self.next_u64() % u64::try_from(i + 1).expect("len"))
                .expect("index");
            slice.swap(i, j);
        }
    }
}

fn scope_can_read(
    reader: dag::StepScope,
    target: dag::StepScope,
    parents: &BTreeMap<space_node::NodeId, space_node::NodeId>,
) -> bool {
    match (reader, target) {
        (dag::StepScope::Global, dag::StepScope::Global)
        | (_, dag::StepScope::Global)
        | (dag::StepScope::Cutoff, dag::StepScope::Cutoff)
        | (dag::StepScope::Node(_), dag::StepScope::Cutoff) => true,
        (dag::StepScope::Global, _) | (dag::StepScope::Cutoff, dag::StepScope::Node(_)) => false,
        (dag::StepScope::Node(a), dag::StepScope::Node(b)) => {
            if a == b {
                return true;
            }
            let mut cur = a;
            for _ in 0..parents.len().saturating_add(1) {
                let Some(&p) = parents.get(&cur) else {
                    return false;
                };
                if p == b {
                    return true;
                }
                cur = p;
            }
            false
        }
    }
}

#[test]
fn remap_rejects_forward_local_ref_and_out_of_range_global_ref() {
    let (prob, _x0, _x1, _c0, lvl) = super::binary_cover_problem();
    let pol = super::vipr_policy();
    let r_id = cert::root_node_id();
    let spec =
        basis::ViprConstraintSpec::new(basis::ViprSense::AtMost, super::rat_i(1), Some(Vec::new()));

    // Self-reference (`Local(0)` inside step 0) must return CyclicProofDag.
    {
        let mut rec = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("rec");
        let frag = stitch::WorkerProofFragment {
            worker: clock::WorkerId::new(0),
            committed_len: rec.dag().committed_len().expect("len"),
            nodes: vec![stitch::FragStep {
                kind: stitch::FragStepKind::Linear {
                    constraint: spec.clone(),
                    terms: vec![(
                        stitch::FragStepRef::Local(stitch::LocalStepId(0)),
                        super::rat_i(1),
                    )],
                },
                scope: dag::StepScope::Global,
            }],
            tree_nodes: BTreeMap::new(),
        };
        assert_eq!(
            rec.stitch_fragments(vec![frag]),
            Err(cert::ViprError::CyclicProofDag)
        );
    }

    // Forward reference (`Local(1)` inside step 0) must return CyclicProofDag.
    {
        let mut rec = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("rec");
        let frag = stitch::WorkerProofFragment {
            worker: clock::WorkerId::new(0),
            committed_len: rec.dag().committed_len().expect("len"),
            nodes: vec![
                stitch::FragStep {
                    kind: stitch::FragStepKind::Linear {
                        constraint: spec.clone(),
                        terms: vec![(
                            stitch::FragStepRef::Local(stitch::LocalStepId(1)),
                            super::rat_i(1),
                        )],
                    },
                    scope: dag::StepScope::Global,
                },
                stitch::FragStep {
                    kind: stitch::FragStepKind::Assumption {
                        constraint: spec.clone(),
                        scope: dag::StepScope::Cutoff,
                    },
                    scope: dag::StepScope::Cutoff,
                },
            ],
            tree_nodes: BTreeMap::new(),
        };
        assert_eq!(
            rec.stitch_fragments(vec![frag]),
            Err(cert::ViprError::CyclicProofDag)
        );
    }

    // Out-of-range global ref (`id >= committed_len`) must return UnknownReference.
    {
        let mut rec = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("rec");
        let committed = rec.dag().committed_len().expect("len");
        let snap = rec
            .snapshot_for_nodes(&[(clock::WorkerId::new(0), Some(r_id))])
            .expect("snap");
        let mut fb = snap.start_builder(clock::WorkerId::new(0), Some(r_id));
        fb.push_linear(
            spec,
            vec![(
                stitch::FragStepRef::Global(basis::ProofStepId::new(committed)),
                super::rat_i(1),
            )],
        )
        .expect("push");
        assert_eq!(
            rec.stitch_fragments(vec![fb.finish()]),
            Err(cert::ViprError::UnknownReference)
        );
    }
}

#[test]
fn remap_scope_matrix_matches_dominance_lattice_on_three_level_tree() {
    let (prob, x0, x1, _c0, lvl) = super::binary_cover_problem();
    let pol = super::vipr_policy();
    let root = cert::root_node_id();
    let n1 = space_node::NodeId::new(0, 1);
    let n2 = space_node::NodeId::new(0, 2);
    let n3 = space_node::NodeId::new(1, 3);
    let n4 = space_node::NodeId::new(1, 4);
    let n5 = space_node::NodeId::new(1, 5);
    let n6 = space_node::NodeId::new(1, 6);

    let mut parents = BTreeMap::new();
    parents.insert(n1, root);
    parents.insert(n2, root);
    parents.insert(n3, n1);
    parents.insert(n4, n1);
    parents.insert(n5, n2);
    parents.insert(n6, n2);

    let mut rec = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("rec");
    let (cutoff_step, _) = rec
        .assume_gridded_cutoff(&super::core_rat(2, 1))
        .expect("cutoff")
        .expect("gridded");
    rec.record_branch(root, x0, 0, n1, n2).expect("b root");
    rec.record_branch(n1, x1, 0, n3, n4).expect("b n1");
    rec.record_branch(n2, x1, 0, n5, n6).expect("b n2");

    let step_for_node = |r: &cert::ViprRecorder, nid: space_node::NodeId| {
        let bounds = r.node_bounds(nid).expect("bounds");
        bounds
            .lower
            .iter()
            .chain(bounds.upper.iter())
            .filter_map(|e| e.as_ref().map(|ab| ab.step))
            .max()
            .expect("node asm step")
    };
    let global_step = basis::ProofStepId::new(0);
    let scoped_steps = [
        (dag::StepScope::Global, global_step),
        (dag::StepScope::Cutoff, cutoff_step),
        (dag::StepScope::Node(n1), step_for_node(&rec, n1)),
        (dag::StepScope::Node(n2), step_for_node(&rec, n2)),
        (dag::StepScope::Node(n3), step_for_node(&rec, n3)),
        (dag::StepScope::Node(n4), step_for_node(&rec, n4)),
        (dag::StepScope::Node(n5), step_for_node(&rec, n5)),
        (dag::StepScope::Node(n6), step_for_node(&rec, n6)),
    ];
    let reader_scopes = [
        (dag::StepScope::Global, root),
        (dag::StepScope::Cutoff, root),
        (dag::StepScope::Node(n1), n1),
        (dag::StepScope::Node(n2), n2),
        (dag::StepScope::Node(n3), n3),
        (dag::StepScope::Node(n4), n4),
        (dag::StepScope::Node(n5), n5),
        (dag::StepScope::Node(n6), n6),
    ];

    let spec =
        basis::ViprConstraintSpec::new(basis::ViprSense::AtMost, super::rat_i(1), Some(Vec::new()));
    let mut rng = SplitMix64::new(0x00C0_FFEE_5A11_7B9D);
    let mut pairs = Vec::with_capacity(reader_scopes.len() * scoped_steps.len());
    for &(r_scope, r_node) in &reader_scopes {
        for &(t_scope, t_step) in &scoped_steps {
            pairs.push((r_scope, r_node, t_scope, t_step));
        }
    }
    rng.shuffle(&mut pairs);

    for (r_scope, r_node, t_scope, t_step) in pairs {
        let mut trial = rec.clone();
        let snap = trial
            .snapshot_for_nodes(&[(clock::WorkerId::new(0), Some(r_node))])
            .expect("snap");
        // Build fragment directly to test step scope checking without mutating node bounds.
        let frag = stitch::WorkerProofFragment {
            worker: clock::WorkerId::new(0),
            committed_len: snap.committed_len(),
            nodes: vec![stitch::FragStep {
                kind: stitch::FragStepKind::Linear {
                    constraint: spec.clone(),
                    terms: vec![(stitch::FragStepRef::Global(t_step), super::rat_i(1))],
                },
                scope: r_scope,
            }],
            tree_nodes: BTreeMap::new(),
        };
        let expected_ok = scope_can_read(r_scope, t_scope, &parents);
        let got = trial.stitch_fragments(vec![frag]);
        assert_eq!(
            got.is_ok(),
            expected_ok,
            "scope mismatch for reader={r_scope:?} target={t_scope:?}: {got:?}"
        );
    }
}

#[test]
fn stitch_order_invariance_and_local_bound_claim_remap_round_trip() {
    let (prob, x0, x1, _c0, lvl) = super::binary_cover_problem();
    let pol = super::vipr_policy();
    let lp_pol = pol.lp_bridge;
    let root = cert::root_node_id();
    let n1 = space_node::NodeId::new(0, 1);
    let n2 = space_node::NodeId::new(0, 2);
    let n3 = space_node::NodeId::new(1, 3);
    let n4 = space_node::NodeId::new(1, 4);
    let n5 = space_node::NodeId::new(1, 5);
    let n6 = space_node::NodeId::new(1, 6);

    let run_shuffled = |seed: u64| -> Vec<u8> {
        let mut rng = SplitMix64::new(seed);
        let mut rec = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("rec");
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, pol.execution.family_weights());

        rec.record_branch(root, x0, 0, n1, n2).expect("b root");
        rec.record_branch(n1, x1, 0, n3, n4).expect("b n1");
        rec.record_branch(n2, x1, 0, n5, n6).expect("b n2");

        let workers = [
            (clock::WorkerId::new(0), n3),
            (clock::WorkerId::new(1), n4),
            (clock::WorkerId::new(2), n5),
            (clock::WorkerId::new(3), n6),
        ];
        let snap = rec
            .snapshot_for_nodes(&[
                (workers[0].0, Some(workers[0].1)),
                (workers[1].0, Some(workers[1].1)),
                (workers[2].0, Some(workers[2].1)),
                (workers[3].0, Some(workers[3].1)),
            ])
            .expect("snap");

        let mut frags = Vec::with_capacity(workers.len());
        for (wid, nid) in workers {
            let mut fb = snap.start_builder(wid, Some(nid));
            let claim = leaf::derive_exact_leaf_with_hint_into_fragment(
                &mut fb, &prob, nid, lvl, &lp_pol, None, &mut clk,
            )
            .expect("leaf");
            fb.set_leaf_claim(nid, claim).expect("set claim");
            frags.push(fb.finish());
        }
        rng.shuffle(&mut frags);

        let before_len = rec.dag().committed_len().expect("before");
        rec.stitch_fragments(frags).expect("stitch");
        let after_len = rec.dag().committed_len().expect("after");
        assert!(after_len > before_len);

        // Verify every leaf node now carries a globalized ProofStepId in [0, after_len)
        // whose recorded scope matches that leaf node.
        for &nid in &[n3, n4, n5, n6] {
            let tree_rec = rec.tree_nodes.get(&nid).expect("tree node");
            let claim = tree_rec.leaf_claim.as_ref().expect("claim");
            let step = claim.step();
            assert!(step.get() < after_len);
            if step.get() >= before_len {
                assert_eq!(rec.dag().step_scope(step), Some(dag::StepScope::Node(nid)));
            }
        }

        let inc_vals = [super::core_rat(1, 1), super::core_rat(0, 1)];
        let inc_obj = super::core_rat(1, 1);
        let emitted = rec
            .finish_and_emit(Some(&inc_vals), Some(&inc_obj), None)
            .expect("emit");
        assert!(emitted.proven);
        super::assert_vipr_accepted(&emitted.bytes);
        emitted.bytes
    };

    let baseline = run_shuffled(0x1111);
    for seed in [0x2222_u64, 0x3333, 0x4444, 0xABCD_EF01, 0xDEAD_BEEF] {
        assert_eq!(
            run_shuffled(seed),
            baseline,
            "stitched VIPR bytes varied under worker shuffle seed {seed:#x}"
        );
    }
}

#[test]
fn remap_handles_cyclic_parent_map_and_global_unsplit_cutoff_scope() {
    let (prob, _x0, _x1, _c0, lvl) = super::binary_cover_problem();
    let spec =
        basis::ViprConstraintSpec::new(basis::ViprSense::AtMost, super::rat_i(1), Some(Vec::new()));

    // Cyclic parent map in tree_nodes terminates cleanly and rejects unrelated scope access.
    let mut d = dag::ProofDag::from_problem(&prob, lvl).expect("dag");
    let a = space_node::NodeId::new(0, 10);
    let b = space_node::NodeId::new(0, 11);
    let asm_a = d
        .push_with_scope(
            basis::ProofNodeKind::Assumption {
                constraint: spec.clone(),
            },
            dag::StepScope::Node(a),
        )
        .expect("asm a");
    let empty_bounds = basis::NodeActiveBounds::from_dag(&d);
    let mut tree = BTreeMap::new();
    tree.insert(
        a,
        cert::BranchRecord {
            parent: Some(b),
            asm_step: Some(asm_a),
            children: None,
            leaf_claim: None,
            active_bounds: empty_bounds.clone(),
        },
    );
    tree.insert(
        b,
        cert::BranchRecord {
            parent: Some(a),
            asm_step: None,
            children: None,
            leaf_claim: None,
            active_bounds: empty_bounds,
        },
    );
    let c = space_node::NodeId::new(0, 12);
    let frag_cyc = stitch::WorkerProofFragment {
        worker: clock::WorkerId::new(0),
        committed_len: d.committed_len().expect("len"),
        nodes: vec![stitch::FragStep {
            kind: stitch::FragStepKind::Linear {
                constraint: spec.clone(),
                terms: vec![(stitch::FragStepRef::Global(asm_a), super::rat_i(1))],
            },
            scope: dag::StepScope::Node(c),
        }],
        tree_nodes: BTreeMap::new(),
    };
    assert!(matches!(
        remap::stitch_epoch_fragments_undo(&mut d, &mut tree, vec![frag_cyc]),
        Err(cert::ViprError::ConflictingTreeUpdate(_))
    ));

    // Global Unsplit rejects unverified Cutoff operands and accepts only verified complementary
    // integer-split discharges with zero leaking non-Global assumptions.
    let mut d2 = dag::ProofDag::from_problem(&prob, lvl).expect("dag2");
    let mut tree2 = BTreeMap::new();
    let cutoff_asm = d2
        .push_with_scope(
            basis::ProofNodeKind::Assumption {
                constraint: spec.clone(),
            },
            dag::StepScope::Cutoff,
        )
        .expect("cutoff asm");
    let split_le = d2
        .push_with_scope(
            basis::ProofNodeKind::Assumption {
                constraint: basis::ViprConstraintSpec::new(
                    basis::ViprSense::AtMost,
                    super::rat_i(0),
                    Some(vec![(0, super::rat_i(1))]),
                ),
            },
            dag::StepScope::Cutoff,
        )
        .expect("split le");
    let split_ge = d2
        .push_with_scope(
            basis::ProofNodeKind::Assumption {
                constraint: basis::ViprConstraintSpec::new(
                    basis::ViprSense::AtLeast,
                    super::rat_i(1),
                    Some(vec![(0, super::rat_i(1))]),
                ),
            },
            dag::StepScope::Cutoff,
        )
        .expect("split ge");
    let derived_le = d2
        .push_with_scope(
            basis::ProofNodeKind::Linear {
                constraint: spec.clone(),
                terms: vec![(split_le, super::rat_i(1))],
            },
            dag::StepScope::Cutoff,
        )
        .expect("derived le");
    let derived_ge = d2
        .push_with_scope(
            basis::ProofNodeKind::Linear {
                constraint: spec.clone(),
                terms: vec![(split_ge, super::rat_i(1))],
            },
            dag::StepScope::Cutoff,
        )
        .expect("derived ge");
    let leaking_le = d2
        .push_with_scope(
            basis::ProofNodeKind::Linear {
                constraint: spec.clone(),
                terms: vec![(split_le, super::rat_i(1)), (cutoff_asm, super::rat_i(1))],
            },
            dag::StepScope::Cutoff,
        )
        .expect("leaking le");
    let node_asm = d2
        .push_with_scope(
            basis::ProofNodeKind::Assumption {
                constraint: spec.clone(),
            },
            dag::StepScope::Node(a),
        )
        .expect("node asm");
    let committed = d2.committed_len().expect("len2");

    // Non-complementary Cutoff operands must be rejected as Global.
    let bad_non_comp = stitch::WorkerProofFragment {
        worker: clock::WorkerId::new(0),
        committed_len: committed,
        nodes: vec![stitch::FragStep {
            kind: stitch::FragStepKind::Unsplit {
                constraint: spec.clone(),
                first_derived: stitch::FragStepRef::Global(cutoff_asm),
                first_asm: stitch::FragStepRef::Global(cutoff_asm),
                second_derived: stitch::FragStepRef::Global(cutoff_asm),
                second_asm: stitch::FragStepRef::Global(cutoff_asm),
            },
            scope: dag::StepScope::Global,
        }],
        tree_nodes: BTreeMap::new(),
    };
    assert!(matches!(
        remap::stitch_epoch_fragments_undo(&mut d2, &mut tree2, vec![bad_non_comp]),
        Err(cert::ViprError::ConflictingTreeUpdate(_))
    ));

    // Complementary Cutoff assumptions with an undischarged Cutoff dependency must be rejected.
    let bad_leak = stitch::WorkerProofFragment {
        worker: clock::WorkerId::new(0),
        committed_len: committed,
        nodes: vec![stitch::FragStep {
            kind: stitch::FragStepKind::Unsplit {
                constraint: spec.clone(),
                first_derived: stitch::FragStepRef::Global(leaking_le),
                first_asm: stitch::FragStepRef::Global(split_le),
                second_derived: stitch::FragStepRef::Global(derived_ge),
                second_asm: stitch::FragStepRef::Global(split_ge),
            },
            scope: dag::StepScope::Global,
        }],
        tree_nodes: BTreeMap::new(),
    };
    assert!(matches!(
        remap::stitch_epoch_fragments_undo(&mut d2, &mut tree2, vec![bad_leak]),
        Err(cert::ViprError::ConflictingTreeUpdate(_))
    ));

    // Valid complementary Cutoff split discharging all non-Global assumptions is accepted.
    let ok_unsplit = stitch::WorkerProofFragment {
        worker: clock::WorkerId::new(0),
        committed_len: committed,
        nodes: vec![stitch::FragStep {
            kind: stitch::FragStepKind::Unsplit {
                constraint: spec.clone(),
                first_derived: stitch::FragStepRef::Global(derived_le),
                first_asm: stitch::FragStepRef::Global(split_le),
                second_derived: stitch::FragStepRef::Global(derived_ge),
                second_asm: stitch::FragStepRef::Global(split_ge),
            },
            scope: dag::StepScope::Global,
        }],
        tree_nodes: BTreeMap::new(),
    };
    remap::stitch_epoch_fragments_undo(&mut d2, &mut tree2, vec![ok_unsplit])
        .expect("global unsplit may discharge complementary cutoff assumptions");

    let bad_unsplit = stitch::WorkerProofFragment {
        worker: clock::WorkerId::new(0),
        committed_len: d2.committed_len().expect("len3"),
        nodes: vec![stitch::FragStep {
            kind: stitch::FragStepKind::Unsplit {
                constraint: spec,
                first_derived: stitch::FragStepRef::Global(node_asm),
                first_asm: stitch::FragStepRef::Global(node_asm),
                second_derived: stitch::FragStepRef::Global(cutoff_asm),
                second_asm: stitch::FragStepRef::Global(cutoff_asm),
            },
            scope: dag::StepScope::Global,
        }],
        tree_nodes: BTreeMap::new(),
    };
    assert!(matches!(
        remap::stitch_epoch_fragments_undo(&mut d2, &mut tree2, vec![bad_unsplit]),
        Err(cert::ViprError::ConflictingTreeUpdate(_))
    ));

    // Verify `emit` succeeds cleanly on a trivial fresh DAG with no stray steps.
    let d3 = dag::ProofDag::from_problem(&prob, lvl).expect("dag3");
    assert!(emit::emit_vipr_bytes(&d3, None, None, 1 << 16).is_ok());
}

#[test]
fn stitch_epoch_fragments_rolls_back_dag_and_tree_atomically_on_error() {
    let (prob, x0, _x1, _c0, lvl) = super::binary_cover_problem();
    let pol = super::vipr_policy();
    let root = cert::root_node_id();
    let n1 = space_node::NodeId::new(0, 1);
    let n2 = space_node::NodeId::new(0, 2);
    let n3 = space_node::NodeId::new(1, 3);
    let n4 = space_node::NodeId::new(1, 4);
    let n5 = space_node::NodeId::new(1, 5);
    let spec =
        basis::ViprConstraintSpec::new(basis::ViprSense::AtMost, super::rat_i(1), Some(Vec::new()));

    let mut rec = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("rec");
    rec.record_branch(root, x0, 0, n1, n2).expect("branch root");
    let before_dag_len = rec.dag().nodes().len();
    let before_live_bytes = rec.live_bytes();
    let before_open = rec.open_leaf_ids();

    // Case 1: append_fragment_steps fails on step 1 after pushing step 0.
    {
        let committed = rec.dag().committed_len().expect("len");
        let frag = stitch::WorkerProofFragment {
            worker: clock::WorkerId::new(0),
            committed_len: committed,
            nodes: vec![
                stitch::FragStep {
                    kind: stitch::FragStepKind::Assumption {
                        constraint: spec.clone(),
                        scope: dag::StepScope::Cutoff,
                    },
                    scope: dag::StepScope::Cutoff,
                },
                stitch::FragStep {
                    kind: stitch::FragStepKind::Linear {
                        constraint: spec.clone(),
                        terms: vec![(
                            stitch::FragStepRef::Global(basis::ProofStepId::new(committed)),
                            super::rat_i(1),
                        )],
                    },
                    scope: dag::StepScope::Global,
                },
            ],
            tree_nodes: BTreeMap::new(),
        };
        assert_eq!(
            rec.stitch_fragments(vec![frag]),
            Err(cert::ViprError::UnknownReference)
        );
        assert_eq!(rec.dag().nodes().len(), before_dag_len);
        assert_eq!(rec.live_bytes(), before_live_bytes);
        assert_eq!(rec.open_leaf_ids(), before_open);
    }

    // Case 2: fragment 0 succeeds completely, fragment 1 fails in merge_fragment_tree.
    {
        let snap = rec
            .snapshot_for_nodes(&[
                (clock::WorkerId::new(0), Some(n1)),
                (clock::WorkerId::new(1), Some(n2)),
            ])
            .expect("snap");

        let mut f0 = snap.start_builder(clock::WorkerId::new(0), Some(n1));
        f0.open_branch(n1, x0.slot(), 0, n3, n4)
            .expect("open n1 branch");

        let mut f1 = snap.start_builder(clock::WorkerId::new(1), Some(n2));
        f1.set_scope(dag::StepScope::Node(n2));
        let local_step = f1.push_assumption(spec).expect("local step");
        let mut f1_frag = f1.finish();
        // Insert a conflicting child claim targeting already-attached child n1.
        f1_frag.tree_nodes.insert(
            n5,
            stitch::FragBranchRecord {
                parent: Some(n2),
                asm_step: Some(local_step),
                children: Some([
                    (n1, milp_core::domain::Side::Upper),
                    (n5, milp_core::domain::Side::Lower),
                ]),
                leaf_claim: None,
                active_bounds: stitch::FragmentActiveBounds {
                    lower: vec![None; prob.columns().len()],
                    upper: vec![None; prob.columns().len()],
                },
            },
        );

        assert!(matches!(
            rec.stitch_fragments(vec![f0.finish(), f1_frag]),
            Err(cert::ViprError::ConflictingTreeUpdate(_))
        ));
        assert_eq!(rec.dag().nodes().len(), before_dag_len);
        assert_eq!(rec.live_bytes(), before_live_bytes);
        assert_eq!(rec.open_leaf_ids(), before_open);
        assert!(rec.node_bounds(n3).is_none());
        assert!(rec.node_bounds(n4).is_none());
        assert!(rec.node_bounds(n5).is_none());
    }
}

#[test]
fn merge_fragment_tree_rejects_cross_sibling_claim_and_bound_scopes() {
    let (prob, x0, _x1, _c0, lvl) = super::binary_cover_problem();
    let pol = super::vipr_policy();
    let root = cert::root_node_id();
    let n1 = space_node::NodeId::new(0, 1);
    let n2 = space_node::NodeId::new(0, 2);

    let mut rec = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("rec");
    rec.record_branch(root, x0, 0, n1, n2).expect("branch root");
    let before_dag_len = rec.dag().nodes().len();
    let before_live_bytes = rec.live_bytes();

    let n1_step = rec
        .node_bounds(n1)
        .and_then(|b| b.upper.get(x0.slot()))
        .and_then(|o| o.as_ref())
        .map(|ab| ab.step)
        .expect("n1 bound step");

    // 1. Cross-sibling leaf_claim: attach Node(n1) step as Node(n2)'s leaf_claim.
    {
        let snap = rec
            .snapshot_for_nodes(&[(clock::WorkerId::new(0), Some(n2))])
            .expect("snap");
        let mut fb = snap.start_builder(clock::WorkerId::new(0), Some(n2));
        fb.set_scope(dag::StepScope::Node(n2));
        let _local = fb
            .push_assumption(basis::ViprConstraintSpec::absurd())
            .expect("local");
        fb.set_leaf_claim(
            n2,
            stitch::FragProvedClaim::Absurd(stitch::FragStepRef::Global(n1_step)),
        )
        .expect("set claim");
        assert!(matches!(
            rec.stitch_fragments(vec![fb.finish()]),
            Err(cert::ViprError::ConflictingTreeUpdate(_))
        ));
        assert_eq!(rec.dag().nodes().len(), before_dag_len);
        assert_eq!(rec.live_bytes(), before_live_bytes);
        assert!(!rec.has_leaf_claim(n2));
    }

    // 2. Cross-sibling local leaf_claim derived in the same fragment under Node(n1).
    {
        let snap = rec
            .snapshot_for_nodes(&[(clock::WorkerId::new(0), Some(n2))])
            .expect("snap");
        let mut fb = snap.start_builder(clock::WorkerId::new(0), Some(n2));
        fb.set_scope(dag::StepScope::Node(n1));
        let local_n1 = fb
            .push_assumption(basis::ViprConstraintSpec::absurd())
            .expect("local n1");
        fb.set_leaf_claim(n2, stitch::FragProvedClaim::Absurd(local_n1))
            .expect("set claim");
        assert!(matches!(
            rec.stitch_fragments(vec![fb.finish()]),
            Err(cert::ViprError::ConflictingTreeUpdate(_))
        ));
        assert_eq!(rec.dag().nodes().len(), before_dag_len);
        assert_eq!(rec.live_bytes(), before_live_bytes);
        assert!(!rec.has_leaf_claim(n2));
    }

    // 3. Cross-sibling active_bounds entry referencing Node(n1)'s bound step on Node(n2).
    {
        let snap = rec
            .snapshot_for_nodes(&[(clock::WorkerId::new(0), Some(n2))])
            .expect("snap");
        let fb = snap.start_builder(clock::WorkerId::new(0), Some(n2));
        let mut frag = fb.finish();
        if let Some(node_rec) = frag.tree_nodes.get_mut(&n2)
            && let Some(slot) = node_rec.active_bounds.upper.get_mut(x0.slot())
        {
            *slot = Some((stitch::FragStepRef::Global(n1_step), super::rat_i(0)));
        }
        assert!(matches!(
            rec.stitch_fragments(vec![frag]),
            Err(cert::ViprError::ConflictingTreeUpdate(_))
        ));
        assert_eq!(rec.dag().nodes().len(), before_dag_len);
        assert_eq!(rec.live_bytes(), before_live_bytes);
    }

    // 4. Cross-sibling asm_step referencing Node(n1)'s bound step on Node(n2).
    {
        let snap = rec
            .snapshot_for_nodes(&[(clock::WorkerId::new(0), Some(n2))])
            .expect("snap");
        let mut frag = snap
            .start_builder(clock::WorkerId::new(0), Some(n2))
            .finish();
        if let Some(node_rec) = frag.tree_nodes.get_mut(&n2) {
            node_rec.asm_step = Some(stitch::FragStepRef::Global(n1_step));
        }
        assert!(matches!(
            rec.stitch_fragments(vec![frag]),
            Err(cert::ViprError::ConflictingTreeUpdate(_))
        ));
        assert_eq!(rec.dag().nodes().len(), before_dag_len);
        assert_eq!(rec.live_bytes(), before_live_bytes);
    }
}

#[test]
fn stitch_rejects_nested_non_complementary_cutoff_unsplit_under_global_unsplit() {
    let (prob, x0, _x1, _c0, lvl) = super::binary_cover_problem();
    let pol = super::vipr_policy();
    let mut rec = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("rec");
    let (cutoff_asm, _) = rec
        .assume_gridded_cutoff(&super::core_rat(2, 1))
        .expect("cutoff")
        .expect("gridded");
    let before_dag_len = rec.dag().nodes().len();
    let before_live_bytes = rec.live_bytes();

    let spec =
        basis::ViprConstraintSpec::new(basis::ViprSense::AtMost, super::rat_i(1), Some(Vec::new()));
    let split_le = basis::ViprConstraintSpec::new(
        basis::ViprSense::AtMost,
        super::rat_i(0),
        Some(vec![(x0.slot(), super::rat_i(1))]),
    );
    let split_ge = basis::ViprConstraintSpec::new(
        basis::ViprSense::AtLeast,
        super::rat_i(1),
        Some(vec![(x0.slot(), super::rat_i(1))]),
    );

    let snap = rec
        .snapshot_for_nodes(&[(clock::WorkerId::new(0), None)])
        .expect("snap");
    let mut fb = snap.start_builder(clock::WorkerId::new(0), None);
    fb.set_scope(dag::StepScope::Cutoff);
    let a_le = fb.push_assumption(split_le).expect("a_le");
    let a_ge = fb.push_assumption(split_ge).expect("a_ge");
    let cutoff_ref = stitch::FragStepRef::Global(cutoff_asm);
    let fake = fb
        .push_unsplit(spec.clone(), cutoff_ref, cutoff_ref, cutoff_ref, cutoff_ref)
        .expect("fake cutoff unsplit");
    fb.set_scope(dag::StepScope::Global);
    fb.push_unsplit(spec, fake, a_le, a_ge, a_ge)
        .expect("laundered global unsplit");

    assert!(matches!(
        rec.stitch_fragments(vec![fb.finish()]),
        Err(cert::ViprError::ConflictingTreeUpdate(_))
    ));
    assert_eq!(rec.dag().nodes().len(), before_dag_len);
    assert_eq!(rec.live_bytes(), before_live_bytes);
}

#[test]
fn remap_rejects_global_and_mismatched_assumption_scopes_and_defaults_safe() {
    let (prob, x0, x1, c0, lvl) = super::binary_cover_problem();
    let pol = super::vipr_policy();
    let root = cert::root_node_id();
    let n1 = space_node::NodeId::new(0, 1);
    let n2 = space_node::NodeId::new(0, 2);

    let mut rec = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("rec");
    rec.record_branch(root, x0, 0, n1, n2).expect("branch root");
    let committed = rec.dag().committed_len().expect("committed");

    // 1. start_builder defaults to Cutoff (when node_id is None) and Node(nid) (when Some).
    let snap = rec
        .snapshot_for_nodes(&[(clock::WorkerId::new(0), Some(n1))])
        .expect("snap");
    let mut fb_none = snap.start_builder(clock::WorkerId::new(0), None);
    let a_none = fb_none
        .push_assumption(basis::ViprConstraintSpec::absurd())
        .expect("a_none");
    let _l_none = fb_none
        .push_linear(
            basis::ViprConstraintSpec::absurd(),
            vec![(a_none, super::rat_i(1))],
        )
        .expect("l_none");
    let frag_none = fb_none.finish();
    assert_eq!(frag_none.nodes().len(), 2);
    assert!(matches!(
        frag_none.nodes().first().map(|s| s.scope),
        Some(dag::StepScope::Cutoff)
    ));
    rec.stitch_fragments(vec![frag_none])
        .expect("default Cutoff assumption stitches cleanly");
    let asm_id = basis::ProofStepId::new(committed);
    assert_eq!(rec.dag().step_scope(asm_id), Some(dag::StepScope::Cutoff));

    let mut fb_node = snap.start_builder(clock::WorkerId::new(0), Some(n1));
    fb_node
        .push_assumption(basis::ViprConstraintSpec::absurd())
        .expect("a_node");
    let frag_node = fb_node.finish();
    assert!(matches!(
        frag_node.nodes().first().map(|s| s.scope),
        Some(dag::StepScope::Node(id)) if id == n1
    ));

    // 2. Global-scoped FragStepKind::Assumption is rejected and rolled back.
    let committed_after = rec.dag().committed_len().expect("committed_after");
    let len_after_none = rec.dag().nodes().len();
    let bytes_after_none = rec.live_bytes();
    for (outer, inner) in [
        (dag::StepScope::Global, dag::StepScope::Global),
        (dag::StepScope::Cutoff, dag::StepScope::Global),
        (dag::StepScope::Cutoff, dag::StepScope::Node(n1)),
        (dag::StepScope::Node(n1), dag::StepScope::Node(n2)),
    ] {
        let bad_frag = stitch::WorkerProofFragment {
            worker: clock::WorkerId::new(0),
            committed_len: committed_after,
            nodes: vec![stitch::FragStep {
                kind: stitch::FragStepKind::Assumption {
                    constraint: basis::ViprConstraintSpec::absurd(),
                    scope: inner,
                },
                scope: outer,
            }],
            tree_nodes: BTreeMap::new(),
        };
        assert!(
            matches!(
                rec.stitch_fragments(vec![bad_frag]),
                Err(cert::ViprError::ConflictingTreeUpdate(_))
            ),
            "expected rejection for outer={outer:?} inner={inner:?}"
        );
        assert_eq!(rec.dag().nodes().len(), len_after_none);
        assert_eq!(rec.live_bytes(), bytes_after_none);
    }

    // 3. ProofDag::record_cut with StepScope::Global tags split assumptions and intermediate
    //    arm derivations that consume them as Cutoff, while discharging the final cut step back
    //    to Global; a subsequent Global Linear fragment step cannot reference an arm derivation.
    let rp = cut_proof::RowPremise::problem(c0, domain::Side::Lower, 1, 1);
    let x0_lo = cut_proof::ColumnPremise::new(x0, domain::Side::Lower, 0);
    let x1_lo = cut_proof::ColumnPremise::new(x1, domain::Side::Lower, 0);
    let arm0 = cut_proof::SplitArm::new(
        1,
        vec![
            (cut_proof::SplitPremise::Row(rp), 1),
            (cut_proof::SplitPremise::Assumed, 1),
            (cut_proof::SplitPremise::Column(x0_lo), 1),
        ],
    );
    let arm1 = cut_proof::SplitArm::new(
        1,
        vec![
            (cut_proof::SplitPremise::Assumed, 1),
            (cut_proof::SplitPremise::Column(x1_lo), 1),
        ],
    );
    let split_cut = cut::Cut::new(
        cut::SeparatorSlot::Mir,
        vec![(x0, -1), (x1, -1)],
        -1,
        cut_proof::CutProof::split(
            validity::ValidityGuard::from_authorized(prob.validity(), false),
            cut_proof::SplitProof::new(vec![(x0, 1)], 0, [arm0, arm1]),
        ),
    )
    .expect("split cut");
    let active = basis::NodeActiveBounds::from_dag(rec.dag());
    let pre_cut_len = rec.dag().nodes().len();
    let cut_step = rec
        .dag_mut()
        .record_cut(&split_cut, &active, dag::StepScope::Global)
        .expect("record split cut");
    assert_eq!(rec.dag().step_scope(cut_step), Some(dag::StepScope::Global));
    let mut saw_assumption = false;
    let mut arm_linear_steps = Vec::new();
    for idx in pre_cut_len..rec.dag().nodes().len() {
        let id = basis::ProofStepId::new(u32::try_from(idx).expect("idx"));
        match rec.dag().get(id).map(|n| &n.kind) {
            Some(basis::ProofNodeKind::Assumption { .. }) => {
                saw_assumption = true;
                assert_eq!(rec.dag().step_scope(id), Some(dag::StepScope::Cutoff));
            }
            Some(basis::ProofNodeKind::Linear { .. }) => {
                assert_eq!(rec.dag().step_scope(id), Some(dag::StepScope::Cutoff));
                arm_linear_steps.push(id);
            }
            _ => {}
        }
    }
    assert!(saw_assumption, "split cut must emit assumption steps");
    assert_eq!(
        arm_linear_steps.len(),
        2,
        "both split arms must emit Cutoff-scoped intermediate Linear steps"
    );

    let arm0_derived = arm_linear_steps.first().copied().expect("arm0_derived");
    let committed_after_cut = rec.dag().committed_len().expect("committed after cut");
    let pre_leak_len = rec.dag().nodes().len();
    let pre_leak_bytes = rec.live_bytes();
    let leak_frag = stitch::WorkerProofFragment {
        worker: clock::WorkerId::new(0),
        committed_len: committed_after_cut,
        nodes: vec![stitch::FragStep {
            kind: stitch::FragStepKind::Linear {
                constraint: basis::ViprConstraintSpec::absurd(),
                terms: vec![(stitch::FragStepRef::Global(arm0_derived), super::rat_i(1))],
            },
            scope: dag::StepScope::Global,
        }],
        tree_nodes: BTreeMap::new(),
    };
    assert!(matches!(
        rec.stitch_fragments(vec![leak_frag]),
        Err(cert::ViprError::ConflictingTreeUpdate(_))
    ));
    assert_eq!(rec.dag().nodes().len(), pre_leak_len);
    assert_eq!(rec.live_bytes(), pre_leak_bytes);

    // 4. DagScopedSink rejects Global Linear/Rounded referencing Node(_) and Global Unsplit over
    //    undischarged Cutoff assumptions.
    let mut d = dag::ProofDag::from_problem(&prob, lvl).expect("dag");
    let asm_a = d
        .push_with_scope(
            basis::ProofNodeKind::Assumption {
                constraint: basis::ViprConstraintSpec::new(
                    basis::ViprSense::AtMost,
                    super::rat_i(0),
                    Some(vec![(x0.slot(), super::rat_i(1))]),
                ),
            },
            dag::StepScope::Cutoff,
        )
        .expect("asm_a");
    let asm_b = d
        .push_with_scope(
            basis::ProofNodeKind::Assumption {
                constraint: basis::ViprConstraintSpec::new(
                    basis::ViprSense::AtLeast,
                    super::rat_i(1),
                    Some(vec![(x0.slot(), super::rat_i(1))]),
                ),
            },
            dag::StepScope::Cutoff,
        )
        .expect("asm_b");
    let asm_extra = d
        .push_with_scope(
            basis::ProofNodeKind::Assumption {
                constraint: basis::ViprConstraintSpec::new(
                    basis::ViprSense::AtMost,
                    super::rat_i(0),
                    Some(vec![(x1.slot(), super::rat_i(1))]),
                ),
            },
            dag::StepScope::Cutoff,
        )
        .expect("asm_extra");
    let undischarged_arm = d
        .push_with_scope(
            basis::ProofNodeKind::Linear {
                constraint: basis::ViprConstraintSpec::absurd(),
                terms: vec![(asm_a, super::rat_i(1)), (asm_extra, super::rat_i(1))],
            },
            dag::StepScope::Cutoff,
        )
        .expect("undischarged_arm");
    let node_local = d
        .push_with_scope(
            basis::ProofNodeKind::Assumption {
                constraint: basis::ViprConstraintSpec::absurd(),
            },
            dag::StepScope::Node(n1),
        )
        .expect("node_local");
    let mut g_sink = d.scoped_sink(dag::StepScope::Global);
    assert!(matches!(
        g_sink.push_linear(
            basis::ViprConstraintSpec::absurd(),
            vec![(node_local, super::rat_i(1))],
        ),
        Err(cert::ViprError::ConflictingTreeUpdate(_))
    ));
    assert!(matches!(
        g_sink.push_rounded(
            basis::ViprConstraintSpec::absurd(),
            vec![(node_local, super::rat_i(1))],
        ),
        Err(cert::ViprError::ConflictingTreeUpdate(_))
    ));
    assert!(matches!(
        g_sink.push_unsplit(
            basis::ViprConstraintSpec::absurd(),
            undischarged_arm,
            asm_a,
            asm_b,
            asm_b,
        ),
        Err(cert::ViprError::ConflictingTreeUpdate(_))
    ));
    let promoted_round = g_sink
        .push_rounded(
            basis::ViprConstraintSpec::absurd(),
            vec![(asm_a, super::rat_i(1))],
        )
        .expect("cutoff rounded step promoted");
    assert_eq!(d.step_scope(promoted_round), Some(dag::StepScope::Cutoff));
}

#[test]
fn remap_rejects_orphan_child_on_open_parent_and_root_reparent() {
    let (prob, x0, x1, _c0, lvl) = super::binary_cover_problem();
    let pol = super::vipr_policy();
    let root = cert::root_node_id();
    let n1 = space_node::NodeId::new(0, 1);
    let n2 = space_node::NodeId::new(0, 2);
    let n_fake = space_node::NodeId::new(1, 9);
    let n_missing = space_node::NodeId::new(9, 9);
    let spec =
        basis::ViprConstraintSpec::new(basis::ViprSense::AtMost, super::rat_i(1), Some(Vec::new()));
    let empty_bounds = stitch::FragmentActiveBounds {
        lower: vec![None; prob.columns().len()],
        upper: vec![None; prob.columns().len()],
    };

    let mut rec = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("rec");
    rec.record_branch(root, x0, 0, n1, n2).expect("branch root");
    let before_dag_len = rec.dag().nodes().len();
    let before_live_bytes = rec.live_bytes();
    let committed = rec.dag().committed_len().expect("committed");
    let n1_step = rec
        .node_bounds(n1)
        .and_then(|b| b.upper.get(x0.slot()))
        .and_then(|o| o.as_ref())
        .map(|ab| ab.step)
        .expect("n1 bound step");

    // 1. Orphan new node attaching to open unbranched parent n1 cannot inherit n1's scope.
    let orphan_frag = stitch::WorkerProofFragment {
        worker: clock::WorkerId::new(0),
        committed_len: committed,
        nodes: vec![stitch::FragStep {
            kind: stitch::FragStepKind::Linear {
                constraint: spec.clone(),
                terms: vec![(stitch::FragStepRef::Global(n1_step), super::rat_i(1))],
            },
            scope: dag::StepScope::Node(n_fake),
        }],
        tree_nodes: BTreeMap::from([(
            n_fake,
            stitch::FragBranchRecord {
                parent: Some(n1),
                asm_step: None,
                children: None,
                leaf_claim: None,
                active_bounds: empty_bounds.clone(),
            },
        )]),
    };
    assert!(matches!(
        rec.stitch_fragments(vec![orphan_frag]),
        Err(cert::ViprError::ConflictingTreeUpdate(_))
    ));
    assert_eq!(rec.dag().nodes().len(), before_dag_len);
    assert_eq!(rec.live_bytes(), before_live_bytes);
    assert!(rec.node_bounds(n_fake).is_none());

    // 2. Fragment cannot override root's None parent to inherit n1's scope.
    let root_reparent_frag = stitch::WorkerProofFragment {
        worker: clock::WorkerId::new(0),
        committed_len: committed,
        nodes: vec![stitch::FragStep {
            kind: stitch::FragStepKind::Linear {
                constraint: spec,
                terms: vec![(stitch::FragStepRef::Global(n1_step), super::rat_i(1))],
            },
            scope: dag::StepScope::Node(root),
        }],
        tree_nodes: BTreeMap::from([(
            root,
            stitch::FragBranchRecord {
                parent: Some(n1),
                asm_step: None,
                children: None,
                leaf_claim: None,
                active_bounds: empty_bounds.clone(),
            },
        )]),
    };
    assert!(matches!(
        rec.stitch_fragments(vec![root_reparent_frag]),
        Err(cert::ViprError::ConflictingTreeUpdate(_))
    ));
    assert_eq!(rec.dag().nodes().len(), before_dag_len);
    assert_eq!(rec.live_bytes(), before_live_bytes);

    // 3. New node referencing a nonexistent parent is rejected.
    let missing_parent_frag = stitch::WorkerProofFragment {
        worker: clock::WorkerId::new(0),
        committed_len: committed,
        nodes: Vec::new(),
        tree_nodes: BTreeMap::from([(
            n_fake,
            stitch::FragBranchRecord {
                parent: Some(n_missing),
                asm_step: None,
                children: None,
                leaf_claim: None,
                active_bounds: empty_bounds,
            },
        )]),
    };
    assert!(matches!(
        rec.stitch_fragments(vec![missing_parent_frag]),
        Err(cert::ViprError::ConflictingTreeUpdate(_))
    ));
    assert_eq!(rec.dag().nodes().len(), before_dag_len);
    assert!(rec.node_bounds(n_fake).is_none());

    // 4. Positive: branching an existing node whose new child NodeId sorts before parent succeeds.
    let high_parent = space_node::NodeId::new(2, 5);
    let high_sib = space_node::NodeId::new(2, 6);
    let low_child_a = space_node::NodeId::new(1, 1);
    let low_child_b = space_node::NodeId::new(1, 2);
    rec.record_branch(n1, x1, 0, high_parent, high_sib)
        .expect("branch n1");
    let snap = rec
        .snapshot_for_nodes(&[(clock::WorkerId::new(0), Some(high_parent))])
        .expect("snap");
    let mut fb = snap.start_builder(clock::WorkerId::new(0), Some(high_parent));
    fb.open_branch(high_parent, x0.slot(), 0, low_child_a, low_child_b)
        .expect("open branch with smaller child ids");
    rec.stitch_fragments(vec![fb.finish()])
        .expect("child ids sorting before parent must merge cleanly");
    assert!(rec.node_bounds(low_child_a).is_some());
    assert!(rec.node_bounds(low_child_b).is_some());
}

#[test]
fn remap_rejects_cyclic_new_fragment_parent_chain() {
    let (prob, _x0, _x1, _c0, lvl) = super::binary_cover_problem();
    let pol = super::vipr_policy();
    let a = space_node::NodeId::new(2, 1);
    let b = space_node::NodeId::new(2, 2);
    let c = space_node::NodeId::new(2, 3);
    let d = space_node::NodeId::new(2, 4);
    let empty_bounds = stitch::FragmentActiveBounds {
        lower: vec![None; prob.columns().len()],
        upper: vec![None; prob.columns().len()],
    };
    let spec =
        basis::ViprConstraintSpec::new(basis::ViprSense::AtMost, super::rat_i(1), Some(Vec::new()));

    let mut rec = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("rec");
    let before_dag_len = rec.dag().nodes().len();
    let before_live_bytes = rec.live_bytes();
    let before_open = rec.open_leaf_ids();
    let committed = rec.dag().committed_len().expect("committed");

    let cyclic_frag = stitch::WorkerProofFragment {
        worker: clock::WorkerId::new(0),
        committed_len: committed,
        nodes: vec![
            stitch::FragStep {
                kind: stitch::FragStepKind::Assumption {
                    constraint: spec.clone(),
                    scope: dag::StepScope::Node(a),
                },
                scope: dag::StepScope::Node(a),
            },
            stitch::FragStep {
                kind: stitch::FragStepKind::Linear {
                    constraint: spec,
                    terms: vec![(
                        stitch::FragStepRef::Local(stitch::LocalStepId(0)),
                        super::rat_i(1),
                    )],
                },
                scope: dag::StepScope::Node(b),
            },
        ],
        tree_nodes: BTreeMap::from([
            (
                a,
                stitch::FragBranchRecord {
                    parent: Some(b),
                    asm_step: None,
                    children: Some([(b, domain::Side::Upper), (c, domain::Side::Lower)]),
                    leaf_claim: None,
                    active_bounds: empty_bounds.clone(),
                },
            ),
            (
                b,
                stitch::FragBranchRecord {
                    parent: Some(a),
                    asm_step: None,
                    children: Some([(a, domain::Side::Upper), (d, domain::Side::Lower)]),
                    leaf_claim: None,
                    active_bounds: empty_bounds.clone(),
                },
            ),
            (
                c,
                stitch::FragBranchRecord {
                    parent: Some(a),
                    asm_step: None,
                    children: None,
                    leaf_claim: None,
                    active_bounds: empty_bounds.clone(),
                },
            ),
            (
                d,
                stitch::FragBranchRecord {
                    parent: Some(b),
                    asm_step: None,
                    children: None,
                    leaf_claim: None,
                    active_bounds: empty_bounds,
                },
            ),
        ]),
    };

    assert!(matches!(
        rec.stitch_fragments(vec![cyclic_frag]),
        Err(cert::ViprError::ConflictingTreeUpdate(
            "cyclic parent link in fragment"
        ))
    ));
    assert_eq!(rec.dag().nodes().len(), before_dag_len);
    assert_eq!(rec.live_bytes(), before_live_bytes);
    assert_eq!(rec.open_leaf_ids(), before_open);
    assert!(rec.node_bounds(a).is_none());
    assert!(rec.node_bounds(b).is_none());
    assert!(rec.node_bounds(c).is_none());
    assert!(rec.node_bounds(d).is_none());
}

#[test]
fn stitch_fragments_rolls_back_state_when_proof_cap_exceeded() {
    let (prob, x0, x1, _c0, lvl) = super::binary_cover_problem();
    let pol = super::vipr_policy();
    let root = cert::root_node_id();
    let n1 = space_node::NodeId::new(0, 1);
    let n2 = space_node::NodeId::new(0, 2);
    let n3 = space_node::NodeId::new(1, 3);
    let n4 = space_node::NodeId::new(1, 4);

    // Measure exact live bytes before and after stitching the epoch fragment.
    let mut probe = cert::ViprRecorder::new(&prob, lvl, &pol, 1 << 20).expect("probe");
    probe.record_branch(root, x0, 0, n1, n2).expect("branch");
    let pre_live = probe.live_bytes();
    let snap = probe
        .snapshot_for_nodes(&[(clock::WorkerId::new(0), Some(n1))])
        .expect("snap");
    let mut fb = snap.start_builder(clock::WorkerId::new(0), Some(n1));
    fb.open_branch(n1, x1.slot(), 0, n3, n4)
        .expect("open branch");
    let frag = fb.finish();
    probe
        .stitch_fragments(vec![frag.clone()])
        .expect("probe stitch");
    let post_live = probe.live_bytes();
    assert!(post_live > pre_live);

    // Build recorder whose cap fits the pre-stitch state but rejects the stitched epoch by 1 byte.
    let cap = post_live - 1;
    let mut rec = cert::ViprRecorder::new(&prob, lvl, &pol, cap).expect("rec");
    rec.record_branch(root, x0, 0, n1, n2).expect("branch");
    let before_dag_len = rec.dag().nodes().len();
    let before_live_bytes = rec.live_bytes();
    let before_accounted = rec.accounted_dag_len;
    let before_open = rec.open_leaf_ids();

    assert_eq!(
        rec.stitch_fragments(vec![frag]),
        Err(cert::ViprError::ProofCapExceeded { cap })
    );
    assert_eq!(rec.dag().nodes().len(), before_dag_len);
    assert_eq!(rec.live_bytes(), before_live_bytes);
    assert_eq!(rec.accounted_dag_len, before_accounted);
    assert_eq!(rec.open_leaf_ids(), before_open);
    assert!(rec.node_bounds(n3).is_none());
    assert!(rec.node_bounds(n4).is_none());
}
