//! Deterministic and SplitMix64-randomized DAG remap round-trip and cross-scope isolation tests.

use std::collections::BTreeMap;

use milp_core::clock;
use milp_core::space::node as space_node;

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
                        scope: dag::StepScope::Global,
                    },
                    scope: dag::StepScope::Global,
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
        remap::stitch_epoch_fragments(&mut d, &mut tree, vec![frag_cyc]),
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
        remap::stitch_epoch_fragments(&mut d2, &mut tree2, vec![bad_non_comp]),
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
        remap::stitch_epoch_fragments(&mut d2, &mut tree2, vec![bad_leak]),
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
    remap::stitch_epoch_fragments(&mut d2, &mut tree2, vec![ok_unsplit])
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
        remap::stitch_epoch_fragments(&mut d2, &mut tree2, vec![bad_unsplit]),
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
                        scope: dag::StepScope::Global,
                    },
                    scope: dag::StepScope::Global,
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
