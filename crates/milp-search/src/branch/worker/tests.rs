//! Unit tests for the branch-and-bound worker execution loop and node diving.

use std::sync::Arc;

use milp_core::problem::{builder, constraint, objective};
use milp_core::space::node as space_node;
use milp_core::{clock, domain};
use milp_cuts::pool;
use milp_exact::number;
use milp_model::kernel::conflict;
use milp_model::policy;

use crate::branch::dive_runner::NodeDiveRunner;
use crate::branch::{state, store, test_helpers, trail, worker};

fn all_finite_bounds(tr: &trail::BranchTrail) -> Vec<(i64, i64)> {
    tr.kernel()
        .boxes()
        .iter()
        .map(|cb| {
            let lo = cb.lower.finite().unwrap_or(-domain::BOUND_LIMIT);
            let hi = cb.upper.finite().unwrap_or(domain::BOUND_LIMIT);
            (lo, hi)
        })
        .collect()
}

#[test]
fn plunge_side_follows_inference_only_after_an_incumbent_across_ladder() {
    use milp_core::problem::{column, metadata};

    use crate::branch::{self, select};

    let inc = number::Rational::from(1_i128);
    for n in [1_u32, 4, 16, 64] {
        let mut sel = select::ReliabilitySelector::new(u64::from(n));
        // Up branchings propagate fixings and down ones none, so the global history prefers
        // up for a column without history of its own.
        for i in 0..n {
            sel.record_branch_inferences(
                column::Id::new(i),
                branch::BranchDirection::Up,
                f64::from(n) * 2.0,
            );
            sel.record_branch_inferences(column::Id::new(i), branch::BranchDirection::Down, 0.0);
        }
        let col = column::Id::new(n);
        let cand = branch::BranchCandidate {
            col,
            lp_value: 0.25,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 0,
            inference_gain_ppm: 0,
            priority_class: metadata::PriorityClass::new(0),
        };
        assert_eq!(
            super::learning::plunge_direction(&sel, Some(&cand), col, None),
            branch::BranchDirection::Down,
            "n={n}: the pseudocost side rules before an incumbent"
        );
        assert_eq!(
            super::learning::plunge_direction(&sel, Some(&cand), col, Some(&inc)),
            branch::BranchDirection::Up,
            "n={n}: the inference side rules after one"
        );
    }
}

#[test]
fn worker_resolves_sb_forced_fixings_to_close_root_optimum() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    // 2 x0 + 2 x1 >= 3, min x0 + 2 x1: forcing x1>=1 and x0>=1 proves root integer optimum (1, 1) = 3.
    mb.add_linear_domain(
        vec![(x0, 2), (x1, 2)],
        domain::Range::AtLeast(3),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1), (x1, 2)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = Arc::new(mb.build().unwrap());
    let bundle = state::ProblemBundle::unreduced(prob).unwrap();
    let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
    let mip = policy::MipPolicy::default();
    let mut w = test_helpers::worker_from_context(&ctx, mip, clock::WorkerId::MAIN, 1, 0).unwrap();
    let mut clauses = conflict::ConflictStore::from_policy(&mip.kernel);
    let mut cpool = pool::CutPool::with_capacity(64);
    let root_id = space_node::NodeId::new(0, 0);
    let mut root = store::StoredNode::root(root_id, 0);
    let mut tables = worker::NodeStepTables {
        clauses: Some(&mut clauses),
        cut_pool: Some(&mut cpool),
        cancel: None,
    };
    let spec = worker::NodeRunSpec {
        ctx: &ctx,
        global_fixings: &[],
        incumbent_bound: None,
        incumbent_rank: None,
        held_limits: &[],
        topology: worker::ExecutionTopology::SingleWorker,
        tree_cuts_enabled: policy::Switch::Off,
        metrics: None,
        stop_sub_ticks: None,
    };
    let res = worker::run_node_step(&spec, &mut root, &mut w, &mut tables).unwrap();
    let expected_obj = number::Rational::from(3_i128);
    assert!(matches!(
        res.kind,
        worker::NodeStepKind::IntegralAccepted { ref incumbent, .. }
            if incumbent.candidate.active_value == expected_obj
    ));
}

#[test]
fn worker_pauses_cleanly_when_cancelled_during_strong_branching() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let x2 = mb.add_binary().unwrap();
    let x3 = mb.add_binary().unwrap();
    // Fractional LP relaxation (0.5, 0.5, ...) without triggering LP pruning so SB runs.
    mb.add_linear_domain(
        vec![(x0, 2), (x1, 2), (x2, 2), (x3, 2)],
        domain::Range::AtLeast(3),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = Arc::new(mb.build().unwrap());
    let bundle = state::ProblemBundle::unreduced(prob).unwrap();
    let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
    let mip = policy::MipPolicy::default();
    let mut w = test_helpers::worker_from_context(&ctx, mip, clock::WorkerId::MAIN, 1, 0).unwrap();
    let mut clauses = conflict::ConflictStore::from_policy(&mip.kernel);
    let mut cpool = pool::CutPool::with_capacity(64);
    let root_id = space_node::NodeId::new(0, 0);
    let mut root = store::StoredNode::root(root_id, 0);
    let cancelled = clock::CancelToken::new();
    cancelled.cancel();
    let mut tables = worker::NodeStepTables {
        clauses: Some(&mut clauses),
        cut_pool: Some(&mut cpool),
        cancel: Some(&cancelled),
    };
    let spec = worker::NodeRunSpec {
        ctx: &ctx,
        global_fixings: &[],
        incumbent_bound: None,
        incumbent_rank: None,
        held_limits: &[],
        topology: worker::ExecutionTopology::SingleWorker,
        tree_cuts_enabled: policy::Switch::Off,
        metrics: None,
        stop_sub_ticks: None,
    };
    let mut artifacts = super::step::StepArtifacts::default();
    let step_start = w.runtime.clock.spent_sub_ticks();
    let disp = super::optimal::handle_optimal_node(
        &spec,
        &mut root,
        &mut w,
        &mut tables,
        (
            1.5,
            Some(number::Rational::from(1_i128)),
            crate::branch::eval::LeafClosureProof::Proven,
            &[0.5, 0.5, 0.5, 0.0],
            None,
        ),
        (0, step_start),
        &mut artifacts,
    )
    .expect("cancelled strong branching pauses cleanly instead of erroring");
    assert!(matches!(
        disp,
        super::step::OptimalDisposition::Finished(kind)
            if matches!(*kind, worker::NodeStepKind::Paused { .. })
    ));
}

#[test]
fn incremental_lca_plunging_matches_fresh_depth_zero_boxes_and_avoids_replay() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let x2 = mb.add_binary().unwrap();
    let x3 = mb.add_binary().unwrap();
    let x4 = mb.add_binary().unwrap();
    let tag = constraint::Tag::new(0);
    // Chain of constraints forcing propagations down a plunge:
    // x0 + x1 <= 1, x1 + x2 == 1, 2 x0 + 2 x3 + 2 x4 >= 3
    mb.add_linear_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtMost(1),
        constraint::Origin::Model(tag),
    )
    .unwrap();
    mb.add_linear_domain(
        vec![(x1, 1), (x2, 1)],
        domain::Range::Equal(1),
        constraint::Origin::Model(tag),
    )
    .unwrap();
    mb.add_linear_domain(
        vec![(x0, 2), (x3, 2), (x4, 2)],
        domain::Range::AtLeast(3),
        constraint::Origin::Model(tag),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1), (x1, 2), (x2, 3), (x3, 4), (x4, 5)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = Arc::new(mb.build().unwrap());
    let bundle = state::ProblemBundle::unreduced(prob).unwrap();
    let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
    let mip = policy::MipPolicy::default();

    let mut inc_w =
        test_helpers::worker_from_context(&ctx, mip, clock::WorkerId::MAIN, 17, 0).unwrap();
    let mut inc_clauses = conflict::ConflictStore::from_policy(&mip.kernel);
    let mut inc_pool = pool::CutPool::with_capacity(64);

    let spec = worker::NodeRunSpec {
        ctx: &ctx,
        global_fixings: &[],
        incumbent_bound: None,
        incumbent_rank: None,
        held_limits: &[],
        topology: worker::ExecutionTopology::SingleWorker,
        tree_cuts_enabled: policy::Switch::Off,
        metrics: None,
        stop_sub_ticks: None,
    };

    let mut root = store::StoredNode::root(space_node::NodeId::new(0, 0), 0);
    let root_res = {
        let mut tables = worker::NodeStepTables {
            clauses: Some(&mut inc_clauses),
            cut_pool: Some(&mut inc_pool),
            cancel: None,
        };
        worker::run_node_step(&spec, &mut root, &mut inc_w, &mut tables).unwrap()
    };
    let worker::NodeStepKind::Branched {
        children: root_children,
        ..
    } = root_res.kind
    else {
        panic!("expected root branch");
    };
    assert_eq!(root_children.len(), 2);

    // Plunge down child 0, then jump to sibling child 1, verifying exact agreement on
    // propagated boxes and NodeStepKind against a fresh depth-0 worker at every step.
    let mut plunge_node = root_children.first().cloned().unwrap();
    let sibling_node = root_children.get(1).cloned().unwrap();

    let prop_before_child0 = inc_w
        .pending
        .metrics
        .phase_sub_ticks
        .get(milp_model::kernel::metrics::Phase::PropagationConflict.index())
        .copied()
        .unwrap_or(0);
    let child0_res = {
        let mut tables = worker::NodeStepTables {
            clauses: Some(&mut inc_clauses),
            cut_pool: Some(&mut inc_pool),
            cancel: None,
        };
        worker::run_node_step(&spec, &mut plunge_node, &mut inc_w, &mut tables).unwrap()
    };
    let prop_after_child0 = inc_w
        .pending
        .metrics
        .phase_sub_ticks
        .get(milp_model::kernel::metrics::Phase::PropagationConflict.index())
        .copied()
        .unwrap_or(0);
    let inc_child0_prop_ticks = prop_after_child0.saturating_sub(prop_before_child0);
    let inc_child0_boxes = all_finite_bounds(&inc_w.relaxation.trail);

    let mut fresh_w =
        test_helpers::worker_from_context(&ctx, mip, clock::WorkerId::MAIN, 17, 0).unwrap();
    let mut fresh_clauses = conflict::ConflictStore::from_policy(&mip.kernel);
    let mut fresh_pool = pool::CutPool::with_capacity(64);
    let mut fresh_tables = worker::NodeStepTables {
        clauses: Some(&mut fresh_clauses),
        cut_pool: Some(&mut fresh_pool),
        cancel: None,
    };
    let mut fresh_child0 = root_children.first().cloned().unwrap();
    let fresh_child0_res =
        worker::run_node_step(&spec, &mut fresh_child0, &mut fresh_w, &mut fresh_tables).unwrap();
    assert_eq!(
        std::mem::discriminant(&child0_res.kind),
        std::mem::discriminant(&fresh_child0_res.kind)
    );
    if matches!(child0_res.kind, worker::NodeStepKind::Branched { .. }) {
        assert_eq!(
            inc_child0_boxes,
            all_finite_bounds(&fresh_w.relaxation.trail)
        );
    }
    let fresh_child0_prop_ticks = fresh_w
        .pending
        .metrics
        .phase_sub_ticks
        .get(milp_model::kernel::metrics::Phase::PropagationConflict.index())
        .copied()
        .unwrap_or(0);
    assert!(
        inc_child0_prop_ticks <= fresh_child0_prop_ticks,
        "incremental prop ({inc_child0_prop_ticks}) exceeded fresh ({fresh_child0_prop_ticks})"
    );

    // If child 0 branched, plunge one level deeper and compare against fresh depth-0 worker.
    if let worker::NodeStepKind::Branched {
        children: grand_children,
        ..
    } = child0_res.kind
    {
        let mut gc0 = grand_children.first().cloned().unwrap();
        let prop_before_gc0 = inc_w
            .pending
            .metrics
            .phase_sub_ticks
            .get(milp_model::kernel::metrics::Phase::PropagationConflict.index())
            .copied()
            .unwrap_or(0);
        let gc0_res = {
            let mut tables = worker::NodeStepTables {
                clauses: Some(&mut inc_clauses),
                cut_pool: Some(&mut inc_pool),
                cancel: None,
            };
            worker::run_node_step(&spec, &mut gc0, &mut inc_w, &mut tables).unwrap()
        };
        let prop_after_gc0 = inc_w
            .pending
            .metrics
            .phase_sub_ticks
            .get(milp_model::kernel::metrics::Phase::PropagationConflict.index())
            .copied()
            .unwrap_or(0);
        let inc_gc0_prop = prop_after_gc0.saturating_sub(prop_before_gc0);

        let mut fresh_gc_w =
            test_helpers::worker_from_context(&ctx, mip, clock::WorkerId::MAIN, 17, 0).unwrap();
        let mut fgc_clauses = conflict::ConflictStore::from_policy(&mip.kernel);
        let mut fgc_pool = pool::CutPool::with_capacity(64);
        let mut fgc_tables = worker::NodeStepTables {
            clauses: Some(&mut fgc_clauses),
            cut_pool: Some(&mut fgc_pool),
            cancel: None,
        };
        let mut fresh_gc0 = grand_children.first().cloned().unwrap();
        let fresh_gc0_res =
            worker::run_node_step(&spec, &mut fresh_gc0, &mut fresh_gc_w, &mut fgc_tables).unwrap();
        assert_eq!(
            std::mem::discriminant(&gc0_res.kind),
            std::mem::discriminant(&fresh_gc0_res.kind)
        );
        if matches!(gc0_res.kind, worker::NodeStepKind::Branched { .. }) {
            assert_eq!(
                all_finite_bounds(&inc_w.relaxation.trail),
                all_finite_bounds(&fresh_gc_w.relaxation.trail)
            );
        }
        let fresh_gc0_prop = fresh_gc_w
            .pending
            .metrics
            .phase_sub_ticks
            .get(milp_model::kernel::metrics::Phase::PropagationConflict.index())
            .copied()
            .unwrap_or(0);
        assert!(inc_gc0_prop <= fresh_gc0_prop);
    }

    // Now jump back to sibling_node (child 1 of root) on inc_w and compare against fresh!
    let mut sib = sibling_node.clone();
    let sib_res = {
        let mut tables = worker::NodeStepTables {
            clauses: Some(&mut inc_clauses),
            cut_pool: Some(&mut inc_pool),
            cancel: None,
        };
        worker::run_node_step(&spec, &mut sib, &mut inc_w, &mut tables).unwrap()
    };
    let mut fresh_sib_w =
        test_helpers::worker_from_context(&ctx, mip, clock::WorkerId::MAIN, 17, 0).unwrap();
    let mut fsib_clauses = conflict::ConflictStore::from_policy(&mip.kernel);
    let mut fsib_pool = pool::CutPool::with_capacity(64);
    let mut fsib_tables = worker::NodeStepTables {
        clauses: Some(&mut fsib_clauses),
        cut_pool: Some(&mut fsib_pool),
        cancel: None,
    };
    let mut fresh_sib = sibling_node;
    let fresh_sib_res =
        worker::run_node_step(&spec, &mut fresh_sib, &mut fresh_sib_w, &mut fsib_tables).unwrap();
    assert_eq!(
        std::mem::discriminant(&sib_res.kind),
        std::mem::discriminant(&fresh_sib_res.kind)
    );
    if matches!(sib_res.kind, worker::NodeStepKind::Branched { .. }) {
        assert_eq!(
            all_finite_bounds(&inc_w.relaxation.trail),
            all_finite_bounds(&fresh_sib_w.relaxation.trail)
        );
    }
}

#[test]
fn worker_combines_live_pending_metrics_for_sb_budget() {
    // Live intra-epoch SB work must reach the SB budget whether or not synced metrics exist.
    for synced_sb_wu in [None, Some(0_u64), Some(1_000), Some(64_000)] {
        let synced = synced_sb_wu.map(|wu| {
            let mut m = milp_model::kernel::metrics::Metrics::new();
            m.record_phase(
                milp_model::kernel::metrics::Phase::StrongBranching,
                clock::DetClock::work_units_to_sub_ticks(wu),
            );
            m
        });
        let mut pending = milp_model::kernel::metrics::MetricsDelta::default();
        pending.add_phase_sub_ticks(
            milp_model::kernel::metrics::Phase::StrongBranching,
            clock::DetClock::work_units_to_sub_ticks(16_384),
        );
        let combined = super::learning::branch_metrics(synced.as_ref(), &pending);
        assert_eq!(
            combined.phase_sub_ticks(milp_model::kernel::metrics::Phase::StrongBranching),
            clock::DetClock::work_units_to_sub_ticks(
                synced_sb_wu.unwrap_or(0).saturating_add(16_384)
            )
        );
    }
}

#[test]
fn worker_records_child_lp_pseudocost_observation_and_inference_gains() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let x2 = mb.add_binary().unwrap();
    // 2 x0 + 2 x1 + 2 x2 >= 3 and x0 + x1 <= 1 -> root LP has fractionality; branching on x0
    // gives child LP objective increase recorded via parent_lp_obj.
    mb.add_linear_domain(
        vec![(x0, 2), (x1, 2), (x2, 2)],
        domain::Range::AtLeast(3),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_linear_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtMost(1),
        constraint::Origin::Model(constraint::Tag::new(1)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 2), (x1, 4), (x2, 6)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = Arc::new(mb.build().unwrap());
    let bundle = state::ProblemBundle::unreduced(prob).unwrap();
    let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
    let mut mip = policy::MipPolicy::default();
    mip.branch.probe.max_pivots = policy::PositiveCount::const_new(4);
    let mut w = test_helpers::worker_from_context(&ctx, mip, clock::WorkerId::MAIN, 7, 0).unwrap();
    let mut clauses = conflict::ConflictStore::from_policy(&mip.kernel);
    let mut cpool = pool::CutPool::with_capacity(64);
    let spec = worker::NodeRunSpec {
        ctx: &ctx,
        global_fixings: &[],
        incumbent_bound: None,
        incumbent_rank: None,
        held_limits: &[],
        topology: worker::ExecutionTopology::SingleWorker,
        tree_cuts_enabled: policy::Switch::Off,
        metrics: None,
        stop_sub_ticks: None,
    };

    let mut root = store::StoredNode::root(space_node::NodeId::new(0, 0), 0);
    let root_res = {
        let mut tables = worker::NodeStepTables {
            clauses: Some(&mut clauses),
            cut_pool: Some(&mut cpool),
            cancel: None,
        };
        worker::run_node_step(&spec, &mut root, &mut w, &mut tables).unwrap()
    };
    let worker::NodeStepKind::Branched { children } = root_res.kind else {
        panic!("expected root to branch");
    };
    let branch_col = children
        .first()
        .and_then(|c| c.tree.last_branch_col)
        .expect("branch col");
    let _ = w.flush_epoch_output();

    // Execute child node with known parent_lp_obj; settling Optimal must push a real
    // PseudocostObservation for branch_col into pending.pseudocosts.observations.
    let mut child = children.into_iter().next().expect("child");
    assert!(child.bound.parent_lp_obj.is_some());
    assert!(child.payload.branch_lp_value.is_some());
    child.bound.parent_lp_obj = Some(0.0);
    let _child_res = {
        let mut tables = worker::NodeStepTables {
            clauses: Some(&mut clauses),
            cut_pool: Some(&mut cpool),
            cancel: None,
        };
        worker::run_node_step(&spec, &mut child, &mut w, &mut tables).unwrap()
    };
    let delta = w.flush_epoch_output();
    assert!(
        delta
            .pseudocosts
            .observations
            .iter()
            .any(|o| o.col == branch_col && o.probe_work_sub_ticks == 0 && o.unit_gain_ppm > 0),
        "expected child LP pseudocost observation for {branch_col:?}, got {:?}",
        delta.pseudocosts.observations
    );

    // Inference gains must populate from clique/implication structure + dynamic trail bumps
    // in O(|cands|) while recording Scan clock ticks.
    if let Some(slot) = w.policies.inference_scores.get_mut(x0.slot()) {
        *slot = 2;
    }
    w.policies.inference_max = w.policies.inference_max.max(2);
    let mut cands = Vec::new();
    crate::branch::eval::candidates::fill_fractional_candidates_dense(
        &ctx.problems.problem,
        &w.relaxation.trail,
        &[0.5, 0.5, 0.5],
        &[],
        0.0,
        &[],
        &mut cands,
    );
    let scan_before = w.runtime.clock.family_count(clock::CounterFamily::Scan);
    super::learning::populate_inference_gains(
        &mut cands,
        &ctx.problems.kernel_model,
        &ctx.problems.structure,
        &w.policies.inference_scores,
        w.policies.inference_max,
        &mut Vec::new(),
        &mut w.runtime.clock,
    );
    let scan_after = w.runtime.clock.family_count(clock::CounterFamily::Scan);
    assert_eq!(
        scan_after.saturating_sub(scan_before),
        u64::try_from(cands.len()).unwrap()
    );
    let cand_x0 = cands.iter().find(|c| c.col == x0).expect("x0 candidate");
    assert!(cand_x0.inference_gain_ppm >= 50_000);
}

#[test]
fn worker_objective_cutoff_tightens_vub_chain_and_prunes_dominated_node() {
    let mut mb = builder::Builder::new();
    let y_open = mb.add_binary().unwrap();
    let flow = mb.add_integer(0, 10).unwrap();
    let z_slack = mb.add_binary().unwrap();
    // VUB: flow <= 5 * y_open; demand: flow + z_slack >= 2 -> if y_open == 0, z_slack <= 1
    // cannot satisfy 0 + z_slack >= 2!
    mb.add_linear_domain(
        vec![(flow, 1), (y_open, -5)],
        domain::Range::AtMost(0),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_linear_domain(
        vec![(flow, 1), (z_slack, 1)],
        domain::Range::AtLeast(2),
        constraint::Origin::Model(constraint::Tag::new(1)),
    )
    .unwrap();
    // Minimize 10*y_open + z_slack.
    mb.add_level(
        objective::Sense::Minimize,
        vec![(y_open, 10), (z_slack, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = Arc::new(mb.build().unwrap());
    let bundle = state::ProblemBundle::unreduced(prob).unwrap();
    let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
    let mip = policy::MipPolicy::default();
    let mut w = test_helpers::worker_from_context(&ctx, mip, clock::WorkerId::MAIN, 1, 0).unwrap();
    let mut clauses = conflict::ConflictStore::from_policy(&mip.kernel);
    let mut cpool = pool::CutPool::with_capacity(64);
    let nid = space_node::NodeId::new(0, 1);
    let mut node = store::StoredNode::root(nid, 0);
    node.tree.depth = 1;
    let mut tables = worker::NodeStepTables {
        clauses: Some(&mut clauses),
        cut_pool: Some(&mut cpool),
        cancel: None,
    };
    let inc = number::Rational::from(10_i128);
    let spec = worker::NodeRunSpec {
        ctx: &ctx,
        global_fixings: &[],
        incumbent_bound: Some(&inc),
        incumbent_rank: None,
        held_limits: &[],
        topology: worker::ExecutionTopology::SingleWorker,
        tree_cuts_enabled: policy::Switch::Off,
        metrics: None,
        stop_sub_ticks: None,
    };
    let res = worker::run_node_step(&spec, &mut node, &mut w, &mut tables).unwrap();
    assert!(
        matches!(res.kind, worker::NodeStepKind::Narrowed),
        "expected objective cutoff + VUB chain to prune node before LP, got {:?}",
        res.kind
    );
    assert_eq!(w.pending.metrics.lp_solves, 0);
}

#[test]
fn worker_sync_symmetry_installs_propagator_after_none_init() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    mb.add_linear_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtLeast(1),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1), (x1, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = Arc::new(mb.build().unwrap());
    let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).unwrap();
    let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
    let mip = policy::MipPolicy::default();

    let mut w = test_helpers::worker_from_context(&ctx, mip, clock::WorkerId::MAIN, 1, 0).unwrap();
    assert!(w.relaxation.sym_prop.is_none());

    let mut sym_clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let sym_det = milp_sym::detect_symmetries(
        &prob,
        mip.symmetry,
        milp_sym::DetectionContext::default(),
        None,
        &mut sym_clk,
    )
    .unwrap();
    assert!(!sym_det.propagator.is_empty());

    let sym_arc = Arc::new(sym_det.propagator);
    w.sync_symmetry(Some(&sym_arc));
    assert!(w.relaxation.sym_prop.is_some());
}

#[test]
fn strict_rc_cutoff_subtracts_grid_only_for_last_untied_integer_level() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let obj_id = mb.objective(vec![(x0, 3), (x1, 6)]).unwrap();
    mb.level(objective::Level::new(
        obj_id,
        0_i128,
        Some(3_i128),
        objective::HoldRule::exact(),
        None,
        objective::Position::Last,
    ))
    .unwrap();
    let prob = mb.build().unwrap();
    let obj_last = state::ObjectiveState::from_problem(&prob, 0).unwrap();
    let inc = number::Rational::from(9_i128);

    // Last level, empty ties, grid = 3 -> strict improvement cutoff is 9 - 3 = 6.
    assert_eq!(
        obj_last.strict_rc_cutoff(&prob, &inc),
        number::Rational::from(6_i128)
    );

    // Earlier level must preserve ties -> keeps 9.
    let mut obj_earlier = obj_last;
    obj_earlier.position = objective::Position::Earlier;
    assert_eq!(obj_earlier.strict_rc_cutoff(&prob, &inc), inc);

    // Non-integer objective keeps inc unchanged.
    let mut obj_cont = obj_last;
    obj_cont.all_integer_objective = false;
    assert_eq!(obj_cont.strict_rc_cutoff(&prob, &inc), inc);
}

#[test]
fn live_node_dive_finds_incumbent_and_restores_trail_and_warm_lp() {
    let mut mb = builder::Builder::new();
    let vars: Vec<_> = (0..6).map(|_| mb.add_binary().unwrap()).collect();
    for &(a, b) in &[(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)] {
        mb.add_linear_domain(
            vec![
                (vars.get(a).copied().unwrap(), 1),
                (vars.get(b).copied().unwrap(), 1),
            ],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
    }
    mb.add_level(
        objective::Sense::Minimize,
        vars.iter().map(|&v| (v, 1_i64)),
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = Arc::new(mb.build().unwrap());
    let bundle = state::ProblemBundle::unreduced(prob).unwrap();
    let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
    let mip = policy::MipPolicy::default();
    let mut w = test_helpers::worker_from_context(&ctx, mip, clock::WorkerId::MAIN, 11, 0).unwrap();
    let mut clauses = conflict::ConflictStore::from_policy(&mip.kernel);
    let mut cpool = pool::CutPool::with_capacity(32);
    let mut root = store::StoredNode::root(space_node::NodeId::new(0, 0), 0);
    let spec = worker::NodeRunSpec {
        ctx: &ctx,
        global_fixings: &[],
        incumbent_bound: None,
        incumbent_rank: None,
        held_limits: &[],
        topology: worker::ExecutionTopology::SingleWorker,
        tree_cuts_enabled: policy::Switch::Off,
        metrics: None,
        stop_sub_ticks: None,
    };
    let mut tables = worker::NodeStepTables {
        clauses: Some(&mut clauses),
        cut_pool: Some(&mut cpool),
        cancel: None,
    };
    let step = worker::run_node_step(&spec, &mut root, &mut w, &mut tables).unwrap();
    let worker::NodeStepKind::Branched { .. } = step.kind else {
        panic!("expected fractional root to branch");
    };
    let primals = step.last_primals.expect("branching primals");
    let bounds_before = all_finite_bounds(&w.relaxation.trail);
    let trail_len_before = w.relaxation.trail.kernel().len();
    let lp_bounds_before: Vec<_> = ctx
        .problems
        .kernel_model
        .columns()
        .iter()
        .map(|c| w.relaxation.lp.column_bounds(c.id))
        .collect();

    let dive_res = w
        .run_live_node_dive(worker::LiveNodeDiveRequest {
            spec: &spec,
            node: &root,
            initial_primals: &primals,
            root_point: None,
            incumbent_f64: None,
            arm: milp_model::kernel::dive::DiveArm::Fractional,
            budget_sub_ticks: clock::DetClock::work_units_to_sub_ticks(65_536),
            stop_sub_ticks: None,
            cancel: None,
        })
        .expect("live dive ok");

    assert!(dive_res.spent_sub_ticks > 0);
    assert!(
        dive_res.candidate.is_some(),
        "warm-basis live-node dive must find a verified incumbent"
    );
    assert_eq!(all_finite_bounds(&w.relaxation.trail), bounds_before);
    assert_eq!(w.relaxation.trail.kernel().len(), trail_len_before);
    let lp_bounds_after: Vec<_> = ctx
        .problems
        .kernel_model
        .columns()
        .iter()
        .map(|c| w.relaxation.lp.column_bounds(c.id))
        .collect();
    assert_eq!(lp_bounds_after, lp_bounds_before);
}

#[test]
fn live_node_dive_verifies_mixed_integer_completion_with_reserve() {
    let mut mb = builder::Builder::new();
    let vars: Vec<_> = (0..3).map(|_| mb.add_binary().unwrap()).collect();
    let y = mb.add_continuous(0_i64, 10_i64).unwrap();
    for &(a, b) in &[(0, 1), (1, 2), (2, 0)] {
        mb.add_linear_domain(
            vec![
                (vars.get(a).copied().unwrap(), 1),
                (vars.get(b).copied().unwrap(), 1),
            ],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
    }
    // 2*y - x0 - x1 - x2 >= 1 forces fractional continuous completion y = 3/2 at optimum.
    mb.add_linear_domain(
        vec![
            (y, 2),
            (vars.first().copied().unwrap(), -1),
            (vars.get(1).copied().unwrap(), -1),
            (vars.get(2).copied().unwrap(), -1),
        ],
        domain::Range::AtLeast(1),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vars.iter()
            .map(|&v| (v, 1_i64))
            .chain(std::iter::once((y, 1_i64))),
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = Arc::new(mb.build().unwrap());
    let bundle = state::ProblemBundle::unreduced(prob).unwrap();
    let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
    let mip = policy::MipPolicy::default();
    let mut w = test_helpers::worker_from_context(&ctx, mip, clock::WorkerId::MAIN, 13, 0).unwrap();
    let mut clauses = conflict::ConflictStore::from_policy(&mip.kernel);
    let mut root = store::StoredNode::root(space_node::NodeId::new(0, 0), 0);
    let spec = worker::NodeRunSpec {
        ctx: &ctx,
        global_fixings: &[],
        incumbent_bound: None,
        incumbent_rank: None,
        held_limits: &[],
        topology: worker::ExecutionTopology::SingleWorker,
        tree_cuts_enabled: policy::Switch::Off,
        metrics: None,
        stop_sub_ticks: None,
    };
    let mut tables = worker::NodeStepTables {
        clauses: Some(&mut clauses),
        cut_pool: None,
        cancel: None,
    };
    let step = worker::run_node_step(&spec, &mut root, &mut w, &mut tables).unwrap();
    let worker::NodeStepKind::Branched { .. } = step.kind else {
        panic!("expected fractional root on mixed-integer model");
    };
    let primals = step.last_primals.expect("branching primals");
    let dive_res = w
        .run_live_node_dive(worker::LiveNodeDiveRequest {
            spec: &spec,
            node: &root,
            initial_primals: &primals,
            root_point: None,
            incumbent_f64: None,
            arm: milp_model::kernel::dive::DiveArm::Fractional,
            budget_sub_ticks: clock::DetClock::work_units_to_sub_ticks(65_536),
            stop_sub_ticks: None,
            cancel: None,
        })
        .expect("mixed-integer live dive ok");
    let cand = dive_res
        .candidate
        .expect("mixed-integer completion reserve must verify continuous completion");
    assert!(
        cand.candidate.active_value >= number::Rational::new(7_i128, 2_i128).unwrap(),
        "verified incumbent objective {} must satisfy exact MILP constraints",
        cand.candidate.active_value
    );
}

#[test]
fn live_node_dive_replays_global_fixings_and_deltas_cleanly_after_lp_rebuild() {
    let mut mb = builder::Builder::new();
    let vars: Vec<_> = (0..6).map(|_| mb.add_binary().unwrap()).collect();
    for &(a, b) in &[(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)] {
        mb.add_linear_domain(
            vec![
                (vars.get(a).copied().unwrap(), 1),
                (vars.get(b).copied().unwrap(), 1),
            ],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
    }
    mb.add_level(
        objective::Sense::Minimize,
        vars.iter().map(|&v| (v, 1_i64)),
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = Arc::new(mb.build().unwrap());
    let bundle = state::ProblemBundle::unreduced(prob).unwrap();
    let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
    let mip = policy::MipPolicy::default();
    let mut w = test_helpers::worker_from_context(&ctx, mip, clock::WorkerId::MAIN, 17, 0).unwrap();
    let mut clauses = conflict::ConflictStore::from_policy(&mip.kernel);
    let mut root = store::StoredNode::root(space_node::NodeId::new(0, 0), 0);
    let root_spec = worker::NodeRunSpec {
        ctx: &ctx,
        global_fixings: &[],
        incumbent_bound: None,
        incumbent_rank: None,
        held_limits: &[],
        topology: worker::ExecutionTopology::SingleWorker,
        tree_cuts_enabled: policy::Switch::Off,
        metrics: None,
        stop_sub_ticks: None,
    };
    let mut tables = worker::NodeStepTables {
        clauses: Some(&mut clauses),
        cut_pool: None,
        cancel: None,
    };
    let step = worker::run_node_step(&root_spec, &mut root, &mut w, &mut tables).unwrap();
    let worker::NodeStepKind::Branched { children, .. } = step.kind else {
        panic!("expected root branch");
    };
    let child = children.into_iter().next().expect("child node");
    let primals = step.last_primals.expect("root primals");

    // Simulate cut compaction clearing active_path.frames while a valid global fixing exists.
    w.on_lp_rebuilt();
    assert!(w.active_path.frames.is_empty());

    let fixed_col = vars.get(5).copied().expect("v5");
    let global_fixings = [crate::branch::reduced_costs::GlobalFixing {
        column: fixed_col,
        side: domain::Side::Upper,
        value: 0,
        validity: ctx.objective.base_validity,
    }];
    let replay_spec = worker::NodeRunSpec {
        ctx: &ctx,
        global_fixings: &global_fixings,
        incumbent_bound: None,
        incumbent_rank: None,
        held_limits: &[],
        topology: worker::ExecutionTopology::SingleWorker,
        tree_cuts_enabled: policy::Switch::Off,
        metrics: None,
        stop_sub_ticks: None,
    };
    let trail_len_before = w.relaxation.trail.kernel().len();

    let dive_res = w
        .run_live_node_dive(worker::LiveNodeDiveRequest {
            spec: &replay_spec,
            node: &child,
            initial_primals: &primals,
            root_point: None,
            incumbent_f64: None,
            arm: milp_model::kernel::dive::DiveArm::Fractional,
            budget_sub_ticks: clock::DetClock::work_units_to_sub_ticks(65_536),
            stop_sub_ticks: None,
            cancel: None,
        })
        .expect("replay live dive ok");

    let cand = dive_res
        .candidate
        .expect("replay live dive must find valid incumbent");
    let v5_val = cand
        .candidate
        .rational_values
        .get(fixed_col.slot())
        .cloned()
        .expect("v5");
    assert_eq!(
        v5_val,
        number::Rational::zero(),
        "replay live dive must honor valid spec.global_fixings"
    );
    // Active path must not be mutated or left with stale frames/deltas.
    assert!(w.active_path.frames.is_empty());
    assert_eq!(w.relaxation.trail.kernel().len(), trail_len_before);
}

#[test]
fn live_node_dive_prefix_determinism_under_l_and_2l_budgets() {
    let build = || {
        let mut mb = builder::Builder::new();
        let vars: Vec<_> = (0..6).map(|_| mb.add_binary().unwrap()).collect();
        for &(a, b) in &[(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)] {
            mb.add_linear_domain(
                vec![
                    (vars.get(a).copied().unwrap(), 1),
                    (vars.get(b).copied().unwrap(), 1),
                ],
                domain::Range::AtLeast(1),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
        }
        mb.add_level(
            objective::Sense::Minimize,
            vars.iter().map(|&v| (v, 1_i64)),
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let bundle = state::ProblemBundle::unreduced(prob).unwrap();
        state::LevelContext::new(bundle, 0, None).unwrap()
    };
    let mip = policy::MipPolicy::default();
    let wu = clock::DetClock::work_units_to_sub_ticks;

    let run_with_budget = |budget_wu: u64| {
        let ctx = build();
        let mut w =
            test_helpers::worker_from_context(&ctx, mip, clock::WorkerId::MAIN, 19, 0).unwrap();
        let mut clauses = conflict::ConflictStore::from_policy(&mip.kernel);
        let mut root = store::StoredNode::root(space_node::NodeId::new(0, 0), 0);
        let spec = worker::NodeRunSpec {
            ctx: &ctx,
            global_fixings: &[],
            incumbent_bound: None,
            incumbent_rank: None,
            held_limits: &[],
            topology: worker::ExecutionTopology::SingleWorker,
            tree_cuts_enabled: policy::Switch::Off,
            metrics: None,
            stop_sub_ticks: None,
        };
        let mut tables = worker::NodeStepTables {
            clauses: Some(&mut clauses),
            cut_pool: None,
            cancel: None,
        };
        let step = worker::run_node_step(&spec, &mut root, &mut w, &mut tables).unwrap();
        let primals = step.last_primals.expect("primals");
        w.run_live_node_dive(worker::LiveNodeDiveRequest {
            spec: &spec,
            node: &root,
            initial_primals: &primals,
            root_point: None,
            incumbent_f64: None,
            arm: milp_model::kernel::dive::DiveArm::Fractional,
            budget_sub_ticks: wu(budget_wu),
            stop_sub_ticks: None,
            cancel: None,
        })
        .expect("dive ok")
    };

    let r_l = run_with_budget(65_536);
    let r_2l = run_with_budget(131_072);
    assert_eq!(
        r_l.candidate.as_ref().map(|c| &c.candidate.rational_values),
        r_2l.candidate
            .as_ref()
            .map(|c| &c.candidate.rational_values)
    );
    assert_eq!(r_l.spent_sub_ticks, r_2l.spent_sub_ticks);
}

#[test]
fn live_node_dive_certifies_integral_point_reached_as_its_budget_expires() {
    let mut mb = builder::Builder::new();
    let vars: Vec<_> = (0..6).map(|_| mb.add_binary().unwrap()).collect();
    for &(a, b) in &[(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)] {
        mb.add_linear_domain(
            vec![
                (vars.get(a).copied().unwrap(), 1),
                (vars.get(b).copied().unwrap(), 1),
            ],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
    }
    mb.add_level(
        objective::Sense::Minimize,
        vars.iter().map(|&v| (v, 1_i64)),
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let bundle = state::ProblemBundle::unreduced(Arc::new(mb.build().unwrap())).unwrap();
    let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
    let mip = policy::MipPolicy::default();
    let spec = worker::NodeRunSpec {
        ctx: &ctx,
        global_fixings: &[],
        incumbent_bound: None,
        incumbent_rank: None,
        held_limits: &[],
        topology: worker::ExecutionTopology::SingleWorker,
        tree_cuts_enabled: policy::Switch::Off,
        metrics: None,
        stop_sub_ticks: None,
    };
    let run = |budget_sub_ticks: u64, stop_sub_ticks: Option<u64>| {
        let mut w =
            test_helpers::worker_from_context(&ctx, mip, clock::WorkerId::MAIN, 19, 0).unwrap();
        let mut root = store::StoredNode::root(space_node::NodeId::new(0, 0), 0);
        let mut tables = worker::NodeStepTables {
            clauses: None,
            cut_pool: None,
            cancel: None,
        };
        let step = worker::run_node_step(&spec, &mut root, &mut w, &mut tables).unwrap();
        let primals = step.last_primals.expect("primals");
        w.run_live_node_dive(worker::LiveNodeDiveRequest {
            spec: &spec,
            node: &root,
            initial_primals: &primals,
            root_point: None,
            incumbent_f64: None,
            arm: milp_model::kernel::dive::DiveArm::Fractional,
            budget_sub_ticks,
            stop_sub_ticks,
            cancel: None,
        })
        .expect("dive ok")
    };
    let full = run(clock::DetClock::work_units_to_sub_ticks(65_536), None);
    assert!(full.candidate.is_some());

    let (mut miss, mut hit) = (0_u64, full.spent_sub_ticks);
    while miss.saturating_add(1) < hit {
        let mid = miss.midpoint(hit);
        if run(mid, None).candidate.is_some() {
            hit = mid;
        } else {
            miss = mid;
        }
    }
    // The smallest budget that reaches the leaf is already spent there. An outer stop at the same
    // work puts the point beyond the work limit, so only the budget-bound dive certifies it.
    assert!(run(hit, None).candidate.is_some());
    assert!(
        run(hit, Some(hit)).candidate.is_none(),
        "the leaf reached as budget {hit} expired was not the one certified"
    );
}

#[test]
fn live_node_dive_conflict_arm_rounds_half_down() {
    use crate::branch::{self, trail};

    let mut mb = builder::Builder::new();
    let x = mb.add_binary().unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x, 1)],
        0,
        objective::HoldRule::Exact,
    )
    .unwrap();
    let bundle = state::ProblemBundle::unreduced(Arc::new(mb.build().unwrap())).unwrap();
    let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
    let spec = worker::NodeRunSpec {
        ctx: &ctx,
        global_fixings: &[],
        incumbent_bound: None,
        incumbent_rank: None,
        held_limits: &[],
        topology: worker::ExecutionTopology::SingleWorker,
        tree_cuts_enabled: policy::Switch::Off,
        metrics: None,
        stop_sub_ticks: None,
    };
    let root_trail = trail::BranchTrail::from_model(&ctx.problems.kernel_model);
    let pc_table = branch::PseudocostTable::new();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

    for (value, side) in [
        (0.25, domain::Side::Upper),
        (0.5, domain::Side::Upper),
        (0.75, domain::Side::Lower),
    ] {
        let mut choices = Vec::new();
        super::live_dive_ops::fill_live_dive_choices(
            &super::live_dive::LiveDiveChoiceContext {
                spec: &spec,
                branch_trail: &root_trail,
                arm: milp_model::kernel::dive::DiveArm::Conflict,
                primal: &[value],
                root_point: None,
                incumbent_f64: None,
                pc_table: &pc_table,
                obj_coeffs: &[1.0],
            },
            &mut vec![0],
            &mut clk,
            &mut choices,
        );
        let sides: Vec<_> = choices.iter().map(|c| c.primary_side).collect();
        assert_eq!(sides, [side], "x = {value}");
    }
}

#[test]
fn live_node_dive_linesearch_uses_root_point_when_incumbent_missing() {
    use milp_core::problem::scalar;

    use crate::branch::{self, trail};

    let mut mb = builder::Builder::new();
    let tag = constraint::Tag::new(0);
    let x0 = mb.add_integer(0, 10).unwrap();
    let x1 = mb.add_integer(0, 10).unwrap();
    // Fractional relaxation leaves both integers fractional and wide open.
    mb.add_linear(
        vec![(x0, 2), (x1, 2)],
        scalar::LinearRange::ge(5),
        constraint::Origin::Model(tag),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1), (x1, 1)],
        0,
        objective::HoldRule::Exact,
    )
    .unwrap();
    let prob = Arc::new(mb.build().unwrap());
    let bundle = state::ProblemBundle::unreduced(prob).unwrap();
    let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
    let mip = policy::MipPolicy::default();
    let spec = worker::NodeRunSpec {
        ctx: &ctx,
        global_fixings: &[],
        incumbent_bound: None,
        incumbent_rank: None,
        held_limits: &[],
        topology: worker::ExecutionTopology::SingleWorker,
        tree_cuts_enabled: policy::Switch::Off,
        metrics: None,
        stop_sub_ticks: None,
    };
    let root_trail = trail::BranchTrail::from_model(&ctx.problems.kernel_model);
    let pc_table = branch::PseudocostTable::new();
    let obj_coeffs = [1.0, 1.0];
    let mut open = vec![0, 1];
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, mip.execution.family_weights());
    let primal = [1.5_f64, 1.5_f64];

    // With `incumbent_f64: None` and `root_point = [0.0, 4.0]`:
    // x1 moved down from root (diff = -2.5 < 0) -> smaller score than x0 (diff = +1.5),
    // with primary_side = Upper.
    let rp_a = [0.0_f64, 4.0_f64];
    let mut choices_a = Vec::new();
    super::live_dive_ops::fill_live_dive_choices(
        &super::live_dive::LiveDiveChoiceContext {
            spec: &spec,
            branch_trail: &root_trail,
            arm: milp_model::kernel::dive::DiveArm::Linesearch,
            primal: &primal,
            root_point: Some(&rp_a),
            incumbent_f64: None,
            pc_table: &pc_table,
            obj_coeffs: &obj_coeffs,
        },
        &mut open.clone(),
        &mut clk,
        &mut choices_a,
    );
    let first_a = choices_a.first().copied().expect("choices_a non-empty");
    assert_eq!(first_a.col, 1);
    assert_eq!(first_a.primary_side, domain::Side::Upper);

    // Reversing the root_point rays flips which column is top-ranked.
    let rp_b = [4.0_f64, 0.0_f64];
    let mut choices_b = Vec::new();
    super::live_dive_ops::fill_live_dive_choices(
        &super::live_dive::LiveDiveChoiceContext {
            spec: &spec,
            branch_trail: &root_trail,
            arm: milp_model::kernel::dive::DiveArm::Linesearch,
            primal: &primal,
            root_point: Some(&rp_b),
            incumbent_f64: None,
            pc_table: &pc_table,
            obj_coeffs: &obj_coeffs,
        },
        &mut open,
        &mut clk,
        &mut choices_b,
    );
    let first_b = choices_b.first().copied().expect("choices_b non-empty");
    assert_eq!(first_b.col, 0);
    assert_eq!(first_b.primary_side, domain::Side::Upper);

    // Also verify `run_live_node_dive` threads `root_point` into Linesearch cleanly end-to-end.
    let mut w = test_helpers::worker_from_context(&ctx, mip, clock::WorkerId::MAIN, 1, 0).unwrap();
    let node = store::StoredNode::root(space_node::NodeId::new(0, 0), 0);
    let out = w
        .run_live_node_dive(worker::LiveNodeDiveRequest {
            spec: &spec,
            node: &node,
            initial_primals: &primal,
            root_point: Some(&rp_a),
            incumbent_f64: None,
            arm: milp_model::kernel::dive::DiveArm::Linesearch,
            budget_sub_ticks: clock::DetClock::work_units_to_sub_ticks(65_536),
            stop_sub_ticks: None,
            cancel: None,
        })
        .expect("live Linesearch dive with root_point ok");
    assert!(out.candidate.is_some());
}

#[test]
fn active_path_caches_frames_and_bounds_rollback_work_across_budget_expired_plunge_ladder() {
    let mut mb = builder::Builder::new();
    let nvars = 120_usize;
    let nrows = 50_usize;
    let vars: Vec<_> = (0..nvars).map(|_| mb.add_integer(0, 10).unwrap()).collect();
    let tag = constraint::Tag::new(0);
    // Each row touches all 120 integer columns with even base weights plus a fractional RHS so
    // depth >= 1 propagation (`prop_wu <= 1075`) expires mid-queue (`has_pending_work == true`)
    // while keeping LP relaxations fractional across a multi-step plunge.
    for r in 0..nrows {
        let mut terms: Vec<_> = vars
            .iter()
            .enumerate()
            .map(|(j, &col)| {
                let c = if j == r { 3 } else { 2 };
                (col, c)
            })
            .collect();
        terms.shrink_to_fit();
        mb.add_linear_domain(
            terms,
            domain::Range::AtLeast(15),
            constraint::Origin::Model(tag),
        )
        .unwrap();
    }
    mb.add_level(
        objective::Sense::Minimize,
        vars.iter().map(|&c| (c, 1_i64)),
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = Arc::new(mb.build().unwrap());
    let bundle = state::ProblemBundle::unreduced(prob).unwrap();
    let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
    let mip = policy::MipPolicy::default();

    let mut w = test_helpers::worker_from_context(&ctx, mip, clock::WorkerId::MAIN, 1, 0).unwrap();
    let mut clauses = conflict::ConflictStore::from_policy(&mip.kernel);
    let mut tables = worker::NodeStepTables {
        clauses: Some(&mut clauses),
        cut_pool: None,
        cancel: None,
    };
    let spec = worker::NodeRunSpec {
        ctx: &ctx,
        global_fixings: &[],
        incumbent_bound: None,
        incumbent_rank: None,
        held_limits: &[],
        topology: worker::ExecutionTopology::SingleWorker,
        tree_cuts_enabled: policy::Switch::Off,
        metrics: None,
        stop_sub_ticks: None,
    };

    let mut current = store::StoredNode::root(space_node::NodeId::new(0, 0), 0);
    let mut sibling_at_depth2: Option<store::StoredNode> = None;

    for depth in 0_usize..=5 {
        let res = worker::run_node_step(&spec, &mut current, &mut w, &mut tables).unwrap();
        assert!(
            !w.relaxation.propagator.has_pending_work(),
            "restore_active_tip must clear any undrained queues after depth {depth}"
        );
        assert!(
            w.active_path.frames.len() > depth,
            "active_path must cache plunged frame at depth {depth}, got {} frames",
            w.active_path.frames.len()
        );
        let worker::NodeStepKind::Branched { mut children, .. } = res.kind else {
            panic!("expected branch at depth {depth}");
        };
        assert!(
            children.len() >= 2,
            "expected binary split at depth {depth}"
        );
        let mut it = children.drain(..);
        let first = it.next().unwrap();
        let second = it.next().unwrap();
        if depth == 1 {
            sibling_at_depth2 = Some(second);
        }
        current = first;
    }

    // Backtrack from depth-5 plunge tip to the saved depth-2 sibling and verify exact parity
    // with a fresh worker solving that sibling from scratch.
    let mut sib_node = sibling_at_depth2.unwrap();
    let mut sib_copy = sib_node.clone();
    let sib_res = worker::run_node_step(&spec, &mut sib_node, &mut w, &mut tables).unwrap();
    assert!(!w.relaxation.propagator.has_pending_work());

    let mut fresh_w =
        test_helpers::worker_from_context(&ctx, mip, clock::WorkerId::MAIN, 1, 0).unwrap();
    let mut fresh_clauses = conflict::ConflictStore::from_policy(&mip.kernel);
    let mut fresh_tables = worker::NodeStepTables {
        clauses: Some(&mut fresh_clauses),
        cut_pool: None,
        cancel: None,
    };
    let fresh_res =
        worker::run_node_step(&spec, &mut sib_copy, &mut fresh_w, &mut fresh_tables).unwrap();
    assert_eq!(
        std::mem::discriminant(&sib_res.kind),
        std::mem::discriminant(&fresh_res.kind)
    );
    assert_eq!(
        all_finite_bounds(&w.relaxation.trail),
        all_finite_bounds(&fresh_w.relaxation.trail)
    );
}

#[test]
fn closed_node_immediately_prunes_below_clauses_and_keeps_global_clauses() {
    use milp_core::space::validity;
    use milp_model::kernel::{structure, trail as kernel_trail};

    use crate::branch::trail;

    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let x2 = mb.add_binary().unwrap();
    let x3 = mb.add_binary().unwrap();
    mb.add_linear_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtMost(1),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = Arc::new(mb.build().unwrap());
    let bundle = state::ProblemBundle::unreduced(prob).unwrap();
    let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
    let mip = policy::MipPolicy::default();
    let mut w = test_helpers::worker_from_context(&ctx, mip, clock::WorkerId::MAIN, 1, 0).unwrap();
    let mut clauses = conflict::ConflictStore::from_policy(&mip.kernel);
    let level0 = objective::LevelId::new(0);
    let global = structure::global_validity();
    let root_id = space_node::NodeId::new(0, 0);
    let nid = space_node::NodeId::new(0, 5);
    let lin = space_node::Lineage::root(root_id).child(nid);

    let g_id = clauses
        .insert_with_lbd(
            &[
                kernel_trail::Literal::upper(x2, 0),
                kernel_trail::Literal::lower(x3, 1),
            ],
            validity::ValidityGuard::from_authorized(global, false),
            2,
            level0,
            None,
            &mut w.runtime.clock,
        )
        .unwrap();
    let _local_id = clauses
        .insert_with_lbd(
            &[
                kernel_trail::Literal::upper(x0, 0),
                kernel_trail::Literal::lower(x1, 1),
            ],
            validity::ValidityGuard::from_authorized(validity::Validity::below(nid), false),
            2,
            level0,
            Some(&lin),
            &mut w.runtime.clock,
        )
        .unwrap();
    assert_eq!(clauses.local_multi_count(), 1);

    let mut node = store::StoredNode::new(
        nid,
        store::NodeTreeMeta {
            depth: 1,
            generation: 0,
            lineage: lin,
            parent: Some(root_id),
            last_branch_col: Some(x0),
        },
        store::NodeBoundMeta {
            lower: None,
            estimate: number::Rational::zero(),
            parent_lp_obj: None,
        },
        vec![trail::PendingBoundDelta::new(
            x0,
            domain::Side::Lower,
            1,
            trail::BoxOrigin::Exact,
        )],
    );
    let spec = worker::NodeRunSpec {
        ctx: &ctx,
        global_fixings: &[],
        incumbent_bound: None,
        incumbent_rank: None,
        held_limits: &[],
        topology: worker::ExecutionTopology::SingleWorker,
        tree_cuts_enabled: policy::Switch::Off,
        metrics: None,
        stop_sub_ticks: None,
    };
    let mut tables = worker::NodeStepTables {
        clauses: Some(&mut clauses),
        cut_pool: None,
        cancel: None,
    };
    let res = worker::run_node_step(&spec, &mut node, &mut w, &mut tables).unwrap();
    assert!(matches!(res.kind, worker::NodeStepKind::Narrowed));
    assert_eq!(clauses.local_unit_count(), 0);
    assert_eq!(clauses.local_multi_count(), 0);
    assert!(!clauses.has_local_clauses());
    assert_eq!(clauses.clause_validity(g_id), Some(global));
}

#[test]
fn node_step_and_live_dive_cleanup_run_all_unwind_steps_and_preserve_primary_error() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_integer(0, 5).unwrap();
    let _ = mb
        .add_level(
            objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
    let prob = Arc::new(mb.build().unwrap());
    let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).unwrap();
    let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
    let mip = policy::MipPolicy::default();

    let mut w = test_helpers::worker_from_context(&ctx, mip, clock::WorkerId::MAIN, 19, 0).unwrap();
    let mut other_lp = milp_model::lp_bridge::session::LpSession::from_kernel_model(
        &ctx.problems.kernel_model,
        mip.lp_bridge,
    )
    .unwrap();
    let _ = other_lp.tighten_column(x0, domain::Side::Lower, 2).unwrap();
    let invalid_lp_mark = other_lp.mark();

    // 1. node_step cleanup: corrupt root_lp_mark so restore_active_tip fails, append a node-local
    //    dynamic cut after dyn_mark, and verify deactivation still runs AND primary error wins.
    let dyn_mark = w.relaxation.lp.dynamic_cut_mark();
    let _ = w
        .relaxation
        .lp
        .append_integer_row(&[(x0, 1)], domain::Range::AtLeast(1))
        .unwrap();
    assert_eq!(w.relaxation.lp.active_dynamic_cut_rows().len(), 1);
    let orig_root_mark = w.active_path.root_lp_mark;
    w.active_path.root_lp_mark = invalid_lp_mark;
    let err = worker::step::finish_node_step_cleanup(
        &mut w,
        dyn_mark,
        Err(crate::branch::BranchError::EmptyCandidateSet),
    )
    .unwrap_err();
    assert!(matches!(err, crate::branch::BranchError::EmptyCandidateSet));
    assert!(
        w.relaxation.lp.active_dynamic_cut_rows().is_empty(),
        "deactivate_dynamic_cuts_since must run even when restore_active_tip fails"
    );

    // When primary result is Ok, cleanup error is still surfaced (never swallowed).
    let ok_res = worker::step::NodeStepResult {
        kind: worker::NodeStepKind::ClosedInfeasible,
        emitted_cuts: Vec::new(),
        last_primals: None,
    };
    let cleanup_err =
        worker::step::finish_node_step_cleanup(&mut w, dyn_mark, Ok(ok_res)).unwrap_err();
    assert!(matches!(
        cleanup_err,
        crate::branch::BranchError::Session(_)
    ));

    // 2. live_dive cleanup: fail lp.undo(invalid_lp_mark) and verify lp_trail_synced_len and
    //    restore_active_tip still unwind AND primary error is preserved.
    w.active_path.root_lp_mark = orig_root_mark;
    let hold = w.relaxation.lp.hold();
    let t_mark = w.relaxation.trail.mark();
    let p_mark = w.relaxation.propagator.mark();
    w.active_path.lp_trail_synced_len = 99;
    let dive_err = w
        .finish_live_dive_cleanup(
            t_mark,
            p_mark,
            invalid_lp_mark,
            &hold,
            0,
            Err(crate::branch::BranchError::EmptyCandidateSet),
        )
        .unwrap_err();
    assert!(matches!(
        dive_err,
        crate::branch::BranchError::EmptyCandidateSet
    ));
    assert_eq!(w.active_path.lp_trail_synced_len, 0);

    w.active_path.lp_trail_synced_len = 77;
    let dive_cleanup_err = w
        .finish_live_dive_cleanup(t_mark, p_mark, invalid_lp_mark, &hold, 0, Ok(None))
        .unwrap_err();
    assert!(matches!(
        dive_cleanup_err,
        crate::branch::BranchError::Session(_)
    ));
    assert_eq!(w.active_path.lp_trail_synced_len, 0);
}

#[test]
fn run_node_step_preserves_equal_bound_node_when_incumbent_rank_is_present() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_integer(0, 1).unwrap();
    let y0 = mb
        .add_column(
            milp_core::problem::column::Column::bounded(
                1,
                2,
                milp_core::problem::column::Integrality::Continuous,
            )
            .unwrap(),
        )
        .unwrap();
    let _ = mb
        .add_level(
            objective::Sense::Minimize,
            vec![(y0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
    let _ = mb
        .add_level(
            objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
    let prob = Arc::new(mb.build().unwrap());
    assert!(prob.tie().entries().is_empty());
    let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).unwrap();
    // Use `Position::Last` with empty `prob.tie()` to exercise the exact tie-pruning gate.
    let mut ctx = state::LevelContext::new(bundle, 0, None).unwrap();
    ctx.objective.position = objective::Position::Last;
    assert!(!ctx.objective.all_integer_objective);

    let mip = policy::MipPolicy::default();
    let mut w = test_helpers::worker_from_context(&ctx, mip, clock::WorkerId::MAIN, 23, 0).unwrap();

    let inc_one = number::Rational::from(1_i64);
    let lb_one = number::Rational::from(1_i64);
    let lb_two = number::Rational::from(2_i64);
    let inc_rank = milp_core::space::Rank::new(vec![1_i128, 5_i128], Vec::new());

    let spec_with_rank = worker::NodeRunSpec {
        ctx: &ctx,
        global_fixings: &[],
        incumbent_bound: Some(&inc_one),
        incumbent_rank: Some(&inc_rank),
        held_limits: &[],
        topology: worker::ExecutionTopology::SingleWorker,
        tree_cuts_enabled: policy::Switch::Off,
        metrics: None,
        stop_sub_ticks: None,
    };
    assert!(!worker::step::is_node_bound_dominated(
        &spec_with_rank,
        Some(&lb_one)
    ));
    assert!(worker::step::is_node_bound_dominated(
        &spec_with_rank,
        Some(&lb_two)
    ));

    let spec_no_rank = worker::NodeRunSpec {
        incumbent_rank: None,
        ..spec_with_rank
    };
    assert!(worker::step::is_node_bound_dominated(
        &spec_no_rank,
        Some(&lb_one)
    ));

    let mut tables = worker::NodeStepTables {
        clauses: None,
        cut_pool: None,
        cancel: None,
    };
    let mut w_no_rank =
        test_helpers::worker_from_context(&ctx, mip, clock::WorkerId::MAIN, 24, 0).unwrap();
    let mut node_with_rank = store::StoredNode::root(space_node::NodeId::new(0, 1), 0);
    node_with_rank.bound.lower = Some(lb_one.clone());
    let res_with_rank =
        worker::run_node_step(&spec_with_rank, &mut node_with_rank, &mut w, &mut tables).unwrap();
    assert!(
        matches!(
            res_with_rank.kind,
            worker::NodeStepKind::IntegralAccepted { .. }
        ),
        "equal-bound node with incumbent_rank must reach evaluation and accept, got {:?}",
        res_with_rank.kind
    );

    let mut node_no_rank = store::StoredNode::root(space_node::NodeId::new(0, 2), 0);
    node_no_rank.bound.lower = Some(lb_one);
    let res_no_rank = worker::run_node_step(
        &spec_no_rank,
        &mut node_no_rank,
        &mut w_no_rank,
        &mut tables,
    )
    .unwrap();
    assert!(
        matches!(
            res_no_rank.kind,
            worker::NodeStepKind::ClosedDominated | worker::NodeStepKind::DomainCrossed
        ),
        "equal-bound node without incumbent_rank must be pruned, got {:?}",
        res_no_rank.kind
    );
}

#[test]
fn accepted_leaf_without_dual_proof_splits_its_open_integers() {
    use milp_core::problem::column;

    // The leaf bound only ties the accepted value while a later level is open, so closing the
    // node would drop the other integer assignments without a proof.
    let mut mb = builder::Builder::new();
    let x0 = mb
        .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
        .unwrap();
    let y0 = mb
        .add_column(column::Column::bounded(1, 2, column::Integrality::Continuous).unwrap())
        .unwrap();
    for col in [y0, x0] {
        mb.add_level(
            objective::Sense::Minimize,
            vec![(col, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
    }
    let bundle = state::ProblemBundle::unreduced(Arc::new(mb.build().unwrap())).unwrap();
    let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
    let mip = policy::MipPolicy::default();
    let mut w = test_helpers::worker_from_context(&ctx, mip, clock::WorkerId::MAIN, 25, 0).unwrap();
    let bound = number::Rational::from(1_i64);
    let rank = milp_core::space::Rank::new(vec![1_i128, 5_i128], Vec::new());
    let spec = worker::NodeRunSpec {
        ctx: &ctx,
        global_fixings: &[],
        incumbent_bound: Some(&bound),
        incumbent_rank: Some(&rank),
        held_limits: &[],
        topology: worker::ExecutionTopology::SingleWorker,
        tree_cuts_enabled: policy::Switch::Off,
        metrics: None,
        stop_sub_ticks: None,
    };
    let mut tables = worker::NodeStepTables {
        clauses: None,
        cut_pool: None,
        cancel: None,
    };
    let mut node = store::StoredNode::root(space_node::NodeId::new(0, 1), 0);
    node.bound.lower = Some(bound.clone());

    let step = worker::run_node_step(&spec, &mut node, &mut w, &mut tables).unwrap();
    let worker::NodeStepKind::IntegralAccepted {
        children,
        closure_proof,
        ..
    } = step.kind
    else {
        panic!("expected an accepted leaf, got {:?}", step.kind);
    };
    assert_eq!(
        closure_proof,
        crate::branch::eval::LeafClosureProof::Unproved
    );
    assert_eq!(children.len(), 2);
    for child in &children {
        assert_eq!(child.tree.last_branch_col, Some(x0));
        assert_eq!(child.bound.lower.as_ref(), Some(&bound));
        assert_eq!(child.payload.deltas.len(), 1);
    }
    let split_deltas: Vec<_> = children
        .iter()
        .filter_map(|child| child.payload.deltas.first().copied())
        .map(|d| (d.column, d.side, d.value))
        .collect();
    assert!(
        split_deltas.contains(&(x0, domain::Side::Upper, 0)),
        "missing down split x0 <= 0 in {split_deltas:?}"
    );
    assert!(
        split_deltas.contains(&(x0, domain::Side::Lower, 1)),
        "missing up split x0 >= 1 in {split_deltas:?}"
    );
}

#[test]
fn unsolved_continuation_preserves_equal_bound_node_when_incumbent_rank_is_present() {
    use crate::branch::spawn;

    let mut mb = builder::Builder::new();
    let x0 = mb.add_integer(0, 1).unwrap();
    let y0 = mb
        .add_column(
            milp_core::problem::column::Column::bounded(
                0,
                2,
                milp_core::problem::column::Integrality::Continuous,
            )
            .unwrap(),
        )
        .unwrap();
    let _ = mb
        .add_level(
            objective::Sense::Minimize,
            vec![(y0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
    let _ = mb
        .add_level(
            objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
    let prob = Arc::new(mb.build().unwrap());
    assert!(prob.tie().entries().is_empty());
    let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).unwrap();
    let mut ctx = state::LevelContext::new(bundle, 0, None).unwrap();
    ctx.objective.position = objective::Position::Last;

    let mip = policy::MipPolicy::default();
    let inc_one = number::Rational::from(1_i64);
    let lb_one = number::Rational::from(1_i64);
    let lb_two = number::Rational::from(2_i64);
    let inc_rank = milp_core::space::Rank::new(vec![1_i128, 5_i128], Vec::new());

    // Direct resolve_unsolved_continuation checks (covers both Unsolved and unverified Infeasible).
    let mut w_direct =
        test_helpers::worker_from_context(&ctx, mip, clock::WorkerId::MAIN, 25, 0).unwrap();
    let mut eq_node = store::StoredNode::root(space_node::NodeId::new(0, 10), 0);
    eq_node.bound.lower = Some(lb_one.clone());
    let cont_with_rank = spawn::resolve_unsolved_continuation(
        spawn::UnsolvedRequest {
            ctx: &ctx,
            node: &eq_node,
            incumbent_bound: Some(&inc_one),
            incumbent_rank: Some(&inc_rank),
            worker_id: w_direct.runtime.worker_id,
        },
        &w_direct.relaxation.trail,
        &mut w_direct.relaxation.lp,
        &mut w_direct.runtime.node_allocator,
        &mut w_direct.runtime.clock,
    );
    assert!(
        !matches!(cont_with_rank, spawn::UnsolvedContinuation::ClosedDominated),
        "equal-bound unsolved/unverified node with incumbent_rank must not close as ClosedDominated"
    );

    let cont_no_rank = spawn::resolve_unsolved_continuation(
        spawn::UnsolvedRequest {
            ctx: &ctx,
            node: &eq_node,
            incumbent_bound: Some(&inc_one),
            incumbent_rank: None,
            worker_id: w_direct.runtime.worker_id,
        },
        &w_direct.relaxation.trail,
        &mut w_direct.relaxation.lp,
        &mut w_direct.runtime.node_allocator,
        &mut w_direct.runtime.clock,
    );
    assert!(matches!(
        cont_no_rank,
        spawn::UnsolvedContinuation::ClosedDominated
    ));

    let mut gt_node = store::StoredNode::root(space_node::NodeId::new(0, 11), 0);
    gt_node.bound.lower = Some(lb_two);
    let cont_strict = spawn::resolve_unsolved_continuation(
        spawn::UnsolvedRequest {
            ctx: &ctx,
            node: &gt_node,
            incumbent_bound: Some(&inc_one),
            incumbent_rank: Some(&inc_rank),
            worker_id: w_direct.runtime.worker_id,
        },
        &w_direct.relaxation.trail,
        &mut w_direct.relaxation.lp,
        &mut w_direct.runtime.node_allocator,
        &mut w_direct.runtime.clock,
    );
    assert!(matches!(
        cont_strict,
        spawn::UnsolvedContinuation::ClosedDominated
    ));

    // End-to-end run_node_step with a pre-cancelled token exercises the LpOutcome::Unsolved arm.
    let cancelled = clock::CancelToken::new();
    cancelled.cancel();
    let mut tables = worker::NodeStepTables {
        clauses: None,
        cut_pool: None,
        cancel: Some(&cancelled),
    };
    let spec_with_rank = worker::NodeRunSpec {
        ctx: &ctx,
        global_fixings: &[],
        incumbent_bound: Some(&inc_one),
        incumbent_rank: Some(&inc_rank),
        held_limits: &[],
        topology: worker::ExecutionTopology::SingleWorker,
        tree_cuts_enabled: policy::Switch::Off,
        metrics: None,
        stop_sub_ticks: None,
    };
    let spec_no_rank = worker::NodeRunSpec {
        incumbent_rank: None,
        ..spec_with_rank
    };
    let mut w_rank =
        test_helpers::worker_from_context(&ctx, mip, clock::WorkerId::MAIN, 26, 0).unwrap();
    let mut node_rank = store::StoredNode::root(space_node::NodeId::new(0, 12), 0);
    node_rank.bound.lower = Some(lb_one.clone());
    let res_rank =
        worker::run_node_step(&spec_with_rank, &mut node_rank, &mut w_rank, &mut tables).unwrap();
    assert!(
        matches!(
            res_rank.kind,
            worker::NodeStepKind::Branched { .. } | worker::NodeStepKind::Paused { .. }
        ),
        "equal-bound cancelled node with incumbent_rank must continue instead of closing as ClosedDominated, got {:?}",
        res_rank.kind
    );

    let mut w_no_rank =
        test_helpers::worker_from_context(&ctx, mip, clock::WorkerId::MAIN, 27, 0).unwrap();
    let mut node_no_rank = store::StoredNode::root(space_node::NodeId::new(0, 13), 0);
    node_no_rank.bound.lower = Some(lb_one);
    let res_no_rank = worker::run_node_step(
        &spec_no_rank,
        &mut node_no_rank,
        &mut w_no_rank,
        &mut tables,
    )
    .unwrap();
    assert!(
        matches!(res_no_rank.kind, worker::NodeStepKind::ClosedDominated),
        "equal-bound cancelled node without incumbent_rank must close as ClosedDominated, got {:?}",
        res_no_rank.kind
    );
}

fn stop_test_context() -> state::LevelContext {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let x2 = mb.add_binary().unwrap();
    let x3 = mb.add_binary().unwrap();
    let origin = constraint::Origin::Model(constraint::Tag::new(0));
    mb.add_linear_domain(
        vec![(x0, 2), (x1, 2), (x2, 2), (x3, 2)],
        domain::Range::AtLeast(3),
        origin,
    )
    .unwrap();
    mb.add_linear_domain(vec![(x0, 1), (x1, 1)], domain::Range::AtMost(1), origin)
        .unwrap();
    mb.add_linear_domain(vec![(x2, 1), (x3, 1)], domain::Range::AtLeast(1), origin)
        .unwrap();
    mb.add_linear_domain(vec![(x0, 2), (x2, 1)], domain::Range::AtMost(2), origin)
        .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 3), (x1, 2), (x2, 4), (x3, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = Arc::new(mb.build().unwrap());
    let bundle = state::ProblemBundle::unreduced(prob).unwrap();
    state::LevelContext::new(bundle, 0, None).unwrap()
}

#[test]
fn run_node_step_honors_outer_stop_sub_ticks_and_pauses_cleanly() {
    let mip = policy::MipPolicy::default();
    let ctx = stop_test_context();
    let mut w = test_helpers::worker_from_context(&ctx, mip, clock::WorkerId::MAIN, 41, 0).unwrap();
    let mut clauses = conflict::ConflictStore::from_policy(&mip.kernel);
    let mut cpool = pool::CutPool::with_capacity(64);
    let mut tables = worker::NodeStepTables {
        clauses: Some(&mut clauses),
        cut_pool: Some(&mut cpool),
        cancel: None,
    };
    let mut root = store::StoredNode::root(space_node::NodeId::new(0, 100), 0);
    // Tiny hard stop cap ensures the node pauses instead of running strong branching / branching.
    let tight_stop = clock::DetClock::work_units_to_sub_ticks(1);
    let spec = worker::NodeRunSpec {
        ctx: &ctx,
        global_fixings: &[],
        incumbent_bound: None,
        incumbent_rank: None,
        held_limits: &[],
        topology: worker::ExecutionTopology::SingleWorker,
        tree_cuts_enabled: policy::Switch::Off,
        metrics: None,
        stop_sub_ticks: Some(tight_stop),
    };
    let t0 = w.runtime.clock.spent_sub_ticks();
    let res = worker::run_node_step(&spec, &mut root, &mut w, &mut tables).unwrap();
    let spent = w.runtime.clock.spent_sub_ticks().saturating_sub(t0);
    assert!(
        matches!(res.kind, worker::NodeStepKind::Paused { .. }),
        "tight outer stop_sub_ticks must pause node cleanly, got {:?}",
        res.kind
    );
    assert!(
        spent <= tight_stop.saturating_add(clock::DetClock::work_units_to_sub_ticks(16_384)),
        "tight outer stop_sub_ticks overspent: spent={spent} > cap={tight_stop}"
    );

    // Zero stop cap pauses immediately before running propagation or LP.
    let mut w_zero =
        test_helpers::worker_from_context(&ctx, mip, clock::WorkerId::MAIN, 41, 0).unwrap();
    let mut root_zero = store::StoredNode::root(space_node::NodeId::new(0, 100), 0);
    let spec_zero = worker::NodeRunSpec {
        stop_sub_ticks: Some(0),
        ..spec
    };
    let z0 = w_zero.runtime.clock.spent_sub_ticks();
    let res_zero =
        worker::run_node_step(&spec_zero, &mut root_zero, &mut w_zero, &mut tables).unwrap();
    assert!(matches!(res_zero.kind, worker::NodeStepKind::Paused { .. }));
    assert_eq!(w_zero.runtime.clock.spent_sub_ticks(), z0);
}

#[test]
fn run_node_step_is_prefix_deterministic_across_larger_stop_sub_ticks() {
    let run_with = |stop: Option<u64>| {
        let mip = policy::MipPolicy::default();
        let ctx = stop_test_context();
        let mut w =
            test_helpers::worker_from_context(&ctx, mip, clock::WorkerId::MAIN, 42, 0).unwrap();
        let mut clauses = conflict::ConflictStore::from_policy(&mip.kernel);
        let mut cpool = pool::CutPool::with_capacity(64);
        let mut tables = worker::NodeStepTables {
            clauses: Some(&mut clauses),
            cut_pool: Some(&mut cpool),
            cancel: None,
        };
        let mut root = store::StoredNode::root(space_node::NodeId::new(0, 101), 0);
        let spec = worker::NodeRunSpec {
            ctx: &ctx,
            global_fixings: &[],
            incumbent_bound: None,
            incumbent_rank: None,
            held_limits: &[],
            topology: worker::ExecutionTopology::SingleWorker,
            tree_cuts_enabled: policy::Switch::Off,
            metrics: None,
            stop_sub_ticks: stop,
        };
        let res = worker::run_node_step(&spec, &mut root, &mut w, &mut tables).unwrap();
        (res.kind, w.runtime.clock.spent_sub_ticks())
    };

    let (kind_none, ticks_none) = run_with(None);
    let large = Some(clock::DetClock::work_units_to_sub_ticks(10_000_000));
    let (kind_large, ticks_large) = run_with(large);
    assert_eq!(ticks_none, ticks_large);
    let (
        worker::NodeStepKind::Branched { children: ca },
        worker::NodeStepKind::Branched { children: cb },
    ) = (kind_none, kind_large)
    else {
        panic!("expected Branched outcomes for both runs");
    };
    assert_eq!(ca.len(), cb.len());
    for (a, b) in ca.iter().zip(cb.iter()) {
        assert_eq!(a.id, b.id);
        assert_eq!(a.tree.depth, b.tree.depth);
        assert_eq!(a.tree.last_branch_col, b.tree.last_branch_col);
        assert_eq!(a.bound, b.bound);
        assert_eq!(a.payload.deltas, b.payload.deltas);
        assert_eq!(a.payload.branch_lp_value, b.payload.branch_lp_value);
    }
}

#[test]
fn live_dive_speculative_step_propagates_invalid_col_and_rolls_back_on_error() {
    use milp_core::problem::column;
    use milp_model::lp_bridge::session;

    let mip = policy::MipPolicy::default();
    let ctx = stop_test_context();
    let mut w = test_helpers::worker_from_context(&ctx, mip, clock::WorkerId::MAIN, 42, 0).unwrap();
    let x0 = column::Id::new(0);
    let invalid_col = column::Id::new(999);
    let bounds_before = all_finite_bounds(&w.relaxation.trail);
    let prop_mark_before = w.relaxation.propagator.mark();
    let mut synced_len = w.relaxation.trail.kernel().len();
    let base_synced = synced_len;
    let base_lp_req = session::LpRequest::from_policy(&mip.lp_bridge)
        .with_bound_mode(policy::BoundEvalMode::SteeringOnly);
    let params = worker::live_dive_ops::SpeculativeStepParams {
        st: &ctx.problems.structure,
        level_id: ctx.objective.active_level,
        search_cap_sub: clock::DetClock::work_units_to_sub_ticks(4_096),
        dive_pivots: 64,
        lp_policy: &mip.lp_bridge,
        base_lp_req,
        cancel: None,
    };
    let mut frame = w
        .runtime
        .clock
        .push_frame_sub_ticks(clock::DetClock::work_units_to_sub_ticks(4_096));
    let err = worker::live_dive_ops::run_speculative_dive_step(
        &mut w.relaxation,
        &mut synced_len,
        &[
            (x0, domain::Side::Lower, 1),
            (invalid_col, domain::Side::Upper, 0),
        ],
        &params,
        &mut frame,
    )
    .unwrap_err();
    let _ = frame.finish();

    assert_eq!(
        err,
        crate::branch::BranchError::InvalidDomainBound {
            col: invalid_col,
            lower: 0,
            upper: 0,
        }
    );
    assert_eq!(all_finite_bounds(&w.relaxation.trail), bounds_before);
    assert_eq!(w.relaxation.propagator.mark(), prop_mark_before);
    assert_eq!(synced_len, base_synced);
}

#[test]
fn load_basis_or_cold_distinguishes_incompatible_from_corrupt_basis() {
    use milp_model::lp_bridge::{basis, session};
    use milp_simplex::session::snapshot as simplex_snapshot;

    let mut mb1 = builder::Builder::new();
    let x = mb1.add_integer(0, 1).unwrap();
    mb1.add_level(
        objective::Sense::Minimize,
        vec![(x, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob1 = mb1.build().unwrap();

    let mut mb2 = builder::Builder::new();
    let a = mb2.add_integer(0, 1).unwrap();
    let b = mb2.add_integer(0, 1).unwrap();
    mb2.add_linear_domain(
        vec![(a, 1), (b, 1)],
        domain::Range::AtLeast(1),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb2.add_level(
        objective::Sense::Minimize,
        vec![(a, 1), (b, 2)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob2 = mb2.build().unwrap();

    let lp_pol = policy::LpBridgePolicy::default();
    let mut lp1 = session::LpSession::from_problem(&prob1, lp_pol).unwrap();
    let mut lp2 = session::LpSession::from_problem(&prob2, lp_pol).unwrap();
    let foreign_basis = lp2.capture_basis(basis::CaptureWeights::Omit);

    // Foreign-model mismatch falls back to cold start cleanly (`Ok(false)`).
    assert!(!crate::load_basis_or_cold(&mut lp1, &foreign_basis).unwrap());

    // Expected mismatch classification holds only for Foreign/Rows, never for corrupt states.
    let foreign_err = basis::BridgeBasisError::RestoreFailed {
        error: simplex_snapshot::Error::Foreign,
    };
    let rows_err = basis::BridgeBasisError::RestoreFailed {
        error: simplex_snapshot::Error::Rows {
            snapshot: 3,
            engine: 2,
        },
    };
    let status_err = basis::BridgeBasisError::RestoreFailed {
        error: simplex_snapshot::Error::Statuses { given: 5, model: 2 },
    };
    let basics_err = basis::BridgeBasisError::RestoreFailed {
        error: simplex_snapshot::Error::Basics { basic: 4, rows: 2 },
    };
    assert!(foreign_err.is_incompatible());
    assert!(rows_err.is_incompatible());
    assert!(!status_err.is_incompatible());
    assert!(!basics_err.is_incompatible());
}

#[test]
fn node_step_evicts_probe_cache_after_tightened_resolve_close() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    // 2 x0 + 2 x1 >= 3, min x0 + 2 x1: SB probes a fractional column, fathoms an arm,
    // returns TightenedResolve, and closes the root as IntegralAccepted on the next pass.
    mb.add_linear_domain(
        vec![(x0, 2), (x1, 2)],
        domain::Range::AtLeast(3),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1), (x1, 2)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = Arc::new(mb.build().unwrap());
    let bundle = state::ProblemBundle::unreduced(prob).unwrap();
    let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
    let mip = policy::MipPolicy::default();
    let mut w = test_helpers::worker_from_context(&ctx, mip, clock::WorkerId::MAIN, 1, 0).unwrap();
    let mut clauses = conflict::ConflictStore::from_policy(&mip.kernel);
    let mut cpool = pool::CutPool::with_capacity(64);
    let root_id = space_node::NodeId::new(0, 0);
    let spec = worker::NodeRunSpec {
        ctx: &ctx,
        global_fixings: &[],
        incumbent_bound: None,
        incumbent_rank: None,
        held_limits: &[],
        topology: worker::ExecutionTopology::SingleWorker,
        tree_cuts_enabled: policy::Switch::Off,
        metrics: None,
        stop_sub_ticks: None,
    };

    // First pass: TightenedResolve followed by IntegralAccepted close.
    let mut root1 = store::StoredNode::root(root_id, 0);
    let mut tables1 = worker::NodeStepTables {
        clauses: Some(&mut clauses),
        cut_pool: Some(&mut cpool),
        cancel: None,
    };
    let res1 = worker::run_node_step(&spec, &mut root1, &mut w, &mut tables1).unwrap();
    assert!(matches!(
        res1.kind,
        worker::NodeStepKind::IntegralAccepted { .. }
    ));
    let delta1 = w.flush_epoch_output();
    assert!(
        delta1.metrics.tightenings > 0,
        "expected SB TightenedResolve fixing on first pass"
    );
    let probe_obs1 = delta1
        .pseudocosts
        .observations
        .iter()
        .filter(|o| o.probe_work_sub_ticks > 0)
        .count();
    let probe_arms1 = delta1.closes.probe_arms.total();
    assert!(
        probe_obs1 > 0 || probe_arms1 > 0,
        "expected SB to probe and populate probe cache on first pass"
    );

    // Reset relaxation and active path while keeping branch_selector (and its probe_cache)
    // intact, then rerun the exact same (generation, node_id). If the cache entry leaked,
    // pass 0 would hit the cache and skip probe_candidate_with_learning (zero live probes).
    let fresh_w =
        test_helpers::worker_from_context(&ctx, mip, clock::WorkerId::MAIN, 1, 0).unwrap();
    w.relaxation = fresh_w.relaxation;
    w.active_path = fresh_w.active_path;

    let mut root2 = store::StoredNode::root(root_id, 0);
    let mut tables2 = worker::NodeStepTables {
        clauses: Some(&mut clauses),
        cut_pool: Some(&mut cpool),
        cancel: None,
    };
    let res2 = worker::run_node_step(&spec, &mut root2, &mut w, &mut tables2).unwrap();
    assert!(matches!(
        res2.kind,
        worker::NodeStepKind::IntegralAccepted { .. }
    ));
    let delta2 = w.flush_epoch_output();
    let probe_obs2 = delta2
        .pseudocosts
        .observations
        .iter()
        .filter(|o| o.probe_work_sub_ticks > 0)
        .count();
    let probe_arms2 = delta2.closes.probe_arms.total();
    assert!(
        probe_obs2 > 0 || probe_arms2 > 0,
        "expected evicted probe cache to re-probe on rerun, got obs={probe_obs2} arms={probe_arms2}"
    );
}
