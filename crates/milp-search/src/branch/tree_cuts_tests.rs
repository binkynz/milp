//! Unit and parametric continuity tests for adaptive tree cutting-plane rounds and throttling.

use std::sync::Arc;

use milp_core::domain;
use milp_core::problem::{builder, constraint, objective};
use milp_core::space::{node as space_node, validity};
use milp_exact::number;

use crate::branch::{eval, state, store, trail, tree_cuts};

#[test]
fn tree_cut_controller_persists_streaks_and_cools_down_per_family_and_work_share() {
    use milp_core::clock;
    use milp_cuts::control as scheduler;
    use milp_cuts::pool;
    use milp_model::lp_bridge::session;
    use milp_model::policy;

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
    let bundle = state::ProblemBundle::unreduced(prob).unwrap();
    let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
    let mip = policy::MipPolicy::default();
    let mut lp = session::LpSession::from_problem(&ctx.problems.problem, mip.lp_bridge).unwrap();
    let tr = crate::branch::test_helpers::trail_from_problem(&ctx.problems.problem).unwrap();
    let mut cpool = pool::CutPool::with_capacity(64);
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut metrics_delta = milp_model::kernel::metrics::MetricsDelta::default();
    let mut tree_cuts = tree_cuts::TreeCutController::default();
    let mut cut_sched = scheduler::CutSchedulerState::new(mip.cuts.strategy);

    let nid = space_node::NodeId::new(0, 1);
    let mut node = store::StoredNode::root(nid, 0);
    node.tree.depth = 1;

    let req = eval::RelaxSolveRequest {
        ctx: &ctx,
        node: &node,
        mip,
        tree_cuts_enabled: policy::Switch::On,
        incumbent_bound: None,
        lp_cutoff: None,
        cancel: None,
    };

    // First two zero-yield nodes run separation and trigger per-family cooldown (1 node) while
    // keeping `cuts_active == true` (within work-share budget) and caching static bases.
    for _ in 0..2 {
        let _ = crate::branch::test_helpers::solve_relaxation_with_tree_cuts(
            req,
            &tr,
            &mut lp,
            eval::RelaxSolveTargets {
                cut_pool: Some(&mut cpool),
                metrics: &mut metrics_delta,
                emitted_cuts: &mut Vec::new(),
                applied_cut_refs: &mut Vec::new(),
            },
            &mut tree_cuts,
            &mut cut_sched,
            &mut clk,
        )
        .unwrap();
    }
    assert_eq!(cut_sched.rounds_completed(), 2);
    assert!(cut_sched.cuts_active());
    assert_eq!(tree_cuts.nodes_observed, 2);

    // Node 3 is skipped while all active families cool down for 1 node (zero TreeCuts ticks),
    // then node 4 wakes families back up and increments `rounds_completed` to 3.
    let tree_cuts_before_cd = metrics_delta
        .phase_sub_ticks
        .get(milp_model::kernel::metrics::Phase::TreeCuts.index())
        .copied()
        .unwrap_or(0);
    let _ = crate::branch::test_helpers::solve_relaxation_with_tree_cuts(
        req,
        &tr,
        &mut lp,
        eval::RelaxSolveTargets {
            cut_pool: Some(&mut cpool),
            metrics: &mut metrics_delta,
            emitted_cuts: &mut Vec::new(),
            applied_cut_refs: &mut Vec::new(),
        },
        &mut tree_cuts,
        &mut cut_sched,
        &mut clk,
    )
    .unwrap();
    let tree_cuts_after_cd = metrics_delta
        .phase_sub_ticks
        .get(milp_model::kernel::metrics::Phase::TreeCuts.index())
        .copied()
        .unwrap_or(0);
    assert_eq!(cut_sched.rounds_completed(), 2);
    assert_eq!(tree_cuts_before_cd, tree_cuts_after_cd);

    let _ = crate::branch::test_helpers::solve_relaxation_with_tree_cuts(
        req,
        &tr,
        &mut lp,
        eval::RelaxSolveTargets {
            cut_pool: Some(&mut cpool),
            metrics: &mut metrics_delta,
            emitted_cuts: &mut Vec::new(),
            applied_cut_refs: &mut Vec::new(),
        },
        &mut tree_cuts,
        &mut cut_sched,
        &mut clk,
    )
    .unwrap();
    assert_eq!(cut_sched.rounds_completed(), 3);

    // Work-share gate (`cum_tree_cuts <= cum_node_lp / 8 + 16_384 WU`) disables separation once
    // cumulative tree cuts exceed the share allowance.
    tree_cuts.cum_tree_cuts_sub = clock::DetClock::work_units_to_sub_ticks(32_768);
    let rounds_before_gate = cut_sched.rounds_completed();
    let _ = crate::branch::test_helpers::solve_relaxation_with_tree_cuts(
        req,
        &tr,
        &mut lp,
        eval::RelaxSolveTargets {
            cut_pool: Some(&mut cpool),
            metrics: &mut metrics_delta,
            emitted_cuts: &mut Vec::new(),
            applied_cut_refs: &mut Vec::new(),
        },
        &mut tree_cuts,
        &mut cut_sched,
        &mut clk,
    )
    .unwrap();
    assert_eq!(cut_sched.rounds_completed(), rounds_before_gate);
    assert!(!cut_sched.cuts_active());

    // Resetting `cut_sched` clears `tree_cuts` cleanly for a new search phase.
    cut_sched = scheduler::CutSchedulerState::new(mip.cuts.strategy);
    tree_cuts.sync_reset_if_cleared(&cut_sched);
    let _ = crate::branch::test_helpers::solve_relaxation_with_tree_cuts(
        req,
        &tr,
        &mut lp,
        eval::RelaxSolveTargets {
            cut_pool: Some(&mut cpool),
            metrics: &mut metrics_delta,
            emitted_cuts: &mut Vec::new(),
            applied_cut_refs: &mut Vec::new(),
        },
        &mut tree_cuts,
        &mut cut_sched,
        &mut clk,
    )
    .unwrap();
    assert_eq!(cut_sched.rounds_completed(), 1);
    assert!(cut_sched.cuts_active());
}

#[test]
fn tree_cut_round_passes_live_tableau_to_separate_gomory_cuts() {
    use milp_core::clock;
    use milp_cuts::pool;
    use milp_model::kernel::cut;
    use milp_model::lp_bridge::session;
    use milp_model::policy;

    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    // 2 x0 + 2 x1 >= 3 has fractional LP optimum (1, 0.5); Gomory from live tableau cuts x0 + x1 >= 2.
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
    let mut lp = session::LpSession::from_problem(&ctx.problems.problem, mip.lp_bridge).unwrap();
    let tr = crate::branch::test_helpers::trail_from_problem(&ctx.problems.problem).unwrap();
    let mut cpool = pool::CutPool::with_capacity(64);
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let session::LpOutcome::Optimal { primal, .. } = lp
        .solve(
            session::LpRequest::from_policy(&mip.lp_bridge),
            None,
            &mut clk,
        )
        .unwrap()
    else {
        panic!("expected Optimal");
    };

    let nid = space_node::NodeId::new(0, 2);
    let mut node = store::StoredNode::root(nid, 0);
    node.tree.depth = 1;
    let mut cuts_policy = mip.cuts;
    cuts_policy.family_bits = 1_u32 << cut::SeparatorSlot::Gomory.bit();
    let mut metrics_delta = milp_model::kernel::metrics::MetricsDelta::default();
    let res = crate::branch::test_helpers::run_node_cut_round(
        tree_cuts::NodeCutRoundRequest {
            ctx: &ctx,
            node: &node,
            primals: &primal,
            cuts_policy,
            lp_cutoff: None,
            cancel: None,
        },
        &tr,
        &mut lp,
        &mut cpool,
        &mut metrics_delta,
        &mut clk,
    )
    .unwrap();
    assert!(
        res.cuts_applied_count >= 1,
        "expected live tableau Gomory cut at tree node, got 0"
    );
}

#[test]
fn tree_cuts_gate_uses_eligibility_and_work_share_without_node_count_cliff() {
    use milp_core::clock;
    use milp_cuts::control as scheduler;
    use milp_cuts::pool;
    use milp_model::lp_bridge::session;
    use milp_model::policy;

    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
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
    let mut lp = session::LpSession::from_problem(&ctx.problems.problem, mip.lp_bridge).unwrap();
    let tr = crate::branch::test_helpers::trail_from_problem(&ctx.problems.problem).unwrap();
    let mut cpool = pool::CutPool::with_capacity(64);
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut metrics_delta = milp_model::kernel::metrics::MetricsDelta::default();
    let mut tree_cuts = tree_cuts::TreeCutController::default();
    let mut cut_sched = scheduler::CutSchedulerState::new(mip.cuts.strategy);

    let nid = space_node::NodeId::new(0, 1);
    let mut node = store::StoredNode::root(nid, 0);
    node.tree.depth = 1;

    let ineligible_req = eval::RelaxSolveRequest {
        ctx: &ctx,
        node: &node,
        mip: {
            let mut m = mip;
            m.cuts.node_rounds = policy::BoundCount::const_new(0);
            m
        },
        tree_cuts_enabled: policy::Switch::On,
        incumbent_bound: None,
        lp_cutoff: None,
        cancel: None,
    };
    let mut scratch = tree_cuts::round::NodeCutScratch::default();
    let _ = eval::solve_relaxation_with_tree_cuts_and_basis(
        ineligible_req,
        &tr,
        &mut lp,
        eval::RelaxSolveTargets {
            cut_pool: Some(&mut cpool),
            metrics: &mut metrics_delta,
            emitted_cuts: &mut Vec::new(),
            applied_cut_refs: &mut Vec::new(),
        },
        (&mut tree_cuts, &mut cut_sched, &mut scratch),
        &mut clk,
    )
    .unwrap();
    assert_eq!(cut_sched.rounds_completed(), 0);

    let eligible_req = eval::RelaxSolveRequest {
        mip,
        ..ineligible_req
    };
    let _ = eval::solve_relaxation_with_tree_cuts_and_basis(
        eligible_req,
        &tr,
        &mut lp,
        eval::RelaxSolveTargets {
            cut_pool: Some(&mut cpool),
            metrics: &mut metrics_delta,
            emitted_cuts: &mut Vec::new(),
            applied_cut_refs: &mut Vec::new(),
        },
        (&mut tree_cuts, &mut cut_sched, &mut scratch),
        &mut clk,
    )
    .unwrap();
    assert_eq!(cut_sched.rounds_completed(), 1);
}

#[test]
fn tree_cut_controller_honors_all_configured_families() {
    use milp_cuts::control::{self as scheduler, tree_policy};
    use milp_cuts::settings;
    use milp_model::kernel::cut;
    use milp_model::policy;

    let can_separate = |ctrl: &mut tree_cuts::TreeCutController,
                        pol: policy::CutsPolicy,
                        depth: u32,
                        sched: &mut scheduler::CutSchedulerState| {
        let decision = ctrl.evaluate_node(
            pol,
            depth,
            None,
            None,
            tree_policy::IncumbentDominationMode::EqualPermitted,
            sched,
        );
        decision
            .is_eligible()
            .then_some(decision.active_family_bits)
    };

    let mut cuts_pol = policy::CutsPolicy::default();
    cuts_pol.family_bits = settings::FamilyMask::ALL.bits();
    let mut sched = scheduler::CutSchedulerState::new(cuts_pol.strategy);
    let mut ctrl = tree_cuts::TreeCutController::default();

    let active = can_separate(&mut ctrl, cuts_pol, 1, &mut sched)
        .expect("all configured families should be active");
    let mask = settings::FamilyMask::new(active);
    for slot in cut::SeparatorSlot::ALL {
        assert!(
            mask.contains(slot),
            "expected configured family {slot:?} to remain enabled"
        );
    }

    let aux_bits = (1_u32 << cut::SeparatorSlot::Flow.bit())
        | (1_u32 << cut::SeparatorSlot::StrongCg.bit())
        | (1_u32 << cut::SeparatorSlot::Implied.bit());
    cuts_pol.family_bits = aux_bits;
    assert_eq!(
        can_separate(&mut ctrl, cuts_pol, 1, &mut sched),
        Some(aux_bits)
    );
}

#[test]
fn adaptive_tree_cuts_allow_deep_bound_defining_nodes_and_throttle_distant_shallow_nodes() {
    use milp_core::clock;
    use milp_cuts::control as scheduler;
    use milp_cuts::control::tree_policy;
    use milp_cuts::pool;
    use milp_model::kernel::cut;
    use milp_model::lp_bridge::session;
    use milp_model::policy;

    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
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
    let mut mip = policy::MipPolicy::default();
    mip.cuts.family_bits = 1_u32 << cut::SeparatorSlot::Gomory.bit();
    let mut lp = session::LpSession::from_problem(&ctx.problems.problem, mip.lp_bridge).unwrap();
    let tr = crate::branch::test_helpers::trail_from_problem(&ctx.problems.problem).unwrap();
    let mut cpool = pool::CutPool::with_capacity(64);
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut metrics_delta = milp_model::kernel::metrics::MetricsDelta::default();
    let mut tree_cuts = tree_cuts::TreeCutController::default();
    let mut cut_sched = scheduler::CutSchedulerState::new(mip.cuts.strategy);

    // Deep node (depth = 20, far beyond legacy node_max_depth = 4) at global bound separates cuts!
    let global_best = number::Rational::from(2_i64);
    let inc = number::Rational::from(10_i64);
    tree_cuts.set_global_dual_bound(Some(&global_best));

    let nid_deep = space_node::NodeId::new(0, 20);
    let mut deep_node = store::StoredNode::root(nid_deep, 0);
    deep_node.tree.depth = 20;
    let deep_req = eval::RelaxSolveRequest {
        ctx: &ctx,
        node: &deep_node,
        mip,
        tree_cuts_enabled: policy::Switch::On,
        incumbent_bound: Some(&inc),
        lp_cutoff: None,
        cancel: None,
    };
    let _ = crate::branch::test_helpers::solve_relaxation_with_tree_cuts(
        deep_req,
        &tr,
        &mut lp,
        eval::RelaxSolveTargets {
            cut_pool: Some(&mut cpool),
            metrics: &mut metrics_delta,
            emitted_cuts: &mut Vec::new(),
            applied_cut_refs: &mut Vec::new(),
        },
        &mut tree_cuts,
        &mut cut_sched,
        &mut clk,
    )
    .unwrap();
    assert_eq!(cut_sched.rounds_completed(), 1);
    assert!(cut_sched.total_cuts_applied() >= 1);
    assert_eq!(
        tree_cuts
            .family_tracker
            .fail_streak(cut::SeparatorSlot::Gomory),
        0
    );
    assert!(
        tree_cuts
            .family_tracker
            .efficacy_ema(cut::SeparatorSlot::Gomory)
            > 0.0
    );

    // Shallow node (depth = 2) far above global bound is smoothly throttled without running separation.
    let far_lb = number::Rational::from(8_i64);
    let dec_shallow = tree_cuts.evaluate_node(
        mip.cuts,
        2,
        Some(&far_lb),
        Some(&inc),
        tree_policy::IncumbentDominationMode::EqualPermitted,
        &mut cut_sched,
    );
    assert!(!dec_shallow.is_eligible());
    assert_eq!(
        dec_shallow.eligibility,
        tree_policy::NodeCutEligibility::FarFromGlobalBound
    );
}

#[test]
fn tree_cut_controller_advances_global_bound_avoids_nnz_ratchet_and_respects_allowance() {
    use milp_core::clock;
    use milp_cuts::control as scheduler;
    use milp_cuts::control::tree_policy;
    use milp_cuts::pool;
    use milp_model::kernel::cut;
    use milp_model::lp_bridge::session;
    use milp_model::policy;

    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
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
    let tr = crate::branch::test_helpers::trail_from_problem(&ctx.problems.problem).unwrap();
    let mut lp = session::LpSession::from_problem(&ctx.problems.problem, mip.lp_bridge).unwrap();
    let mut cpool = pool::CutPool::with_capacity(32);
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut metrics_delta = milp_model::kernel::metrics::MetricsDelta::default();
    let mut tree_cuts = tree_cuts::TreeCutController::default();
    let mut cut_sched = scheduler::CutSchedulerState::new(mip.cuts.strategy);

    // 1. Advancing coordinator global dual bound from 100 -> 118 with incumbent 120 keeps
    //    depth-10 node at 118 eligible with bound_weight = 1.0 (never stalled at 100).
    let b100 = number::Rational::from(100_i64);
    let b118 = number::Rational::from(118_i64);
    let inc120 = number::Rational::from(120_i64);
    tree_cuts.observe_node_bound(Some(&b100));
    tree_cuts.set_global_dual_bound(Some(&b118));
    let dec_adv = tree_cuts.evaluate_node(
        mip.cuts,
        10,
        Some(&b118),
        Some(&inc120),
        tree_policy::IncumbentDominationMode::EqualPermitted,
        &mut cut_sched,
    );
    assert!(dec_adv.is_eligible());
    assert!((dec_adv.bound_weight - 1.0).abs() < 1e-12);

    // 2. Fluctuating dynamic cut footprint (10x20 -> 1x2 -> 10x2) never ratchets phantom nnz.
    tree_cuts.update_lp_footprint(100, 400, 10, 200);
    tree_cuts.update_lp_footprint(100, 400, 1, 2);
    tree_cuts.update_lp_footprint(100, 400, 10, 20);
    let snap = tree_cuts.lp_size_snapshot().expect("lp_size_snapshot");
    assert_eq!(snap.current_rows, 110);
    assert_eq!(snap.current_nnz, 420);
    let hd = tree_policy::DensityHeadroom::compute(
        snap,
        &tree_policy::TreeCutPolicy::from_policy(mip.cuts),
    );
    assert!(
        hd.pressure_milli() <= 260,
        "sparse cuts must not inflate phantom nnz pressure (10% row growth / 1.4x cap = 250): {}",
        hd.pressure_milli()
    );

    // 3. node_round_budget strictly respects tiny work_allowance_sub_ticks and small budget_scale.
    let ctrl = tree_cuts.build_node_controller(mip.cuts, 10, &ctx, 50_000, None, &cpool);
    let tiny_allow_dec = tree_policy::NodeCutDecision {
        eligibility: tree_policy::NodeCutEligibility::Eligible,
        bound_weight: 0.06,
        density_headroom: hd,
        budget_scale: 0.015,
        work_allowance_sub_ticks: 1,
        active_family_bits: 1_u32 << cut::SeparatorSlot::Gomory.bit(),
    };
    let b_tiny = tree_cuts.node_round_budget(&ctrl, &tiny_allow_dec, &cut_sched);
    assert_eq!(b_tiny.work_remaining, 1);

    let scaled_dec = tree_policy::NodeCutDecision {
        work_allowance_sub_ticks: clock::DetClock::work_units_to_sub_ticks(1_000_000),
        ..tiny_allow_dec
    };
    let b_scaled = tree_cuts.node_round_budget(&ctrl, &scaled_dec, &cut_sched);
    assert!(
        b_scaled.work_remaining < tree_cuts::MIN_TREE_CUT_WORK_SUB_TICKS,
        "small budget_scale must not be flattened up to 16_384 WU ({})",
        b_scaled.work_remaining
    );

    // 4. Unexecuted trailing families (budget-starved) keep fail_streak == 0 in record_round_outcome.
    let _ = lp
        .solve(
            session::LpRequest::from_policy(&mip.lp_bridge),
            None,
            &mut clk,
        )
        .unwrap();
    let nid = space_node::NodeId::new(0, 3);
    let mut node = store::StoredNode::root(nid, 0);
    node.tree.depth = 5;
    let req = eval::RelaxSolveRequest {
        ctx: &ctx,
        node: &node,
        mip,
        tree_cuts_enabled: policy::Switch::On,
        incumbent_bound: None,
        lp_cutoff: None,
        cancel: None,
    };
    let mut stats = tree_cuts::NodeCutRoundStats {
        applied_total: 0,
        nnz_applied: 0,
        sep_work: 100,
        lp_resolve_work: 0,
        applied_by_slot: [0; cut::SeparatorSlot::ALL.len()],
        efficacy_sum_by_slot: [0.0; cut::SeparatorSlot::ALL.len()],
        ran_family_mask: 1_u32 << cut::SeparatorSlot::Gomory.bit(),
        structural_skipped_mask: 0,
        added_rows: 0,
        added_nnz: 0,
    };
    let _ = &mut stats;
    let mut local_ctrl = tree_cuts.build_node_controller(mip.cuts, 5, &ctx, 50_000, None, &cpool);
    tree_cuts.record_round_outcome(req, None, stats, None, (&mut local_ctrl, &mut cut_sched));
    assert_eq!(
        tree_cuts
            .family_tracker
            .fail_streak(cut::SeparatorSlot::Gomory),
        1
    );
    assert_eq!(
        tree_cuts
            .family_tracker
            .fail_streak(cut::SeparatorSlot::Implied),
        0
    );
    assert_eq!(
        tree_cuts
            .family_tracker
            .fail_streak(cut::SeparatorSlot::Cglp),
        0
    );
    let _ = (&tr, &mut cpool, &mut metrics_delta);
}

#[test]
fn dominated_and_disabled_nodes_pay_zero_tree_cut_scan_ticks() {
    use milp_core::clock;
    use milp_cuts::control as scheduler;
    use milp_cuts::pool;
    use milp_model::lp_bridge::session;
    use milp_model::policy;

    let mut b = builder::Builder::new();
    let x = b.add_binary().unwrap();
    let y = b.add_binary().unwrap();
    b.add_linear_domain(
        vec![(x, 2), (y, 2)],
        domain::Range::AtLeast(3),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    b.add_level(
        objective::Sense::Minimize,
        vec![(x, 3), (y, 5)],
        0_i64,
        objective::HoldRule::Exact,
    )
    .unwrap();
    let prob = Arc::new(b.build().unwrap());
    let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).unwrap();
    let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
    let mip = policy::MipPolicy::default();
    let tr = crate::branch::test_helpers::trail_from_problem(&ctx.problems.problem).unwrap();
    let mut lp = session::LpSession::from_problem(&ctx.problems.problem, mip.lp_bridge).unwrap();
    // Append dynamic cut rows onto the LP session so `dynamic_cut_footprint().2 > 0`.
    let _ = lp
        .append_integer_rows(&[(&[(x, 1), (y, 1)], domain::Range::AtMost(2))])
        .unwrap();
    assert!(lp.dynamic_cut_footprint().2 > 0);

    let mut cpool = pool::CutPool::with_capacity(16);
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut tree_cuts = tree_cuts::TreeCutController::default();
    let mut cut_sched = scheduler::CutSchedulerState::new(mip.cuts.strategy);
    let mut node = store::StoredNode::root(space_node::NodeId::new(0, 1), 0);
    node.tree.depth = 3;

    // 1. Dominated node (`incumbent = 0 <= lp_bound`) must pay zero `TreeCuts` scan ticks.
    let mut md_dom = milp_model::kernel::metrics::MetricsDelta::default();
    let mut emitted = Vec::new();
    let mut applied = Vec::new();
    let dom_inc = number::Rational::from(0_i64);
    let mut scratch = tree_cuts::round::NodeCutScratch::default();
    let _ = eval::solve_relaxation_with_tree_cuts_and_basis(
        eval::RelaxSolveRequest {
            ctx: &ctx,
            node: &node,
            mip,
            tree_cuts_enabled: policy::Switch::On,
            incumbent_bound: Some(&dom_inc),
            lp_cutoff: None,
            cancel: None,
        },
        &tr,
        &mut lp,
        eval::RelaxSolveTargets {
            cut_pool: Some(&mut cpool),
            metrics: &mut md_dom,
            emitted_cuts: &mut emitted,
            applied_cut_refs: &mut applied,
        },
        (&mut tree_cuts, &mut cut_sched, &mut scratch),
        &mut clk,
    )
    .unwrap();
    assert_eq!(
        md_dom
            .phase_sub_ticks
            .get(milp_model::kernel::metrics::Phase::TreeCuts.index())
            .copied()
            .unwrap_or(0),
        0,
        "dominated node must pay zero TreeCuts scan ticks"
    );

    // 2. Policy-disabled node (`node_rounds = 0`) must also pay zero `TreeCuts` scan ticks.
    let mut mip_dis = mip;
    mip_dis.cuts.node_rounds = policy::BoundCount::const_new(0);
    let mut md_dis = milp_model::kernel::metrics::MetricsDelta::default();
    let _ = eval::solve_relaxation_with_tree_cuts_and_basis(
        eval::RelaxSolveRequest {
            ctx: &ctx,
            node: &node,
            mip: mip_dis,
            tree_cuts_enabled: policy::Switch::On,
            incumbent_bound: None,
            lp_cutoff: None,
            cancel: None,
        },
        &tr,
        &mut lp,
        eval::RelaxSolveTargets {
            cut_pool: Some(&mut cpool),
            metrics: &mut md_dis,
            emitted_cuts: &mut emitted,
            applied_cut_refs: &mut applied,
        },
        (&mut tree_cuts, &mut cut_sched, &mut scratch),
        &mut clk,
    )
    .unwrap();
    assert_eq!(
        md_dis
            .phase_sub_ticks
            .get(milp_model::kernel::metrics::Phase::TreeCuts.index())
            .copied()
            .unwrap_or(0),
        0,
        "policy-disabled node must pay zero TreeCuts scan ticks"
    );
}

/// Runs one cut round at a depth-0 node over `2x + 2y + 2z >= 3` after `shape` moved `z`'s upper
/// bound to `0`, which is what makes `x + y >= 2` separable.
fn root_node_round_with_fixed_z(
    reason: milp_model::kernel::trail::TrailReason,
    sym_taint: bool,
) -> tree_cuts::NodeCutRoundResult {
    use milp_core::clock;
    use milp_cuts::pool;
    use milp_model::lp_bridge::session;
    use milp_model::policy;

    let mut b = builder::Builder::new();
    let x = b.add_binary().unwrap();
    let y = b.add_binary().unwrap();
    let z = b.add_binary().unwrap();
    b.add_linear_domain(
        vec![(x, 2), (y, 2), (z, 2)],
        domain::Range::AtLeast(3),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    b.add_level(
        objective::Sense::Minimize,
        vec![(x, 3), (y, 5), (z, 4)],
        0_i64,
        objective::HoldRule::Exact,
    )
    .unwrap();
    let prob = Arc::new(b.build().unwrap());
    let bundle = state::ProblemBundle::unreduced(prob).unwrap();
    let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
    let mip = policy::MipPolicy::default();
    let mut tr = crate::branch::test_helpers::trail_from_problem(&ctx.problems.problem).unwrap();
    let mut lp = session::LpSession::from_problem(&ctx.problems.problem, mip.lp_bridge).unwrap();
    tr.tighten(
        z,
        domain::Side::Upper,
        0,
        reason,
        trail::BoxOrigin::Exact,
        sym_taint,
    )
    .unwrap();
    let _ = lp.tighten_column(z, domain::Side::Upper, 0).unwrap();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let session::LpOutcome::Optimal { primal, .. } = lp
        .solve(
            session::LpRequest::from_policy(&mip.lp_bridge),
            None,
            &mut clk,
        )
        .unwrap()
    else {
        panic!("relaxation is feasible and bounded");
    };
    let node = store::StoredNode::root(space_node::NodeId::new(0, 0), 0);
    let mut cpool = pool::CutPool::with_capacity(16);
    let mut md = milp_model::kernel::metrics::MetricsDelta::default();
    let res = crate::branch::test_helpers::run_node_cut_round(
        tree_cuts::NodeCutRoundRequest {
            ctx: &ctx,
            node: &node,
            primals: &primal,
            cuts_policy: mip.cuts,
            lp_cutoff: None,
            cancel: None,
        },
        &tr,
        &mut lp,
        &mut cpool,
        &mut md,
        &mut clk,
    )
    .unwrap();
    assert!(res.cuts_applied_count > 0, "the round must separate a cut");
    res
}

#[test]
fn cuts_from_cutoff_fixed_root_bounds_never_outlive_their_level() {
    use milp_model::kernel::trail as kernel_trail;

    let active = objective::LevelId::new(0);
    let plain = root_node_round_with_fixed_z(kernel_trail::TrailReason::Root, false);
    assert!(!plain.emitted_cuts.is_empty());

    let cutoff = root_node_round_with_fixed_z(
        kernel_trail::TrailReason::ObjectiveCutoff { level: active },
        false,
    );
    assert!(!cutoff.emitted_cuts.is_empty());
    for cut in &cutoff.emitted_cuts {
        assert_eq!(cut.validity().reach(), validity::Reach::Level(active));
    }
}

#[test]
fn cuts_from_symmetry_tainted_root_bounds_are_never_promoted() {
    use milp_model::kernel::trail as kernel_trail;

    let tainted = root_node_round_with_fixed_z(kernel_trail::TrailReason::Symmetry, true);
    assert!(tainted.emitted_cuts.is_empty());
}
