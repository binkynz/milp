use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{column, metadata};
use milp_core::space::node as space_node;
use milp_model::policy;

use super::super::probe_eval;
use super::super::scoring;
use crate::branch::{self, probe, pseudocost, select, state, strong_cache, test_helpers};

#[test]
fn zero_gain_probes_trigger_sb_cooldown_and_batch_multiple_forced_fixings() {
    use milp_model::lp_bridge::session;

    let mut mb = milp_core::problem::builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let x2 = mb.add_binary().unwrap();
    // Constraint forces x0=1 when x0<=0 fails, while x1 and x2 remain fractional.
    mb.add_linear_domain(
        vec![(x0, 2), (x1, 1), (x2, 1)],
        domain::Range::AtLeast(3),
        milp_core::problem::constraint::Origin::Model(milp_core::problem::constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        milp_core::problem::objective::Sense::Minimize,
        vec![(x0, 1), (x1, 0), (x2, 0)],
        0_i64,
        milp_core::problem::objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let lp_pol = policy::LpBridgePolicy::default();
    let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let parent_obj = match lp
        .solve(session::LpRequest::from_policy(&lp_pol), None, &mut clk)
        .unwrap()
    {
        session::LpOutcome::Optimal {
            objective_approx, ..
        } => objective_approx,
        other => panic!("unexpected LP outcome {other:?}"),
    };

    let mut tr = test_helpers::trail_from_problem(&prob).unwrap();
    let mut sel = select::ReliabilitySelector::new(3);
    let pol = policy::BranchPolicy::default();
    let metrics = milp_model::kernel::metrics::Metrics::new();
    let cands = vec![
        branch::BranchCandidate {
            col: x0,
            lp_value: 0.5,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 1_000,
            inference_gain_ppm: 0,
            priority_class: metadata::PriorityClass::new(0),
        },
        branch::BranchCandidate {
            col: x1,
            lp_value: 0.5,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 100,
            inference_gain_ppm: 0,
            priority_class: metadata::PriorityClass::new(0),
        },
        branch::BranchCandidate {
            col: x2,
            lp_value: 0.5,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 10,
            inference_gain_ppm: 0,
            priority_class: metadata::PriorityClass::new(0),
        },
    ];

    // Probing x0 triggers TightenedResolve and suppresses stale `parent_obj` pseudocost
    // recording for x1.
    let out = sel
        .select_with_lp(
            branch::BranchInput {
                node_id: space_node::NodeId::new(0, 0),
                depth: 0,
                policy: &pol,
                candidates: &cands,
                metrics: &metrics,
            },
            select::LpSelectContext::new(parent_obj, None, 0),
            &mut lp,
            &mut tr,
            None,
            &mut clk,
        )
        .unwrap();
    assert_eq!(
        out,
        select::LpSelectOutcome::TightenedResolve(vec![branch::DomainBoundChange::new(
            x0,
            domain::Side::Lower,
            1,
        )])
    );
    assert!(sel.table().entry(x0).is_some());
    assert!(sel.table().entry(x1).is_none());

    // Zero-gain arms must classify as ZeroGain and activate cooldown after trigger rounds.
    let zero_arm = crate::branch::probe::ProbeArmOutcome::Optimal {
        objective_approx: 10.0,
        safe_bound: None,
        gain: 0.0,
    };
    assert!(!super::arm_is_productive(&zero_arm, 10.0));
    for _ in 0..pol.sb_backoff.zero_gain_trigger_rounds.get() {
        sel.table_mut()
            .note_sb_round_outcome(branch::SbRoundOutcome::ZeroGain, pol.sb_backoff);
    }
    assert!(sel.table().in_cooldown());

    // Root (depth 0) keeps full lookahead, while deeper nodes decay smoothly by depth and
    // `combined_scale_ppm`.
    let root_budget = super::compute_sb_budget(
        &branch::BranchInput {
            node_id: space_node::NodeId::new(0, 0),
            depth: 0,
            policy: &pol,
            candidates: &cands,
            metrics: &metrics,
        },
        0,
        false,
        cands.len(),
        cands.len(),
    );
    assert_eq!(root_budget.eff_lookahead, 8);
    assert_eq!(root_budget.max_probes, 32);

    let shallow_budget = super::compute_sb_budget(
        &branch::BranchInput {
            node_id: space_node::NodeId::new(0, 0),
            depth: 2,
            policy: &pol,
            candidates: &cands,
            metrics: &metrics,
        },
        0,
        false,
        cands.len(),
        cands.len(),
    );
    assert!(shallow_budget.eff_lookahead < root_budget.eff_lookahead);
    assert!(shallow_budget.max_probes < root_budget.max_probes);

    let mid_budget = super::compute_sb_budget(
        &branch::BranchInput {
            node_id: space_node::NodeId::new(0, 0),
            depth: 6,
            policy: &pol,
            candidates: &cands,
            metrics: &metrics,
        },
        0,
        false,
        cands.len(),
        cands.len(),
    );
    assert!(mid_budget.eff_lookahead <= shallow_budget.eff_lookahead);
    assert!(mid_budget.max_probes < shallow_budget.max_probes);

    let deep_budget = super::compute_sb_budget(
        &branch::BranchInput {
            node_id: space_node::NodeId::new(0, 0),
            depth: 7,
            policy: &pol,
            candidates: &cands,
            metrics: &metrics,
        },
        0,
        false,
        cands.len(),
        cands.len(),
    );
    assert!(deep_budget.eff_lookahead <= mid_budget.eff_lookahead);
    assert!(deep_budget.max_probes <= mid_budget.max_probes);

    let shallow_reliable = super::compute_sb_budget(
        &branch::BranchInput {
            node_id: space_node::NodeId::new(0, 0),
            depth: 2,
            policy: &pol,
            candidates: &cands,
            metrics: &metrics,
        },
        0,
        false,
        cands.len(),
        0,
    );
    assert!(shallow_reliable.eff_lookahead < shallow_budget.eff_lookahead);
    assert!(shallow_reliable.max_probes < shallow_budget.max_probes);

    // At depth >= 9, lookahead and probe counts remain >= 1 so SB stays active when unreliable
    // candidates remain.
    let very_deep_budget = super::compute_sb_budget(
        &branch::BranchInput {
            node_id: space_node::NodeId::new(0, 0),
            depth: 9,
            policy: &pol,
            candidates: &cands,
            metrics: &metrics,
        },
        0,
        false,
        cands.len(),
        cands.len(),
    );
    assert!(very_deep_budget.eff_lookahead >= 1);
    assert!(very_deep_budget.max_probes >= 1);
    assert!(very_deep_budget.allow_sb);

    // Zero-gain streak halves `work_cap` cleanly while honoring the 2,048 WU floor.
    let mut rich_metrics = milp_model::kernel::metrics::Metrics::new();
    rich_metrics.record_phase(
        milp_model::kernel::metrics::Phase::NodeLp,
        clock::DetClock::work_units_to_sub_ticks(32_768),
    );
    let streak0 = super::compute_sb_budget_with_streak(
        &branch::BranchInput {
            node_id: space_node::NodeId::new(0, 0),
            depth: 0,
            policy: &pol,
            candidates: &cands,
            metrics: &rich_metrics,
        },
        0,
        false,
        cands.len(),
        cands.len(),
        0,
    );
    let streak2 = super::compute_sb_budget_with_streak(
        &branch::BranchInput {
            node_id: space_node::NodeId::new(0, 0),
            depth: 0,
            policy: &pol,
            candidates: &cands,
            metrics: &rich_metrics,
        },
        0,
        false,
        cands.len(),
        cands.len(),
        2,
    );
    let streak8 = super::compute_sb_budget_with_streak(
        &branch::BranchInput {
            node_id: space_node::NodeId::new(0, 0),
            depth: 0,
            policy: &pol,
            candidates: &cands,
            metrics: &rich_metrics,
        },
        0,
        false,
        cands.len(),
        cands.len(),
        8,
    );
    assert!(streak2.work_cap < streak0.work_cap);
    assert_eq!(streak8.work_cap, select::MIN_SB_WORK_CAP_SUB_TICKS);

    // Reset trail and LP back to initial optimal state before cooldown/backoff checks.
    let mut tr_cd = test_helpers::trail_from_problem(&prob).unwrap();
    let mut lp_cd = session::LpSession::from_problem(&prob, lp_pol).unwrap();
    let _ = lp_cd
        .solve(session::LpRequest::from_policy(&lp_pol), None, &mut clk)
        .unwrap();

    // Depth 1 preserves active cooldown and zero_gain_streak without resetting them; depth 0
    // bypasses cooldown without clearing zero_gain_streak on a zero-gain round.
    let mut sel_shallow = select::ReliabilitySelector::new(3);
    for _ in 0..pol.sb_backoff.zero_gain_trigger_rounds.get() {
        sel_shallow
            .table_mut()
            .note_sb_round_outcome(branch::SbRoundOutcome::ZeroGain, pol.sb_backoff);
    }
    sel_shallow.zero_gain_streak = 3;
    assert!(sel_shallow.table().in_cooldown());
    let two_cands = [
        branch::BranchCandidate {
            col: x1,
            lp_value: 0.5,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 100,
            inference_gain_ppm: 0,
            priority_class: metadata::PriorityClass::new(0),
        },
        branch::BranchCandidate {
            col: x2,
            lp_value: 0.5,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 50,
            inference_gain_ppm: 0,
            priority_class: metadata::PriorityClass::new(0),
        },
    ];
    let _ = sel_shallow
        .select_with_lp(
            branch::BranchInput {
                node_id: space_node::NodeId::new(0, 0),
                depth: 1,
                policy: &pol,
                candidates: &two_cands,
                metrics: &metrics,
            },
            select::LpSelectContext::new(1.0, None, 0),
            &mut lp_cd,
            &mut tr_cd,
            None,
            &mut clk,
        )
        .unwrap();
    assert!(sel_shallow.table().in_cooldown());
    assert_eq!(sel_shallow.zero_gain_streak, 3);

    // Depth 0 bypasses cooldown to probe, and zero-gain candidates emit ZeroGain.
    let _ = sel_shallow
        .select_with_lp(
            branch::BranchInput {
                node_id: space_node::NodeId::new(0, 0),
                depth: 0,
                policy: &pol,
                candidates: &two_cands,
                metrics: &metrics,
            },
            select::LpSelectContext::new(1.0, None, 0),
            &mut lp_cd,
            &mut tr_cd,
            None,
            &mut clk,
        )
        .unwrap();
    assert_eq!(sel_shallow.zero_gain_streak, 4);
    let pending = sel_shallow.take_pending();
    assert!(
        pending
            .sb_rounds
            .contains(&branch::SbRoundOutcome::ZeroGain)
    );

    // Probing zero-gain candidates at depth >= 3 triggers cooldown up to policy.sb_backoff.max_shift
    // (default 5 -> 4 << 5 = 128 nodes max).
    let mut sel_cd = select::ReliabilitySelector::new(5);
    for _ in 0..pol.sb_backoff.zero_gain_trigger_rounds.get() {
        let _ = sel_cd
            .select_with_lp(
                branch::BranchInput {
                    node_id: space_node::NodeId::new(0, 0),
                    depth: 3,
                    policy: &pol,
                    candidates: &two_cands,
                    metrics: &metrics,
                },
                select::LpSelectContext::new(1.0, None, 0),
                &mut lp_cd,
                &mut tr_cd,
                None,
                &mut clk,
            )
            .unwrap();
    }
    assert!(sel_cd.table().in_cooldown());

    let mut pol_cooldown = pol;
    pol_cooldown.scoring.reliability_threshold = policy::PositiveCount::const_new(32);
    for _ in 0..pol_cooldown
        .sb_backoff
        .zero_gain_trigger_rounds
        .get()
        .saturating_add(6)
    {
        if sel_cd.table().in_cooldown() {
            for _ in 0..128 {
                sel_cd.table_mut().step_node();
            }
            assert!(!sel_cd.table().in_cooldown());
        }
        let _ = sel_cd
            .select_with_lp(
                branch::BranchInput {
                    node_id: space_node::NodeId::new(0, 0),
                    depth: 3,
                    policy: &pol_cooldown,
                    candidates: &two_cands,
                    metrics: &metrics,
                },
                select::LpSelectContext::new(1.0, None, 0),
                &mut lp_cd,
                &mut tr_cd,
                None,
                &mut clk,
            )
            .unwrap();
    }
    assert!(sel_cd.table().in_cooldown());
    for _ in 0..64 {
        sel_cd.table_mut().step_node();
    }
    assert!(sel_cd.table().in_cooldown());
    for _ in 0..64 {
        sel_cd.table_mut().step_node();
    }
    assert!(!sel_cd.table().in_cooldown());
}

#[test]
fn forced_fixing_stops_probing_immediately_without_stale_probes() {
    use milp_model::lp_bridge::session;

    let mut mb = milp_core::problem::builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let x2 = mb.add_binary().unwrap();
    let x3 = mb.add_binary().unwrap();
    // Two independent implications: 2 x0 + 2 x1 >= 3 and 2 x2 + 2 x3 >= 3.
    // Probing x1 and x3 fixes BOTH x1>=1 and x3>=1 in one batch while suppressing stale
    // `parent_obj` pseudocost recording on x3.
    mb.add_linear_domain(
        vec![(x0, 2), (x1, 2)],
        domain::Range::AtLeast(3),
        milp_core::problem::constraint::Origin::Model(milp_core::problem::constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_linear_domain(
        vec![(x2, 2), (x3, 2)],
        domain::Range::AtLeast(3),
        milp_core::problem::constraint::Origin::Model(milp_core::problem::constraint::Tag::new(1)),
    )
    .unwrap();
    mb.add_level(
        milp_core::problem::objective::Sense::Minimize,
        vec![(x0, 1), (x1, 2), (x2, 1), (x3, 2)],
        0_i64,
        milp_core::problem::objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let lp_pol = policy::LpBridgePolicy::default();
    let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let session::LpOutcome::Optimal {
        objective_approx: parent_obj,
        ..
    } = lp
        .solve(session::LpRequest::from_policy(&lp_pol), None, &mut clk)
        .unwrap()
    else {
        panic!("expected Optimal");
    };

    let mut tr = test_helpers::trail_from_problem(&prob).unwrap();
    let mut sel = select::ReliabilitySelector::new(11);
    let pol = policy::BranchPolicy::default();
    let metrics = milp_model::kernel::metrics::Metrics::new();
    let cands = vec![
        branch::BranchCandidate {
            col: x1,
            lp_value: 0.5,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 100,
            inference_gain_ppm: 0,
            priority_class: metadata::PriorityClass::new(0),
        },
        branch::BranchCandidate {
            col: x3,
            lp_value: 0.5,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 50,
            inference_gain_ppm: 0,
            priority_class: metadata::PriorityClass::new(0),
        },
    ];

    let out = sel
        .select_with_lp(
            branch::BranchInput {
                node_id: space_node::NodeId::new(0, 0),
                depth: 0,
                policy: &pol,
                candidates: &cands,
                metrics: &metrics,
            },
            select::LpSelectContext::new(parent_obj, None, 0),
            &mut lp,
            &mut tr,
            None,
            &mut clk,
        )
        .unwrap();
    assert_eq!(
        out,
        select::LpSelectOutcome::TightenedResolve(vec![branch::DomainBoundChange::new(
            x1,
            domain::Side::Lower,
            1,
        )])
    );
    assert!(sel.table().entry(x1).is_some());
    assert!(sel.table().entry(x3).is_none());
}

#[test]
fn probe_arm_estimate_snaps_integer_and_grid_objectives() {
    use milp_core::problem::{builder, objective};
    use milp_exact::number;

    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let obj_id = mb.objective(vec![(x0, 6)]).unwrap();
    mb.level(objective::Level::new(
        obj_id,
        3_i128,
        Some(3_i128),
        objective::HoldRule::exact(),
        None,
        objective::Position::Last,
    ))
    .unwrap();
    let prob = mb.build().unwrap();
    let obj_state = state::ObjectiveState::from_problem(&prob, 0).unwrap();

    let arm = probe::ProbeArmOutcome::Optimal {
        objective_approx: 1.5,
        safe_bound: Some(number::Rational::new(7, 2).unwrap()),
        gain: 1.0,
    };
    // 7/2 + 3 = 13/2 = 6.5 -> snapped to grid=3 => 9.
    let est = super::probe_arm_estimate(&arm, Some(&obj_state), obj_state.offset);
    assert_eq!(est, number::Rational::from(9_i128));

    // Partial safe bound on Unsolved also snaps cleanly.
    let partial = probe::ProbeArmOutcome::Unsolved {
        partial_bound: Some(number::Rational::new(7, 2).unwrap()),
    };
    assert_eq!(
        super::probe_arm_estimate(&partial, Some(&obj_state), obj_state.offset),
        number::Rational::from(9_i128)
    );
}

#[test]
fn probe_cache_hits_same_stamp_misses_after_fixing_and_avoids_phantom_cooldown() {
    use milp_core::problem::{builder, constraint, objective};
    use milp_model::lp_bridge::session;

    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let x2 = mb.add_binary().unwrap();
    let x3 = mb.add_binary().unwrap();
    mb.add_linear_domain(
        vec![(x0, 2), (x1, 2)],
        domain::Range::AtLeast(3),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_linear_domain(
        vec![(x2, 2), (x3, 2)],
        domain::Range::AtLeast(1),
        constraint::Origin::Model(constraint::Tag::new(1)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1), (x1, 2), (x2, 1), (x3, 2)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let lp_pol = policy::LpBridgePolicy::default();
    let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let session::LpOutcome::Optimal {
        objective_approx: parent_obj,
        ..
    } = lp
        .solve(session::LpRequest::from_policy(&lp_pol), None, &mut clk)
        .unwrap()
    else {
        panic!("expected Optimal");
    };

    let mut tr = test_helpers::trail_from_problem(&prob).unwrap();
    let mut sel = select::ReliabilitySelector::new(9);
    let pol = policy::BranchPolicy::default();
    let metrics = milp_model::kernel::metrics::Metrics::new();
    let node_id = space_node::NodeId::new(1, 7);

    // Pre-seed cache for (epoch=1, seq=7) at resolve_pass=0 so pass 1 with identical cuts/trail
    // hits cleanly with zero LP pivots and zero phantom ZeroGain cooldown increments.
    let cands_branch = vec![
        super::make_test_cand(x2, 0.5, 500_000, 0),
        super::make_test_cand(x3, 0.5, 100_000, 0),
    ];
    sel.probe_cache.insert(
        strong_cache::NodeKey::new(1, node_id),
        x2,
        strong_cache::CachedProbeEntry {
            floor_val: 0,
            ceil_val: 1,
            parent_obj,
            down_gain: 1.0,
            up_gain: 2.0,
            down: strong_cache::CachedArmOutcome::Optimal {
                objective_approx: parent_obj + 1.0,
                safe_bound: None,
                gain: 1.0,
            },
            up: strong_cache::CachedArmOutcome::Optimal {
                objective_approx: parent_obj + 2.0,
                safe_bound: None,
                gain: 2.0,
            },
            probe_stamp: strong_cache::LpChangeStamp::new(0, 0, None, 0),
            last_access_seq: 0,
        },
    );
    // Set x3 above warm-up reliability threshold (`hi_obs = 8`) so only x2 is probed (hitting cache -> probes_done == 0).
    for _ in 0..8 {
        sel.table_mut()
            .record_observation(x3, branch::BranchDirection::Down, 0, 0);
        sel.table_mut()
            .record_observation(x3, branch::BranchDirection::Up, 0, 0);
    }
    let pivots_before = lp.counters().pivots;
    let _ = sel.take_pending();
    let out_cached = sel
        .select_with_lp(
            branch::BranchInput {
                node_id,
                depth: 1,
                policy: &pol,
                candidates: &cands_branch,
                metrics: &metrics,
            },
            select::LpSelectContext::new(parent_obj, None, 0).with_resolve_pass(1),
            &mut lp,
            &mut tr,
            None,
            &mut clk,
        )
        .unwrap();
    assert!(matches!(out_cached, select::LpSelectOutcome::Branch(_)));
    assert_eq!(lp.counters().pivots, pivots_before);
    assert!(sel.take_pending().sb_rounds.is_empty());
    assert!(sel.probe_cache.entries.is_empty());

    // When TightenedResolve mutates trail_len (`0 -> 1`), pass 1 MUST miss cleanly so stale
    // Optimal probes from before the fixing are re-probed rather than served blindly.
    let mut sel2 = select::ReliabilitySelector::new(10);
    let cands_tighten = vec![
        super::make_test_cand(x2, 0.5, 500_000, 0),
        super::make_test_cand(x1, 0.5, 100_000, 0),
    ];
    let out_tight = sel2
        .select_with_lp(
            branch::BranchInput {
                node_id,
                depth: 1,
                policy: &pol,
                candidates: &cands_tighten,
                metrics: &metrics,
            },
            select::LpSelectContext::new(parent_obj, None, 0),
            &mut lp,
            &mut tr,
            None,
            &mut clk,
        )
        .unwrap();
    assert!(matches!(
        out_tight,
        select::LpSelectOutcome::TightenedResolve(_)
    ));
    assert_eq!(sel2.probe_cache.entries.len(), 2);
    let _ = sel2.take_pending();
    let x2_obs_before = sel2
        .table()
        .entry(x2)
        .map_or(0, |e| e.down_obs.saturating_add(e.up_obs));
    let out_after_fix = sel2
        .select_with_lp(
            branch::BranchInput {
                node_id,
                depth: 1,
                policy: &pol,
                candidates: &cands_tighten,
                metrics: &metrics,
            },
            select::LpSelectContext::new(parent_obj, None, 0).with_resolve_pass(1),
            &mut lp,
            &mut tr,
            None,
            &mut clk,
        )
        .unwrap();
    assert!(matches!(out_after_fix, select::LpSelectOutcome::Branch(_)));
    assert!(!sel2.take_pending().sb_rounds.is_empty());
    let x2_obs_after = sel2
        .table()
        .entry(x2)
        .map_or(0, |e| e.down_obs.saturating_add(e.up_obs));
    assert!(x2_obs_after > x2_obs_before);
    assert!(sel2.probe_cache.entries.is_empty());

    // CleanFrontier restart resetting epoch back to 1 clears prior epoch's stale cache.
    sel2.probe_cache.insert(
        strong_cache::NodeKey::new(0, space_node::NodeId::new(1, 7)),
        x2,
        strong_cache::CachedProbeEntry {
            floor_val: 0,
            ceil_val: 1,
            parent_obj,
            down_gain: 1.0,
            up_gain: 2.0,
            down: strong_cache::CachedArmOutcome::Optimal {
                objective_approx: parent_obj + 1.0,
                safe_bound: None,
                gain: 1.0,
            },
            up: strong_cache::CachedArmOutcome::Optimal {
                objective_approx: parent_obj + 2.0,
                safe_bound: None,
                gain: 2.0,
            },
            probe_stamp: strong_cache::LpChangeStamp::new(0, 0, None, 0),
            last_access_seq: 0,
        },
    );
    let mut tr_fresh = test_helpers::trail_from_problem(&prob).unwrap();
    let _ = sel2
        .select_with_lp(
            branch::BranchInput {
                node_id: space_node::NodeId::new(1, 0),
                depth: 0,
                policy: &pol,
                candidates: &[super::make_test_cand(x2, 0.5, 100, 0)],
                metrics: &metrics,
            },
            select::LpSelectContext::new(parent_obj, None, 0),
            &mut lp,
            &mut tr_fresh,
            None,
            &mut clk,
        )
        .unwrap();
    assert!(sel2.probe_cache.entries.is_empty());
}

#[test]
fn select_with_lp_evicts_probe_cache_on_stopped_error() {
    use milp_core::problem::{builder, objective};
    use milp_model::kernel::metrics;
    use milp_model::lp_bridge::session;

    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let _ = mb
        .add_level(
            objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
    let prob = mb.build().unwrap();
    let mut lp =
        session::LpSession::from_problem(&prob, policy::LpBridgePolicy::default()).unwrap();
    let mut tr = test_helpers::trail_from_problem(&prob).unwrap();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let pol = policy::BranchPolicy::default();
    let metrics = metrics::Metrics::new();

    let node_id = space_node::NodeId::new(1, 7);
    let node_key = strong_cache::NodeKey::new(1, node_id);
    let sibling_key = strong_cache::NodeKey::new(1, space_node::NodeId::new(1, 8));
    let mut sel = select::ReliabilitySelector::new(5);
    let entry = strong_cache::CachedProbeEntry {
        floor_val: 0,
        ceil_val: 1,
        parent_obj: 0.0,
        down_gain: 1.0,
        up_gain: 2.0,
        down: strong_cache::CachedArmOutcome::Optimal {
            objective_approx: 1.0,
            safe_bound: None,
            gain: 1.0,
        },
        up: strong_cache::CachedArmOutcome::Optimal {
            objective_approx: 2.0,
            safe_bound: None,
            gain: 2.0,
        },
        probe_stamp: strong_cache::LpChangeStamp::new(0, 0, None, 0),
        last_access_seq: 0,
    };
    sel.probe_cache.insert(node_key, x0, entry.clone());
    sel.probe_cache.insert(sibling_key, x0, entry);

    let cancel = clock::CancelToken::new();
    cancel.cancel();
    let err = sel
        .select_with_lp(
            branch::BranchInput {
                node_id,
                depth: 0,
                policy: &pol,
                candidates: &[super::make_test_cand(x0, 0.5, 100, 0)],
                metrics: &metrics,
            },
            select::LpSelectContext::new(0.0, None, 0),
            &mut lp,
            &mut tr,
            Some(&cancel),
            &mut clk,
        )
        .unwrap_err();
    assert!(matches!(err, branch::BranchError::Stopped { .. }));
    assert!(
        sel.probe_cache
            .peek_child_bounds_opt(node_key, x0, 0, 1, None, 0)
            .is_none(),
        "stopped selection must evict cached probes for node_key"
    );
    assert!(
        sel.probe_cache
            .peek_child_bounds_opt(sibling_key, x0, 0, 1, None, 0)
            .is_some(),
        "eviction on stopped selection must not rely on generation sweep"
    );
}

#[test]
fn unsolved_arm_uses_partial_bound_gain_as_lower_bound_on_estimate() {
    use milp_exact::number;

    let pol = policy::BranchPolicy::default();
    let cand = super::make_test_cand(column::Id::new(0), 0.5, 0, 0);
    let mut table = branch::PseudocostTable::new();
    table.record_observation(cand.col, branch::BranchDirection::Down, 2_000_000, 1);
    let mut steering = pseudocost::SteeringTable::new();
    steering.observe_per_unit(cand.col, branch::BranchDirection::Down, 2.0);
    // Pseudocost estimate is 2.0 * 0.5 = 1.0.

    let ctx_present = probe_eval::ProbeEvalContext {
        parent_obj: 10.0,
        pseudo_cap: None,
        inc_presence: select::IncumbentPresence::Present,
        primal_urgency: 0.5,
        scoring: &pol.scoring,
    };

    // Larger partial bound (14.0 -> gain 4.0 > est 1.0) lifts the score gain cleanly.
    let strong_partial = strong_cache::CachedArmOutcome::Unsolved {
        partial_bound: Some(number::Rational::from(14_i64)),
    };
    let g_strong = scoring::conditioned_cached_arm_gain(
        &strong_partial,
        None,
        &cand,
        branch::BranchDirection::Down,
        (&table, &steering),
        ctx_present,
    );
    assert!((g_strong - 4.0).abs() < 1e-12, "got {g_strong}");

    // Smaller partial bound (10.5 -> gain 0.5 < est 1.0) keeps the pseudocost estimate.
    let weak_partial = strong_cache::CachedArmOutcome::Unsolved {
        partial_bound: Some(number::Rational::new(21, 2).unwrap()),
    };
    let g_weak = scoring::conditioned_cached_arm_gain(
        &weak_partial,
        None,
        &cand,
        branch::BranchDirection::Down,
        (&table, &steering),
        ctx_present,
    );
    assert!((g_weak - 1.0).abs() < 1e-12, "got {g_weak}");

    // Partial bound below parent objective (9.0) or non-finite parent_obj keeps estimate safely.
    let below_parent = strong_cache::CachedArmOutcome::Unsolved {
        partial_bound: Some(number::Rational::from(9_i64)),
    };
    let g_below = scoring::conditioned_cached_arm_gain(
        &below_parent,
        None,
        &cand,
        branch::BranchDirection::Down,
        (&table, &steering),
        ctx_present,
    );
    assert!((g_below - 1.0).abs() < 1e-12, "got {g_below}");

    let ctx_nan = probe_eval::ProbeEvalContext {
        parent_obj: f64::NAN,
        ..ctx_present
    };
    let g_nan = scoring::conditioned_cached_arm_gain(
        &strong_partial,
        None,
        &cand,
        branch::BranchDirection::Down,
        (&table, &steering),
        ctx_nan,
    );
    assert!((g_nan - 1.0).abs() < 1e-12, "got {g_nan}");

    // Pre-incumbent pseudo-cutoff smoothly saturates large partial bounds (`cap=100, gain=400 -> 175`).
    let huge_partial = strong_cache::CachedArmOutcome::Unsolved {
        partial_bound: Some(number::Rational::from(410_i64)),
    };
    let ctx_capped = probe_eval::ProbeEvalContext {
        pseudo_cap: Some(100.0),
        inc_presence: select::IncumbentPresence::Absent,
        ..ctx_present
    };
    let g_capped = scoring::conditioned_cached_arm_gain(
        &huge_partial,
        None,
        &cand,
        branch::BranchDirection::Down,
        (&table, &steering),
        ctx_capped,
    );
    assert!((g_capped - 175.0).abs() < 1e-12, "got {g_capped}");
}

#[test]
fn cached_unsolved_arm_does_not_inflate_zero_pseudocost_or_override_steering_global_mean() {
    let pol = policy::BranchPolicy::default();
    let cand = super::make_test_cand(column::Id::new(0), 0.5, 0, 0);
    let other = column::Id::new(1);

    // Case 1: observed 0.0 pseudocost on `cand.col` while `other` gives large global mean (200.0).
    // `CachedArmOutcome::Unsolved` must return `0.0` (the direct `pseudocost::estimate`),
    // never inflated to `global_fallback_mean * step`.
    let mut table_obs = branch::PseudocostTable::new();
    table_obs.record_observation(cand.col, branch::BranchDirection::Down, 0, 1);
    table_obs.record_observation(other, branch::BranchDirection::Down, 200_000_000, 1);
    let mut steering_obs = pseudocost::SteeringTable::new();
    steering_obs.observe_per_unit(cand.col, branch::BranchDirection::Down, 0.0);
    steering_obs.observe_per_unit(other, branch::BranchDirection::Down, 200.0);

    let unsolved = strong_cache::CachedArmOutcome::Unsolved {
        partial_bound: None,
    };
    let ctx_present = probe_eval::ProbeEvalContext {
        parent_obj: 10.0,
        pseudo_cap: None,
        inc_presence: select::IncumbentPresence::Present,
        primal_urgency: 0.5,
        scoring: &pol.scoring,
    };
    let gain_zero = scoring::conditioned_cached_arm_gain(
        &unsolved,
        None,
        &cand,
        branch::BranchDirection::Down,
        (&table_obs, &steering_obs),
        ctx_present,
    );
    assert!(
        gain_zero.abs() < 1e-12,
        "observed 0.0 pseudocost must not be inflated to global mean, got {gain_zero}"
    );

    // Case 2: empty `PseudocostTable` while `SteeringTable::global_mean` is smaller (`0.25`)
    // than `PseudocostTable::global_fallback_mean` (`1.0`). Must respect `SteeringTable::global_mean`.
    let empty_table = branch::PseudocostTable::new();
    let mut small_steering = pseudocost::SteeringTable::new();
    small_steering.observe_per_unit(other, branch::BranchDirection::Down, 0.25);

    let gain_steering = scoring::conditioned_cached_arm_gain(
        &unsolved,
        None,
        &cand,
        branch::BranchDirection::Down,
        (&empty_table, &small_steering),
        ctx_present,
    );
    let expected = 0.25 * 0.5;
    assert!(
        (gain_steering - expected).abs() < 1e-12,
        "empty table must respect SteeringTable::global_mean * step ({expected}), got {gain_steering}"
    );
}
