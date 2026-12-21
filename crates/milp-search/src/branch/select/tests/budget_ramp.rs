use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{column, metadata};
use milp_core::space::node as space_node;
use milp_model::policy;

use super::super::budget;
use crate::branch::{self, pseudocost, select, test_helpers};

#[test]
fn lookahead_cap_limits_strong_branching_probes() {
    use milp_model::lp_bridge::session;

    let mut mb = milp_core::problem::builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let x2 = mb.add_binary().unwrap();
    mb.add_linear_domain(
        vec![(x0, 2), (x1, 2), (x2, 2)],
        domain::Range::AtLeast(3),
        milp_core::problem::constraint::Origin::Model(milp_core::problem::constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        milp_core::problem::objective::Sense::Minimize,
        vec![(x0, 10), (x1, 10), (x2, 10)],
        0_i64,
        milp_core::problem::objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();

    let lp_pol = policy::LpBridgePolicy::default();
    let mut lp1 = session::LpSession::from_problem(&prob, lp_pol).unwrap();
    let mut lp2 = session::LpSession::from_problem(&prob, lp_pol).unwrap();
    let mut clk1 = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut clk2 = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let session::LpOutcome::Optimal {
        objective_approx: obj1,
        ..
    } = lp1
        .solve(session::LpRequest::from_policy(&lp_pol), None, &mut clk1)
        .unwrap()
    else {
        panic!("expected Optimal");
    };
    let _ = lp2
        .solve(session::LpRequest::from_policy(&lp_pol), None, &mut clk2)
        .unwrap();

    let mut tr1 = test_helpers::trail_from_problem(&prob).unwrap();
    let mut tr2 = test_helpers::trail_from_problem(&prob).unwrap();
    let mut sel1 = select::ReliabilitySelector::new(1);
    let mut sel2 = select::ReliabilitySelector::new(1);
    let metrics = milp_model::kernel::metrics::Metrics::new();
    let cands = vec![
        branch::BranchCandidate {
            col: x0,
            lp_value: 0.5,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 300,
            inference_gain_ppm: 0,
            priority_class: metadata::PriorityClass::new(0),
        },
        branch::BranchCandidate {
            col: x1,
            lp_value: 0.5,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 200,
            inference_gain_ppm: 0,
            priority_class: metadata::PriorityClass::new(0),
        },
        branch::BranchCandidate {
            col: x2,
            lp_value: 0.5,
            current_bounds: domain::Bounds::new(0, 1).unwrap(),
            conflict_score_ppm: 100,
            inference_gain_ppm: 0,
            priority_class: metadata::PriorityClass::new(0),
        },
    ];

    let mut pol1 = policy::BranchPolicy::default();
    pol1.probe.max_pivots = policy::PositiveCount::const_new(4_096);
    pol1.probe.lookahead_cap = policy::PositiveCount::const_new(1);
    let mut pol3 = policy::BranchPolicy::default();
    pol3.probe.max_pivots = policy::PositiveCount::const_new(4_096);
    pol3.probe.lookahead_cap = policy::PositiveCount::const_new(3);

    let t1_before = clk1.spent_sub_ticks();
    let t2_before = clk2.spent_sub_ticks();
    let _ = sel1
        .select_with_lp(
            branch::BranchInput {
                node_id: space_node::NodeId::new(0, 0),
                depth: 0,
                policy: &pol1,
                candidates: &cands,
                metrics: &metrics,
            },
            select::LpSelectContext {
                parent_obj: obj1,
                cutoff: None,
                obj_offset: 0,
                resolve_pass: 0,
                lp_hold: None,
                objective: None,
            },
            &mut lp1,
            &mut tr1,
            None,
            &mut clk1,
        )
        .unwrap();
    let _ = sel2
        .select_with_lp(
            branch::BranchInput {
                node_id: space_node::NodeId::new(0, 0),
                depth: 0,
                policy: &pol3,
                candidates: &cands,
                metrics: &metrics,
            },
            select::LpSelectContext {
                parent_obj: obj1,
                cutoff: None,
                obj_offset: 0,
                resolve_pass: 0,
                lp_hold: None,
                objective: None,
            },
            &mut lp2,
            &mut tr2,
            None,
            &mut clk2,
        )
        .unwrap();
    let d1 = clk1.spent_sub_ticks() - t1_before;
    let d2 = clk2.spent_sub_ticks() - t2_before;
    assert!(
        d1 < d2,
        "expected lookahead_cap=1 ({d1}) < lookahead_cap=3 ({d2})"
    );
}

#[test]
fn sb_share_scaling_is_continuous_without_abort_cliff() {
    let pol = policy::BranchPolicy::default();
    let cand = branch::BranchCandidate {
        col: column::Id::new(0),
        lp_value: 0.5,
        current_bounds: domain::Bounds::new(0, 1).unwrap(),
        conflict_score_ppm: 0,
        inference_gain_ppm: 0,
        priority_class: metadata::PriorityClass::new(0),
    };
    let cands = [cand];
    // Node LP ladder x SB/LP ratio ladder crossing the 1/4 target and the former 1/3 cliff:
    // SB stays enabled and work cap / probe limits are non-increasing in the SB share.
    for node_lp_wu in [1_000_u64, 64_000, 4_000_000] {
        for depth in [2_u32, 8, 32] {
            let mut prev: Option<(u64, usize)> = None;
            for sb_per_mille in [0_u64, 200, 250, 300, 333, 334, 400, 1_000, 4_000, 64_000] {
                let mut m = milp_model::kernel::metrics::Metrics::new();
                m.record_phase(
                    milp_model::kernel::metrics::Phase::NodeLp,
                    clock::DetClock::work_units_to_sub_ticks(node_lp_wu),
                );
                m.record_phase(
                    milp_model::kernel::metrics::Phase::StrongBranching,
                    clock::DetClock::work_units_to_sub_ticks(node_lp_wu * sb_per_mille / 1_000),
                );
                let input = branch::BranchInput {
                    node_id: space_node::NodeId::new(0, 0),
                    depth,
                    policy: &pol,
                    candidates: &cands,
                    metrics: &m,
                };
                let b = super::compute_sb_budget(&input, 0, false, 4, 4);
                assert!(
                    b.allow_sb,
                    "lp={node_lp_wu} depth={depth} sb={sb_per_mille}"
                );
                assert!(b.work_cap >= select::MIN_SB_WORK_CAP_SUB_TICKS);
                assert!(b.max_probes >= 1);
                if let Some((w, p)) = prev {
                    assert!(b.work_cap <= w && b.max_probes <= p);
                }
                prev = Some((b.work_cap, b.max_probes));
            }
        }
    }
}

#[test]
fn sb_share_gate_caps_root_lp_by_node_lp_and_scales_smoothly() {
    let mut sel = select::ReliabilitySelector::new(7);
    let pol = policy::BranchPolicy::default();
    let col = column::Id::new(0);
    let cand = branch::BranchCandidate {
        col,
        lp_value: 0.5,
        current_bounds: domain::Bounds::new(0, 1).unwrap(),
        conflict_score_ppm: 0,
        inference_gain_ppm: 0,
        priority_class: metadata::PriorityClass::new(0),
    };
    let cands = [cand];

    // RootLp contribution is capped by NodeLp: with NodeLp = 0 and RootLp = 300,000 WU,
    // effective_lp = 16,384 WU, so SB = 110,000 WU is far above its share; SB stays active at
    // every depth with work_cap bounded at <= 4,096 WU.
    let mut m = milp_model::kernel::metrics::Metrics::new();
    m.record_phase(
        milp_model::kernel::metrics::Phase::RootLp,
        clock::DetClock::work_units_to_sub_ticks(300_000),
    );
    m.record_phase(
        milp_model::kernel::metrics::Phase::StrongBranching,
        clock::DetClock::work_units_to_sub_ticks(110_000),
    );

    let depth0_input = branch::BranchInput {
        node_id: space_node::NodeId::new(0, 0),
        depth: 0,
        policy: &pol,
        candidates: &cands,
        metrics: &m,
    };
    let b0 = super::compute_sb_budget(&depth0_input, 0, false, 4, 4);
    assert!(b0.allow_sb);
    assert!(b0.work_cap >= select::MIN_SB_WORK_CAP_SUB_TICKS);
    assert!(b0.work_cap <= select::DEFAULT_SB_WORK_CAP_SUB_TICKS);

    // Single-candidate non-root nodes skip SB (root allows 1-candidate probing for forced fixings).
    let depth1_input = branch::BranchInput {
        depth: 1,
        ..depth0_input
    };
    let b_single = super::compute_sb_budget(&depth1_input, 0, false, 1, 1);
    assert!(!b_single.allow_sb);
    let b_single_root = super::compute_sb_budget(&depth0_input, 0, false, 1, 1);
    assert!(b_single_root.allow_sb);
    let b1_multi = super::compute_sb_budget(&depth1_input, 0, false, 4, 4);
    assert!(b1_multi.allow_sb);

    let depth2_input = branch::BranchInput {
        depth: 2,
        ..depth0_input
    };
    let b2 = super::compute_sb_budget(&depth2_input, 0, false, 4, 4);
    assert!(b2.allow_sb);
    assert_eq!(b2.work_cap, select::MIN_SB_WORK_CAP_SUB_TICKS);

    // Once NodeLp grows to 400,000 WU (effective_lp = 400k + min(300k, 400k) + 16,384 = 716,384),
    // SB is within its share again, and reliability scaling reduces probes.
    let mut m_with_node = m.clone();
    m_with_node.record_phase(
        milp_model::kernel::metrics::Phase::NodeLp,
        clock::DetClock::work_units_to_sub_ticks(400_000),
    );
    let depth3_input = branch::BranchInput {
        node_id: space_node::NodeId::new(0, 0),
        depth: 3,
        policy: &pol,
        candidates: &cands,
        metrics: &m_with_node,
    };
    let depth3_unrel = super::compute_sb_budget(&depth3_input, 0, false, 4, 4);
    let depth3_half_rel = super::compute_sb_budget(&depth3_input, 0, false, 4, 2);
    assert!(depth3_unrel.allow_sb);
    assert!(depth3_half_rel.max_probes < depth3_unrel.max_probes);
    assert!(depth3_unrel.work_cap <= select::DEFAULT_SB_WORK_CAP_SUB_TICKS);

    let depth8_input = branch::BranchInput {
        depth: 8,
        ..depth3_input
    };

    // Resolve pass 1 halves max_probes cleanly while resolve_pass >= 2 disables SB.
    let pass0 = super::compute_sb_budget(&depth8_input, 0, false, 4, 4);
    let pass1_within = super::compute_sb_budget(&depth8_input, 1, false, 4, 4);
    let pass2_within = super::compute_sb_budget(&depth8_input, 2, false, 4, 4);
    let pass2_depth0 = super::compute_sb_budget(&depth0_input, 2, false, 4, 4);
    assert!(pass1_within.allow_sb);
    assert!(pass1_within.max_probes < pass0.max_probes);
    assert!(!pass2_within.allow_sb);
    assert!(!pass2_depth0.allow_sb);

    // Huge RootLp alone (400,000 WU, NodeLp = 0) must NOT subsidize SB at depth >= 2: the
    // work cap stays at its throttled minimum.
    let mut m_root_rich = milp_model::kernel::metrics::Metrics::new();
    m_root_rich.record_phase(
        milp_model::kernel::metrics::Phase::RootLp,
        clock::DetClock::work_units_to_sub_ticks(400_000),
    );
    m_root_rich.record_phase(
        milp_model::kernel::metrics::Phase::StrongBranching,
        clock::DetClock::work_units_to_sub_ticks(110_000),
    );
    let b_root_rich = super::compute_sb_budget(
        &branch::BranchInput {
            metrics: &m_root_rich,
            ..depth2_input
        },
        0,
        false,
        4,
        4,
    );
    assert!(b_root_rich.allow_sb);
    assert_eq!(b_root_rich.work_cap, select::MIN_SB_WORK_CAP_SUB_TICKS);

    // Large RootLp (64,000 vs 640,000 WU) with NodeLp = 0 must NOT inflate work_cap above 4,096 WU.
    let mut m_small = milp_model::kernel::metrics::Metrics::new();
    m_small.record_phase(
        milp_model::kernel::metrics::Phase::RootLp,
        clock::DetClock::work_units_to_sub_ticks(64_000),
    );
    let mut m_large = milp_model::kernel::metrics::Metrics::new();
    m_large.record_phase(
        milp_model::kernel::metrics::Phase::RootLp,
        clock::DetClock::work_units_to_sub_ticks(640_000),
    );
    let b_small = super::compute_sb_budget(
        &branch::BranchInput {
            metrics: &m_small,
            ..depth0_input
        },
        0,
        false,
        4,
        4,
    );
    let b_large = super::compute_sb_budget(
        &branch::BranchInput {
            metrics: &m_large,
            ..depth0_input
        },
        0,
        false,
        4,
        4,
    );
    assert_eq!(b_small.work_cap, select::DEFAULT_SB_WORK_CAP_SUB_TICKS);
    assert_eq!(b_large.work_cap, select::DEFAULT_SB_WORK_CAP_SUB_TICKS);
    let _ = &mut sel;
}

#[test]
fn adaptive_probe_policy_uses_max_pivots_at_shallow_depths() {
    let def = policy::BranchProbePolicy::default();
    let root = budget::adaptive_probe_policy(def, 0, 0);
    let mid = budget::adaptive_probe_policy(def, 8, 0);
    let deep = budget::adaptive_probe_policy(def, 64, 0);
    assert_eq!(root.base_pivots, def.max_pivots);
    assert!(mid.base_pivots.get() < root.base_pivots.get());
    assert!(deep.base_pivots.get() < mid.base_pivots.get());
    assert!(deep.base_pivots.get() >= def.base_pivots.get());
}

#[test]
fn decayed_probe_policy_never_drops_below_min_pivots_or_collapses_max_pivots() {
    let def = policy::BranchProbePolicy::default();
    for streak in [0, 1, 2, 5, 8, 16] {
        let decayed = budget::decay_probe_policy(def, streak);
        assert!(
            decayed.base_pivots.get() >= select::DEFAULT_PROBE_MIN_PIVOTS,
            "streak {streak} decayed base_pivots to {}",
            decayed.base_pivots.get()
        );
        assert!(
            decayed.max_pivots.get() > decayed.base_pivots.get(),
            "streak {streak} collapsed max_pivots ({}) vs base_pivots ({})",
            decayed.max_pivots.get(),
            decayed.base_pivots.get()
        );
    }
}

#[test]
fn reliability_scaling_uses_total_integer_cols_and_worker_headroom() {
    let mut sel = select::ReliabilitySelector::new(7);
    sel.set_active_workers(4);
    assert_eq!(sel.active_workers, 4);
    sel.set_total_integer_cols(100);
    assert_eq!(sel.total_integer_cols, Some(100));

    let pol = policy::BranchPolicy::default();
    let cand = branch::BranchCandidate {
        col: column::Id::new(0),
        lp_value: 0.5,
        current_bounds: domain::Bounds::new(0, 1).unwrap(),
        conflict_score_ppm: 0,
        inference_gain_ppm: 0,
        priority_class: metadata::PriorityClass::new(0),
    };
    let cands = [cand];
    let mut m = milp_model::kernel::metrics::Metrics::new();
    m.record_phase(
        milp_model::kernel::metrics::Phase::NodeLp,
        clock::DetClock::work_units_to_sub_ticks(90_000),
    );
    m.record_phase(
        milp_model::kernel::metrics::Phase::StrongBranching,
        clock::DetClock::work_units_to_sub_ticks(26_000),
    );
    let input = branch::BranchInput {
        node_id: space_node::NodeId::new(0, 0),
        depth: 2,
        policy: &pol,
        candidates: &cands,
        metrics: &m,
    };

    // Only 2 of 4 fractional candidates unreliable: scaling over 100 total integer columns keeps
    // full probe budget compared to scaling over 4 fractional columns.
    let small_denom = budget::compute_sb_budget_with_context(
        &input,
        budget::SbBudgetContext {
            resolve_pass: 0,
            was_in_cooldown: false,
            total_eligible: 4,
            unreliable_count: 0,
            total_integer_cols: 4,
            zero_gain_streak: 0,
            active_workers: 1,
            top_unreliable_frac_ppm: 0,
        },
    );
    let wide_denom = budget::compute_sb_budget_with_context(
        &input,
        budget::SbBudgetContext {
            resolve_pass: 0,
            was_in_cooldown: false,
            total_eligible: 4,
            unreliable_count: 0,
            total_integer_cols: 100,
            zero_gain_streak: 0,
            active_workers: 1,
            top_unreliable_frac_ppm: 0,
        },
    );
    assert!(wide_denom.max_probes > small_denom.max_probes);

    let multi_worker = budget::compute_sb_budget_with_context(
        &input,
        budget::SbBudgetContext {
            resolve_pass: 0,
            was_in_cooldown: false,
            total_eligible: 4,
            unreliable_count: 4,
            total_integer_cols: 100,
            zero_gain_streak: 0,
            active_workers: 4,
            top_unreliable_frac_ppm: 1_000_000,
        },
    );
    assert!(multi_worker.work_cap < wide_denom.work_cap);
    assert!(multi_worker.work_cap >= select::MIN_SB_WORK_CAP_SUB_TICKS);
}

#[test]
fn multi_worker_sb_scales_continuously_across_the_share_and_worker_ladder() {
    let pol = policy::BranchPolicy::default();
    let cand = branch::BranchCandidate {
        col: column::Id::new(0),
        lp_value: 0.5,
        current_bounds: domain::Bounds::new(0, 1).unwrap(),
        conflict_score_ppm: 0,
        inference_gain_ppm: 0,
        priority_class: metadata::PriorityClass::new(0),
    };
    let cands = [cand];
    let budget = |node_lp_wu: u64, sb_per_mille: u64, workers: usize| {
        let mut m = milp_model::kernel::metrics::Metrics::new();
        m.record_phase(
            milp_model::kernel::metrics::Phase::NodeLp,
            clock::DetClock::work_units_to_sub_ticks(node_lp_wu),
        );
        m.record_phase(
            milp_model::kernel::metrics::Phase::StrongBranching,
            clock::DetClock::work_units_to_sub_ticks(node_lp_wu * sb_per_mille / 1_000),
        );
        let input = branch::BranchInput {
            node_id: space_node::NodeId::new(0, 0),
            depth: 4,
            policy: &pol,
            candidates: &cands,
            metrics: &m,
        };
        budget::compute_sb_budget_with_context(
            &input,
            budget::SbBudgetContext {
                resolve_pass: 0,
                was_in_cooldown: false,
                total_eligible: 4,
                unreliable_count: 4,
                total_integer_cols: 4,
                zero_gain_streak: 0,
                active_workers: workers,
                top_unreliable_frac_ppm: 1_000_000,
            },
        )
    };
    for node_lp_wu in [64_000_u64, 256_000, 1_024_000] {
        for workers in [1_usize, 2, 4, 8] {
            let mut prev: Option<u64> = None;
            for sb_per_mille in [0_u64, 200, 250, 300, 333, 334, 400, 1_000] {
                let b = budget(node_lp_wu, sb_per_mille, workers);
                assert!(b.allow_sb, "lp={node_lp_wu} w={workers} sb={sb_per_mille}");
                if let Some(p) = prev {
                    // Non-increasing in the share, and no step across the former 1/3 cliff
                    // beyond what the share itself moves (334/333 < 1.01).
                    assert!(b.work_cap <= p);
                    if sb_per_mille == 334 {
                        assert!(b.work_cap.saturating_mul(101) >= p.saturating_mul(100));
                    }
                }
                if workers > 1 {
                    assert!(b.work_cap <= budget(node_lp_wu, sb_per_mille, workers / 2).work_cap);
                }
                prev = Some(b.work_cap);
            }
        }
    }
}

#[test]
fn continuous_sl_reliability_ramp_has_zero_cliff_across_low_and_high_lp_ladders() {
    let sel = select::ReliabilitySelector::new(17);

    // Verify zero step cliff around `SB_WARMUP_FLOOR_SUB_TICKS` (16_384 WU) across low/high LP.
    let lo_wu = 16_384_u64;
    for node_lp_wu in [0_u64, 1_000, 16_384, 64_000, 256_000] {
        let mut prev_thr: Option<u32> = None;
        let mut sb_wu = 0_u64;
        let max_sb_wu = node_lp_wu.saturating_mul(2).max(lo_wu * 4);
        while sb_wu <= max_sb_wu {
            let mut m = milp_model::kernel::metrics::Metrics::new();
            m.record_phase(
                milp_model::kernel::metrics::Phase::NodeLp,
                clock::DetClock::work_units_to_sub_ticks(node_lp_wu),
            );
            m.record_phase(
                milp_model::kernel::metrics::Phase::StrongBranching,
                clock::DetClock::work_units_to_sub_ticks(sb_wu),
            );
            let thr = sel.effective_reliability_threshold(&m, 4);
            assert!((1..=4).contains(&thr));
            if let Some(prev) = prev_thr {
                assert!(
                    thr <= prev && prev - thr <= 1,
                    "node_lp={node_lp_wu} sb={sb_wu}: prev={prev} -> thr={thr}"
                );
            }
            prev_thr = Some(thr);
            sb_wu = sb_wu.saturating_add(1_024);
        }
        let mut m_at = milp_model::kernel::metrics::Metrics::new();
        m_at.record_phase(
            milp_model::kernel::metrics::Phase::NodeLp,
            clock::DetClock::work_units_to_sub_ticks(node_lp_wu),
        );
        m_at.record_phase(
            milp_model::kernel::metrics::Phase::StrongBranching,
            clock::DetClock::work_units_to_sub_ticks(lo_wu),
        );
        let mut m_plus1 = m_at.clone();
        m_plus1.record_phase(milp_model::kernel::metrics::Phase::StrongBranching, 1);
        assert_eq!(
            sel.effective_reliability_threshold(&m_at, 4),
            sel.effective_reliability_threshold(&m_plus1, 4),
            "cliff at lo_wu + 1 sub-tick for node_lp={node_lp_wu}"
        );
    }

    let empty = milp_model::kernel::metrics::Metrics::new();
    assert_eq!(sel.effective_reliability_threshold(&empty, 1), 1);
    assert_eq!(
        sel.effective_reliability_threshold(&empty, 32),
        pseudocost::EFFECTIVE_SAMPLE_CAP
    );
}

#[test]
fn adaptive_lookahead_patience_scales_with_uninitialized_top_fraction() {
    let pol = policy::BranchPolicy::default();
    let cands = [super::make_test_cand(column::Id::new(0), 0.5, 0, 0)];
    let mut metrics = milp_model::kernel::metrics::Metrics::new();
    metrics.record_phase(
        milp_model::kernel::metrics::Phase::NodeLp,
        clock::DetClock::work_units_to_sub_ticks(256_000),
    );
    let input = branch::BranchInput {
        node_id: space_node::NodeId::new(0, 0),
        depth: 1,
        policy: &pol,
        candidates: &cands,
        metrics: &metrics,
    };
    let mk_ctx = |frac| budget::SbBudgetContext {
        resolve_pass: 0,
        was_in_cooldown: false,
        total_eligible: 16,
        unreliable_count: 8,
        total_integer_cols: 16,
        zero_gain_streak: 0,
        active_workers: 1,
        top_unreliable_frac_ppm: frac,
    };
    let sparse = budget::compute_sb_budget_with_context(&input, mk_ctx(1_000_000));
    let seasoned = budget::compute_sb_budget_with_context(&input, mk_ctx(0));
    assert!(sparse.eff_lookahead > seasoned.eff_lookahead);
    assert!(seasoned.eff_lookahead >= 1);
}
