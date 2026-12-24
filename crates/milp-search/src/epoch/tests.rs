use milp_core::clock;
use milp_core::problem;
use milp_core::space::node as space_node;
use milp_exact::number;
use milp_heur as heur;
use milp_heur::scheduler;
use milp_model::kernel::{metrics, model, regime};
use milp_model::policy;

use crate as search;
use crate::branch::store;
use crate::commit::open_work;

fn tree_cuts_budget_allows(
    search_metrics: &metrics::Metrics,
    cuts_policy: &policy::CutsPolicy,
) -> bool {
    super::tree_cuts_budget_allows_with_regime(search_metrics, cuts_policy, None)
}

/// Builds an `n`-column binary conflict chain (`x_i + x_{i+1} <= 1`, maximize the sum), so
/// rows, columns, and nonzeros all grow linearly with `n`.
fn chain_model(n: usize) -> model::Model {
    let mut b = problem::builder::Builder::new();
    let vars: Vec<_> = (0..n).map(|_| b.add_binary().expect("bin")).collect();
    for pair in vars.windows(2) {
        b.add_linear(
            pair.iter().map(|&c| (c, 1_i64)),
            problem::scalar::LinearRange::le(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("row");
    }
    b.add_level(
        problem::objective::Sense::Minimize,
        vars.iter().map(|&c| (c, -1_i64)).collect::<Vec<_>>(),
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = b.build().expect("prob");
    model::Model::from_problem(&prob).expect("km")
}

/// Metrics after `nodes` tree nodes costing `node_lp_wu` work units of LP each.
fn tree_metrics(nodes: u64, node_lp_wu: u64, tree_heur_sub: u64) -> metrics::Metrics {
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let mut m = metrics::Metrics::new();
    m.merge_delta(&metrics::MetricsDelta {
        nodes_processed: nodes,
        ..Default::default()
    });
    m.record_phase(metrics::Phase::NodeLp, wu(node_lp_wu.saturating_mul(nodes)));
    m.record_phase(metrics::Phase::TreeHeuristics, tree_heur_sub);
    m
}

fn test_regime(
    inc: Option<&search::IncumbentRecord>,
    lb: Option<&number::Rational>,
    m: &metrics::Metrics,
    sched: &scheduler::HeurScheduler,
) -> milp_model::kernel::regime::SearchRegime {
    milp_model::kernel::regime::SearchRegime::from_bounds_and_metrics(
        inc.map(|r| &r.point.objective),
        inc.map(|r| r.found_work_sub_ticks),
        lb,
        m,
        sched.global_consecutive_misses(),
        milp_model::kernel::regime::RegimeConfig::default(),
    )
}

fn refreshed_scheduler(
    m: &metrics::Metrics,
    base: &scheduler::HeurScheduler,
    inc: Option<&search::IncumbentRecord>,
    lb: Option<&number::Rational>,
    incumbent_pool_len: usize,
    num_workers: usize,
    mip_policy: &policy::MipPolicy,
) -> scheduler::HeurScheduler {
    let mut sched = base.clone();
    let reg = test_regime(inc, lb, m, &sched);
    sched.refresh_credits(
        m,
        &reg,
        &mip_policy.heur,
        0,
        incumbent_pool_len,
        num_workers,
    );
    sched
}

/// Standard-rule credit pool before any tree heuristic spending, as planned by
/// [`milp_heur::scheduler::HeurScheduler`].
fn no_inc_std_pool(
    m: &metrics::Metrics,
    sched: &scheduler::HeurScheduler,
    mip_policy: &policy::MipPolicy,
) -> u64 {
    refreshed_scheduler(m, sched, None, None, 0, 1, mip_policy).std_pool_credit_sub_ticks()
}

/// Scheduler past its one-shot deferred root pass, so plans use the periodic tree rules.
fn tree_scheduler() -> scheduler::HeurScheduler {
    let mut sched = scheduler::HeurScheduler::default();
    sched.mark_deferred_root_fired();
    sched
}

fn plan_single_rule(
    m: &metrics::Metrics,
    base_sched: &scheduler::HeurScheduler,
    costs: super::TreeRuleCosts,
    mip_policy: &policy::MipPolicy,
) -> Option<(heur::RuleFamily, u64)> {
    let mut open =
        open_work::OpenWork::new(store::FrontierQueue::new(mip_policy.branch.node_selection));
    open.push_spawned(store::StoredNode::root(space_node::NodeId::new(0, 1), 0));
    let sched = refreshed_scheduler(m, base_sched, None, None, 0, 1, mip_policy);
    let plan = plan_epoch(super::EpochPlanInput {
        epoch_index: 1,
        num_workers: 1,
        open: &mut open,
        bounds: super::EpochPlanBounds {
            best_incumbent: None,
            best_dual_bound: None,
            incumbent_pool_len: 0,
        },
        telemetry: super::EpochPlanTelemetry {
            search_regime: test_regime(None, None, m, &sched),
            search_metrics: m,
            heur_scheduler: &sched,
            has_fresh_tree_frac_snapshot: false,
        },
        mip_policy,
        rule_costs: costs,
    });
    let assign = plan.assignments.first()?;
    Some((assign.tree_heur?, assign.tree_heur_cap_sub_ticks?))
}

#[test]
fn standard_tree_slot_waits_for_its_useful_floor_across_a_scaling_ladder() {
    let mip_policy = policy::MipPolicy::default();
    let weights = clock::FamilyWeights::default();
    let sched = tree_scheduler();
    let fj = heur::RuleFamily::FeasibilityJump;
    let dive = heur::RuleFamily::Dive(milp_model::kernel::dive::DiveArm::Fractional);
    let mut prev_floors: Option<(u64, u64)> = None;
    for k in [1_u64, 4, 16] {
        let n = usize::try_from(k.saturating_mul(64)).unwrap_or(64);
        let km = chain_model(n);
        let costs = super::TreeRuleCosts::for_model(&km, weights);
        let node_lp_wu = k.saturating_mul(2_048);
        let probe = tree_metrics(40, node_lp_wu, 0);
        let fj_floor =
            super::min_useful_tree_cost_sub_ticks(fj, costs, &probe, &sched, &mip_policy.heur);
        let dive_floor =
            super::min_useful_tree_cost_sub_ticks(dive, costs, &probe, &sched, &mip_policy.heur);
        // A pure-integer dive must afford its setup plus the minimum LP steps.
        let steps = milp_heur::dive::min_useful_lp_steps(&mip_policy.heur);
        let lp_steps_sub =
            clock::DetClock::work_units_to_sub_ticks(node_lp_wu).saturating_mul(steps);
        assert!(
            dive_floor > lp_steps_sub,
            "k={k}: {dive_floor} <= {lp_steps_sub}"
        );
        assert!(fj_floor > 0 && fj_floor < dive_floor, "k={k}");
        if let Some((prev_fj, prev_dive)) = prev_floors {
            assert!(
                fj_floor > prev_fj && dive_floor > prev_dive,
                "k={k}: floors must grow"
            );
        }
        prev_floors = Some((fj_floor, dive_floor));

        // Identify the top-ranked Standard rule and verify it waits when credit is just short
        // of its floor, then fires when credit meets its floor.
        let pool = no_inc_std_pool(&probe, &sched, &mip_policy);
        let (top_rule, _) = plan_single_rule(&probe, &sched, costs, &mip_policy).expect("top rule");
        let top_floor = super::min_useful_tree_cost_sub_ticks(
            top_rule,
            costs,
            &probe,
            &sched,
            &mip_policy.heur,
        );
        let min_std_floor = heur::RuleFamily::ALL
            .iter()
            .copied()
            .filter(|&rule| {
                rule.lns_class() == heur::LnsClass::Standard && rule != heur::RuleFamily::CutoffJump
            })
            .map(|rule| {
                super::min_useful_tree_cost_sub_ticks(rule, costs, &probe, &sched, &mip_policy.heur)
            })
            .min()
            .unwrap_or(1);
        let starved = tree_metrics(40, node_lp_wu, pool.saturating_sub(min_std_floor) + 1);
        assert_eq!(
            plan_single_rule(&starved, &sched, costs, &mip_policy),
            None,
            "k={k}: a pool below every Standard rule floor must keep accruing"
        );
        let funded = tree_metrics(40, node_lp_wu, pool.saturating_sub(top_floor));
        let (rule, cap) =
            plan_single_rule(&funded, &sched, costs, &mip_policy).expect("funded head");
        assert!(cap > 0 && cap <= top_floor, "k={k}: rule={rule:?}");
    }
}

#[test]
fn standard_tree_scheduler_ranks_fresh_rules_and_admits_affordable_without_ring_stall() {
    let mip_policy = policy::MipPolicy::default();
    let km = chain_model(256);
    let costs = super::TreeRuleCosts::for_model(&km, clock::FamilyWeights::default());
    let fj = heur::RuleFamily::FeasibilityJump;
    let probe = tree_metrics(40, 4_096, 0);
    let node_lp_sub = probe.phase_sub_ticks(metrics::Phase::NodeLp);

    // FeasibilityJump is unrun while all other rules ran recently: it ranks first.
    let rounding = heur::RuleFamily::Rounding;
    let mut sched = tree_scheduler();
    for rule in heur::RuleFamily::ALL {
        if rule.lns_class() == heur::LnsClass::Standard && rule != fj {
            let cp = if rule == rounding {
                node_lp_sub / 2
            } else {
                node_lp_sub
            };
            sched.record_rule_outcome(
                heur::ExecutionStage::Tree,
                Some(rule),
                scheduler::IncumbentOutcome::NoImprovement,
                0.0,
                512,
                cp,
            );
        }
    }
    let fj_floor =
        super::min_useful_tree_cost_sub_ticks(fj, costs, &probe, &sched, &mip_policy.heur);
    let pool = no_inc_std_pool(&probe, &sched, &mip_policy);
    let (rule, cap) = plan_single_rule(
        &tree_metrics(40, 4_096, pool.saturating_sub(fj_floor)),
        &sched,
        costs,
        &mip_policy,
    )
    .expect("fresh FeasibilityJump funded");
    assert_eq!(rule, fj);
    assert_eq!(cap, fj_floor);

    // Once FeasibilityJump runs and misses, a cheaper due rule (Rounding) can still run when
    // credit covers Rounding's floor without being blocked by an expensive ring head.
    sched.record_rule_outcome(
        heur::ExecutionStage::Tree,
        Some(fj),
        scheduler::IncumbentOutcome::NoImprovement,
        0.0,
        512,
        node_lp_sub,
    );
    let pool_after = no_inc_std_pool(&probe, &sched, &mip_policy);
    let rounding_floor =
        super::min_useful_tree_cost_sub_ticks(rounding, costs, &probe, &sched, &mip_policy.heur);
    let (picked_rule, picked_cap) = plan_single_rule(
        &tree_metrics(40, 4_096, pool_after.saturating_sub(rounding_floor)),
        &sched,
        costs,
        &mip_policy,
    )
    .expect("affordable due rule is not starved");
    assert_eq!(picked_rule, rounding);
    assert!(picked_cap <= rounding_floor);
}

#[test]
fn failing_rule_family_floor_doubles_its_mean_call_up_to_the_ceiling() {
    let mip_policy = policy::MipPolicy::default();
    let km = chain_model(256);
    let costs = super::TreeRuleCosts::for_model(&km, clock::FamilyWeights::default());
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let m = tree_metrics(400, 4_096, 0);
    let fractional = heur::RuleFamily::Dive(milp_model::kernel::dive::DiveArm::Fractional);
    let guided = heur::RuleFamily::Dive(milp_model::kernel::dive::DiveArm::Guided);
    let rounding = heur::RuleFamily::Rounding;
    let mut sched = tree_scheduler();
    let base =
        super::min_useful_tree_cost_sub_ticks(fractional, costs, &m, &sched, &mip_policy.heur);
    let rounding_base =
        super::min_useful_tree_cost_sub_ticks(rounding, costs, &m, &sched, &mip_policy.heur);
    let ceiling = super::standard_tree_budget_ceiling(fractional, costs, &m, &mip_policy.heur);
    assert!(base < ceiling);

    // One exhausted Guided dive of `base` raises every dive arm's floor to `2 * base`.
    sched.record_rule_outcome(
        heur::ExecutionStage::Tree,
        Some(guided),
        scheduler::IncumbentOutcome::NoImprovement,
        0.0,
        base,
        0,
    );
    let doubled =
        super::min_useful_tree_cost_sub_ticks(fractional, costs, &m, &sched, &mip_policy.heur);
    assert_eq!(doubled, base.saturating_mul(2).min(ceiling));
    assert_eq!(
        super::min_useful_tree_cost_sub_ticks(rounding, costs, &m, &sched, &mip_policy.heur),
        rounding_base,
        "LP-free rules keep their own history"
    );

    // Growth stops at the per-call ceiling.
    sched.record_rule_outcome(
        heur::ExecutionStage::Tree,
        Some(guided),
        scheduler::IncumbentOutcome::NoImprovement,
        0.0,
        wu(64_000_000),
        0,
    );
    assert_eq!(
        super::min_useful_tree_cost_sub_ticks(fractional, costs, &m, &sched, &mip_policy.heur),
        ceiling
    );
}

#[test]
fn standard_ceiling_is_the_lp_share_bounded_by_the_planning_horizon_across_a_ladder() {
    let mip_policy = policy::MipPolicy::default();
    let heur_pol = &mip_policy.heur;
    let horizon = u64::try_from(milp_heur::dive::planning_depth(heur_pol)).unwrap_or(64);
    let dive = heur::RuleFamily::Dive(milp_model::kernel::dive::DiveArm::Fractional);
    let fj = heur::RuleFamily::FeasibilityJump;
    let mut prev: Option<(u64, u64)> = None;
    for k in [1_u64, 4, 16] {
        let km = chain_model(usize::try_from(k.saturating_mul(64)).unwrap_or(64));
        let costs = super::TreeRuleCosts::for_model(&km, clock::FamilyWeights::default());
        let node_lp_wu = k.saturating_mul(2_048);
        let step = clock::DetClock::work_units_to_sub_ticks(node_lp_wu);

        // Few nodes: the LP share binds.
        let early = tree_metrics(4, node_lp_wu, 0);
        let share = early.phase_sub_ticks(metrics::Phase::NodeLp) / 16;
        assert!(super::standard_tree_budget_ceiling(dive, costs, &early, heur_pol) <= share);

        // Many nodes: the share outgrows one call over the full horizon.
        let late = tree_metrics(4_096, node_lp_wu, 0);
        let dive_ceiling = super::standard_tree_budget_ceiling(dive, costs, &late, heur_pol);
        let fj_ceiling = super::standard_tree_budget_ceiling(fj, costs, &late, heur_pol);
        assert_eq!(
            dive_ceiling,
            costs.setup_sub_ticks + horizon * step,
            "k={k}"
        );
        assert_eq!(
            fj_ceiling,
            costs.setup_sub_ticks + horizon * costs.pass_sub_ticks,
            "k={k}"
        );
        if let Some((prev_dive, prev_fj)) = prev {
            assert!(dive_ceiling > prev_dive && fj_ceiling > prev_fj, "k={k}");
        }
        prev = Some((dive_ceiling, fj_ceiling));
    }
}

#[test]
fn plan_epoch_gates_tree_heuristics_by_lp_interval_and_decouples_submip() {
    let mip_policy = policy::MipPolicy::default();
    let mut open =
        open_work::OpenWork::new(store::FrontierQueue::new(mip_policy.branch.node_selection));
    open.push_spawned(store::StoredNode::root(space_node::NodeId::new(0, 1), 0));
    let mut sched = scheduler::HeurScheduler::default();
    let mut m = metrics::Metrics::new();
    let wu = clock::DetClock::work_units_to_sub_ticks;

    // With 0 NodeLp work, no tree heuristic is due even on epoch > 0.
    let s0 = refreshed_scheduler(&m, &sched, None, None, 0, 1, &mip_policy);
    let plan_zero = plan_epoch(super::EpochPlanInput {
        epoch_index: 1,
        num_workers: 1,
        open: &mut open,
        bounds: super::EpochPlanBounds {
            best_incumbent: None,
            best_dual_bound: None,
            incumbent_pool_len: 0,
        },
        telemetry: super::EpochPlanTelemetry {
            search_regime: test_regime(None, None, &m, &s0),
            search_metrics: &m,
            heur_scheduler: &s0,
            has_fresh_tree_frac_snapshot: false,
        },
        mip_policy: &mip_policy,
        rule_costs: super::TreeRuleCosts::default(),
    });
    assert!(
        plan_zero
            .assignments
            .first()
            .expect("worker assignment")
            .tree_heur
            .is_none()
    );

    // Saturate TreeHeuristics while leaving SubMip below cap and advancing NodeLp past Rins gate.
    open.push_spawned(store::StoredNode::root(space_node::NodeId::new(0, 2), 0));
    m.record_phase(metrics::Phase::NodeLp, wu(16_384));
    m.record_phase(metrics::Phase::TreeHeuristics, wu(100_000));
    let inc = crate::test_support::incumbent(
        heur::PrimalCandidate {
            values: Vec::new(),
            objective: number::Rational::from(200_i128),
            source: heur::CandidateSource::Rounding,
            rule: None,
        },
        Vec::new(),
    );
    let lb = number::Rational::from(100_i128);
    let s1 = refreshed_scheduler(&m, &sched, Some(&inc), Some(&lb), 1, 1, &mip_policy);
    let plan_lns = plan_epoch(super::EpochPlanInput {
        epoch_index: 2,
        num_workers: 1,
        open: &mut open,
        bounds: super::EpochPlanBounds {
            best_incumbent: Some(&inc),
            best_dual_bound: Some(&lb),
            incumbent_pool_len: 1,
        },
        telemetry: super::EpochPlanTelemetry {
            search_regime: test_regime(Some(&inc), Some(&lb), &m, &s1),
            search_metrics: &m,
            heur_scheduler: &s1,
            has_fresh_tree_frac_snapshot: false,
        },
        mip_policy: &mip_policy,
        rule_costs: super::TreeRuleCosts::default(),
    });
    let picked = plan_lns
        .assignments
        .first()
        .expect("worker assignment")
        .tree_heur
        .expect("SubMip rule must not be starved by TreeHeuristics");
    assert_eq!(picked.lns_class(), heur::LnsClass::Lns);

    // Once all LNS rules in WIDE_INC_RULES miss at 16,384 WU, they enter cooldown and are skipped
    // until NodeLp advances by their 2x cooldown (65,536 WU -> 81,920 WU).
    for rule in [
        heur::RuleFamily::Rens,
        heur::RuleFamily::Rins,
        heur::RuleFamily::Crossover,
        heur::RuleFamily::Dins,
        heur::RuleFamily::LocalBranching,
        heur::RuleFamily::Proximity,
    ] {
        sched.record_rule_outcome(
            heur::ExecutionStage::Tree,
            Some(rule),
            scheduler::IncumbentOutcome::NoImprovement,
            0.0,
            wu(512),
            wu(16_384),
        );
    }
    open.push_spawned(store::StoredNode::root(space_node::NodeId::new(0, 3), 0));
    let s2 = refreshed_scheduler(&m, &sched, Some(&inc), Some(&lb), 1, 1, &mip_policy);
    let plan_cooled = plan_epoch(super::EpochPlanInput {
        epoch_index: 3,
        num_workers: 1,
        open: &mut open,
        bounds: super::EpochPlanBounds {
            best_incumbent: Some(&inc),
            best_dual_bound: Some(&lb),
            incumbent_pool_len: 1,
        },
        telemetry: super::EpochPlanTelemetry {
            search_regime: test_regime(Some(&inc), Some(&lb), &m, &s2),
            search_metrics: &m,
            heur_scheduler: &s2,
            has_fresh_tree_frac_snapshot: false,
        },
        mip_policy: &mip_policy,
        rule_costs: super::TreeRuleCosts::default(),
    });
    assert!(
        plan_cooled
            .assignments
            .first()
            .expect("worker assignment")
            .tree_heur
            .is_none()
    );
}

#[test]
fn select_due_tree_slot_clamps_lns_cap_to_remaining_max_lns_heur() {
    let mip_policy = policy::MipPolicy::default();
    let mut open =
        open_work::OpenWork::new(store::FrontierQueue::new(mip_policy.branch.node_selection));
    let sched = tree_scheduler();
    let mut m = metrics::Metrics::new();
    let wu = clock::DetClock::work_units_to_sub_ticks;

    // NodeLp = 32,768 WU, RootLp = 0, NoIncumbent -> lp_ref = 32,768 WU.
    m.record_phase(metrics::Phase::NodeLp, wu(32_768));
    m.record_phase(metrics::Phase::TreeHeuristics, wu(100_000));
    m.record_phase(metrics::Phase::SubMip, wu(18_000));
    open.push_spawned(store::StoredNode::root(space_node::NodeId::new(0, 10), 0));

    let s1 = refreshed_scheduler(&m, &sched, None, None, 0, 1, &mip_policy);
    let expected_rem_lns = s1.lns_pool_credit_sub_ticks();

    let plan = plan_epoch(super::EpochPlanInput {
        epoch_index: 3,
        num_workers: 1,
        open: &mut open,
        bounds: super::EpochPlanBounds {
            best_incumbent: None,
            best_dual_bound: None,
            incumbent_pool_len: 0,
        },
        telemetry: super::EpochPlanTelemetry {
            search_regime: test_regime(None, None, &m, &s1),
            search_metrics: &m,
            heur_scheduler: &s1,
            has_fresh_tree_frac_snapshot: true,
        },
        mip_policy: &mip_policy,
        rule_costs: super::TreeRuleCosts::default(),
    });
    let assign = plan.assignments.first().expect("worker assignment");
    let picked = assign.tree_heur.expect("LNS rule due below max_lns_heur");
    assert_eq!(picked.lns_class(), heur::LnsClass::Lns);
    assert_eq!(assign.tree_heur_cap_sub_ticks, Some(expected_rem_lns));

    // Once remaining SubMip credit drops below 32,768 WU, no further LNS stub is scheduled.
    m.record_phase(
        metrics::Phase::SubMip,
        expected_rem_lns.saturating_sub(wu(16_384)),
    );
    open.push_spawned(store::StoredNode::root(space_node::NodeId::new(0, 11), 0));
    let s2 = refreshed_scheduler(&m, &sched, None, None, 0, 1, &mip_policy);
    let plan_capped = plan_epoch(super::EpochPlanInput {
        epoch_index: 3,
        num_workers: 1,
        open: &mut open,
        bounds: super::EpochPlanBounds {
            best_incumbent: None,
            best_dual_bound: None,
            incumbent_pool_len: 0,
        },
        telemetry: super::EpochPlanTelemetry {
            search_regime: test_regime(None, None, &m, &s2),
            search_metrics: &m,
            heur_scheduler: &s2,
            has_fresh_tree_frac_snapshot: false,
        },
        mip_policy: &mip_policy,
        rule_costs: super::TreeRuleCosts::default(),
    });
    assert!(
        plan_capped
            .assignments
            .first()
            .expect("worker assignment")
            .tree_heur
            .is_none()
    );
}

#[test]
fn wide_gap_incumbent_ring_includes_rens_and_exploratory_dives() {
    let mip_policy = policy::MipPolicy::default();
    let mut open =
        open_work::OpenWork::new(store::FrontierQueue::new(mip_policy.branch.node_selection));
    let mut sched = scheduler::HeurScheduler::default();
    let mut m = metrics::Metrics::new();
    let wu = clock::DetClock::work_units_to_sub_ticks;

    m.record_phase(metrics::Phase::NodeLp, wu(16_384));
    m.record_phase(metrics::Phase::TreeHeuristics, wu(100_000));
    // Put Nominal INC_RULES LNS rules on cooldown so only Wide-gap Rens remains due.
    for rule in [
        heur::RuleFamily::Rins,
        heur::RuleFamily::Crossover,
        heur::RuleFamily::Dins,
        heur::RuleFamily::LocalBranching,
        heur::RuleFamily::Proximity,
    ] {
        sched.record_rule_outcome(
            heur::ExecutionStage::Tree,
            Some(rule),
            scheduler::IncumbentOutcome::NoImprovement,
            0.0,
            wu(512),
            wu(16_384),
        );
    }

    let inc = crate::test_support::incumbent(
        heur::PrimalCandidate {
            values: Vec::new(),
            objective: number::Rational::from(200_i128),
            source: heur::CandidateSource::Rounding,
            rule: None,
        },
        Vec::new(),
    );
    let lb = number::Rational::from(100_i128);
    open.push_spawned(store::StoredNode::root(space_node::NodeId::new(0, 20), 0));
    let s1 = refreshed_scheduler(&m, &sched, Some(&inc), Some(&lb), 1, 1, &mip_policy);
    let plan = plan_epoch(super::EpochPlanInput {
        epoch_index: 1,
        num_workers: 1,
        open: &mut open,
        bounds: super::EpochPlanBounds {
            best_incumbent: Some(&inc),
            best_dual_bound: Some(&lb),
            incumbent_pool_len: 1,
        },
        telemetry: super::EpochPlanTelemetry {
            search_regime: test_regime(Some(&inc), Some(&lb), &m, &s1),
            search_metrics: &m,
            heur_scheduler: &s1,
            has_fresh_tree_frac_snapshot: true,
        },
        mip_policy: &mip_policy,
        rule_costs: super::TreeRuleCosts::default(),
    });
    assert_eq!(
        plan.assignments
            .first()
            .expect("worker assignment")
            .tree_heur,
        Some(heur::RuleFamily::Rens),
        "wide gap regime must allow Rens in tree incumbent ring"
    );
}

#[test]
fn tree_cuts_budget_gates_on_node_lp_to_root_lp_ratio() {
    let mip_policy = policy::MipPolicy::default();
    let mut m = metrics::Metrics::new();
    let wu = clock::DetClock::work_units_to_sub_ticks;
    m.record_phase(metrics::Phase::RootLp, wu(400_000));
    assert!(!tree_cuts_budget_allows(&m, &mip_policy.cuts));

    m.record_phase(metrics::Phase::NodeLp, wu(50_000));
    assert!(
        !tree_cuts_budget_allows(&m, &mip_policy.cuts),
        "tree cuts must wait until NodeLp >= RootLp / 4"
    );

    m.record_phase(metrics::Phase::NodeLp, wu(50_000));
    assert!(tree_cuts_budget_allows(&m, &mip_policy.cuts));
}

#[test]
fn deferred_root_fires_once_after_node_lp_ratio_without_incumbent() {
    let mip_policy = policy::MipPolicy::default();
    let mut open =
        open_work::OpenWork::new(store::FrontierQueue::new(mip_policy.branch.node_selection));
    let mut sched = scheduler::HeurScheduler::default();
    let mut m = metrics::Metrics::new();
    let wu = clock::DetClock::work_units_to_sub_ticks;

    m.record_phase(metrics::Phase::RootLp, wu(4_000_000));
    m.record_phase(metrics::Phase::NodeLp, wu(500_000));

    open.push_spawned(store::StoredNode::root(space_node::NodeId::new(0, 1), 0));
    let s0 = refreshed_scheduler(&m, &sched, None, None, 0, 1, &mip_policy);
    let plan_before = plan_epoch(super::EpochPlanInput {
        epoch_index: 2,
        num_workers: 1,
        open: &mut open,
        bounds: super::EpochPlanBounds {
            best_incumbent: None,
            best_dual_bound: None,
            incumbent_pool_len: 0,
        },
        telemetry: super::EpochPlanTelemetry {
            search_regime: test_regime(None, None, &m, &s0),
            search_metrics: &m,
            heur_scheduler: &s0,
            has_fresh_tree_frac_snapshot: false,
        },
        mip_policy: &mip_policy,
        rule_costs: super::TreeRuleCosts::default(),
    });
    assert_eq!(
        plan_before.assignments.first().expect("assign").heur_mode,
        super::TreeHeurMode::SingleSlot
    );

    // Advancing NodeLp to RootLp / 4 (1_000_000 WU) activates DeferredRoot cleanly.
    m.record_phase(metrics::Phase::NodeLp, wu(500_000));
    open.push_spawned(store::StoredNode::root(space_node::NodeId::new(0, 2), 0));
    let s1 = refreshed_scheduler(&m, &sched, None, None, 0, 1, &mip_policy);
    let plan_fire = plan_epoch(super::EpochPlanInput {
        epoch_index: 3,
        num_workers: 1,
        open: &mut open,
        bounds: super::EpochPlanBounds {
            best_incumbent: None,
            best_dual_bound: None,
            incumbent_pool_len: 0,
        },
        telemetry: super::EpochPlanTelemetry {
            search_regime: test_regime(None, None, &m, &s1),
            search_metrics: &m,
            heur_scheduler: &s1,
            has_fresh_tree_frac_snapshot: false,
        },
        mip_policy: &mip_policy,
        rule_costs: super::TreeRuleCosts::default(),
    });
    let assign = plan_fire.assignments.first().expect("assign");
    assert_eq!(assign.heur_mode, super::TreeHeurMode::DeferredRoot);
    let expected_lp_ref = wu(1_000_000).saturating_add(wu(4_000_000) / 2);
    assert_eq!(assign.tree_heur_cap_sub_ticks, Some(expected_lp_ref / 2));

    sched.mark_deferred_root_fired();
    open.push_spawned(store::StoredNode::root(space_node::NodeId::new(0, 3), 0));
    let s2 = refreshed_scheduler(&m, &sched, None, None, 0, 1, &mip_policy);
    let plan_after = plan_epoch(super::EpochPlanInput {
        epoch_index: 4,
        num_workers: 1,
        open: &mut open,
        bounds: super::EpochPlanBounds {
            best_incumbent: None,
            best_dual_bound: None,
            incumbent_pool_len: 0,
        },
        telemetry: super::EpochPlanTelemetry {
            search_regime: test_regime(None, None, &m, &s2),
            search_metrics: &m,
            heur_scheduler: &s2,
            has_fresh_tree_frac_snapshot: false,
        },
        mip_policy: &mip_policy,
        rule_costs: super::TreeRuleCosts::default(),
    });
    assert_eq!(
        plan_after.assignments.first().expect("assign").heur_mode,
        super::TreeHeurMode::SingleSlot
    );
}

#[test]
fn tree_lns_readiness_anchors_to_node_plus_half_root_lp() {
    let mip_policy = policy::MipPolicy::default();
    let mut open =
        open_work::OpenWork::new(store::FrontierQueue::new(mip_policy.branch.node_selection));
    open.push_spawned(store::StoredNode::root(space_node::NodeId::new(0, 1), 0));
    let base_sched = scheduler::HeurScheduler::default();
    let mut m = metrics::Metrics::new();
    let wu = clock::DetClock::work_units_to_sub_ticks;
    m.record_phase(metrics::Phase::RootLp, wu(64_000));

    let inc = crate::test_support::incumbent(
        heur::PrimalCandidate {
            values: Vec::new(),
            objective: number::Rational::from(200_i128),
            source: heur::CandidateSource::Rounding,
            rule: None,
        },
        Vec::new(),
    );
    let lb = number::Rational::from(100_i128);
    let sched = refreshed_scheduler(&m, &base_sched, Some(&inc), Some(&lb), 1, 1, &mip_policy);
    let plan = plan_epoch(super::EpochPlanInput {
        epoch_index: 1,
        num_workers: 1,
        open: &mut open,
        bounds: super::EpochPlanBounds {
            best_incumbent: Some(&inc),
            best_dual_bound: Some(&lb),
            incumbent_pool_len: 1,
        },
        telemetry: super::EpochPlanTelemetry {
            search_regime: test_regime(Some(&inc), Some(&lb), &m, &sched),
            search_metrics: &m,
            heur_scheduler: &sched,
            has_fresh_tree_frac_snapshot: true,
        },
        mip_policy: &mip_policy,
        rule_costs: super::TreeRuleCosts::default(),
    });
    let picked = plan
        .assignments
        .first()
        .expect("worker assignment")
        .tree_heur
        .expect("LNS tree rule should be due from root_lp / 2 with zero NodeLp");
    assert_eq!(picked.lns_class(), heur::LnsClass::Lns);
}

#[test]
fn tree_rens_paces_by_fresh_snapshot_and_exponential_ledger_cooldown() {
    let mip_policy = policy::MipPolicy::default();
    let mut open =
        open_work::OpenWork::new(store::FrontierQueue::new(mip_policy.branch.node_selection));
    open.push_spawned(store::StoredNode::root(space_node::NodeId::new(0, 1), 0));
    let mut sched = tree_scheduler();
    let mut m = metrics::Metrics::new();
    let wu = clock::DetClock::work_units_to_sub_ticks;
    m.record_phase(metrics::Phase::RootLp, wu(2_000_000));
    m.record_phase(metrics::Phase::NodeLp, wu(400_000));

    assert_eq!(
        super::scheduler::tree_lp_axis_sub_ticks(true, wu(100_000), wu(200_000)),
        wu(200_000)
    );
    assert_eq!(
        super::scheduler::tree_lp_axis_sub_ticks(false, wu(100_000), wu(200_000)),
        wu(100_000)
    );

    let rens_rule = heur::RuleFamily::Rens;
    // A root-stage sample prices one useful call well inside the tree LNS pool.
    sched.record_submip_reach(
        rens_rule,
        wu(64_000),
        heur::submip::SubMipReach::RootSolved {
            after_root_sub_ticks: wu(32_000),
            to_first_leaf_sub_ticks: Some(wu(32_000)),
            expired: false,
        },
    );
    // Without a fresh tree relaxation snapshot, tree Rens is skipped to avoid duplicating Stage 4.
    let s_stale = refreshed_scheduler(&m, &sched, None, None, 0, 2, &mip_policy);
    let plan_stale = plan_epoch(super::EpochPlanInput {
        epoch_index: 3,
        num_workers: 2,
        open: &mut open,
        bounds: super::EpochPlanBounds {
            best_incumbent: None,
            best_dual_bound: None,
            incumbent_pool_len: 0,
        },
        telemetry: super::EpochPlanTelemetry {
            search_regime: test_regime(None, None, &m, &s_stale),
            search_metrics: &m,
            heur_scheduler: &s_stale,
            has_fresh_tree_frac_snapshot: false,
        },
        mip_policy: &mip_policy,
        rule_costs: super::TreeRuleCosts::default(),
    });
    assert_ne!(
        plan_stale.assignments.last().and_then(|a| a.tree_heur),
        Some(rens_rule),
        "stale snapshot must not dispatch tree Rens"
    );

    for _ in 0..3 {
        sched.record_rule_outcome(
            heur::ExecutionStage::Tree,
            Some(rens_rule),
            scheduler::IncumbentOutcome::NoImprovement,
            0.0,
            wu(32_768),
            0,
        );
    }
    // Even after 3 prior calls, once fresh snapshot + cooldown allow, Rens remains eligible
    // (no hard count wall), and recording a tree LP checkpoint enforces exponential backoff.
    open.push_spawned(store::StoredNode::root(space_node::NodeId::new(0, 2), 0));
    open.push_spawned(store::StoredNode::root(space_node::NodeId::new(0, 20), 0));
    let s_allowed = refreshed_scheduler(&m, &sched, None, None, 0, 2, &mip_policy);
    let plan_allowed = plan_epoch(super::EpochPlanInput {
        epoch_index: 3,
        num_workers: 2,
        open: &mut open,
        bounds: super::EpochPlanBounds {
            best_incumbent: None,
            best_dual_bound: None,
            incumbent_pool_len: 0,
        },
        telemetry: super::EpochPlanTelemetry {
            search_regime: test_regime(None, None, &m, &s_allowed),
            search_metrics: &m,
            heur_scheduler: &s_allowed,
            has_fresh_tree_frac_snapshot: true,
        },
        mip_policy: &mip_policy,
        rule_costs: super::TreeRuleCosts::default(),
    });
    assert_eq!(
        plan_allowed.assignments.last().and_then(|a| a.tree_heur),
        Some(rens_rule),
        "fresh snapshot and elapsed cooldown must allow tree Rens without hard count cliff"
    );

    sched.record_rule_outcome(
        heur::ExecutionStage::Tree,
        Some(rens_rule),
        scheduler::IncumbentOutcome::NoImprovement,
        0.0,
        wu(1),
        wu(1_400_000),
    );
    open.push_spawned(store::StoredNode::root(space_node::NodeId::new(0, 3), 0));
    open.push_spawned(store::StoredNode::root(space_node::NodeId::new(0, 30), 0));
    let s_cooled = refreshed_scheduler(&m, &sched, None, None, 0, 2, &mip_policy);
    let plan_cooled = plan_epoch(super::EpochPlanInput {
        epoch_index: 3,
        num_workers: 2,
        open: &mut open,
        bounds: super::EpochPlanBounds {
            best_incumbent: None,
            best_dual_bound: None,
            incumbent_pool_len: 0,
        },
        telemetry: super::EpochPlanTelemetry {
            search_regime: test_regime(None, None, &m, &s_cooled),
            search_metrics: &m,
            heur_scheduler: &s_cooled,
            has_fresh_tree_frac_snapshot: true,
        },
        mip_policy: &mip_policy,
        rule_costs: super::TreeRuleCosts::default(),
    });
    assert_ne!(
        plan_cooled.assignments.last().and_then(|a| a.tree_heur),
        Some(rens_rule),
        "exponential miss backoff must pace subsequent tree Rens until NodeLp advances"
    );
}

#[test]
fn multi_worker_decouples_standard_on_worker0_and_lns_on_trailing_worker() {
    let mip_policy = policy::MipPolicy::default();
    let mut open =
        open_work::OpenWork::new(store::FrontierQueue::new(mip_policy.branch.node_selection));
    for seq in 1..=4 {
        open.push_spawned(store::StoredNode::root(space_node::NodeId::new(0, seq), 0));
    }
    let base_sched = tree_scheduler();
    let mut m = metrics::Metrics::new();
    let wu = clock::DetClock::work_units_to_sub_ticks;
    m.merge_delta(&metrics::MetricsDelta {
        nodes_processed: 64,
        ..Default::default()
    });
    m.record_phase(metrics::Phase::RootLp, wu(64_000));
    m.record_phase(metrics::Phase::NodeLp, wu(64_000));

    // Epoch 1 starts on a Standard rule, while Rens/Rins (Lns) is also due.
    // Multi-worker planning must give Worker 0 a Standard rule on NodeBatch AND
    // trailing Worker 3 an LNS HeuristicRule without Worker 0 stealing LNS.
    let sched = refreshed_scheduler(&m, &base_sched, None, None, 0, 4, &mip_policy);
    let plan = plan_epoch(super::EpochPlanInput {
        epoch_index: 1,
        num_workers: 4,
        open: &mut open,
        bounds: super::EpochPlanBounds {
            best_incumbent: None,
            best_dual_bound: None,
            incumbent_pool_len: 0,
        },
        telemetry: super::EpochPlanTelemetry {
            search_regime: test_regime(None, None, &m, &sched),
            search_metrics: &m,
            heur_scheduler: &sched,
            has_fresh_tree_frac_snapshot: true,
        },
        mip_policy: &mip_policy,
        rule_costs: super::TreeRuleCosts::default(),
    });
    assert_eq!(plan.assignments.len(), 4);
    let w0 = plan.assignments.first().expect("w0");
    assert_eq!(w0.kind, search::EpochTaskKind::NodeBatch);
    let w0_heur = w0.tree_heur.expect("Worker 0 takes due Standard rule");
    assert_eq!(w0_heur.lns_class(), heur::LnsClass::Standard);

    let w3 = plan.assignments.get(3).expect("w3");
    match w3.kind {
        search::EpochTaskKind::HeuristicRule(rule) => {
            assert_eq!(rule.lns_class(), heur::LnsClass::Lns);
            assert_eq!(w3.tree_heur, Some(rule));
        }
        other => panic!("trailing worker must run LNS HeuristicRule, got {other:?}"),
    }

    // When only 1 frontier node exists and LNS is due, Worker 0 must not steal LNS.
    let mut single_open =
        open_work::OpenWork::new(store::FrontierQueue::new(mip_policy.branch.node_selection));
    let mut deep_node = store::StoredNode::root(space_node::NodeId::new(0, 10), 0);
    deep_node.tree.depth = 3;
    single_open.push_spawned(deep_node);
    let plan_one = plan_epoch(super::EpochPlanInput {
        epoch_index: 3,
        num_workers: 4,
        open: &mut single_open,
        bounds: super::EpochPlanBounds {
            best_incumbent: None,
            best_dual_bound: None,
            incumbent_pool_len: 0,
        },
        telemetry: super::EpochPlanTelemetry {
            search_regime: test_regime(None, None, &m, &sched),
            search_metrics: &m,
            heur_scheduler: &sched,
            has_fresh_tree_frac_snapshot: true,
        },
        mip_policy: &mip_policy,
        rule_costs: super::TreeRuleCosts::default(),
    });
    assert_eq!(
        plan_one.assignments.len(),
        2,
        "Worker 0 takes NodeBatch and trailing Worker 3 takes HeuristicRule"
    );
    let w0_one = plan_one.assignments.first().expect("w0");
    assert_eq!(w0_one.kind, search::EpochTaskKind::NodeBatch);
    if let Some(rule) = w0_one.tree_heur {
        assert_eq!(rule.lns_class(), heur::LnsClass::Standard);
    }
    let trailing = plan_one.assignments.get(1).expect("w3");
    assert_eq!(trailing.worker_id, clock::WorkerId::new(3));
    assert_eq!(
        trailing.kind,
        search::EpochTaskKind::HeuristicRule(heur::RuleFamily::Rens)
    );
}

#[test]
fn strong_branch_probe_on_shallow_single_node_retains_worker0_standard_slot() {
    let mip_policy = policy::MipPolicy::default();
    let mut open =
        open_work::OpenWork::new(store::FrontierQueue::new(mip_policy.branch.node_selection));
    open.push_spawned(store::StoredNode::root(space_node::NodeId::new(0, 1), 0));
    let base_sched = tree_scheduler();
    let mut m = metrics::Metrics::new();
    let wu = clock::DetClock::work_units_to_sub_ticks;
    m.merge_delta(&metrics::MetricsDelta {
        nodes_processed: 64,
        ..Default::default()
    });
    m.record_phase(metrics::Phase::RootLp, wu(64_000));
    m.record_phase(metrics::Phase::NodeLp, wu(64_000));

    let sched = refreshed_scheduler(&m, &base_sched, None, None, 0, 4, &mip_policy);
    let plan = plan_epoch(super::EpochPlanInput {
        epoch_index: 1,
        num_workers: 4,
        open: &mut open,
        bounds: super::EpochPlanBounds {
            best_incumbent: None,
            best_dual_bound: None,
            incumbent_pool_len: 0,
        },
        telemetry: super::EpochPlanTelemetry {
            search_regime: test_regime(None, None, &m, &sched),
            search_metrics: &m,
            heur_scheduler: &sched,
            has_fresh_tree_frac_snapshot: true,
        },
        mip_policy: &mip_policy,
        rule_costs: super::TreeRuleCosts::default(),
    });
    let w0 = plan.assignments.first().expect("w0");
    assert_eq!(w0.kind, search::EpochTaskKind::StrongBranchProbe);
    let w0_heur = w0
        .tree_heur
        .expect("Worker 0 must retain Standard heuristic rule during StrongBranchProbe");
    assert_eq!(w0_heur.lns_class(), heur::LnsClass::Standard);
}

/// Tree LNS admission follows one measured useful call with no fixed floor: across sub-MIP
/// costs from far below to far above the old floor and node LP scales, the planner admits an
/// LNS rule exactly when the LNS pool covers the cheapest due rule's call, and grants at least it.
#[test]
fn tree_lns_admission_tracks_measured_useful_call_across_a_ladder() {
    let mip_policy = policy::MipPolicy::default();
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let inc = crate::test_support::incumbent(
        heur::PrimalCandidate {
            values: Vec::new(),
            objective: number::Rational::from(200_i128),
            source: heur::CandidateSource::Rounding,
            rule: None,
        },
        Vec::new(),
    );
    let lb = number::Rational::from(100_i128);
    let lns_rules = [
        heur::RuleFamily::Rens,
        heur::RuleFamily::Rins,
        heur::RuleFamily::Crossover,
        heur::RuleFamily::Dins,
        heur::RuleFamily::LocalBranching,
        heur::RuleFamily::Proximity,
    ];
    let mut admitted = [false; 2];
    for call_wu in [500_u64, 4_000, 32_768, 250_000, 2_000_000] {
        for node_lp_wu in [10_000_u64, 100_000, 4_000_000] {
            let mut base_sched = tree_scheduler();
            for rule in lns_rules {
                base_sched.record_submip_reach(
                    rule,
                    wu(call_wu),
                    heur::submip::SubMipReach::RootSolved {
                        after_root_sub_ticks: wu(call_wu / 2),
                        to_first_leaf_sub_ticks: Some(wu(call_wu / 2)),
                        expired: false,
                    },
                );
            }
            let mut m = metrics::Metrics::new();
            m.record_phase(metrics::Phase::RootLp, wu(node_lp_wu));
            m.record_phase(metrics::Phase::NodeLp, wu(node_lp_wu));
            let sched =
                refreshed_scheduler(&m, &base_sched, Some(&inc), Some(&lb), 1, 1, &mip_policy);
            let need = lns_rules
                .iter()
                .map(|&r| {
                    super::tree_lns_need_sub_ticks(
                        r,
                        super::TreeRuleCosts::default(),
                        &m,
                        &sched,
                        &mip_policy.heur.submip,
                    )
                })
                .min()
                .unwrap_or(0);
            assert_eq!(need, wu(call_wu));
            let mut open = open_work::OpenWork::new(store::FrontierQueue::new(
                mip_policy.branch.node_selection,
            ));
            open.push_spawned(store::StoredNode::root(space_node::NodeId::new(0, 1), 0));
            let input = super::EpochPlanInput {
                epoch_index: 2,
                num_workers: 1,
                open: &mut open,
                bounds: super::EpochPlanBounds {
                    best_incumbent: Some(&inc),
                    best_dual_bound: Some(&lb),
                    incumbent_pool_len: 1,
                },
                telemetry: super::EpochPlanTelemetry {
                    search_regime: test_regime(Some(&inc), Some(&lb), &m, &sched),
                    search_metrics: &m,
                    heur_scheduler: &sched,
                    has_fresh_tree_frac_snapshot: true,
                },
                mip_policy: &mip_policy,
                rule_costs: super::TreeRuleCosts::default(),
            };
            let lns = super::select_due_tree_rule(&input, Some(heur::LnsClass::Lns));
            let pool = sched.lns_pool_credit_sub_ticks();
            match lns {
                Some((_, cap)) => {
                    assert!(
                        pool >= need,
                        "admitted beyond the pool ({call_wu}, {node_lp_wu})"
                    );
                    assert!(cap >= need);
                    admitted[0] = true;
                }
                None => {
                    assert!(
                        pool < need,
                        "starved an affordable call ({call_wu}, {node_lp_wu})"
                    );
                    admitted[1] = true;
                }
            }
        }
    }
    assert_eq!(
        admitted,
        [true, true],
        "the ladder covers both sides of the rule"
    );
}

#[test]
fn tree_lns_nominal_gap_respects_min_floor_before_and_after_first_miss() {
    let mip_policy = policy::MipPolicy::default();
    let mut open =
        open_work::OpenWork::new(store::FrontierQueue::new(mip_policy.branch.node_selection));
    open.push_spawned(store::StoredNode::root(space_node::NodeId::new(0, 1), 0));
    let mut sched = tree_scheduler();
    let mut m = metrics::Metrics::new();
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let rins = heur::RuleFamily::Rins;
    let need = |m: &metrics::Metrics, s: &scheduler::HeurScheduler| {
        super::tree_lns_need_sub_ticks(
            rins,
            super::TreeRuleCosts::default(),
            m,
            s,
            &mip_policy.heur.submip,
        )
    };

    m.record_phase(metrics::Phase::RootLp, wu(64_000));
    m.record_phase(metrics::Phase::NodeLp, wu(64_000));

    let inc = crate::test_support::incumbent(
        heur::PrimalCandidate {
            values: Vec::new(),
            objective: number::Rational::from(110_i128),
            source: heur::CandidateSource::Rounding,
            rule: None,
        },
        Vec::new(),
    );
    let lb = number::Rational::from(100_i128);
    // Root-stage samples seed the tree's useful-call cost.
    sched.record_submip_reach(
        rins,
        wu(48_000),
        heur::submip::SubMipReach::RootSolved {
            after_root_sub_ticks: wu(16_000),
            to_first_leaf_sub_ticks: Some(wu(16_000)),
            expired: false,
        },
    );
    let min_lns = need(&m, &sched);
    assert_eq!(min_lns, wu(48_000));

    // Initial Nominal-gap attempt must select Rins with at least one useful call.
    let s0 = refreshed_scheduler(&m, &sched, Some(&inc), Some(&lb), 1, 2, &mip_policy);
    let plan_initial = plan_epoch(super::EpochPlanInput {
        epoch_index: 1,
        num_workers: 2,
        open: &mut open,
        bounds: super::EpochPlanBounds {
            best_incumbent: Some(&inc),
            best_dual_bound: Some(&lb),
            incumbent_pool_len: 1,
        },
        telemetry: super::EpochPlanTelemetry {
            search_regime: test_regime(Some(&inc), Some(&lb), &m, &s0),
            search_metrics: &m,
            heur_scheduler: &s0,
            has_fresh_tree_frac_snapshot: true,
        },
        mip_policy: &mip_policy,
        rule_costs: super::TreeRuleCosts::default(),
    });
    let w1_init = plan_initial.assignments.last().expect("w1_init");
    assert_eq!(w1_init.tree_heur, Some(rins));
    assert!(w1_init.tree_heur_cap_sub_ticks >= Some(min_lns));

    // Record 1st miss on Rins (while putting peer LNS rules on cooldown) and advance NodeLp.
    for rule in [
        rins,
        heur::RuleFamily::Rens,
        heur::RuleFamily::Crossover,
        heur::RuleFamily::Dins,
        heur::RuleFamily::LocalBranching,
        heur::RuleFamily::Proximity,
    ] {
        sched.record_rule_outcome(
            heur::ExecutionStage::Tree,
            Some(rule),
            scheduler::IncumbentOutcome::NoImprovement,
            0.0,
            wu(32_768),
            wu(96_000),
        );
    }
    m.record_phase(metrics::Phase::NodeLp, wu(100_000));

    open.push_spawned(store::StoredNode::root(space_node::NodeId::new(0, 2), 0));
    let s1 = refreshed_scheduler(&m, &sched, Some(&inc), Some(&lb), 1, 2, &mip_policy);
    let plan_after_miss = plan_epoch(super::EpochPlanInput {
        epoch_index: 1,
        num_workers: 2,
        open: &mut open,
        bounds: super::EpochPlanBounds {
            best_incumbent: Some(&inc),
            best_dual_bound: Some(&lb),
            incumbent_pool_len: 1,
        },
        telemetry: super::EpochPlanTelemetry {
            search_regime: test_regime(Some(&inc), Some(&lb), &m, &s1),
            search_metrics: &m,
            heur_scheduler: &s1,
            has_fresh_tree_frac_snapshot: true,
        },
        mip_policy: &mip_policy,
        rule_costs: super::TreeRuleCosts::default(),
    });
    let picked_after = plan_after_miss
        .assignments
        .last()
        .expect("w1_after")
        .tree_heur;
    if let Some((_, cap)) = plan_after_miss
        .assignments
        .last()
        .and_then(|a| a.tree_heur.zip(a.tree_heur_cap_sub_ticks))
    {
        assert!(
            cap >= need(&m, &s1),
            "epoch planner must never schedule an LNS rule below one useful call"
        );
    } else {
        assert!(picked_after.is_none());
    }

    // Once LP scales and cooldown elapses, Rins is eligible again.
    m.record_phase(metrics::Phase::RootLp, wu(336_000));
    m.record_phase(metrics::Phase::NodeLp, wu(236_000));
    open.push_spawned(store::StoredNode::root(space_node::NodeId::new(0, 3), 0));
    let s2 = refreshed_scheduler(&m, &sched, Some(&inc), Some(&lb), 1, 2, &mip_policy);
    let plan_high_lp = plan_epoch(super::EpochPlanInput {
        epoch_index: 1,
        num_workers: 2,
        open: &mut open,
        bounds: super::EpochPlanBounds {
            best_incumbent: Some(&inc),
            best_dual_bound: Some(&lb),
            incumbent_pool_len: 1,
        },
        telemetry: super::EpochPlanTelemetry {
            search_regime: test_regime(Some(&inc), Some(&lb), &m, &s2),
            search_metrics: &m,
            heur_scheduler: &s2,
            has_fresh_tree_frac_snapshot: true,
        },
        mip_policy: &mip_policy,
        rule_costs: super::TreeRuleCosts::default(),
    });
    assert_eq!(
        plan_high_lp.assignments.last().expect("w1_high").tree_heur,
        Some(rins)
    );
}

#[test]
fn scheduler_removes_static_no_inc_ring_restriction_and_is_prefix_deterministic() {
    let mip_policy = policy::MipPolicy::default();
    let mut base_sched = tree_scheduler();
    let mut m = metrics::Metrics::new();
    let wu = clock::DetClock::work_units_to_sub_ticks;
    m.merge_delta(&metrics::MetricsDelta {
        nodes_processed: 64,
        ..Default::default()
    });
    m.record_phase(metrics::Phase::RootLp, wu(64_000));
    m.record_phase(metrics::Phase::NodeLp, wu(64_000));

    // Give Dive(BasisRoom) a verified hit and put other Standard rules behind.
    let basis_room = heur::RuleFamily::Dive(milp_model::kernel::dive::DiveArm::BasisRoom);
    for rule in heur::RuleFamily::ALL {
        if rule.lns_class() == heur::LnsClass::Standard && rule != basis_room {
            base_sched.record_rule_outcome(
                heur::ExecutionStage::Tree,
                Some(rule),
                scheduler::IncumbentOutcome::NoImprovement,
                0.0,
                wu(512),
                0,
            );
        }
    }
    base_sched.record_rule_outcome(
        heur::ExecutionStage::Tree,
        Some(basis_room),
        scheduler::IncumbentOutcome::FoundIncumbent,
        0.5,
        wu(512),
        0,
    );

    let mut open1 =
        open_work::OpenWork::new(store::FrontierQueue::new(mip_policy.branch.node_selection));
    open1.push_spawned(store::StoredNode::root(space_node::NodeId::new(0, 1), 0));
    let mut open2 = open1.clone();

    let s1 = refreshed_scheduler(&m, &base_sched, None, None, 0, 1, &mip_policy);
    let plan1 = plan_epoch(super::EpochPlanInput {
        epoch_index: 1,
        num_workers: 1,
        open: &mut open1,
        bounds: super::EpochPlanBounds {
            best_incumbent: None,
            best_dual_bound: None,
            incumbent_pool_len: 0,
        },
        telemetry: super::EpochPlanTelemetry {
            search_regime: test_regime(None, None, &m, &s1),
            search_metrics: &m,
            heur_scheduler: &s1,
            has_fresh_tree_frac_snapshot: false,
        },
        mip_policy: &mip_policy,
        rule_costs: super::TreeRuleCosts::default(),
    });
    assert_eq!(
        plan1.assignments.first().and_then(|a| a.tree_heur),
        Some(basis_room),
        "all Standard rules compete via ROI"
    );

    let mut high_limit_policy = mip_policy;
    high_limit_policy.execution.work_limit =
        Some(policy::DetBudget::from_sub_ticks(wu(10_000_000)));
    let s2 = refreshed_scheduler(&m, &base_sched, None, None, 0, 1, &high_limit_policy);
    let plan2 = plan_epoch(super::EpochPlanInput {
        epoch_index: 1,
        num_workers: 1,
        open: &mut open2,
        bounds: super::EpochPlanBounds {
            best_incumbent: None,
            best_dual_bound: None,
            incumbent_pool_len: 0,
        },
        telemetry: super::EpochPlanTelemetry {
            search_regime: test_regime(None, None, &m, &s2),
            search_metrics: &m,
            heur_scheduler: &s2,
            has_fresh_tree_frac_snapshot: false,
        },
        mip_policy: &high_limit_policy,
        rule_costs: super::TreeRuleCosts::default(),
    });
    assert_eq!(plan1.assignments, plan2.assignments);
}

fn plan_epoch(input: super::EpochPlanInput<'_>) -> super::EpochPlan {
    let tracker = milp_cuts::control::tree_policy::TreeFamilyTracker::new();
    super::plan_epoch_with_tracker(input, &tracker)
}

#[test]
fn tree_cuts_budget_honors_cut_strategy_and_custom_work_cap_floor_in_plan_epoch() {
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let mut m = metrics::Metrics::new();
    m.record_phase(metrics::Phase::RootLp, wu(100_000));
    m.record_phase(metrics::Phase::NodeLp, wu(400_000));
    // 40,000 WU spent with 400,000 WU NodeLp and wide-gap regime weighting:
    // Conservative (4% * ~0.68 + 16,384 ~= 27,200) -> denied;
    // Aggressive (12.5% * ~0.68 + 16,384 ~= 50,300) -> allowed;
    // Conservative + custom work_cap_floor (256 ticks => 65,536 WU floor) -> allowed.
    m.record_phase(metrics::Phase::TreeCuts, wu(40_000));
    let base_sched = tree_scheduler();
    let lb = number::Rational::from(100_i128);
    let inc = crate::test_support::incumbent(
        heur::PrimalCandidate {
            values: Vec::new(),
            objective: number::Rational::from(200_i128),
            source: heur::CandidateSource::Rounding,
            rule: None,
        },
        Vec::new(),
    );
    let reg = test_regime(Some(&inc), Some(&lb), &m, &base_sched);

    let plan_with_policy = |cuts: policy::CutsPolicy, depth: u32| {
        let mut mip_policy = policy::MipPolicy::default();
        mip_policy.cuts = cuts;
        let sched = refreshed_scheduler(&m, &base_sched, Some(&inc), Some(&lb), 1, 1, &mip_policy);
        let mut open =
            open_work::OpenWork::new(store::FrontierQueue::new(mip_policy.branch.node_selection));
        let mut node = store::StoredNode::root(space_node::NodeId::new(0, 1), 0);
        node.tree.depth = depth;
        node.bound.lower = Some(lb.clone());
        open.push_spawned(node);
        let plan = plan_epoch(super::EpochPlanInput {
            epoch_index: 2,
            num_workers: 1,
            open: &mut open,
            bounds: super::EpochPlanBounds {
                best_incumbent: Some(&inc),
                best_dual_bound: Some(&lb),
                incumbent_pool_len: 1,
            },
            telemetry: super::EpochPlanTelemetry {
                search_regime: reg,
                search_metrics: &m,
                heur_scheduler: &sched,
                has_fresh_tree_frac_snapshot: false,
            },
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        plan.assignments.first().expect("w0").apply_tree_cuts
    };

    let mut cons = policy::CutsPolicy::default();
    cons.strategy = policy::CutStrategy::Conservative;
    let mut aggr = policy::CutsPolicy::default();
    aggr.strategy = policy::CutStrategy::Aggressive;
    let mut custom_floor = cons;
    custom_floor.budget.work_cap_floor = policy::DetBudget::from_ticks(256);

    assert!(!plan_with_policy(cons, 12));
    assert!(plan_with_policy(aggr, 12));
    assert!(plan_with_policy(custom_floor, 12));
    assert!(plan_with_policy(aggr, 24));
}

fn bounds_regime(ub: Option<f64>, lb: Option<f64>, m: &metrics::Metrics) -> regime::SearchRegime {
    regime::SearchRegime::from_f64_bounds_and_metrics(
        ub,
        None,
        lb,
        m,
        0,
        regime::RegimeConfig::default(),
    )
}

/// Metrics whose strong-branching work exceeds its target by exactly `excess` sub-ticks.
fn metrics_with_sb_excess(excess: u64) -> metrics::Metrics {
    let mut m = tree_metrics(100, 10_000, 0);
    let target = super::budget::target_sb_sub_ticks(&m);
    m.record_phase(
        metrics::Phase::StrongBranching,
        target.saturating_add(excess),
    );
    m
}

#[test]
fn matched_lns_work_is_zero_without_incumbent_bound_or_strong_branching_excess() {
    let m = metrics_with_sb_excess(clock::DetClock::work_units_to_sub_ticks(50_000));
    for (ub, lb) in [(None, Some(100.0)), (Some(100.0), None), (None, None)] {
        assert_eq!(
            super::matched_lns_sub_ticks(&m, &bounds_regime(ub, lb, &m)),
            0
        );
    }

    let on_target = metrics_with_sb_excess(0);
    let closed = bounds_regime(Some(100.0), Some(100.0), &on_target);
    assert_eq!(super::matched_lns_sub_ticks(&on_target, &closed), 0);
}

#[test]
fn matched_lns_work_grows_smoothly_from_zero_to_the_full_excess_as_the_gap_closes() {
    let excess = clock::DetClock::work_units_to_sub_ticks(50_000);
    let m = metrics_with_sb_excess(excess);
    let matched =
        |ub: f64, lb: f64| super::matched_lns_sub_ticks(&m, &bounds_regime(Some(ub), Some(lb), &m));

    // Relative gap 2: `1 - 2 / 2.15` of the excess.
    assert!(matched(1.0, -1.0) < excess / 14);
    // Relative gap 1e-4.
    assert!(matched(10_000.0, 9_999.0) > excess / 1_000 * 999);
    assert_eq!(matched(100.0, 100.0), excess);

    let mut prev = matched(1_000.0, 0.0);
    for lb in 1..=1_000 {
        let next = matched(1_000.0, f64::from(lb));
        assert!(prev < next && next - prev < excess / 100, "step at {lb}");
        prev = next;
    }
}

#[test]
fn lns_pool_gains_exactly_the_matched_work_and_banks_no_unspent_exemption() {
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let hp = policy::MipPolicy::default().heur;
    let mut m = metrics_with_sb_excess(wu(50_000));
    let reg = bounds_regime(Some(101.0), Some(100.0), &m);
    let matched = super::matched_lns_sub_ticks(&m, &reg);
    assert!(matched > wu(40_000) && matched < wu(50_000));

    let pool = |m: &metrics::Metrics, exempt: u64| {
        let mut sched = scheduler::HeurScheduler::from_heur_policy(&hp);
        sched.refresh_credits(m, &reg, &hp, exempt, 1, 1);
        sched.lns_pool_credit_sub_ticks()
    };
    assert_eq!(pool(&m, matched), pool(&m, 0));

    m.record_phase(metrics::Phase::SubMip, wu(60_000));
    assert_eq!(super::matched_lns_sub_ticks(&m, &reg), matched);
    assert_eq!(pool(&m, matched), pool(&m, 0) + matched);
}

#[test]
fn crossover_is_gated_by_incumbent_pool_len_in_plan_epoch() {
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let mip_policy = policy::MipPolicy::default();
    let mut base_sched = tree_scheduler();
    let mut m = metrics::Metrics::new();
    m.record_phase(metrics::Phase::RootLp, wu(100_000));
    m.record_phase(metrics::Phase::NodeLp, wu(100_000));
    let lb = number::Rational::from(100_i128);
    let inc = crate::test_support::incumbent(
        heur::PrimalCandidate {
            values: Vec::new(),
            objective: number::Rational::from(150_i128),
            source: heur::CandidateSource::Rounding,
            rule: None,
        },
        Vec::new(),
    );
    let reg = test_regime(Some(&inc), Some(&lb), &m, &base_sched);

    for rule in heur::RuleFamily::ALL {
        if rule.lns_class() == heur::LnsClass::Lns && rule != heur::RuleFamily::Crossover {
            base_sched.record_rule_outcome(
                heur::ExecutionStage::Tree,
                Some(rule),
                scheduler::IncumbentOutcome::NoImprovement,
                0.0,
                wu(1),
                wu(150_000),
            );
        }
    }

    let plan_for_pool = |pool_len: usize| {
        let sched = refreshed_scheduler(
            &m,
            &base_sched,
            Some(&inc),
            Some(&lb),
            pool_len,
            2,
            &mip_policy,
        );
        let mut open =
            open_work::OpenWork::new(store::FrontierQueue::new(mip_policy.branch.node_selection));
        open.push_spawned(store::StoredNode::root(space_node::NodeId::new(0, 1), 0));
        let plan = plan_epoch(super::EpochPlanInput {
            epoch_index: 2,
            num_workers: 2,
            open: &mut open,
            bounds: super::EpochPlanBounds {
                best_incumbent: Some(&inc),
                best_dual_bound: Some(&lb),
                incumbent_pool_len: pool_len,
            },
            telemetry: super::EpochPlanTelemetry {
                search_regime: reg,
                search_metrics: &m,
                heur_scheduler: &sched,
                has_fresh_tree_frac_snapshot: true,
            },
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        plan.assignments.last().and_then(|a| a.tree_heur)
    };

    assert_ne!(plan_for_pool(0), Some(heur::RuleFamily::Crossover));
    assert_ne!(plan_for_pool(1), Some(heur::RuleFamily::Crossover));
    assert_eq!(plan_for_pool(2), Some(heur::RuleFamily::Crossover));
}

#[test]
fn heur_scheduler_credit_continuity_and_non_default_configs() {
    use milp_heur::scheduler;
    use milp_model::kernel::regime;

    struct StaticCostModel(u64, u64);

    impl scheduler::TreeCostModel for StaticCostModel {
        fn min_useful_sub_ticks(&self, _rule: heur::RuleFamily) -> u64 {
            self.0
        }

        fn lns_need_sub_ticks(&self, _rule: heur::RuleFamily) -> u64 {
            self.1
        }
    }

    let wu = clock::DetClock::work_units_to_sub_ticks;
    let cfg = scheduler::SchedulerConfig::default();
    let hp = policy::HeurPolicy::default();
    let r_open = regime::SearchRegime::default();

    // 1. Prefix determinism and proportional LP replenishment.
    for l_wu in [4_096_u64, 16_384, 65_536] {
        let mut two = scheduler::HeurScheduler::new(cfg);
        let _ = two.grant_live_dive_credit(wu(l_wu), &r_open, &hp);
        let g_two = two.grant_live_dive_credit(wu(l_wu.saturating_mul(2)), &r_open, &hp);

        let mut one = scheduler::HeurScheduler::new(cfg);
        let _ = one.grant_live_dive_credit(0, &r_open, &hp);
        let g_one = one.grant_live_dive_credit(wu(l_wu.saturating_mul(2)), &r_open, &hp);
        assert_eq!(g_two.map(|g| g.arm), g_one.map(|g| g.arm));

        let mut m = metrics::Metrics::new();
        m.record_phase(metrics::Phase::NodeLp, wu(l_wu));
        let mut s = scheduler::HeurScheduler::new(cfg);
        s.refresh_credits(&m, &r_open, &hp, 0, 0, 1);
        assert!(s.std_pool_credit_sub_ticks() > cfg.budget.std_initial_credit_sub_ticks);
        assert!(s.lns_pool_credit_sub_ticks() > cfg.budget.lns_initial_credit_sub_ticks);
    }

    // 2. Smooth miss throttling without zeroing out past K calls.
    let mut sched_m = scheduler::HeurScheduler::default();
    let r_abs = regime::SearchRegime::from_f64_bounds_and_metrics(
        None,
        None,
        Some(10.0),
        &metrics::Metrics::new(),
        0,
        regime::RegimeConfig::default(),
    );
    let rule = heur::RuleFamily::FeasibilityJump;
    let ctx_at = |lp_wu: u64| scheduler::RuleScoreContext {
        lp_axis_sub_ticks: wu(lp_wu),
        cooldown_sub_ticks: wu(16_384),
        expected_cost_sub_ticks: wu(1_024),
    };
    let mut prev_score = sched_m.score_rule(rule, &r_abs, ctx_at(16_384));
    for k in 1_u64..=12 {
        sched_m.record_rule_outcome(
            heur::ExecutionStage::Tree,
            Some(rule),
            scheduler::IncumbentOutcome::NoImprovement,
            0.0,
            wu(1_024),
            wu(16_384 * k),
        );
        let score = sched_m.score_rule(rule, &r_abs, ctx_at(16_384 * k));
        assert!(score > 0.0 && score < prev_score);
        prev_score = score;
    }

    // 3. Continuous pool credits across Absent -> Wide -> Tight gap transition.
    let mut m_gap = metrics::Metrics::new();
    m_gap.record_phase(metrics::Phase::RootLp, wu(32_768));
    m_gap.record_phase(metrics::Phase::NodeLp, wu(32_768));
    let mk_sched = |ub: Option<f64>, c: scheduler::SchedulerConfig| {
        let r = regime::SearchRegime::from_f64_bounds_and_metrics(
            ub,
            ub.map(|_| 0),
            Some(100.0),
            &m_gap,
            0,
            regime::RegimeConfig::default(),
        );
        let mut s = scheduler::HeurScheduler::new(c);
        s.refresh_credits(&m_gap, &r, &hp, 0, 1, 1);
        (r, s)
    };
    let (_, s_absent) = mk_sched(None, cfg);
    let (_, s_wide) = mk_sched(Some(10_000.0), cfg);
    assert!(s_wide.lns_pool_credit_sub_ticks() * 10 >= s_absent.lns_pool_credit_sub_ticks() * 9);
    let cost_model = StaticCostModel(wu(1_024), wu(16_384));
    let mut prev_lns = s_absent.lns_pool_credit_sub_ticks();
    for ub in [10_000.0_f64, 500.0, 200.0, 120.0, 102.0, 100.1] {
        let (r, s) = mk_sched(Some(ub), cfg);
        assert!(s.lns_pool_credit_sub_ticks() <= prev_lns);
        prev_lns = s.lns_pool_credit_sub_ticks();
        let picked = s.select_best_tree_rule(&scheduler::TreeSelectionRequest {
            class_filter: Some(heur::LnsClass::Lns),
            node_lp_sub_ticks: wu(32_768),
            root_lp_sub_ticks: wu(32_768),
            frac_snapshot_freshness: scheduler::SnapshotFreshness::Fresh,
            regime: &r,
            heur_policy: &hp,
            cost_model: &cost_model,
            incumbent_pool_len: 1,
        });
        assert!(picked.is_some());
    }

    // 4. Non-default SchedulerConfig exercise across ALL 13 fields.
    let cfg_hi = scheduler::SchedulerConfig {
        budget: scheduler::BudgetShareConfig {
            std_lp_share_min: 0.15,
            std_lp_share_max: 0.45,
            lns_lp_share_min: 0.25,
            lns_lp_share_max: 0.55,
            std_initial_credit_sub_ticks: wu(50_000),
            lns_initial_credit_sub_ticks: wu(400_000),
        },
        live_dive: scheduler::LiveDiveBudgetConfig {
            lp_share: 0.40,
            min_sub_ticks: wu(4_096),
            max_sub_ticks: wu(12_000),
        },
        adaptation: scheduler::AdaptationConfig {
            roi_ema_alpha: 0.90,
            gap_decay_rate: 4.00,
            max_miss_backoff_shift: 1,
            max_lns_backoff_shift: 1,
        },
    };
    let (_, s_def_o) = mk_sched(None, cfg);
    let (_, s_hi_o) = mk_sched(None, cfg_hi);
    let (r_tight, s_def_t) = mk_sched(Some(101.0), cfg);
    let (_, s_hi_t) = mk_sched(Some(101.0), cfg_hi);
    assert!(s_hi_o.std_pool_credit_sub_ticks() > s_def_o.std_pool_credit_sub_ticks());
    assert!(s_hi_o.lns_pool_credit_sub_ticks() > s_def_o.lns_pool_credit_sub_ticks());
    assert!(s_hi_t.std_pool_credit_sub_ticks() > s_def_t.std_pool_credit_sub_ticks());
    assert!(s_hi_t.lns_pool_credit_sub_ticks() > s_def_t.lns_pool_credit_sub_ticks());

    let mut s_dive = s_hi_o;
    let gd = s_dive
        .grant_live_dive_credit(wu(200_000), &r_abs, &hp)
        .expect("gd");
    assert!(
        (cfg_hi.live_dive.min_sub_ticks..=cfg_hi.live_dive.max_sub_ticks)
            .contains(&gd.budget_sub_ticks)
    );

    let rule_lns = heur::RuleFamily::Rins;
    let mut s_fast = scheduler::HeurScheduler::new(cfg_hi);
    let mut s_slow = scheduler::HeurScheduler::new(scheduler::SchedulerConfig {
        adaptation: scheduler::AdaptationConfig {
            roi_ema_alpha: 0.05,
            gap_decay_rate: 0.25,
            max_miss_backoff_shift: 6,
            max_lns_backoff_shift: 5,
        },
        ..cfg
    });
    s_fast.record_rule_outcome(
        heur::ExecutionStage::Tree,
        Some(rule),
        scheduler::IncumbentOutcome::FoundIncumbent,
        1.0,
        wu(1_024),
        wu(1_024),
    );
    s_slow.record_rule_outcome(
        heur::ExecutionStage::Tree,
        Some(rule),
        scheduler::IncumbentOutcome::FoundIncumbent,
        1.0,
        wu(1_024),
        wu(1_024),
    );
    assert!(s_fast.account(rule).ema_roi > s_slow.account(rule).ema_roi);
    let ctx = ctx_at(10_000);
    assert!(s_slow.score_rule(rule, &r_tight, ctx) > s_fast.score_rule(rule, &r_tight, ctx));
    for _ in 0..5 {
        for r in [rule, rule_lns] {
            s_fast.record_rule_outcome(
                heur::ExecutionStage::Tree,
                Some(r),
                scheduler::IncumbentOutcome::NoImprovement,
                0.0,
                wu(1_024),
                wu(10_000),
            );
            s_slow.record_rule_outcome(
                heur::ExecutionStage::Tree,
                Some(r),
                scheduler::IncumbentOutcome::NoImprovement,
                0.0,
                wu(1_024),
                wu(10_000),
            );
        }
    }
    assert!(s_fast.score_rule(rule, &r_abs, ctx) > s_slow.score_rule(rule, &r_abs, ctx));
    assert!(
        s_fast.score_rule(rule_lns, &r_tight, ctx) > s_slow.score_rule(rule_lns, &r_tight, ctx)
    );
}
