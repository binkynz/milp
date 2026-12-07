//! Unit tests for deterministic epoch planning and heuristic scheduling.

use std::sync::Arc;

use milp_core::model::{builder, column, level, problem, row};
use milp_core::space::node as space_node;
use milp_core::{certificate, clock, exec};
use milp_cuts::cut;
use milp_exact::number;
use milp_lp::structure;
use milp_presolve::postsolve;

use crate::config::{self, types};
use crate::metrics;
use crate::node::{candidate, state, store};
use crate::primal::dive;
use crate::schedule::{self, epoch};

fn tiny_problem() -> Arc<problem::MipProblem> {
    let mut b = builder::Builder::new();
    let x = b.add_column(column::Column::binary().unwrap()).unwrap();
    b.add_row(row::Row::at_least(
        vec![(x, 1)],
        1,
        row::Origin::Model(row::Tag::new(0)),
    ))
    .unwrap();
    let o0 = b.objective(vec![(x, 1)]).unwrap();
    b.level(level::Level::new(
        o0,
        0,
        Some(1),
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    Arc::new(b.build())
}

#[test]
fn cut_family_boost_honors_explicit_disable_and_fixed_mode() {
    let prob = tiny_problem();

    // Disabled cuts stay disabled on tiny models.
    let off = config::CutConfig::off();
    assert_eq!(
        schedule::effective_cut_families(&off, &prob, schedule::CutScope::Root),
        0
    );

    // Fixed family policy preserves exact caller mask.
    let custom_mask = 1_u16 << cut::SeparatorSlot::Mir.index();
    let fixed = config::CutConfig::with_families(custom_mask);
    assert_eq!(
        schedule::effective_cut_families(&fixed, &prob, schedule::CutScope::Root),
        custom_mask
    );

    // Default Adaptive policy augments compact root models with StrongCg and Implied.
    let default_cfg = config::CutConfig::default();
    let boosted = schedule::effective_cut_families(&default_cfg, &prob, schedule::CutScope::Root);
    assert_ne!(boosted & (1_u16 << cut::SeparatorSlot::StrongCg.index()), 0);
    assert_ne!(boosted & (1_u16 << cut::SeparatorSlot::Implied.index()), 0);
    assert_eq!(
        schedule::effective_cut_families(&default_cfg, &prob, schedule::CutScope::Node),
        default_cfg.policy.family_bits
    );
}

#[test]
fn parallel_threshold_honors_always_parallel_on_small_models() {
    let prob = tiny_problem();

    let exec_policy = exec::Execution::Dedicated(exec::WorkerCount::new(4).unwrap());
    let default_work = config::WorkConfig::default();
    assert_eq!(
        schedule::select_effective_execution(&exec_policy, &default_work, &prob)
            .workers()
            .get(),
        1
    );

    let forced = config::WorkConfig {
        parallel_threshold: types::ParallelThreshold::AlwaysParallel,
        ..config::WorkConfig::default()
    };
    assert_eq!(
        schedule::select_effective_execution(&exec_policy, &forced, &prob)
            .workers()
            .get(),
        4
    );
}

#[test]
fn plan_epoch_produces_deterministic_slots_without_mutating_state() {
    let prob = tiny_problem();
    let (lvl, _) = prob.objectives().levels().next().expect("objective");

    let ctx = state::LevelContext::new(
        Arc::clone(&prob),
        Arc::clone(&prob),
        Arc::new(postsolve::Postsolve::identity()),
        &structure::Structure::new(),
        lvl,
        Vec::new(),
    );
    let cfg = config::EngineConfig::default();
    let shared = state::SharedState::new(prob.columns().len(), &cfg);
    let metrics_state = metrics::SearchMetrics::default();
    let policy = schedule::PolicyState::new();

    let plan = epoch::plan_epoch(
        &policy,
        &shared,
        &metrics_state,
        &ctx,
        &cfg,
        None,
        epoch::EpochAvailability {
            num_workers: 2,
            paused_count: 0,
            worker_has_paused_sb: &[epoch::PausedSbState::None; 2],
            worker_has_paused_submip: &[epoch::PausedSubMipState::None; 2],
        },
    );

    assert_eq!(plan.slots.len(), 2);
    assert!(matches!(plan.slots.first(), Some(epoch::SlotPlan::Idle)));
}

#[test]
fn plan_epoch_caps_tree_heuristics_and_submip_concurrency() {
    let prob = tiny_problem();
    let (lvl, _) = prob.objectives().levels().next().expect("objective");
    let ctx = state::LevelContext::new(
        Arc::clone(&prob),
        Arc::clone(&prob),
        Arc::new(postsolve::Postsolve::identity()),
        &structure::Structure::new(),
        lvl,
        Vec::new(),
    );
    let cfg = config::EngineConfig::default();
    let mut shared = state::SharedState::new(prob.columns().len(), &cfg);
    for idx in 0..4_u64 {
        shared.tree.node_store.push_frontier(
            store::NodeRecord::new(
                store::NodeId::new(clock::WorkerId::MAIN, idx + 1),
                None,
                0.0,
                1,
                0,
                space_node::Lineage::default(),
                Vec::new(),
            ),
            &cfg.control.memory,
        );
    }
    let mut metrics_state = metrics::SearchMetrics::default();
    let policy = schedule::PolicyState::new();
    metrics_state.commit_barrier_epoch(std::iter::empty(), None, None);
    let root_prims = vec![0.5; prob.columns().len()];

    // Without an incumbent, frontier slots stay uncapped and StartSubMip never steals a frontier slot.
    let no_inc_plan = epoch::plan_epoch(
        &policy,
        &shared,
        &metrics_state,
        &ctx,
        &cfg,
        Some(&root_prims),
        epoch::EpochAvailability {
            num_workers: 4,
            paused_count: 0,
            worker_has_paused_sb: &[epoch::PausedSbState::None; 4],
            worker_has_paused_submip: &[epoch::PausedSubMipState::None; 4],
        },
    );
    assert_eq!(
        no_inc_plan
            .slots
            .iter()
            .filter(|sp| matches!(sp, epoch::SlotPlan::StartSubMip { .. }))
            .count(),
        0,
        "expected no StartSubMip stealing frontier slots before incumbent exists"
    );

    // Once an incumbent exists, at most 1 frontier slot gets a tree heuristic and at most 1 slot starts a sub-MIP.
    shared.incumbent = Some(state::IncumbentState::from_accepted(
        &prob,
        candidate::AcceptedCandidate {
            values: vec![number::Rational::from(1)],
            raw_values: None,
            level_values: vec![number::Rational::from(1)],
            raw_objectives: None,
            active_value: number::Rational::from(1),
            optimality: certificate::Optimality::Proved,
        },
    ));
    let full_frontier_plan = epoch::plan_epoch(
        &policy,
        &shared,
        &metrics_state,
        &ctx,
        &cfg,
        Some(&root_prims),
        epoch::EpochAvailability {
            num_workers: 4,
            paused_count: 0,
            worker_has_paused_sb: &[epoch::PausedSbState::None; 4],
            worker_has_paused_submip: &[epoch::PausedSubMipState::None; 4],
        },
    );
    let heur_slots = full_frontier_plan
        .slots
        .iter()
        .filter(|sp| {
            matches!(
                sp,
                epoch::SlotPlan::PopFrontier {
                    tree_heur: Some(_),
                    ..
                }
            )
        })
        .count();
    assert!(
        heur_slots <= 1,
        "expected at most 1 tree heuristic slot once incumbent exists, got {heur_slots}"
    );
    let full_submips = full_frontier_plan
        .slots
        .iter()
        .filter(|sp| matches!(sp, epoch::SlotPlan::StartSubMip { .. }))
        .count();
    assert!(
        full_submips <= 1,
        "expected at most 1 StartSubMip slot across 4-worker frontier epoch, got {full_submips}"
    );

    // With only 1 frontier node and root_primals present, at most 1 worker starts a sub-MIP.
    let mut single_frontier = state::SharedState::new(prob.columns().len(), &cfg);
    single_frontier.tree.node_store.push_frontier(
        store::NodeRecord::new(
            store::NodeId::new(clock::WorkerId::MAIN, 1),
            None,
            0.0,
            1,
            0,
            space_node::Lineage::default(),
            Vec::new(),
        ),
        &cfg.control.memory,
    );
    let submip_plan = epoch::plan_epoch(
        &policy,
        &single_frontier,
        &metrics_state,
        &ctx,
        &cfg,
        Some(&root_prims),
        epoch::EpochAvailability {
            num_workers: 4,
            paused_count: 0,
            worker_has_paused_sb: &[epoch::PausedSbState::None; 4],
            worker_has_paused_submip: &[epoch::PausedSubMipState::None; 4],
        },
    );
    let new_submips = submip_plan
        .slots
        .iter()
        .filter(|sp| matches!(sp, epoch::SlotPlan::StartSubMip { .. }))
        .count();
    assert!(
        new_submips <= 1,
        "expected at most 1 StartSubMip slot across idle helpers, got {new_submips}"
    );

    // If any worker already holds a paused sub-MIP, 0 additional StartSubMip tasks are launched.
    let paused_plan = epoch::plan_epoch(
        &policy,
        &single_frontier,
        &metrics_state,
        &ctx,
        &cfg,
        Some(&root_prims),
        epoch::EpochAvailability {
            num_workers: 4,
            paused_count: 0,
            worker_has_paused_sb: &[epoch::PausedSbState::None; 4],
            worker_has_paused_submip: &[
                epoch::PausedSubMipState::None,
                epoch::PausedSubMipState::Paused,
                epoch::PausedSubMipState::None,
                epoch::PausedSubMipState::None,
            ],
        },
    );
    let extra_starts = paused_plan
        .slots
        .iter()
        .filter(|sp| matches!(sp, epoch::SlotPlan::StartSubMip { .. }))
        .count();
    assert_eq!(extra_starts, 0);
}

#[test]
fn plan_root_heuristics_parallel_skips_rounding_and_respects_pre_lp_incumbent() {
    let cfg = config::EngineConfig::default();
    let metrics_state = metrics::SearchMetrics::default();

    let no_inc = schedule::plan_root_heuristics(
        &cfg,
        &metrics_state,
        4,
        schedule::PreLpIncumbentStatus::None,
    )
    .expect("plan without pre-lp incumbent");
    assert!(!no_inc.roles.contains(&schedule::RootHeurRole::Rounding));
    assert!(no_inc.roles.contains(&schedule::RootHeurRole::LpFreeWalk));

    let with_inc = schedule::plan_root_heuristics(
        &cfg,
        &metrics_state,
        4,
        schedule::PreLpIncumbentStatus::Present,
    )
    .expect("plan with pre-lp incumbent");
    assert!(!with_inc.roles.contains(&schedule::RootHeurRole::Rounding));
    assert!(!with_inc.roles.contains(&schedule::RootHeurRole::LpFreeWalk));
    assert_eq!(
        with_inc.roles,
        vec![
            schedule::RootHeurRole::Rens,
            schedule::RootHeurRole::Dive(dive::DiveStrategy::Fractional),
            schedule::RootHeurRole::Dive(dive::DiveStrategy::Coefficient),
            schedule::RootHeurRole::Dive(dive::DiveStrategy::VectorLength),
        ]
    );
}

#[test]
fn plan_epoch_enables_shallow_sb_only_when_frontier_at_most_one() {
    let prob = tiny_problem();
    let (lvl, _) = prob.objectives().levels().next().expect("objective");
    let ctx = state::LevelContext::new(
        Arc::clone(&prob),
        Arc::clone(&prob),
        Arc::new(postsolve::Postsolve::identity()),
        &structure::Structure::new(),
        lvl,
        Vec::new(),
    );
    let cfg = config::EngineConfig::default();
    let metrics_state = metrics::SearchMetrics::default();
    let policy = schedule::PolicyState::new();
    let avail = epoch::EpochAvailability {
        num_workers: 4,
        paused_count: 0,
        worker_has_paused_sb: &[epoch::PausedSbState::None; 4],
        worker_has_paused_submip: &[epoch::PausedSubMipState::None; 4],
    };

    for frontier_len in [0_u64, 1, 2, 3] {
        let mut shared = state::SharedState::new(prob.columns().len(), &cfg);
        for idx in 0..frontier_len {
            shared.tree.node_store.push_frontier(
                store::NodeRecord::new(
                    store::NodeId::new(clock::WorkerId::MAIN, idx + 1),
                    None,
                    0.0,
                    1,
                    0,
                    space_node::Lineage::default(),
                    Vec::new(),
                ),
                &cfg.control.memory,
            );
        }

        let plan = epoch::plan_epoch(&policy, &shared, &metrics_state, &ctx, &cfg, None, avail);
        let expected = if frontier_len <= 1 {
            schedule::ShallowSbDirective::Eligible
        } else {
            schedule::ShallowSbDirective::Disabled
        };
        assert_eq!(
            plan.directives.allow_shallow_sb, expected,
            "unexpected allow_shallow_sb for frontier_len={frontier_len}"
        );
    }
}

#[test]
fn select_pop_strategy_for_workers_prefers_policy_with_incumbent_and_scales_no_inc_modulo() {
    let prob = tiny_problem();
    let cfg = config::EngineConfig::default();
    let mut shared = state::SharedState::new(prob.columns().len(), &cfg);
    let mut metrics_state = metrics::SearchMetrics::default();
    for _ in 0..8 {
        metrics_state.commit_barrier_epoch(std::iter::empty(), None, None);
    }

    // Without an incumbent at epoch 8: 1 worker uses modulo 32 (Plunge), 4 workers scales to 8 (Policy).
    assert_eq!(
        epoch::select_pop_strategy_for_workers(&shared, &metrics_state, 1),
        store::PopStrategy::Plunge
    );
    assert_eq!(
        epoch::select_pop_strategy_for_workers(&shared, &metrics_state, 4),
        store::PopStrategy::Policy
    );

    // With an incumbent over epochs 0..8: 4 workers selects Policy on 3 of 4 epochs (6/8) vs Plunge on 4-multiples.
    shared.incumbent = Some(state::IncumbentState::from_accepted(
        &prob,
        candidate::AcceptedCandidate {
            values: vec![number::Rational::from(1)],
            raw_values: None,
            level_values: vec![number::Rational::from(1)],
            raw_objectives: None,
            active_value: number::Rational::from(1),
            optimality: certificate::Optimality::Proved,
        },
    ));
    let mut epoch_metrics = metrics::SearchMetrics::default();
    let mut single_policy = 0_usize;
    let mut parallel_policy = 0_usize;
    let mut parallel_plunge = 0_usize;
    for ep in 0..8 {
        if epoch::select_pop_strategy_for_workers(&shared, &epoch_metrics, 1)
            == store::PopStrategy::Policy
        {
            single_policy += 1;
        }
        match epoch::select_pop_strategy_for_workers(&shared, &epoch_metrics, 4) {
            store::PopStrategy::Policy => parallel_policy += 1,
            store::PopStrategy::Plunge => parallel_plunge += 1,
            other => panic!("unexpected incumbent pop strategy at epoch {ep}: {other:?}"),
        }
        epoch_metrics.commit_barrier_epoch(std::iter::empty(), None, None);
    }
    assert_eq!(single_policy, 4);
    assert_eq!(parallel_policy, 6);
    assert_eq!(parallel_plunge, 2);
}
