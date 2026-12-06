//! Unit tests for deterministic epoch planning and heuristic scheduling.

use std::sync::Arc;

use milp_core::exec;
use milp_core::model::{builder, column, level, problem, row};
use milp_cuts::cut;
use milp_lp::structure;
use milp_presolve::postsolve;

use crate::config;
use crate::config::types;
use crate::metrics;
use crate::node::state;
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
