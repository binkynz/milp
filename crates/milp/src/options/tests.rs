//! Unit tests for validated solve options, budgets, limits, and execution settings.

use crate::{exec, model, options};

#[test]
fn work_units_new_returns_typed_range_errors() {
    assert_eq!(
        options::WorkUnits::new(0),
        Err(options::WorkUnitsError::Zero)
    );
    assert_eq!(options::WorkUnits::new(1), Ok(options::WorkUnits::MIN));
    assert_eq!(
        options::WorkUnits::new(options::WorkUnits::MAX.get()),
        Ok(options::WorkUnits::MAX)
    );
    let over = options::WorkUnits::MAX.get() + 1;
    assert_eq!(
        options::WorkUnits::new(over),
        Err(options::WorkUnitsError::TooLarge(over))
    );
    assert_eq!(
        options::WorkUnits::try_from(0),
        Err(options::WorkUnitsError::Zero)
    );
    assert_eq!(
        options::WorkUnits::try_from(over),
        Err(options::WorkUnitsError::TooLarge(over))
    );
}

#[test]
fn options_fluent_builders_update_every_field() {
    let budget = options::Budget::Units(options::work_units!(12_345));
    let limit = options::time_limit!(15 s);
    let tree_mem = options::tree_memory_limit!(64 MiB);
    let level0 = model::LevelId::from_slot(0);
    let lvl_opts = options::LevelOptions::default()
        .with_budget(budget)
        .with_presolve(options::Presolve::Disabled)
        .with_cuts(options::Cuts::Off)
        .with_heuristics(options::Heuristics::Off)
        .with_unsettled_exact(options::UnsettledExactPolicy::DropHold);
    assert_eq!(
        options::LevelOptions::new().unsettled_exact,
        options::UnsettledExactPolicy::Stop
    );
    assert_eq!(
        lvl_opts.unsettled_exact,
        options::UnsettledExactPolicy::DropHold
    );
    let workers = exec::WorkerCount::new(2).unwrap();
    let token = exec::CancelToken::new();

    let opts = options::Options::default()
        .with_budget(budget)
        .with_time_limit(limit)
        .with_tree_memory(tree_mem)
        .with_presolve(options::Presolve::Disabled)
        .with_cuts(options::Cuts::Aggressive)
        .with_heuristics(options::Heuristics::Off)
        .with_warm_start_policy(options::WarmStartPolicy::IgnoreInvalid)
        .with_execution(exec::Execution::Dedicated(workers))
        .with_seed(42)
        .with_cancel(token.clone())
        .with_level_override(level0, lvl_opts.clone());

    assert_eq!(opts.limits.budget, budget);
    assert_eq!(opts.limits.time_limit, Some(limit));
    assert_eq!(opts.limits.tree_memory, tree_mem);
    assert_eq!(opts.strategy.presolve, options::Presolve::Disabled);
    assert_eq!(opts.strategy.cuts, options::Cuts::Aggressive);
    assert_eq!(opts.strategy.heuristics, options::Heuristics::Off);
    assert_eq!(
        opts.strategy.warm_start_policy,
        options::WarmStartPolicy::IgnoreInvalid
    );
    assert_eq!(opts.runtime.execution.workers(), workers);
    assert_eq!(opts.runtime.seed, 42);
    assert!(opts.runtime.cancel.is_some());
    assert_eq!(opts.level_overrides.get(&level0), Some(&lvl_opts));
    assert_eq!(opts.without_time_limit().limits.time_limit, None);

    let cert = options::CertifiedOptions::new(options::memory_limit!(16 MiB))
        .with_budget(budget)
        .with_time_limit(limit)
        .with_tree_memory(tree_mem)
        .with_execution(exec::Execution::Dedicated(workers))
        .with_seed(7)
        .with_cancel(token);
    assert_eq!(cert.budget, budget);
    assert_eq!(cert.time_limit, Some(limit));
    assert_eq!(cert.tree_memory, tree_mem);
    assert_eq!(cert.execution.workers(), workers);
    assert_eq!(cert.seed, 7);
    assert!(cert.cancel.is_some());
    assert_eq!(cert.without_time_limit().time_limit, None);
}
