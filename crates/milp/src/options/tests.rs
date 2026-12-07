//! Unit tests for validated solve options, budgets, limits, and execution settings.

use std::str::FromStr as _;

use crate::{exact, exec, model, options};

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

#[test]
fn absolute_tolerance_and_hold_rule_constructors_validate_and_normalize() {
    assert!(options::AbsoluteTolerance::ZERO.is_zero());
    assert_eq!(options::AbsoluteTolerance::ZERO.numerator(), 0);
    assert_eq!(options::AbsoluteTolerance::ZERO.denominator().get(), 1);
    assert_eq!(options::AbsoluteTolerance::ZERO.to_string(), "0");
    assert_eq!(
        options::AbsoluteTolerance::ZERO.to_rational(),
        exact::Rational::zero()
    );

    let from_int = options::AbsoluteTolerance::from_integer(5);
    assert_eq!(from_int, options::AbsoluteTolerance::from(5_u64));
    assert_eq!(from_int.numerator(), 5);
    assert_eq!(from_int.denominator().get(), 1);
    assert!(!from_int.is_zero());
    assert_eq!(from_int.to_string(), "5");
    assert_eq!(from_int.to_rational(), exact::Rational::from(5));

    let quarter_new = options::AbsoluteTolerance::new(2, 8).unwrap();
    let quarter_dec =
        options::AbsoluteTolerance::from_scalar(exact::Decimal::from_str("0.25").unwrap()).unwrap();
    let quarter_rat =
        options::AbsoluteTolerance::from_scalar(exact::Rational::new(1, 4).unwrap()).unwrap();
    assert_eq!(quarter_new, quarter_dec);
    assert_eq!(quarter_new, quarter_rat);
    assert_eq!(quarter_new.numerator(), 1);
    assert_eq!(quarter_new.denominator().get(), 4);
    assert_eq!(quarter_new.to_string(), "1/4");
    assert_eq!(
        quarter_new.to_rational(),
        exact::Rational::new(1, 4).unwrap()
    );
    assert_eq!(
        options::AbsoluteTolerance::new(0, 99).unwrap(),
        options::AbsoluteTolerance::ZERO
    );

    assert_eq!(
        options::AbsoluteTolerance::try_from(7_i64),
        Ok(options::AbsoluteTolerance::from_integer(7))
    );
    assert_eq!(
        options::AbsoluteTolerance::try_from(-1_i64),
        Err(options::ToleranceError::Negative)
    );
    assert_eq!(
        options::AbsoluteTolerance::from_scalar(-3_i64),
        Err(options::ToleranceError::Negative)
    );
    assert_eq!(
        options::AbsoluteTolerance::try_from(exact::Rational::new(-1, 4).unwrap()),
        Err(options::ToleranceError::Negative)
    );
    assert_eq!(
        options::AbsoluteTolerance::try_from(exact::Decimal::from_str("-0.25").unwrap()),
        Err(options::ToleranceError::Negative)
    );
    assert_eq!(
        options::AbsoluteTolerance::new(1, 0),
        Err(options::ToleranceError::ZeroDenominator)
    );
    let over_i128 = (i128::MAX as u128) + 1;
    assert_eq!(
        options::AbsoluteTolerance::new(over_i128, 1),
        Err(options::ToleranceError::OutOfRange)
    );
    assert_eq!(
        options::AbsoluteTolerance::new(1, over_i128),
        Err(options::ToleranceError::OutOfRange)
    );
    let big_dec = exact::Decimal::new(1, -40).unwrap();
    assert_eq!(
        options::AbsoluteTolerance::try_from(big_dec),
        Err(options::ToleranceError::OutOfRange)
    );

    assert_eq!(model::HoldRule::exact(), model::HoldRule::Exact);
    assert_eq!(
        model::HoldRule::absolute(exact::Decimal::from_str("0.25").unwrap()).unwrap(),
        model::HoldRule::AbsoluteTolerance(quarter_new)
    );
    let ratio = options::tolerance_ratio!(1 / 50);
    assert_eq!(
        model::HoldRule::relative(ratio),
        model::HoldRule::RelativeTolerance(ratio)
    );
}
