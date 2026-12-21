use milp_core::clock;
use milp_simplex::policy as simplex_policy;

use crate::policy;

#[test]
fn default_mip_policy_validates_and_uses_amortised_smooth_lp() {
    let mip = policy::MipPolicy::default();
    assert_eq!(mip.validate(), Ok(()));
    assert!(mip.cuts.tail_off.mode == policy::CutTailOffMode::ScaleAwareRelative);
    assert_eq!(mip.cuts.min_ortho_per_mille.get(), 100);
    assert_eq!(mip.cuts.budget.cuts_cap.get(), 64);
    assert_eq!(mip.cuts.tail_off.stagnation_rounds.get(), 3);
    assert_eq!(mip.cuts.numeric.wide_dynamism_guard.get(), 100_000);
    assert_eq!(mip.presolve.budget.min_rounds_before_least.get(), 2);
    assert_eq!(mip.presolve.budget.effort_factor.get(), 16);
    assert_eq!(mip.heur.dive_and_pump.feasibility_pump_rounds.get(), 2_000);
    assert_eq!(
        mip.heur.submip.submip_work_cap,
        policy::DetBudget::from_ticks(2_048)
    );
    assert!(mip.lp_bridge.aux_settle_adopt_settled.is_on());

    let simplex = mip.lp_bridge.to_simplex_policy();
    assert_eq!(
        simplex.refactor.trigger,
        simplex_policy::RefactorTrigger::Amortised
    );
    assert_eq!(simplex.bound, simplex_policy::BoundEvaluationPolicy::Direct);
    assert_eq!(simplex.scaling.mode, simplex_policy::Scaling::Equilibrated);
    assert_eq!(simplex.method, simplex_policy::Method::Auto);
}

#[test]
fn invalid_pivot_range_and_zero_epoch_are_rejected() {
    let mut mip = policy::MipPolicy::default();
    mip.lp_bridge.pivot_floor = policy::PositiveCount::const_new(500);
    mip.lp_bridge.max_node_pivots = policy::PositiveCount::const_new(100);
    assert!(matches!(
        mip.validate(),
        Err(policy::PolicyError::InconsistentRange { .. })
    ));

    let exec = policy::ExecutionPolicy {
        work_limit: Some(policy::DetBudget::ZERO),
        ..Default::default()
    };
    assert!(matches!(
        exec.validate(),
        Err(policy::PolicyError::ZeroCount { .. })
    ));
}

#[test]
fn bounded_newtypes_enforce_limits_and_quantization() {
    assert!(policy::PerMille::new(1_000).is_ok());
    assert!(policy::PerMille::new(1_001).is_err());
    assert!(policy::RatioPpm::new(1_000_000).is_ok());
    assert!(policy::RatioPpm::new(1_000_001).is_err());
    assert!(policy::ShiftCap::new(30).is_ok());
    assert!(policy::ShiftCap::new(31).is_err());
    assert!(policy::WorkerCount::new(1).is_ok());
    assert!(policy::WorkerCount::new(0).is_err());
    assert!(policy::WorkerCount::new(1025).is_err());
    assert!(policy::PositiveCount::new(0, "x").is_err());

    let budget = policy::DetBudget::from_ticks(12);
    assert_eq!(budget.as_cap(), clock::QuantizedCap::from_ticks(12));
    assert!(budget.ticks_ceil() >= 12);

    let weights = policy::ExecutionPolicy::default().family_weights();
    assert_eq!(weights, clock::FamilyWeights::default());

    assert!(policy::TreeMemoryBytes::new(policy::TreeMemoryBytes::MIN).is_ok());
    assert!(policy::TreeMemoryBytes::new(policy::TreeMemoryBytes::MAX).is_ok());
    assert!(policy::TreeMemoryBytes::new(policy::TreeMemoryBytes::MIN - 1).is_err());
    assert!(policy::TreeMemoryBytes::new(policy::TreeMemoryBytes::MAX + 1).is_err());
}

#[test]
fn branch_heur_and_search_policies_validate_invariants() {
    let mip = policy::MipPolicy::default();
    assert_eq!(mip.branch.probe.bound_mode, policy::BoundEvalMode::Direct);
    assert_eq!(mip.branch.probe.base_pivots.get(), 32);
    assert!(mip.branch.probe.base_pivots.get() < mip.branch.probe.max_pivots.get());
    assert!(
        mip.search
            .before_lp_gate
            .skip_when_incumbent_present
            .is_on()
    );
    assert!(mip.heur.submip.submip_strong_branching.is_on());
    assert!(mip.heur.submip.lns_dual_reset_exempt.is_on());
    assert!(mip.search.par_root.aux_lp_enabled.is_on());
    assert!(mip.search.epoch.delta_sync_cuts_and_clauses.is_on());
    assert!(mip.search.lex_hold.fail_closed_cancel_reassembly.is_on());

    let mut mip = mip;
    mip.branch.probe.base_pivots = policy::PositiveCount::const_new(128);
    assert!(matches!(
        mip.validate(),
        Err(policy::PolicyError::InconsistentRange { .. })
    ));

    mip = policy::MipPolicy::default();
    mip.heur.submip.submip_work_cap = policy::DetBudget::ZERO;
    assert!(matches!(
        mip.validate(),
        Err(policy::PolicyError::ZeroCount { .. })
    ));

    mip = policy::MipPolicy::default();
    mip.search.before_lp_gate.walk_repair = policy::PreLpStageLimit::new(0, 0, 0);
    assert!(matches!(
        mip.validate(),
        Err(policy::PolicyError::ZeroCount { .. })
    ));

    mip = policy::MipPolicy::default();
    mip.search.before_lp_gate.total_work_cap = policy::DetBudget::ZERO;
    assert!(matches!(
        mip.validate(),
        Err(policy::PolicyError::ZeroCount { .. })
    ));

    mip = policy::MipPolicy::default();
    mip.search.epoch.epoch_work_budget = policy::DetBudget::ZERO;
    assert!(matches!(
        mip.validate(),
        Err(policy::PolicyError::ZeroCount { .. })
    ));

    mip = policy::MipPolicy::default();
    mip.search.budgets.level_work_limit = Some(policy::DetBudget::ZERO);
    assert!(matches!(
        mip.validate(),
        Err(policy::PolicyError::ZeroCount { .. })
    ));

    mip = policy::MipPolicy::default();
    mip.search.cut_loop.oversize_pool_trigger = mip.cuts.pool_capacity;
    assert!(matches!(
        mip.validate(),
        Err(policy::PolicyError::InconsistentRange { .. })
    ));
}

#[test]
fn policy_adts_eliminate_orphan_fields_and_validate_active_budgets() {
    let ind_off = policy::IndicatorPresolve::Off;
    assert_eq!(ind_off.mode(), policy::IndicatorPresolveMode::Off);
    assert_eq!(ind_off.big_m_numeric_limit(), None);

    let ind_basic = policy::IndicatorPresolve::Basic;
    assert_eq!(ind_basic.mode(), policy::IndicatorPresolveMode::Basic);
    assert_eq!(ind_basic.big_m_numeric_limit(), None);

    let ind_six = policy::IndicatorPresolve::default();
    assert_eq!(ind_six.mode(), policy::IndicatorPresolveMode::SixPhase);
    assert_eq!(
        ind_six.big_m_numeric_limit(),
        Some(policy::IndicatorPresolve::DEFAULT_BIG_M_NUMERIC_LIMIT)
    );

    assert!(policy::PolishPolicy::Off.is_off());
    assert_eq!(policy::PolishPolicy::Off.budget(), None);
    assert_eq!(policy::PolishPolicy::Off.validate(), Ok(()));

    let zero_on = policy::PolishPolicy::On {
        budget: policy::DetBudget::ZERO,
    };
    assert!(matches!(
        zero_on.validate(),
        Err(policy::PolicyError::ZeroCount { .. })
    ));

    let zero_auto = policy::PolishPolicy::Auto {
        triggers: policy::PolishTriggers {
            after_work: Some(policy::DetBudget::ZERO),
            ..policy::PolishTriggers::default()
        },
        budget: policy::PolishPolicy::DEFAULT_BUDGET,
    };
    assert!(matches!(
        zero_auto.validate(),
        Err(policy::PolicyError::ZeroCount { .. })
    ));
}

#[cfg(feature = "serde")]
#[test]
fn mip_policy_serde_roundtrip_and_default_fill() {
    let mut policy_cfg = policy::MipPolicy::default();
    policy_cfg.search.lex_hold.unsettled_exact = policy::UnsettledExactMode::DropHold;
    policy_cfg.heur.submip.lns_dual_reset_exempt = policy::Switch::Off;

    let json = serde_json::to_string(&policy_cfg).expect("serialize MipPolicy");
    let parsed: policy::MipPolicy = serde_json::from_str(&json).expect("deserialize MipPolicy");
    assert_eq!(parsed, policy_cfg);
    assert_eq!(parsed.validate(), Ok(()));

    let partial: policy::BranchPolicy =
        serde_json::from_str("{}").expect("empty JSON deserializes with defaults");
    assert_eq!(partial, policy::BranchPolicy::default());
}
