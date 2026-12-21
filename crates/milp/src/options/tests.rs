use std::num::{NonZeroU32, NonZeroU64};

use milp_core::clock;
use milp_model::policy as mip_policy;
use milp_simplex::policy as simplex_policy;

use crate::{exact, exec, model, options};

#[test]
fn options_derive_policies_validates_all_presets() {
    let w2 = exec::WorkerCount::new(2).expect("2 workers");
    let opts = options::Options::new()
        .with_limits(
            options::Limits::work(options::WorkUnits::new(50_000).expect("50k"))
                .with_tree_memory(options::ByteLimit::from_mib(64).expect("64 MiB")),
        )
        .with_emphasis(options::Emphasis::custom(
            options::Presolve::Enabled,
            options::Cuts::Aggressive,
            options::Heuristics::Light,
        ))
        .with_execution(exec::Execution::Dedicated(w2))
        .with_seed(42_u64)
        .with_unsettled(options::UnsettledPolicy::DropHold)
        .with_level_override(
            model::LevelId::from_slot(0),
            options::LevelOptions::new()
                .with_limits(options::Limits::nodes(NonZeroU64::new(100).expect("100"))),
        );

    let derived = options::derive::derive_policies(&opts, None).expect("derives");
    assert_eq!(derived.mip.execution.seed, 42);
    assert_eq!(derived.mip.execution.workers.get(), 2);
    assert_eq!(
        derived.mip.cuts.strategy,
        mip_policy::CutStrategy::Aggressive
    );
    assert_eq!(
        derived.mip.search.lex_hold.unsettled_exact,
        mip_policy::UnsettledExactMode::DropHold
    );
    assert_eq!(derived.simplex.perturbation.seed, 42);

    let sol_opts = options::Options::search_only()
        .with_limits(options::Limits::solutions(NonZeroU32::new(3).expect("3")));
    let sol_derived = options::derive::derive_policies(&sol_opts, None).expect("sol derives");
    assert!(sol_derived.mip.heur.enabled.is_off());

    let cert = options::Certification::new()
        .with_proof_memory(options::ByteLimit::from_mib(32).expect("32 MiB"));
    let cert_derived = options::derive::derive_policies(&opts, Some(&cert)).expect("cert derives");
    assert!(cert_derived.mip.cert.verify_closed_leaves.is_on());

    let abs = options::AbsoluteTolerance::from_decimal(&exact::Decimal::from_i64(2)).expect("abs");
    assert_eq!(abs.value(), &exact::Rational::from_i64(2));
    let ratio = options::ToleranceRatio::new(2, 100).expect("ratio");
    assert_eq!((ratio.numerator(), ratio.denominator().get()), (1, 50));

    assert_eq!(
        derived
            .mip
            .execution
            .work_limit
            .map(mip_policy::DetBudget::sub_ticks),
        Some(
            mip_policy::DetBudget::from_sub_ticks(
                50_000 * clock::DetClock::SUB_TICKS_PER_WORK_UNIT
            )
            .sub_ticks()
        ),
    );
    assert!(
        options::WorkUnits::MAX
            .get()
            .checked_mul(clock::DetClock::SUB_TICKS_PER_WORK_UNIT)
            .is_some_and(|sub| i64::try_from(sub).is_ok())
    );
    assert!(matches!(
        options::WorkUnits::new(options::WorkUnits::MAX.get().saturating_add(1)),
        Err(options::OptionsError::InvalidWorkUnits(_))
    ));

    let too_small_tree = options::Options::new().with_limits(
        options::Limits::new().with_tree_memory(options::ByteLimit::from_mib(4).expect("4 MiB")),
    );
    assert!(matches!(
        options::derive::derive_policies(&too_small_tree, None),
        Err(options::OptionsError::InvalidPolicy { .. })
    ));
}

#[test]
fn per_level_overrides_resolve_independently_and_can_override_unsettled_to_stop() {
    let l0 = model::LevelId::from_slot(0);
    let l1 = model::LevelId::from_slot(1);
    let l2 = model::LevelId::from_slot(2);
    let opts = options::Options::new()
        .with_unsettled(options::UnsettledPolicy::DropHold)
        .with_limits(options::Limits::work(
            options::WorkUnits::new(1_000_000).expect("1M"),
        ))
        .with_level_override(
            l0,
            options::LevelOptions::new()
                .with_emphasis(options::Emphasis::Thorough)
                .with_limits(options::Limits::nodes(NonZeroU64::new(500).expect("500")))
                .with_unsettled(options::UnsettledPolicy::Stop),
        )
        .with_level_override(
            l1,
            options::LevelOptions::new()
                .with_emphasis(options::Emphasis::Fast)
                .with_limits(options::Limits::work(
                    options::WorkUnits::new(200_000).expect("200k"),
                )),
        )
        .with_level_override(
            l2,
            options::LevelOptions::new()
                .with_emphasis(options::Emphasis::SearchOnly)
                .with_limits(options::Limits::solutions(NonZeroU32::new(3).expect("3"))),
        );

    let derived = options::derive::derive_policies(&opts, None).expect("derives");
    assert_eq!(
        derived.mip.search.lex_hold.unsettled_exact,
        mip_policy::UnsettledExactMode::DropHold
    );
    assert!(derived.mip.search.budgets.level_work_limit.is_none());
    assert!(derived.mip.search.budgets.node_limit.is_none());
    assert!(derived.mip.search.budgets.solution_limit.is_none());
    assert_eq!(derived.level_policies.len(), 3);

    let p0 = derived
        .level_policies
        .iter()
        .find(|(id, _)| *id == l0.to_core())
        .map(|(_, p)| p)
        .expect("l0");
    let p1 = derived
        .level_policies
        .iter()
        .find(|(id, _)| *id == l1.to_core())
        .map(|(_, p)| p)
        .expect("l1");
    let p2 = derived
        .level_policies
        .iter()
        .find(|(id, _)| *id == l2.to_core())
        .map(|(_, p)| p)
        .expect("l2");

    assert_eq!(p0.cuts.strategy, mip_policy::CutStrategy::Aggressive);
    assert_eq!(
        p0.search
            .budgets
            .node_limit
            .map(mip_policy::PositiveU64::get),
        Some(500)
    );
    assert_eq!(
        p0.search.lex_hold.unsettled_exact,
        mip_policy::UnsettledExactMode::Stop
    );

    assert_eq!(p1.cuts.strategy, mip_policy::CutStrategy::Conservative);
    assert_eq!(
        p1.search
            .budgets
            .level_work_limit
            .map(mip_policy::DetBudget::sub_ticks),
        Some(200_000 * clock::DetClock::SUB_TICKS_PER_WORK_UNIT)
    );
    assert_eq!(
        p1.search.lex_hold.unsettled_exact,
        mip_policy::UnsettledExactMode::DropHold
    );

    assert!(p2.heur.enabled.is_off());
    assert_eq!(
        p2.search
            .budgets
            .solution_limit
            .map(mip_policy::PositiveCount::get),
        Some(3)
    );
    assert_eq!(
        p2.search.lex_hold.unsettled_exact,
        mip_policy::UnsettledExactMode::DropHold
    );
    assert_eq!(
        derived.simplex.dispatch.method,
        simplex_policy::Method::Auto
    );
}

#[test]
fn options_limits_reject_zero_and_overflowing_values_and_validate_oob_levels() {
    use std::time::Duration;

    use crate::outcome;

    assert!(matches!(
        options::WorkUnits::new(0),
        Err(options::OptionsError::InvalidWorkUnits(0))
    ));
    assert!(matches!(
        options::TimeLimit::from_millis(0),
        Err(options::OptionsError::InvalidTimeLimit(_))
    ));
    assert!(matches!(
        options::TimeLimit::new(Duration::from_secs(24 * 60 * 60 + 1)),
        Err(options::OptionsError::InvalidTimeLimit(_))
    ));
    assert!(matches!(
        options::ByteLimit::from_bytes(0),
        Err(options::OptionsError::InvalidMemoryLimit { .. })
    ));
    assert!(matches!(
        options::ByteLimit::from_mib(u64::MAX),
        Err(options::OptionsError::InvalidMemoryLimit { .. })
    ));
    assert!(matches!(
        options::ByteLimit::from_gib(u64::MAX),
        Err(options::OptionsError::InvalidMemoryLimit { .. })
    ));
    assert!(matches!(
        options::ToleranceRatio::new(1, 0),
        Err(options::OptionsError::InvalidTolerance { .. })
    ));
    assert!(matches!(
        options::ToleranceRatio::new(3, 2),
        Err(options::OptionsError::InvalidTolerance { .. })
    ));
    assert!(matches!(
        options::AbsoluteTolerance::new(exact::Rational::from_i64(-1)),
        Err(options::OptionsError::InvalidTolerance { .. })
    ));

    // Emphasis::Thorough combined with certification produces a validated policy.
    let cert_opts = options::Options::new()
        .with_emphasis(options::Emphasis::Thorough)
        .with_certification(options::Certification::new());
    let cert_derived =
        options::derive::derive_policies(&cert_opts, cert_opts.certification.as_ref())
            .expect("thorough + cert derives cleanly");
    assert!(cert_derived.mip.cert.verify_closed_leaves.is_on());
    #[cfg(feature = "vipr")]
    {
        assert!(cert_derived.mip.presolve.enabled.is_off());
        assert!(cert_derived.mip.cuts.enabled.is_off());
        assert!(cert_derived.mip.symmetry.enabled.is_off());
        assert!(cert_derived.mip.kernel.conflict_clauses.is_off());
    }

    // Out-of-bounds level_overrides must fail cleanly with SolveError::UnknownLevel.
    let mut m = model::Model::new();
    let x = m.bin_var().expect("x");
    m.minimize(x).expect("obj");
    let built = m.build().expect("builds");
    let oob_opts = options::Options::new().with_level_override(
        model::LevelId::from_slot(1),
        options::LevelOptions::new().with_emphasis(options::Emphasis::Fast),
    );
    assert!(matches!(
        built.solve(&oob_opts),
        Err(outcome::SolveError::UnknownLevel(lvl)) if lvl.index() == 1
    ));
}
