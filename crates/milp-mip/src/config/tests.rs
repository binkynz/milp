//! Unit tests for solver configuration presets, bounds validation, and serialization.

use crate::config;
use crate::config::types;

#[test]
fn default_without_heuristics_and_certified_presets_are_valid() {
    let def = config::EngineConfig::default();
    assert_eq!(def.seed(), 0);
    assert!(def.relaxation.presolve.enabled.is_on());
    assert!(def.relaxation.cuts.policy.enabled.is_on());
    assert!(def.search.dive.lp_free.rapid.is_on());
    assert!(def.search.heur.submip.rins.enabled.is_on());
    assert!(!def.runtime.certified.is_on());
    assert!(def.relaxation.presolve.to_presolve_settings().is_ok());
    assert!(!def.relaxation.cuts.to_cut_settings().families.is_empty());

    let no_heur = config::EngineConfig::without_heuristics();
    assert!(no_heur.search.dive.lp_free.rapid.is_off());
    assert!(no_heur.search.dive.lp_free.lp_jump.is_off());
    assert!(no_heur.search.dive.sprint.enabled.is_off());
    assert!(no_heur.search.heur.submip.rins.enabled.is_off());
    assert!(no_heur.search.heur.pace.breakout_enabled.is_off());
    assert_eq!(no_heur.search.dive.pass.budget.get(), 0);

    let cert = config::EngineConfig::certified();
    assert!(cert.runtime.certified.is_on());
    assert!(cert.relaxation.presolve.enabled.is_off());
    assert!(cert.relaxation.cuts.policy.enabled.is_off());
    assert_eq!(
        cert.relaxation.cuts.policy.family_boost,
        types::CutFamilyBoost::Fixed
    );
    assert_eq!(cert.search.branch.lookahead.cap.get(), 0);
    assert!(cert.search.conflict.switches.proofs.is_on());
    assert!(cert.search.conflict.switches.clauses.is_off());
}

#[test]
fn checked_newtypes_enforce_bounds_and_convert_cleanly() {
    assert!(types::WorkerCount::new(0).is_err());
    assert!(types::WorkerCount::new(1025).is_err());
    assert!(types::WorkerCount::new(4).is_ok());

    assert!(types::TreeMemoryLimit::new(512).is_err());
    assert!(types::TreeMemoryLimit::new(1024).is_ok());

    assert!(types::PerMille::new(1001).is_err());
    assert!(types::RatioPpm::new(1_000_001).is_err());
    assert!(types::ReliabilityThreshold::new(1001).is_err());
    assert!(types::LookaheadCap::new(1025).is_err());
    assert!(types::PresolveRounds::new(0).is_err());
    assert!(types::PresolveEffort::new(0).is_err());
    assert!(types::DepthHalfLife::new(0).is_err());
    assert!(types::DepthHalfLife::new(8).is_ok());
    assert!(types::ProbeCount::new(0).is_err());
    assert!(types::PositiveCapacity::new(0).is_err());
    assert!(types::ShiftCap::new(31).is_err());
    assert!(types::WorkUnits::new(16_384).is_ok());

    let cfg = config::EngineConfig::default()
        .with_seed(42)
        .with_execution(types::ExecutionMode::Dedicated(
            types::WorkerCount::new(4).unwrap(),
        ));
    assert_eq!(cfg.seed(), 42);
    assert!(cfg.runtime.execution.to_core_execution().is_ok());
}

#[cfg(feature = "serde")]
#[test]
fn engine_config_round_trips_through_serde_json() {
    let cfg = config::EngineConfig::default().with_seed(9876);
    let encoded = serde_json::to_string(&cfg).unwrap();
    let decoded: config::EngineConfig = serde_json::from_str(&encoded).unwrap();
    assert_eq!(cfg, decoded);

    let defaulted: config::EngineConfig = serde_json::from_str("{}").unwrap();
    assert_eq!(defaulted, config::EngineConfig::default());
}

#[test]
fn cut_schedule_shallow_defaults_and_adaptive_family_boost_fields() {
    let sched = config::CutScheduleConfig::default();
    assert_eq!(sched.node_rounds.get(), 1);
    assert_eq!(sched.node_max_depth.get(), 4);
    assert_eq!(sched.node_min_processed.get(), 8);
    assert_eq!(sched.node_shallow_depth.get(), 4);
    assert_eq!(sched.node_parallel_shallow_depth.get(), 4);
    assert_eq!(sched.node_work_share_denom.get(), 8);
    assert_eq!(sched.node_work_floor.get(), 16_384);

    assert_eq!(
        types::CutFamilyBoost::default(),
        types::CutFamilyBoost::Adaptive {
            compact_row_limit: 512,
            wide_col_min: 10_000,
            wide_row_limit: 2_000,
            flow_row_limit: 2_500,
            flow_col_limit: 10_000,
            implied_col_limit: 20_000,
        }
    );
    assert_eq!(
        config::CutConfig::with_families(0).policy.family_boost,
        types::CutFamilyBoost::Fixed
    );
}

#[test]
fn symmetry_config_defaults_and_certified_disable() {
    let default = config::EngineConfig::default();
    assert!(default.search.symmetry.enabled.is_on());
    assert_eq!(
        default.search.symmetry.detection_point,
        types::SymmetryDetectionPoint::FirstBranch
    );
    assert!(default.search.symmetry.orbitopal.is_on());
    assert!(default.search.symmetry.lex.is_off());
    assert!(default.search.symmetry.orbital.is_on());
    assert_eq!(
        default.search.symmetry.orbital_gate,
        types::SymmetryGateMode::AnyOf {
            min_nodes: 16,
            min_depth: 4,
        }
    );
    assert!(default.search.symmetry.orbital_backoff.enabled.is_on());
    assert_eq!(
        default.search.symmetry.orbital_backoff.trigger_rounds.get(),
        8
    );
    assert_eq!(
        default
            .search
            .symmetry
            .orbital_backoff
            .base_cooldown_calls
            .get(),
        2
    );
    assert_eq!(
        default
            .search
            .symmetry
            .orbital_backoff
            .max_backoff_shift
            .get(),
        4
    );

    let certified = config::EngineConfig::certified();
    assert!(certified.runtime.certified.is_on());
    assert!(certified.search.symmetry.enabled.is_off());
    assert!(certified.search.symmetry.orbitopal.is_off());
    assert!(certified.search.symmetry.lex.is_off());
    assert!(certified.search.symmetry.orbital.is_off());
    assert_eq!(
        certified.search.symmetry.orbital_gate,
        types::SymmetryGateMode::Off
    );
}

#[test]
fn strong_branch_backoff_and_lookahead_defaults_and_bounds() {
    assert_eq!(types::ScoreImprovementFloor::ZERO.get(), 0);
    assert!(types::ScoreImprovementFloor::new(1_000_000_000).is_ok());
    assert!(types::ScoreImprovementFloor::new(1_000_000_001).is_err());
    let floor = types::ScoreImprovementFloor::new(100).unwrap();
    assert!((floor.as_f64() - 1.0e-10).abs() < 1.0e-22);

    let cfg = config::BranchConfig::default();
    assert_eq!(cfg.lookahead.share_abort_min_depth.get(), 2);
    assert_eq!(cfg.lookahead.score_improve_abs_picos.get(), 100);
    assert_eq!(cfg.lookahead.score_improve_rel_ppm.get(), 1);
    assert_eq!(cfg.probing.budget.work.get(), 4_096);
    assert_eq!(cfg.probing.budget.min_work.get(), 2_048);
    assert_eq!(cfg.probing.budget.hard_work_mult.get(), 3);
    assert_eq!(cfg.probing.budget.shallow_probe_mult.get(), 4);
    assert_eq!(cfg.probing.budget.share_abort_factor.get(), 3);
    assert!(cfg.probing.backoff.enabled.is_on());
    assert_eq!(cfg.probing.backoff.trigger_rounds.get(), 4);
    assert_eq!(cfg.probing.backoff.base_cooldown_nodes.get(), 4);
    assert_eq!(cfg.probing.backoff.max_backoff_shift.get(), 5);
    assert_eq!(cfg.probing.backoff.zero_gain_abs_picos.get(), 1_000);
    assert_eq!(cfg.probing.backoff.zero_gain_rel_ppm.get(), 1);
}
