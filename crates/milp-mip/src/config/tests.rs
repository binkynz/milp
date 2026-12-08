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
}

#[test]
fn cut_schedule_and_stall_cglp_default_disabled_with_explicit_opt_in() {
    let sched = config::CutScheduleConfig::default();
    assert_eq!(sched.node_shallow_depth.get(), 0);
    assert_eq!(sched.node_parallel_shallow_depth.get(), 0);
    assert_eq!(sched.node_depth_stride.get(), 0);

    let boost = types::CutFamilyBoost::default();
    assert!(!boost.allows_cglp_root(0, 0, 10));
    assert!(!boost.allows_cglp_root(64, 128, 1));
    assert!(!boost.allows_cglp_node(0, 0, 0, true));
    assert!(!boost.allows_cglp_node(64, 128, 1, true));

    let opt_in = types::CutFamilyBoost::Adaptive {
        compact_row_limit: 128,
        wide_col_min: 10_000,
        wide_row_limit: 2_000,
        cglp_row_limit: 1_024,
        cglp_col_limit: 4_096,
        cglp_root_stall_rounds: 1,
        cglp_node_max_depth: 4,
    };
    assert!(!opt_in.allows_cglp_root(64, 128, 0));
    assert!(opt_in.allows_cglp_root(64, 128, 1));
    assert!(!opt_in.allows_cglp_root(2_048, 128, 1));
    assert!(!opt_in.allows_cglp_node(64, 128, 1, false));
    assert!(opt_in.allows_cglp_node(64, 128, 4, true));
    assert!(!opt_in.allows_cglp_node(64, 128, 5, true));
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
    assert!(default.search.symmetry.orbital.is_off());

    let certified = config::EngineConfig::certified();
    assert!(certified.runtime.certified.is_on());
    assert!(certified.search.symmetry.enabled.is_off());
    assert!(certified.search.symmetry.orbitopal.is_off());
    assert!(certified.search.symmetry.lex.is_off());
    assert!(certified.search.symmetry.orbital.is_off());
}
