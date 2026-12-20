//! Blackbox contract tests for primal heuristics and portfolio dispatch.
//!
//! Verifies that every emitted candidate is exact-feasible under
//! [`milp_core::check::check_problem`], execution stays bounded under
//! [`milp_core::clock::DetClock`], repeated runs are bit-exact deterministic,
//! and [`milp_model::ablation::AblationOverrides`] cleanly gates and scales
//! heuristic rules.

use proptest::prelude::*;

use milp_core::check::{self, CheckMode};
use milp_core::{clock, domain, problem};
use milp_heur::heur::adapter::RuleAdapter;
use milp_heur::heur::suite::{HeurSuite, SuiteStageRequest};
use milp_heur::heur::{
    self, ExecutionStage, HeurContext, HeurOutcome, HeurRunInput, PrimalHeuristic, RuleFamily, pool,
};
use milp_model::ablation::{AblationOverrides, ComponentId, HeurRuleId};
use milp_model::kernel::{metrics, model, regime, structure};
use milp_model::policy;

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

const TEST_RULES: [RuleFamily; 8] = [
    RuleFamily::Rounding,
    RuleFamily::LockFixing,
    RuleFamily::Shift,
    RuleFamily::DepGraph,
    RuleFamily::RapidClique,
    RuleFamily::IntervalSweep,
    RuleFamily::SetCover,
    RuleFamily::FeasibilityJump,
];

fn build_knapsack_problem(
    weights: &[i64],
    values: &[i64],
    cap: i64,
) -> TestResult<problem::Problem> {
    let mut builder = problem::builder::Builder::new();
    let mut vars = Vec::with_capacity(weights.len());
    for _ in weights {
        vars.push(builder.add_binary()?);
    }
    let row_terms: Vec<_> = vars.iter().copied().zip(weights.iter().copied()).collect();
    builder.add_linear_domain(
        row_terms,
        domain::Range::AtMost(cap),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )?;
    let obj_terms: Vec<_> = vars
        .iter()
        .copied()
        .zip(values.iter().map(|v| -v))
        .collect();
    builder.add_level(
        problem::objective::Sense::Minimize,
        obj_terms,
        0_i64,
        problem::objective::HoldRule::exact(),
    )?;
    Ok(builder.build()?)
}

fn build_mixed_problem() -> problem::Problem {
    milp_testkit::test_model! {
        vars: {
            x0: bin,
            x1: bin,
            y: int(0, 4),
            z: cont(0, 3),
        },
        rows: [
            [(x0, 2), (x1, 3), (y, 1)] <= 6,
            [(x0, 1), (x1, 1), (z, -1)] >= 0,
            [(y, 1), (z, 1)] >= 2,
        ],
        obj: min [(x0, -2), (x1, -3), (y, 1), (z, 1)],
    }
}

fn check_outcome_exact_feasible(prob: &problem::Problem, outcome: &HeurOutcome) -> TestResult {
    let check_one = |cand: &heur::PrimalCandidate| -> TestResult {
        let levels = check::check_problem(prob, &cand.values, CheckMode::Integral)?;
        assert_eq!(
            levels.first(),
            Some(&cand.objective),
            "candidate objective must match exact verifier"
        );
        Ok(())
    };
    match outcome {
        HeurOutcome::NoCandidate => Ok(()),
        HeurOutcome::Candidate(cand) => check_one(cand),
        HeurOutcome::Multiple(list) => {
            for cand in list {
                check_one(cand)?;
            }
            Ok(())
        }
        _ => Err("unexpected HeurOutcome variant".into()),
    }
}

fn run_rule_via_trait(
    rule: RuleFamily,
    km: &model::Model,
    st: &structure::Structure,
    cand_pool: &pool::CandidatePool,
    heur_policy: &policy::HeurPolicy,
    budget_wu: u64,
) -> TestResult<(HeurOutcome, u64)> {
    let lp_policy = policy::LpBridgePolicy::default();
    let mut adapter = RuleAdapter::new(rule, lp_policy);
    let budget =
        policy::DetBudget::from_sub_ticks(clock::DetClock::work_units_to_sub_ticks(budget_wu));
    let input = HeurRunInput::new(ExecutionStage::PreLp, km, None, None, heur_policy, budget);
    let mut ctx = HeurContext::new(input, cand_pool, st);
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let mut frame = clk.push_frame(budget.as_cap());
    let res = adapter.execute(&mut ctx, frame.clock_mut())?;
    let _ = frame.finish();
    Ok((res.outcome, clk.spent_sub_ticks()))
}

#[test]
fn rule_family_and_ablation_ids_round_trip() {
    assert_eq!(RuleFamily::COUNT, HeurRuleId::COUNT);
    for rule in RuleFamily::ALL {
        let id = rule.to_ablation_id();
        assert_eq!(RuleFamily::from_ablation_id(id), rule);
        assert_eq!(id.index(), rule.index());
        assert_eq!(id.name(), rule.name());
        assert_eq!(rule.component_id(), ComponentId::Heur(id));
    }
}

#[test]
fn suite_ablation_disables_rules_and_scales_zero_budget() -> TestResult {
    let prob = build_mixed_problem();
    let km = model::Model::from_problem(&prob)?;
    let m = metrics::Metrics::new();
    let hp = policy::HeurPolicy::default();
    let lp = policy::LpBridgePolicy::default();

    let mut overrides = AblationOverrides::default();
    for rule in TEST_RULES {
        overrides.disable(rule.component_id());
    }

    let mut suite = HeurSuite::new(hp, lp);
    suite.set_ablation_overrides(overrides);
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let found = suite.run_stage(
        SuiteStageRequest {
            stage: ExecutionStage::PreLp,
            model: &km,
            relaxation: None,
            structure: None,
            regime: regime::SearchRegime::default(),
            metrics: &m,
            stage_budget_sub_ticks: Some(clock::DetClock::work_units_to_sub_ticks(65_536)),
            cancel: None,
            selected_rules: Some(&TEST_RULES),
            active_slot: 0,
            sub_presolver: None,
            sub_solver: None,
        },
        &mut clk,
    )?;
    assert!(found.is_empty());
    assert_eq!(suite.last_stage_work().total_sub_ticks, 0);

    // Zero per-mille effort scale also suppresses rule execution.
    let mut zero_scale = AblationOverrides::default();
    zero_scale.set_scale(RuleFamily::LockFixing.component_id(), 0);
    suite.set_ablation_overrides(zero_scale);
    let found_zero = suite.run_stage(
        SuiteStageRequest {
            stage: ExecutionStage::PreLp,
            model: &km,
            relaxation: None,
            structure: None,
            regime: regime::SearchRegime::default(),
            metrics: &m,
            stage_budget_sub_ticks: Some(clock::DetClock::work_units_to_sub_ticks(32_768)),
            cancel: None,
            selected_rules: Some(&[RuleFamily::LockFixing]),
            active_slot: 0,
            sub_presolver: None,
            sub_solver: None,
        },
        &mut clk,
    )?;
    assert!(found_zero.is_empty());
    assert_eq!(suite.last_stage_work().total_sub_ticks, 0);
    Ok(())
}

#[test]
fn suite_ablation_scales_budget_deterministically() -> TestResult {
    let prob = build_mixed_problem();
    let km = model::Model::from_problem(&prob)?;
    let m = metrics::Metrics::new();
    let hp = policy::HeurPolicy::default();
    let lp = policy::LpBridgePolicy::default();
    let stage_budget = clock::DetClock::work_units_to_sub_ticks(16_384);

    let mut suite = HeurSuite::new(hp, lp);
    let mut overrides = AblationOverrides::default();
    overrides.set_scale(RuleFamily::FeasibilityJump.component_id(), 100);
    suite.set_ablation_overrides(overrides);
    assert_eq!(
        suite
            .scheduler
            .scale_rule_budget(RuleFamily::FeasibilityJump, stage_budget),
        stage_budget / 10
    );

    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let found = suite.run_stage(
        SuiteStageRequest {
            stage: ExecutionStage::PreLp,
            model: &km,
            relaxation: None,
            structure: None,
            regime: regime::SearchRegime::default(),
            metrics: &m,
            stage_budget_sub_ticks: Some(stage_budget),
            cancel: None,
            selected_rules: Some(&[RuleFamily::FeasibilityJump]),
            active_slot: 0,
            sub_presolver: None,
            sub_solver: None,
        },
        &mut clk,
    )?;
    for cand in &found {
        let levels = check::check_problem(&prob, &cand.values, CheckMode::Integral)?;
        assert_eq!(levels.first(), Some(&cand.objective));
    }
    assert!(
        suite.last_stage_work().total_sub_ticks <= stage_budget,
        "scaled run must stay within stage budget"
    );
    Ok(())
}

proptest! {
    #![proptest_config(milp_testkit::proptest_config(24))]

    #[test]
    fn heuristics_are_exact_feasible_bounded_and_deterministic(
        weights in prop::collection::vec(1_i64..=12, 3..=8),
        values in prop::collection::vec(1_i64..=20, 3..=8),
        cap in 5_i64..=40,
        rule_idx in 0_usize..TEST_RULES.len(),
    ) {
        let n = weights.len().min(values.len());
        let (Some(w_slice), Some(v_slice), Some(&rule)) =
            (weights.get(..n), values.get(..n), TEST_RULES.get(rule_idx))
        else {
            prop_assert!(false, "generated slices or rule index out of bounds");
            return Ok(());
        };
        let prob = build_knapsack_problem(w_slice, v_slice, cap)
            .map_err(|err| TestCaseError::fail(err.to_string()))?;
        let km = model::Model::from_problem(&prob)
            .map_err(|err| TestCaseError::fail(err.to_string()))?;
        let mut st_clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let st = structure::Structure::extract_from_model(&km, &mut st_clk);
        let cand_pool = pool::CandidatePool::new(4);
        let hp = policy::HeurPolicy::default();
        let budget_wu = 16_384_u64;
        let cap_sub = clock::DetClock::work_units_to_sub_ticks(budget_wu);

        let (out1, spent1) = run_rule_via_trait(rule, &km, &st, &cand_pool, &hp, budget_wu)
            .map_err(|err| TestCaseError::fail(err.to_string()))?;
        let (out2, spent2) = run_rule_via_trait(rule, &km, &st, &cand_pool, &hp, budget_wu)
            .map_err(|err| TestCaseError::fail(err.to_string()))?;

        check_outcome_exact_feasible(&prob, &out1)
            .map_err(|err| TestCaseError::fail(err.to_string()))?;
        prop_assert_eq!(out1, out2, "heuristic {:?} must be deterministic", rule);
        prop_assert_eq!(spent1, spent2, "heuristic {:?} work must be deterministic", rule);
        // Quantized work accounting rounds frame charges within one work-unit quantum.
        prop_assert!(
            spent1 <= cap_sub.saturating_add(clock::DetClock::work_units_to_sub_ticks(64)),
            "heuristic {:?} exceeded budget: spent={} cap={}",
            rule,
            spent1,
            cap_sub
        );
    }
}
