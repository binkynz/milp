//! Blackbox contract tests for primal heuristics and portfolio dispatch.
//!
//! Verifies that every emitted candidate is exact-feasible under
//! [`milp_core::check::check_problem`] and
//! [`milp_core::check::check_problem_original`], execution stays bounded under
//! [`milp_core::clock::DetClock`], repeated runs are bit-exact deterministic,
//! and [`milp_model::ablation::AblationOverrides`] cleanly gates and scales
//! heuristic rules.

use proptest::prelude::*;

use milp_core::check;
use milp_core::{clock, domain, problem, space};
use milp_heur as heur;
use milp_heur::PrimalHeuristic as _;
use milp_heur::adapter;
use milp_heur::pool;
use milp_heur::suite;
use milp_model::ablation;
use milp_model::kernel::{metrics, model, regime, structure};
use milp_model::lp_bridge::{basis, session};
use milp_model::policy;

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

const TEST_RULES: [milp_heur::RuleFamily; 8] = [
    milp_heur::RuleFamily::Rounding,
    milp_heur::RuleFamily::LockFixing,
    milp_heur::RuleFamily::Shift,
    milp_heur::RuleFamily::DepGraph,
    milp_heur::RuleFamily::RapidClique,
    milp_heur::RuleFamily::IntervalSweep,
    milp_heur::RuleFamily::SetCover,
    milp_heur::RuleFamily::FeasibilityJump,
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

fn check_candidate_exact(prob: &problem::Problem, cand: &heur::PrimalCandidate) -> TestResult {
    let levels = check::check_problem(prob, &cand.values, check::CheckMode::Integral)?;
    assert_eq!(
        levels.first(),
        Some(&cand.objective),
        "candidate objective must match exact verifier"
    );
    if let Some(rescale) = prob.rescale() {
        let orig_values = rescale.unscale_primal(&cand.values)?;
        let orig_levels =
            check::check_problem_original(prob, &orig_values, check::CheckMode::Integral)?;
        let orig_obj = rescale.unscale_objective(0, &cand.objective)?;
        assert_eq!(
            orig_levels.first(),
            Some(&orig_obj),
            "candidate objective must match original-space exact verifier"
        );
    } else {
        let orig_levels =
            check::check_problem_original(prob, &cand.values, check::CheckMode::Integral)?;
        assert_eq!(
            orig_levels.first(),
            Some(&cand.objective),
            "candidate objective must match original-space exact verifier"
        );
    }
    Ok(())
}

fn check_outcome_exact_feasible(
    prob: &problem::Problem,
    outcome: &milp_heur::HeurOutcome,
) -> TestResult {
    match outcome {
        milp_heur::HeurOutcome::NoCandidate => Ok(()),
        milp_heur::HeurOutcome::Candidate(cand) => check_candidate_exact(prob, cand),
        milp_heur::HeurOutcome::Multiple(list) => {
            for cand in list {
                check_candidate_exact(prob, cand)?;
            }
            Ok(())
        }
        _ => Err("unexpected HeurOutcome variant".into()),
    }
}

fn run_rule_via_trait(
    rule: milp_heur::RuleFamily,
    stage: milp_heur::ExecutionStage,
    km: &model::Model,
    relaxation: Option<&space::Relaxed>,
    st: &structure::Structure,
    cand_pool: &pool::CandidatePool,
    budget_wu: u64,
) -> TestResult<(milp_heur::HeurOutcome, u64)> {
    let heur_policy = policy::HeurPolicy::default();
    let lp_policy = policy::LpBridgePolicy::default();
    let mut adapter = adapter::RuleAdapter::new(rule, lp_policy);
    let budget =
        policy::DetBudget::from_sub_ticks(clock::DetClock::work_units_to_sub_ticks(budget_wu));
    let incumbent = cand_pool.best().map(|e| e.candidate.values.as_slice());
    let input =
        milp_heur::HeurRunInput::new(stage, km, relaxation, incumbent, &heur_policy, budget);
    let mut ctx = milp_heur::HeurContext::new(input, cand_pool, st);
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let mut frame = clk.push_frame(budget.as_cap());
    let res = adapter.execute(&mut ctx, frame.clock_mut())?;
    let _ = frame.finish();
    Ok((res.outcome, clk.spent_sub_ticks()))
}

struct LiveLpFixture {
    session: session::LpSession,
    relaxation: space::Relaxed,
    root_point: Vec<f64>,
    warm_basis: basis::BasisState,
    row_duals: Option<Vec<f64>>,
}

fn solve_live_lp_fixture(
    prob: &problem::Problem,
    km: &model::Model,
    lp_policy: &policy::LpBridgePolicy,
) -> Option<LiveLpFixture> {
    let mut sess = session::LpSession::from_kernel_model(km, *lp_policy).ok()?;
    let req = session::LpRequest::from_policy(lp_policy).with_budget(
        policy::PositiveCount::new(128, "test_lp_pivots").ok()?,
        policy::DetBudget::from_sub_ticks(clock::DetClock::work_units_to_sub_ticks(32_768)),
    );
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    match sess.solve(req, None, &mut clk).ok()? {
        session::LpOutcome::Optimal { primal, .. } => {
            let warm_basis = sess.capture_basis(basis::CaptureWeights::Include);
            let row_duals = sess.row_duals(prob);
            Some(LiveLpFixture {
                session: sess,
                relaxation: space::Relaxed::new(primal.clone()),
                root_point: primal,
                warm_basis,
                row_duals,
            })
        }
        _ => None,
    }
}

#[derive(Clone, Copy, Debug)]
enum ModelFamily {
    Binary,
    GeneralInteger,
    MixedInteger,
    Indicator,
    Cardinality,
}

impl ModelFamily {
    fn from_u8(tag: u8) -> Self {
        match tag % 5 {
            0 => Self::Binary,
            1 => Self::GeneralInteger,
            2 => Self::MixedInteger,
            3 => Self::Indicator,
            _ => Self::Cardinality,
        }
    }
}

fn pick_range_kind(tag: u8) -> u8 {
    tag % 3
}

fn map_into_range(raw: u64, lo: i64, hi: i64) -> i64 {
    if lo >= hi {
        return lo;
    }
    let span = u128::from(hi.abs_diff(lo)).saturating_add(1);
    let offset = u128::from(raw) % span;
    lo.saturating_add(i64::try_from(offset).unwrap_or(0))
}

fn build_linear_terms(
    vars: &[problem::column::Id],
    raw_coeffs: &[i64],
    salt: usize,
) -> Vec<(problem::column::Id, i64)> {
    let mut terms = Vec::new();
    for (idx, &col) in vars.iter().enumerate() {
        let c = raw_coeffs
            .get(idx.wrapping_add(salt) % raw_coeffs.len().max(1))
            .copied()
            .unwrap_or(0);
        if c != 0 {
            terms.push((col, c));
        }
    }
    if terms.is_empty()
        && let Some(&first) = vars.first()
    {
        terms.push((first, 1));
    }
    terms
}

fn terms_bounds(terms: &[(problem::column::Id, i64)], var_bounds: &[(i64, i64)]) -> (i64, i64) {
    let mut min_act = 0_i64;
    let mut max_act = 0_i64;
    for &(col, coeff) in terms {
        let (lo, hi) = var_bounds.get(col.slot()).copied().unwrap_or((0, 0));
        if coeff >= 0 {
            min_act = min_act.saturating_add(coeff.saturating_mul(lo));
            max_act = max_act.saturating_add(coeff.saturating_mul(hi));
        } else {
            min_act = min_act.saturating_add(coeff.saturating_mul(hi));
            max_act = max_act.saturating_add(coeff.saturating_mul(lo));
        }
    }
    (min_act, max_act)
}

fn range_from_activity(
    sense_tag: u8,
    rhs_seed: u64,
    min_act: i64,
    max_act: i64,
    anchor: Option<i64>,
) -> domain::Range {
    let rhs = match (pick_range_kind(sense_tag), anchor) {
        (0, Some(a)) => map_into_range(rhs_seed, a, max_act.max(a)),
        (1, Some(a)) => map_into_range(rhs_seed, min_act.min(a), a),
        (2, Some(a)) => a,
        _ => map_into_range(rhs_seed, min_act, max_act),
    };
    match pick_range_kind(sense_tag) {
        0 => domain::Range::AtMost(rhs),
        1 => domain::Range::AtLeast(rhs),
        _ => domain::Range::Equal(rhs),
    }
}

#[derive(Clone, Debug)]
struct GeneratedInstance {
    family_tag: u8,
    n_vars: usize,
    bounds_raw: Vec<(i64, i64)>,
    var_kinds: Vec<u8>,
    n_rows: usize,
    row_coeffs: Vec<i64>,
    row_senses: Vec<u8>,
    row_rhs_seeds: Vec<u64>,
    obj_coeffs: Vec<i64>,
    obj_offset: i64,
    obj_scale: i64,
    semi_unbounded_slot: u8,
    maximize: bool,
    planted_feasible: bool,
    anchor_seeds: Vec<u64>,
    extra_senses: Vec<u8>,
    extra_modes: Vec<u8>,
    extra_active: Vec<bool>,
    extra_subsets: Vec<u64>,
}

fn instance_strategy() -> impl Strategy<Value = GeneratedInstance> {
    let vars_part = (
        0_u8..5,
        3_usize..=7,
        prop::collection::vec((-2_i64..=1, 1_i64..=5), 7),
        prop::collection::vec(0_u8..3, 7),
        prop::collection::vec(-6_i64..=6, 7),
        -5_i64..=5,
        1_i64..=3,
        0_u8..12,
        any::<bool>(),
        any::<bool>(),
        prop::collection::vec(any::<u64>(), 7),
    );
    let rows_part = (
        1_usize..=5,
        prop::collection::vec(-4_i64..=4, 35),
        prop::collection::vec(0_u8..3, 5),
        prop::collection::vec(any::<u64>(), 5),
        prop::collection::vec(0_u8..3, 3),
        prop::collection::vec(0_u8..3, 3),
        prop::collection::vec(any::<bool>(), 3),
        prop::collection::vec(any::<u64>(), 3),
    );
    (vars_part, rows_part).prop_map(
        |(
            (
                family_tag,
                n_vars,
                bounds_raw,
                var_kinds,
                obj_coeffs,
                obj_offset,
                obj_scale,
                semi_unbounded_slot,
                maximize,
                planted_feasible,
                anchor_seeds,
            ),
            (
                n_rows,
                row_coeffs,
                row_senses,
                row_rhs_seeds,
                extra_senses,
                extra_modes,
                extra_active,
                extra_subsets,
            ),
        )| GeneratedInstance {
            family_tag,
            n_vars,
            bounds_raw,
            var_kinds,
            n_rows,
            row_coeffs,
            row_senses,
            row_rhs_seeds,
            obj_coeffs,
            obj_offset,
            obj_scale,
            semi_unbounded_slot,
            maximize,
            planted_feasible,
            anchor_seeds,
            extra_senses,
            extra_modes,
            extra_active,
            extra_subsets,
        },
    )
}

fn build_generated_problem(spec: &GeneratedInstance) -> TestResult<Option<problem::Problem>> {
    let family = ModelFamily::from_u8(spec.family_tag);
    let mut builder = problem::builder::Builder::new();
    let mut vars = Vec::with_capacity(spec.n_vars);
    let mut var_bounds = Vec::with_capacity(spec.n_vars);
    let mut binary_indices = Vec::new();

    for i in 0..spec.n_vars {
        let (raw_lo, span) = spec.bounds_raw.get(i).copied().unwrap_or((0, 3));
        let kind_tag = spec.var_kinds.get(i).copied().unwrap_or(0);
        let (col, lo, hi, is_bin) = match family {
            ModelFamily::Binary | ModelFamily::Cardinality => (builder.add_binary()?, 0, 1, true),
            ModelFamily::GeneralInteger => {
                if usize::from(spec.semi_unbounded_slot) == i {
                    let bounds = problem::scalar::Bounds::new(Some(raw_lo), None)?;
                    (
                        builder.add_var(bounds, problem::column::Integrality::Integer)?,
                        raw_lo,
                        raw_lo + 8,
                        false,
                    )
                } else {
                    let hi = raw_lo + span;
                    (builder.add_integer(raw_lo, hi)?, raw_lo, hi, false)
                }
            }
            ModelFamily::MixedInteger => match kind_tag {
                0 => (builder.add_binary()?, 0, 1, true),
                1 => {
                    let hi = raw_lo + span;
                    (builder.add_integer(raw_lo, hi)?, raw_lo, hi, false)
                }
                _ => {
                    if usize::from(spec.semi_unbounded_slot) == i {
                        let bounds = problem::scalar::Bounds::new(None, Some(raw_lo + span))?;
                        (
                            builder.add_var(bounds, problem::column::Integrality::Continuous)?,
                            raw_lo - 4,
                            raw_lo + span,
                            false,
                        )
                    } else {
                        let hi = raw_lo + span;
                        (builder.add_continuous(raw_lo, hi)?, raw_lo, hi, false)
                    }
                }
            },
            ModelFamily::Indicator => {
                if i < 2 {
                    (builder.add_binary()?, 0, 1, true)
                } else {
                    match kind_tag {
                        0 => (builder.add_binary()?, 0, 1, true),
                        1 => {
                            let hi = raw_lo + span;
                            (builder.add_integer(raw_lo, hi)?, raw_lo, hi, false)
                        }
                        _ => {
                            let hi = raw_lo + span;
                            (builder.add_continuous(raw_lo, hi)?, raw_lo, hi, false)
                        }
                    }
                }
            }
        };
        if is_bin {
            binary_indices.push(i);
        }
        vars.push(col);
        var_bounds.push((lo, hi));
    }

    let anchor_vals: Option<Vec<i64>> = if spec.planted_feasible {
        Some(
            var_bounds
                .iter()
                .enumerate()
                .map(|(i, &(lo, hi))| {
                    let s = spec.anchor_seeds.get(i).copied().unwrap_or(0);
                    map_into_range(s, lo, hi)
                })
                .collect(),
        )
    } else {
        None
    };

    let mut next_tag = 0_u32;
    let linear_count = match family {
        ModelFamily::Indicator | ModelFamily::Cardinality => spec.n_rows.min(2),
        _ => spec.n_rows,
    };
    for r in 0..linear_count {
        let salt = r.saturating_mul(spec.n_vars);
        let terms = build_linear_terms(&vars, &spec.row_coeffs, salt);
        let (min_act, max_act) = terms_bounds(&terms, &var_bounds);
        let anchor_act = anchor_vals.as_ref().map(|av| {
            terms.iter().fold(0_i64, |acc, &(col, c)| {
                let v = av.get(col.slot()).copied().unwrap_or(0);
                acc.saturating_add(c.saturating_mul(v))
            })
        });
        let sense_tag = spec.row_senses.get(r).copied().unwrap_or(0);
        let rhs_seed = spec.row_rhs_seeds.get(r).copied().unwrap_or(0);
        let range = range_from_activity(sense_tag, rhs_seed, min_act, max_act, anchor_act);
        if builder
            .add_linear_domain(
                terms,
                range,
                problem::constraint::Origin::Model(problem::constraint::Tag::new(next_tag)),
            )
            .is_ok()
        {
            next_tag = next_tag.saturating_add(1);
        }
    }

    match family {
        ModelFamily::Indicator => {
            let ind_count = spec.n_rows.clamp(1, 3);
            for k in 0..ind_count {
                let Some(&lit_pos) = binary_indices.get(k % binary_indices.len().max(1)) else {
                    break;
                };
                let Some(&lit) = vars.get(lit_pos) else {
                    break;
                };
                let payload_vars: Vec<problem::column::Id> = vars
                    .iter()
                    .enumerate()
                    .filter(|&(idx, _)| idx != lit_pos)
                    .map(|(_, &c)| c)
                    .collect();
                if payload_vars.is_empty() {
                    break;
                }
                let terms = build_linear_terms(
                    &payload_vars,
                    &spec.row_coeffs,
                    k.saturating_mul(5).saturating_add(3),
                );
                let (min_act, max_act) = terms_bounds(&terms, &var_bounds);
                let active_on = if spec.extra_active.get(k).copied().unwrap_or(true) {
                    problem::constraint::ActiveOn::One
                } else {
                    problem::constraint::ActiveOn::Zero
                };
                let mode = match spec.extra_modes.get(k).copied().unwrap_or(0) % 3 {
                    0 => problem::constraint::IndicatorMode::If,
                    1 => problem::constraint::IndicatorMode::OnlyIf,
                    _ => problem::constraint::IndicatorMode::Iff,
                };
                let sense_tag = spec.extra_senses.get(k).copied().unwrap_or(0);
                let rhs_seed = spec.row_rhs_seeds.get(k).copied().unwrap_or(0);
                // Keep indicator payload ranges satisfiable at anchor when literal matches.
                let anchor_act = anchor_vals.as_ref().and_then(|av| {
                    let lit_val = av.get(lit_pos).copied().unwrap_or(0);
                    let act = terms.iter().fold(0_i64, |acc, &(col, c)| {
                        let v = av.get(col.slot()).copied().unwrap_or(0);
                        acc.saturating_add(c.saturating_mul(v))
                    });
                    if active_on.matches_i64(lit_val) {
                        Some(act)
                    } else {
                        None
                    }
                });
                let range = match mode {
                    problem::constraint::IndicatorMode::If => {
                        range_from_activity(sense_tag, rhs_seed, min_act, max_act, anchor_act)
                    }
                    // For OnlyIf/Iff with a planted anchor whose literal is inactive, pick a
                    // range safely reachable while not forcing contradictory anchor logic.
                    _ => range_from_activity(sense_tag, rhs_seed, min_act, max_act, None),
                };
                if builder
                    .add_indicator_domain(
                        lit,
                        active_on,
                        mode,
                        terms,
                        range,
                        problem::constraint::Origin::Model(problem::constraint::Tag::new(next_tag)),
                    )
                    .is_ok()
                {
                    next_tag = next_tag.saturating_add(1);
                }
            }
        }
        ModelFamily::Cardinality => {
            let card_count = spec.n_rows.clamp(1, 3);
            for k in 0..card_count {
                let mask = spec.extra_subsets.get(k).copied().unwrap_or(0b111);
                let mut members = Vec::new();
                for (bit, &col) in vars.iter().enumerate() {
                    if ((mask >> bit) & 1) == 1 {
                        members.push(col);
                    }
                }
                if members.len() < 2 {
                    members = vars.iter().copied().take(2).collect();
                }
                let sense = match spec.extra_senses.get(k).copied().unwrap_or(0) % 3 {
                    0 => problem::constraint::CardinalitySense::AtMost,
                    1 => problem::constraint::CardinalitySense::AtLeast,
                    _ => problem::constraint::CardinalitySense::Equal,
                };
                let max_k = members.len();
                let anchor_count = anchor_vals.as_ref().map(|av| {
                    members
                        .iter()
                        .filter(|c| av.get(c.slot()).copied().unwrap_or(0) == 1)
                        .count()
                });
                let seed = spec.row_rhs_seeds.get(k).copied().unwrap_or(0);
                let rhs_usize = match (sense, anchor_count) {
                    (problem::constraint::CardinalitySense::AtMost, Some(a)) => {
                        usize::try_from(map_into_range(seed, a as i64, max_k as i64)).unwrap_or(a)
                    }
                    (problem::constraint::CardinalitySense::AtLeast, Some(a)) => {
                        usize::try_from(map_into_range(seed, 0, a as i64)).unwrap_or(a)
                    }
                    (problem::constraint::CardinalitySense::Equal, Some(a)) => a,
                    _ => usize::try_from(map_into_range(seed, 0, max_k as i64)).unwrap_or(0),
                };
                let rhs = u32::try_from(rhs_usize.min(max_k)).unwrap_or(0);
                if builder
                    .add_cardinality(
                        members,
                        sense,
                        rhs,
                        problem::constraint::Origin::Model(problem::constraint::Tag::new(next_tag)),
                    )
                    .is_ok()
                {
                    next_tag = next_tag.saturating_add(1);
                }
            }
        }
        ModelFamily::Binary | ModelFamily::GeneralInteger | ModelFamily::MixedInteger => {}
    }

    let obj_terms: Vec<(problem::column::Id, i64)> = vars
        .iter()
        .enumerate()
        .filter_map(|(i, &c)| {
            let coeff = spec
                .obj_coeffs
                .get(i)
                .copied()
                .unwrap_or(0)
                .saturating_mul(spec.obj_scale);
            (coeff != 0).then_some((c, coeff))
        })
        .collect();
    let sense = if spec.maximize {
        problem::objective::Sense::Maximize
    } else {
        problem::objective::Sense::Minimize
    };
    builder.add_level(
        sense,
        obj_terms,
        spec.obj_offset,
        problem::objective::HoldRule::exact(),
    )?;

    Ok(builder.build().ok())
}

#[test]
fn rule_family_and_ablation_ids_round_trip() {
    assert_eq!(milp_heur::RuleFamily::COUNT, ablation::HeurRuleId::COUNT);
    for rule in milp_heur::RuleFamily::ALL {
        let id = rule.to_ablation_id();
        assert_eq!(milp_heur::RuleFamily::from_ablation_id(id), rule);
        assert_eq!(id.index(), rule.index());
        assert_eq!(id.name(), rule.name());
        assert_eq!(rule.component_id(), ablation::ComponentId::Heur(id));
    }
}

#[test]
fn suite_ablation_disables_rules_and_scales_zero_budget() -> TestResult {
    let prob = build_mixed_problem();
    let km = model::Model::from_problem(&prob)?;
    let m = metrics::Metrics::new();
    let hp = policy::HeurPolicy::default();
    let lp = policy::LpBridgePolicy::default();

    let mut overrides = ablation::AblationOverrides::default();
    for rule in TEST_RULES {
        overrides.disable(rule.component_id());
    }

    let mut suite = suite::HeurSuite::new(hp, lp);
    suite.set_ablation_overrides(overrides);
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let found = suite.run_stage(
        suite::SuiteStageRequest {
            stage: milp_heur::ExecutionStage::PreLp,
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
    let mut zero_scale = ablation::AblationOverrides::default();
    zero_scale.set_scale(milp_heur::RuleFamily::LockFixing.component_id(), 0);
    suite.set_ablation_overrides(zero_scale);
    let found_zero = suite.run_stage(
        suite::SuiteStageRequest {
            stage: milp_heur::ExecutionStage::PreLp,
            model: &km,
            relaxation: None,
            structure: None,
            regime: regime::SearchRegime::default(),
            metrics: &m,
            stage_budget_sub_ticks: Some(clock::DetClock::work_units_to_sub_ticks(32_768)),
            cancel: None,
            selected_rules: Some(&[milp_heur::RuleFamily::LockFixing]),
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

    let mut suite = suite::HeurSuite::new(hp, lp);
    let mut overrides = ablation::AblationOverrides::default();
    overrides.set_scale(milp_heur::RuleFamily::FeasibilityJump.component_id(), 100);
    suite.set_ablation_overrides(overrides);
    assert_eq!(
        suite
            .scheduler
            .scale_rule_budget(milp_heur::RuleFamily::FeasibilityJump, stage_budget),
        stage_budget / 10
    );

    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let found = suite.run_stage(
        suite::SuiteStageRequest {
            stage: milp_heur::ExecutionStage::PreLp,
            model: &km,
            relaxation: None,
            structure: None,
            regime: regime::SearchRegime::default(),
            metrics: &m,
            stage_budget_sub_ticks: Some(stage_budget),
            cancel: None,
            selected_rules: Some(&[milp_heur::RuleFamily::FeasibilityJump]),
            active_slot: 0,
            sub_presolver: None,
            sub_solver: None,
        },
        &mut clk,
    )?;
    for cand in &found {
        let levels = check::check_problem(&prob, &cand.values, check::CheckMode::Integral)?;
        assert_eq!(levels.first(), Some(&cand.objective));
    }
    assert!(
        suite.last_stage_work().total_sub_ticks <= stage_budget,
        "scaled run must stay within stage budget"
    );
    Ok(())
}

fn run_suite_rules(
    stage: milp_heur::ExecutionStage,
    km: &model::Model,
    mut live_lp: Option<LiveLpFixture>,
    rules: &[milp_heur::RuleFamily],
    seed_pool: &[heur::PrimalCandidate],
    stage_budget: u64,
) -> TestResult<(Vec<heur::PrimalCandidate>, u64)> {
    let m = metrics::Metrics::new();
    let mut suite = suite::HeurSuite::new(
        policy::HeurPolicy::default(),
        policy::LpBridgePolicy::default(),
    );
    for cand in seed_pool {
        let _ = suite.pool.insert(km, cand.clone());
    }
    let rel = live_lp.as_ref().map(|f| f.relaxation.clone());
    let root_pt = live_lp.as_ref().map(|f| f.root_point.clone());
    let hints = heur::dive::DiveHints::new().with_root_point(root_pt.as_deref());
    if let Some(f) = &live_lp {
        suite.set_warm_basis(Some(f.warm_basis.clone()));
        suite.set_lowered_model(Some(std::sync::Arc::clone(f.session.lowered())));
        suite.set_root_point(root_pt.clone());
        suite.set_root_row_duals(f.row_duals.clone());
    }
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let found = suite.run_rules_with_live_lp(
        suite::SuiteStageRequest {
            stage,
            model: km,
            relaxation: rel.as_ref(),
            structure: None,
            regime: regime::SearchRegime::default(),
            metrics: &m,
            stage_budget_sub_ticks: Some(stage_budget),
            cancel: None,
            selected_rules: Some(rules),
            active_slot: 0,
            sub_presolver: None,
            sub_solver: None,
        },
        hints,
        None,
        live_lp.as_mut().map(|f| &mut f.session),
        &mut clk,
    )?;
    Ok((found, suite.last_stage_work().total_sub_ticks))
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
        let budget_wu = 16_384_u64;
        let cap_sub = clock::DetClock::work_units_to_sub_ticks(budget_wu);

        let (out1, spent1) = run_rule_via_trait(
            rule,
            milp_heur::ExecutionStage::PreLp,
            &km,
            None,
            &st,
            &cand_pool,
            budget_wu,
        )
        .map_err(|err| TestCaseError::fail(err.to_string()))?;
        let (out2, spent2) = run_rule_via_trait(
            rule,
            milp_heur::ExecutionStage::PreLp,
            &km,
            None,
            &st,
            &cand_pool,
            budget_wu,
        )
        .map_err(|err| TestCaseError::fail(err.to_string()))?;

        check_outcome_exact_feasible(&prob, &out1)
            .map_err(|err| TestCaseError::fail(err.to_string()))?;
        prop_assert_eq!(out1, out2, "heuristic {:?} must be deterministic", rule);
        prop_assert_eq!(spent1, spent2, "heuristic {:?} work must be deterministic", rule);
        // Cooperative clock polling may finish one in-flight step past the cap; bound
        // overshoot within one coarse work tick (1_024 work units).
        prop_assert!(
            spent1 <= cap_sub.saturating_add(clock::DetClock::work_units_to_sub_ticks(1_024)),
            "heuristic {:?} exceeded budget: spent={} cap={}",
            rule,
            spent1,
            cap_sub
        );
    }

    #[test]
    fn all_rules_diverse_families_exact_and_deterministic(
        spec in instance_strategy(),
        rule_idx in 0_usize..milp_heur::RuleFamily::COUNT,
        use_suite in any::<bool>(),
        use_lp in any::<bool>(),
    ) {
        let Some(&rule) = milp_heur::RuleFamily::ALL.get(rule_idx) else {
            prop_assert!(false, "rule index out of bounds");
            return Ok(());
        };
        let Some(prob) = build_generated_problem(&spec)
            .map_err(|err| TestCaseError::fail(err.to_string()))?
        else {
            return Ok(());
        };
        let km = model::Model::from_problem(&prob)
            .map_err(|err| TestCaseError::fail(err.to_string()))?;
        let lp = policy::LpBridgePolicy::default();
        let want_lp = use_lp
            || matches!(
                rule,
                milp_heur::RuleFamily::Rens
                    | milp_heur::RuleFamily::Rins
                    | milp_heur::RuleFamily::Dins
                    | milp_heur::RuleFamily::FeasibilityPump
                    | milp_heur::RuleFamily::Dive(_)
            );
        let lp1 = if want_lp {
            solve_live_lp_fixture(&prob, &km, &lp)
        } else {
            None
        };
        let lp2 = if want_lp {
            solve_live_lp_fixture(&prob, &km, &lp)
        } else {
            None
        };
        let has_lp = lp1.is_some();
        let stage = match rule {
            milp_heur::RuleFamily::Polish => milp_heur::ExecutionStage::Polish,
            _ if has_lp => milp_heur::ExecutionStage::Root,
            _ => milp_heur::ExecutionStage::PreLp,
        };
        let budget_wu = 16_384_u64;
        let cap_sub = clock::DetClock::work_units_to_sub_ticks(budget_wu);

        let needs_incumbent = matches!(
            rule,
            milp_heur::RuleFamily::CutoffJump
                | milp_heur::RuleFamily::Rins
                | milp_heur::RuleFamily::Crossover
                | milp_heur::RuleFamily::Dins
                | milp_heur::RuleFamily::LocalBranching
                | milp_heur::RuleFamily::Proximity
                | milp_heur::RuleFamily::Polish
        );
        let seed_cands = if needs_incumbent {
            run_suite_rules(
                milp_heur::ExecutionStage::PreLp,
                &km,
                None,
                &[milp_heur::RuleFamily::Rounding, milp_heur::RuleFamily::Shift, milp_heur::RuleFamily::FeasibilityJump],
                &[],
                clock::DetClock::work_units_to_sub_ticks(8_192),
            )
            .map_err(|err| TestCaseError::fail(err.to_string()))?
            .0
        } else {
            Vec::new()
        };

        if use_suite {
            let (found1, spent1) = run_suite_rules(
                stage,
                &km,
                lp1,
                &[rule],
                &seed_cands,
                cap_sub,
            )
            .map_err(|err| TestCaseError::fail(err.to_string()))?;
            let (found2, spent2) = run_suite_rules(
                stage,
                &km,
                lp2,
                &[rule],
                &seed_cands,
                cap_sub,
            )
            .map_err(|err| TestCaseError::fail(err.to_string()))?;

            for cand in &found1 {
                check_candidate_exact(&prob, cand)
                    .map_err(|err| TestCaseError::fail(err.to_string()))?;
            }
            prop_assert_eq!(found1, found2, "suite rule {:?} must be deterministic", rule);
            prop_assert_eq!(spent1, spent2, "suite rule {:?} work must be deterministic", rule);
        } else {
            let rel = lp1.as_ref().map(|f| &f.relaxation);
            let mut st_clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let st = structure::Structure::extract_from_model(&km, &mut st_clk);
            let mut cand_pool = pool::CandidatePool::new(8);
            for cand in &seed_cands {
                let _ = cand_pool.insert(&km, cand.clone());
            }

            let (out1, spent1) = run_rule_via_trait(
                rule,
                stage,
                &km,
                rel,
                &st,
                &cand_pool,
                budget_wu,
            )
            .map_err(|err| TestCaseError::fail(err.to_string()))?;
            let (out2, spent2) = run_rule_via_trait(
                rule,
                stage,
                &km,
                rel,
                &st,
                &cand_pool,
                budget_wu,
            )
            .map_err(|err| TestCaseError::fail(err.to_string()))?;

            check_outcome_exact_feasible(&prob, &out1)
                .map_err(|err| TestCaseError::fail(err.to_string()))?;
            prop_assert_eq!(out1, out2, "heuristic {:?} must be deterministic", rule);
            prop_assert_eq!(spent1, spent2, "heuristic {:?} work must be deterministic", rule);
            prop_assert!(
                spent1 <= cap_sub.saturating_add(clock::DetClock::work_units_to_sub_ticks(1_024)),
                "heuristic {:?} exceeded budget: spent={} cap={}",
                rule,
                spent1,
                cap_sub
            );
        }
    }

    #[test]
    fn suite_all_rules_exact_and_deterministic(
        spec in instance_strategy(),
        use_lp in any::<bool>(),
    ) {
        let Some(prob) = build_generated_problem(&spec)
            .map_err(|err| TestCaseError::fail(err.to_string()))?
        else {
            return Ok(());
        };
        let km = model::Model::from_problem(&prob)
            .map_err(|err| TestCaseError::fail(err.to_string()))?;
        let lp = policy::LpBridgePolicy::default();
        let lp1 = if use_lp {
            solve_live_lp_fixture(&prob, &km, &lp)
        } else {
            None
        };
        let lp2 = if use_lp {
            solve_live_lp_fixture(&prob, &km, &lp)
        } else {
            None
        };
        let stage = if lp1.is_some() {
            milp_heur::ExecutionStage::Root
        } else {
            milp_heur::ExecutionStage::PreLp
        };
        let stage_budget = clock::DetClock::work_units_to_sub_ticks(32_768);

        let (found1, spent1) = run_suite_rules(
            stage,
            &km,
            lp1,
            &milp_heur::RuleFamily::ALL,
            &[],
            stage_budget,
        )
        .map_err(|err| TestCaseError::fail(err.to_string()))?;
        let (found2, spent2) = run_suite_rules(
            stage,
            &km,
            lp2,
            &milp_heur::RuleFamily::ALL,
            &[],
            stage_budget,
        )
        .map_err(|err| TestCaseError::fail(err.to_string()))?;

        for cand in &found1 {
            check_candidate_exact(&prob, cand)
                .map_err(|err| TestCaseError::fail(err.to_string()))?;
        }
        prop_assert_eq!(found1, found2, "full-registry suite dispatch must be deterministic");
        prop_assert_eq!(spent1, spent2, "full-registry suite work must be deterministic");
    }
}

/// Regression test: semi-unbounded column widened back to `BOUND_LIMIT` during a diving
/// `undo` must not trigger catastrophic cancellation in simplex carried-iterate checks.
#[test]
fn semi_unbounded_dive_undo_repro_exact_and_deterministic() -> TestResult {
    let mut builder = problem::builder::Builder::new();
    let x0 = builder.add_integer(0, 4)?;
    let x1 = builder.add_integer(0, 3)?;
    let x2 = builder.add_integer(0, 2)?;
    let x3 = builder.add_var(
        problem::scalar::Bounds::new(Some(0_i64), None)?,
        problem::column::Integrality::Integer,
    )?;
    let x4 = builder.add_integer(0, 1)?;
    let x5 = builder.add_integer(0, 1)?;
    builder.add_linear_domain(
        vec![(x0, -4), (x1, 3), (x2, 1), (x3, -4), (x4, 1), (x5, -4)],
        domain::Range::AtMost(-51),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )?;
    builder.add_level(
        problem::objective::Sense::Minimize,
        vec![(x2, -2), (x4, -1)],
        0_i64,
        problem::objective::HoldRule::exact(),
    )?;
    let prob = builder.build()?;
    let km = model::Model::from_problem(&prob)?;
    let lp = policy::LpBridgePolicy::default();
    let stage_budget = clock::DetClock::work_units_to_sub_ticks(32_768);

    let lp1 = solve_live_lp_fixture(&prob, &km, &lp);
    let lp2 = solve_live_lp_fixture(&prob, &km, &lp);
    assert!(lp1.is_some(), "expected optimal live LP fixture for lp1");
    assert!(lp2.is_some(), "expected optimal live LP fixture for lp2");
    let (found1, spent1) = run_suite_rules(
        milp_heur::ExecutionStage::Root,
        &km,
        lp1,
        &milp_heur::RuleFamily::ALL,
        &[],
        stage_budget,
    )?;
    let (found2, spent2) = run_suite_rules(
        milp_heur::ExecutionStage::Root,
        &km,
        lp2,
        &milp_heur::RuleFamily::ALL,
        &[],
        stage_budget,
    )?;
    for cand in &found1 {
        check_candidate_exact(&prob, cand)?;
    }
    assert_eq!(found1, found2);
    assert_eq!(spent1, spent2);
    Ok(())
}
