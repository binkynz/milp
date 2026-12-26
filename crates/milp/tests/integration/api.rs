//! End-to-end integration tests covering the public `milp` facade API (`model`, `constraint!`,
//! `options`, `outcome`, `exact`, and `check`).

use std::num::{NonZeroU32, NonZeroU64};
use std::str::FromStr as _;
use std::time::Duration;

use milp::{check, exact, model, options, outcome};

use crate::support;

#[test]
fn pure_continuous_lp_returns_exact_fractional_solution_and_passes_checker() {
    let mut m = model::Model::new();
    let x = m.real_var(0.0..=10.0).unwrap();
    let y = m.real_var(0.0..=10.0).unwrap();
    m.constrain((2 * x).le(3)).unwrap();
    m.constrain((x + y).le(3)).unwrap();
    m.maximize(3 * x + 2 * y).unwrap();

    let built = m.build().unwrap();
    assert!(built.is_pure_lp());

    let res = built.solve(&options::Options::new()).unwrap();
    let outcome::Outcome::Optimal(opt) = res else {
        panic!("expected optimal LP outcome, got {res:?}");
    };

    let expected_half = exact::Rational::new(3, 2).unwrap();
    let expected_obj = exact::Rational::new(15, 2).unwrap();
    assert_eq!(opt.objective(), &expected_obj);
    assert_eq!(opt.get(x).unwrap(), &expected_half);
    assert_eq!(opt.get(y).unwrap(), &expected_half);
    assert_eq!(opt.stats().nodes, 0);

    let report = check::check_outcome(&built, &outcome::Outcome::Optimal(opt));
    assert!(report.is_ok(), "checker rejected optimal LP: {report:?}");
}

#[test]
fn model_dsl_operators_names_bounds_and_solution_indexing() {
    let mut m = model::Model::new();
    let x = m.int_var_named("x", 0..=10).unwrap();
    let y = m.real_var_named("y", 0.5..=4.5).unwrap();
    let z = m.bin_var_named("z").unwrap();
    let w = m.int_var(model::Bounds::between(1, 5).unwrap()).unwrap();
    m.set_var_name(w, "w_named").unwrap();

    // Exercise exclusive integer bounds (1..5 -> [1, 4]), decimal scalars, exact rationals,
    // unary negation, subtraction, and sum.
    let k = m.int_var(1..5).unwrap();
    let half = exact::Decimal::from_str("0.5").unwrap();
    let one_third = exact::Rational::new(1, 3).unwrap();

    m.constrain((-x + 2 * y).le(10)).unwrap();
    m.constrain((half * w + z - k).ge(exact::Rational::from(0)))
        .unwrap();
    m.constrain(
        model::sum([(x, 2), (k, 3)]).between(exact::Rational::from(2), exact::Rational::from(18)),
    )
    .unwrap();
    m.constrain((one_third * w).le(exact::Rational::new(4, 3).unwrap()))
        .unwrap();
    let max_lvl = m.maximize(5 * x + 2 * y - z + k - w).unwrap();

    let built = m.build().unwrap();
    assert_eq!(built.num_vars(), 5);
    assert_eq!(built.num_rows(), 4);
    assert_eq!(built.num_levels(), 1);
    assert!(!built.is_pure_lp());
    assert!(built.is_boxed());
    assert_eq!(built.var_name(x), Some("x"));
    assert_eq!(built.var_name(y), Some("y"));
    assert_eq!(built.var_name(z), Some("z"));
    assert_eq!(built.var_name(w), Some("w_named"));
    assert_eq!(built.var_name(k), None);
    assert_eq!(built.sense(max_lvl), Some(model::Sense::Maximize));

    let out = built.solve(&options::Options::default()).unwrap();
    support::assert_outcome_valid("model_dsl", &built, &out);

    let sol = out.solution().expect("optimal solution");
    assert_eq!(sol.values().len(), 5);
    assert!(sol[k] <= exact::Rational::from(4));
    assert!(sol[w] <= exact::Rational::from(4));
    assert!(sol[y] >= exact::Rational::new(1, 2).unwrap());
}

#[test]
fn constraint_macro_triggers_and_indicator_modes_agree() {
    // 1. Infix macro forms + Trigger::implies
    let mut m = model::Model::new();
    let x = m.int_var(0..=10).unwrap();
    let y = m.real_var(0.0..=10.0).unwrap();
    let z = m.bin_var().unwrap();

    m.constrain(milp::constraint!(2 * x + y <= 14)).unwrap();
    m.constrain(milp::constraint!(x + 2 * y - 4 * z >= 3))
        .unwrap();
    m.constrain(milp::constraint!(z == 0 => x <= 0)).unwrap();
    m.constrain(z.is_one().implies(x.ge(1))).unwrap();
    m.maximize(5 * x + 3 * y - 4 * z).unwrap();

    let built = m.build().unwrap();
    let out = built.solve(&options::Options::default()).unwrap();
    support::assert_outcome_valid("macro_triggers", &built, &out);
    let outcome::Outcome::Optimal(opt) = out else {
        panic!("expected optimal outcome, got {out:?}");
    };
    assert_eq!(opt.objective(), &exact::Rational::from(36));
    assert_eq!(opt.get(z).unwrap(), &exact::Rational::ONE);

    // 2. Explicit indicator_with_mode (`If`, `OnlyIf`, `Iff`) and `constrain_all`
    let mut m2 = model::Model::new();
    let b1 = m2.bin_var().unwrap();
    let b2 = m2.bin_var().unwrap();
    let x2 = m2.int_var(0..=5).unwrap();
    m2.constrain_all([milp::constraint!(b1 + b2 <= 2), milp::constraint!(x2 <= 5)])
        .unwrap();
    // b1 == 1 <=> x2 >= 4
    m2.indicator_with_mode(b1.is_one(), model::IndicatorMode::Iff, x2.ge(4))
        .unwrap();
    // b2 == 1 <= x2 <= 2
    m2.indicator_with_mode(b2.is_one(), model::IndicatorMode::OnlyIf, x2.le(2))
        .unwrap();
    m2.maximize(10 * b1 + 7 * b2 + x2).unwrap();

    let b2_built = m2.build().unwrap();
    let out2 = b2_built.solve(&options::Options::default()).unwrap();
    support::assert_outcome_valid("indicator_modes", &b2_built, &out2);
    let outcome::Outcome::Optimal(opt2) = out2 else {
        panic!("expected Optimal, got {out2:?}");
    };
    // Best is x2 = 5 => b1 = 1 (from Iff) and b2 = 1 (allowed since OnlyIf enforces (x2 <= 2) => (b2 == 1)), obj = 10 + 7 + 5 = 22.
    assert_eq!(opt2.objective(), &exact::Rational::from(22));
}

#[test]
fn cardinality_constraints_cover_at_most_at_least_and_equal() {
    for (sense, k, expected_sum) in [
        (model::CardinalitySense::AtMost, 2_u32, 18),
        (model::CardinalitySense::AtLeast, 3_u32, 16),
        (model::CardinalitySense::Equal, 2_u32, 18),
    ] {
        let mut m = model::Model::new();
        let b0 = m.bin_var().unwrap();
        let b1 = m.bin_var().unwrap();
        let b2 = m.bin_var().unwrap();
        let b3 = m.bin_var().unwrap();
        m.cardinality([b0, b1, b2, b3], sense, k).unwrap();
        match sense {
            model::CardinalitySense::AtMost | model::CardinalitySense::Equal => {
                m.maximize(10 * b0 + 8 * b1 + 4 * b2 + 1 * b3).unwrap();
            }
            model::CardinalitySense::AtLeast => {
                m.minimize(10 * b0 + 8 * b1 + 4 * b2 + 1 * b3).unwrap();
            }
            _ => {}
        }
        let built = m.build().unwrap();
        let out = built.solve(&options::Options::default()).unwrap();
        support::assert_outcome_valid("cardinality", &built, &out);
        let outcome::Outcome::Optimal(opt) = out else {
            panic!("expected Optimal for cardinality {sense:?}, got {out:?}");
        };
        let target = match sense {
            model::CardinalitySense::AtLeast => 1 + 4 + 8, // b3 + b2 + b1 = 13
            _ => expected_sum,
        };
        let _ = expected_sum;
        assert_eq!(opt.objective(), &exact::Rational::from(target));
    }
}

#[test]
fn all_five_outcome_variants_expose_typed_accessors() {
    // Optimal
    let mut m_opt = model::Model::new();
    let x = m_opt.int_var(0..=3).unwrap();
    m_opt.maximize(2 * x).unwrap();
    let b_opt = m_opt.build().unwrap();
    let o_opt = b_opt.solve(&options::Options::default()).unwrap();
    assert!(o_opt.is_optimal());
    assert!(o_opt.solution().is_some());
    assert!(o_opt.ray().is_none());
    support::assert_outcome_valid("outcome_optimal", &b_opt, &o_opt);

    // Infeasible
    let mut m_inf = model::Model::new();
    let x = m_inf.int_var(0..=5).unwrap();
    m_inf.constrain(x.le(1)).unwrap();
    m_inf.constrain(x.ge(3)).unwrap();
    m_inf.feasibility().unwrap();
    let b_inf = m_inf.build().unwrap();
    let o_inf = b_inf.solve(&options::Options::default()).unwrap();
    assert!(o_inf.is_infeasible());
    assert!(o_inf.solution().is_none());
    support::assert_outcome_valid("outcome_infeasible", &b_inf, &o_inf);

    // Unbounded continuous model yields Outcome::Unbounded + Ray
    let mut m_unb = model::Model::new();
    let x = m_unb.real_var(0.0..).unwrap();
    m_unb.maximize(3 * x).unwrap();
    let b_unb = m_unb.build().unwrap();
    let o_unb = b_unb.solve(&options::Options::default()).unwrap();
    assert!(o_unb.is_unbounded(), "expected Unbounded, got {o_unb:?}");
    let outcome::Outcome::Unbounded(ref unb) = o_unb else {
        panic!("expected Unbounded, got {o_unb:?}");
    };
    let ray = unb.ray().expect("ray");
    assert!(ray.step(x) > 0);
    support::assert_outcome_valid("outcome_unbounded", &b_unb, &o_unb);

    // Unknown (with tight Budget::Work on non-trivial knapsack) and Feasible (with WarmStart + tight budget)
    let mut m_knap = model::Model::new();
    let vars: Vec<model::Var> = (0..12).map(|_| m_knap.bin_var().unwrap()).collect();
    let weight_expr = model::sum(vars.iter().enumerate().map(|(i, &v)| (v, (i as i64) + 3)));
    let obj_expr: model::LinearExpr = vars
        .iter()
        .enumerate()
        .map(|(i, &v)| ((i as i64) * 2 + 5) * v)
        .sum();
    m_knap.constrain(weight_expr.le(31)).unwrap();
    m_knap.maximize(obj_expr).unwrap();
    let b_knap = m_knap.build().unwrap();

    let unknown_opts = options::Options::new()
        .with_emphasis(options::Emphasis::SearchOnly)
        .with_limits(options::Limits::work(milp::work_units!(1)));
    let o_unk = b_knap.solve(&unknown_opts).unwrap();
    match o_unk {
        outcome::Outcome::Unknown(ref u) => {
            assert_eq!(u.reason(), outcome::StopReason::WorkLimit);
        }
        outcome::Outcome::Feasible(ref f) => {
            assert_eq!(f.reason(), outcome::StopReason::WorkLimit);
        }
        outcome::Outcome::Optimal(_) => {}
        other => panic!("unexpected budgeted outcome {other:?}"),
    }
    support::assert_outcome_valid("outcome_unknown", &b_knap, &o_unk);

    // Feasible via WarmStart + Solution budget(1)
    let ws = outcome::WarmStart::from_assignments(&b_knap, [(*vars.first().unwrap(), 1)]).unwrap();
    let sol_opts = options::Options::new()
        .with_emphasis(options::Emphasis::SearchOnly)
        .with_limits(options::Limits::solutions(NonZeroU32::new(1).unwrap()));
    let o_feas = b_knap.solve_with(&sol_opts, &[ws], None, None).unwrap();
    assert!(matches!(
        o_feas,
        outcome::Outcome::Feasible(_) | outcome::Outcome::Optimal(_)
    ));
    assert!(o_feas.solution().is_some());
    support::assert_outcome_valid("outcome_feasible", &b_knap, &o_feas);
}

#[test]
fn options_presets_and_checked_validators_reject_invalid_values() {
    assert!(matches!(
        options::WorkUnits::new(0),
        Err(options::OptionsError::InvalidWorkUnits(0))
    ));
    assert!(matches!(
        options::WorkUnits::new(options::WorkUnits::MAX.get().saturating_add(1)),
        Err(options::OptionsError::InvalidWorkUnits(_))
    ));
    assert!(matches!(
        options::TimeLimit::from_millis(0),
        Err(options::OptionsError::InvalidTimeLimit(_))
    ));
    assert!(matches!(
        options::TimeLimit::new(Duration::from_secs(24 * 3_600 + 1)),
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
        options::ToleranceRatio::new(3, 2),
        Err(options::OptionsError::InvalidTolerance { .. })
    ));
    assert!(matches!(
        options::ToleranceRatio::new(1, 0),
        Err(options::OptionsError::InvalidTolerance { .. })
    ));
    assert!(matches!(
        options::AbsoluteTolerance::new(exact::Rational::from(-1)),
        Err(options::OptionsError::InvalidTolerance { .. })
    ));

    // Exercise Emphasis variants cleanly on a small model.
    let mut m = model::Model::new();
    let x = m.bin_var().unwrap();
    let y = m.int_var(0..=4).unwrap();
    m.constrain(milp::constraint!(2 * x + y <= 5)).unwrap();
    m.maximize(4 * x + 3 * y).unwrap();
    let built = m.build().unwrap();

    for emphasis in [
        options::Emphasis::Balanced,
        options::Emphasis::Feasibility,
        options::Emphasis::Optimality,
        options::Emphasis::BestBound,
        options::Emphasis::Fast,
        options::Emphasis::Thorough,
        options::Emphasis::SearchOnly,
        options::Emphasis::Minimal,
        options::Emphasis::custom(
            options::Presolve::Off,
            options::Cuts::Aggressive,
            options::Heuristics::Light,
        ),
    ] {
        let opts = options::Options::new()
            .with_emphasis(emphasis)
            .with_seed(42)
            .with_limits(
                options::Limits::nodes(NonZeroU64::new(500).unwrap())
                    .with_tree_memory(milp::tree_memory!(64 MiB)),
            );
        let out = built.solve(&opts).unwrap();
        let outcome::Outcome::Optimal(opt) = out else {
            panic!("expected Optimal with emphasis {emphasis:?}, got {out:?}");
        };
        // Optimal: 2*1 + 3 <= 5 -> x=1, y=3 -> obj = 4*1 + 3*3 = 13.
        assert_eq!(opt.objective(), &exact::Rational::from(13));
    }
}

#[test]
fn build_and_solve_errors_report_typed_variants() {
    // 1. NoObjective
    let mut empty = model::Model::new();
    let _ = empty.bin_var().unwrap();
    assert!(matches!(empty.build(), Err(model::BuildError::NoObjective)));

    // 2. EmptyBounds (integer inverted or empty domain)
    let mut m_empty_bounds = model::Model::new();
    assert!(matches!(
        m_empty_bounds.int_var(std::ops::RangeInclusive::new(5, 2)),
        Err(model::BuildError::EmptyBounds)
    ));
    let mut m_open_empty = model::Model::new();
    assert!(matches!(
        m_open_empty.int_var(1..1),
        Err(model::BuildError::EmptyBounds)
    ));

    // 3. OpenContinuousBound
    let mut m_open_real = model::Model::new();
    assert!(matches!(
        m_open_real.real_var((
            std::ops::Bound::Excluded(0.0),
            std::ops::Bound::Included(5.0)
        )),
        Err(model::BuildError::OpenContinuousBound)
    ));

    // 4. NonFiniteFloat
    let mut m_nan = model::Model::new();
    assert!(matches!(
        m_nan.real_var(0.0..=f64::NAN),
        Err(model::BuildError::NonFiniteFloat)
    ));

    // 5. Foreign variable whose slot index exceeds target model variable count
    let mut foreign = model::Model::new();
    let _f0 = foreign.bin_var().unwrap();
    let foreign_x = foreign.bin_var().unwrap();
    let mut local = model::Model::new();
    let local_y = local.bin_var().unwrap();
    local.minimize(foreign_x).unwrap();
    assert!(matches!(
        local.build(),
        Err(model::BuildError::UnknownVar(v)) if v == foreign_x
    ));

    let mut local2 = model::Model::new();
    let y2 = local2.bin_var().unwrap();
    local2.constrain((y2 + foreign_x).le(1)).unwrap();
    local2.minimize(y2).unwrap();
    assert!(matches!(
        local2.build(),
        Err(model::BuildError::UnknownVar(_))
    ));
    let _ = local_y;

    // 6. UnreachableRow and EmptyBounds (crossed range)
    let mut m_unreach = model::Model::new();
    let x_u = m_unreach.int_var(0..=3).unwrap();
    m_unreach.constrain(model::range(x_u, 10..=12)).unwrap();
    m_unreach.minimize(x_u).unwrap();
    assert!(matches!(
        m_unreach.build(),
        Err(model::BuildError::UnreachableRow)
    ));

    let mut m_crossed_row = model::Model::new();
    let x_c = m_crossed_row.int_var(0..=3).unwrap();
    assert!(matches!(
        m_crossed_row.constrain((2 * x_c).between(5, 2)),
        Err(model::BuildError::EmptyBounds)
    ));
    let _ = m_crossed_row;

    // 7. InvalidIndicator (non-binary trigger) and InvalidCardinality (k > vars.len())
    let mut m_bad_ind = model::Model::new();
    let non_bin = m_bad_ind.int_var(0..=2).unwrap();
    m_bad_ind
        .indicator(non_bin.is_one(), non_bin.le(1))
        .unwrap();
    m_bad_ind.minimize(non_bin).unwrap();
    assert!(matches!(
        m_bad_ind.build(),
        Err(model::BuildError::InvalidIndicator { .. })
    ));

    let mut m_bad_card = model::Model::new();
    let non_bin_card = m_bad_card.int_var(0..=2).unwrap();
    m_bad_card
        .cardinality([non_bin_card], model::CardinalitySense::AtMost, 1)
        .unwrap();
    m_bad_card.minimize(non_bin_card).unwrap();
    assert!(matches!(
        m_bad_card.build(),
        Err(model::BuildError::InvalidCardinality { .. })
    ));

    // 8. SolveError::UnknownLevel and SolveError::InvalidWarmStart
    let mut ok_m = model::Model::new();
    let z1 = ok_m.bin_var().unwrap();
    ok_m.minimize(z1).unwrap();
    let built_ok = ok_m.build().unwrap();

    let mut other_m = model::Model::new();
    let oz = other_m.bin_var().unwrap();
    let _l0 = other_m.minimize(oz).unwrap();
    let unknown_lvl = other_m.minimize(oz).unwrap();
    let bad_opts =
        options::Options::new().with_level_override(unknown_lvl, options::LevelOptions::new());
    assert!(matches!(
        built_ok.solve(&bad_opts),
        Err(outcome::SolveError::UnknownLevel(lvl)) if lvl == unknown_lvl
    ));

    let bad_ws = outcome::WarmStart::from_vec(vec![exact::Rational::ZERO, exact::Rational::ONE]);
    assert!(matches!(
        built_ok.solve_with(&options::Options::default(), &[bad_ws], None, None),
        Err(outcome::SolveError::InvalidWarmStart {
            expected: 1,
            actual: 2
        })
    ));
}

#[test]
fn composable_limits_override_unsettled_pure_lp_presolve_and_invalid_policy_errors() {
    // (a) Composable Limits (work + nodes together) stop on whichever cap hits first.
    let mut m = model::Model::new();
    let mut clique = Vec::with_capacity(8);
    for _ in 0..8 {
        clique.push(m.bin_var().unwrap());
    }
    for i in 0..8 {
        for j in (i + 1)..8 {
            let u = *clique.get(i).unwrap();
            let v = *clique.get(j).unwrap();
            m.constrain((u + v).le(1)).unwrap();
        }
    }
    let expr: model::LinearExpr = clique
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, -10_i64 - i64::try_from(i).unwrap()))
        .collect();
    m.minimize(expr).unwrap();
    let built_clique = m.build().unwrap();

    let combined_opts = options::Options::new()
        .with_emphasis(options::Emphasis::Minimal)
        .with_limits(
            options::Limits::work(milp::work_units!(100_000))
                .with_nodes(NonZeroU64::new(1).unwrap()),
        );
    let combined_out = built_clique.solve(&combined_opts).unwrap();
    support::assert_outcome_valid("composable_limits", &built_clique, &combined_out);
    assert!(!combined_out.is_optimal());
    assert!(combined_out.stats().nodes <= 1);

    // (b) LevelOptions::unsettled = Some(Stop) overrides global DropHold.
    let mut m_lex = model::Model::new();
    let y2 = m_lex.bin_var().unwrap();
    let mut c2 = Vec::with_capacity(8);
    for _ in 0..8 {
        c2.push(m_lex.bin_var().unwrap());
    }
    for i in 0..8 {
        for j in (i + 1)..8 {
            let u = *c2.get(i).unwrap();
            let v = *c2.get(j).unwrap();
            m_lex.constrain((u + v).le(1)).unwrap();
        }
    }
    let l0_expr: model::LinearExpr = c2
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, -10_i64 - i64::try_from(i).unwrap()))
        .collect();
    let l0 = m_lex.minimize(l0_expr).unwrap();
    let _l1 = m_lex
        .add_level(model::Sense::Minimize, y2, model::HoldRule::Exact)
        .unwrap();
    let built_lex = m_lex.build().unwrap();

    let override_opts = options::Options::new()
        .with_emphasis(options::Emphasis::Minimal)
        .with_unsettled(options::UnsettledPolicy::DropHold)
        .with_level_override(
            l0,
            options::LevelOptions::new()
                .with_limits(options::Limits::nodes(NonZeroU64::new(1).unwrap()))
                .with_unsettled(options::UnsettledPolicy::Stop),
        );
    let out_override = built_lex.solve(&override_opts).unwrap();
    support::assert_outcome_valid("override_stop_over_drophold", &built_lex, &out_override);
    assert!(!out_override.is_optimal());
    assert_eq!(out_override.levels().len(), 1);

    // (c) Pure LP honors Presolve::Off (via Emphasis::Custom or Emphasis::Minimal).
    let mut m_lp = model::Model::new();
    let fixed = m_lp.real_var(2.0..=2.0).unwrap();
    let x = m_lp.real_var(0.0..=10.0).unwrap();
    let y = m_lp.real_var(0.0..=10.0).unwrap();
    let s = m_lp.real_var(0.0..).unwrap();
    m_lp.constrain((3 * x + 2 * y).le(12)).unwrap();
    m_lp.constrain((x + 3 * y + fixed).eq(11)).unwrap();
    m_lp.constrain((x + y + s).eq(15)).unwrap();
    m_lp.constrain((x + y).le(100)).unwrap();
    m_lp.maximize(4 * x + 5 * y + fixed).unwrap();
    let built_lp = m_lp.build().unwrap();
    assert!(built_lp.is_pure_lp());

    let lp_auto = built_lp
        .solve(&options::Options::new().with_emphasis(options::Emphasis::Balanced))
        .unwrap();
    let lp_off = built_lp
        .solve(
            &options::Options::new().with_emphasis(options::Emphasis::custom(
                options::Presolve::Off,
                options::Cuts::Standard,
                options::Heuristics::Standard,
            )),
        )
        .unwrap();
    assert_eq!(lp_auto.objective(), Some(&exact::Rational::from(23)));
    assert_eq!(lp_off.objective(), Some(&exact::Rational::from(23)));
    assert_eq!(lp_auto.stats().nodes, 0);
    assert_eq!(lp_off.stats().nodes, 0);
    assert!(lp_off.stats().simplex_pivots >= lp_auto.stats().simplex_pivots);

    // (e) Overflowing/below-engine-minimum limits fail loudly instead of turning into None.
    let too_small_tree = options::ByteLimit::from_mib(8).unwrap();
    let invalid_tree_opts = options::Options::new()
        .with_limits(options::Limits::new().with_tree_memory(too_small_tree));
    assert!(matches!(
        built_clique.solve(&invalid_tree_opts),
        Err(outcome::SolveError::InvalidOptions { .. })
    ));
}

#[cfg(feature = "mps")]
#[test]
fn loaded_mps_trivial_infeasible_returns_infeasible_directly() {
    let empty_int_mps = "\
NAME          EMPTYINTDIRECT
ROWS
 N  OBJ
COLUMNS
    INTORG    'MARKER'                 'INTORG'
    K         OBJ       1
    INTEND    'MARKER'                 'INTEND'
BOUNDS
 LO BND       K         1.25
 UP BND       K         1.75
ENDATA
";
    let loaded = milp::mps::load_str(empty_int_mps).unwrap();
    assert!(loaded.model().is_none());
    let out = loaded.solve(&options::Options::default()).unwrap();
    assert!(out.is_infeasible());
    assert_eq!(out.stats().nodes, 0);
    assert_eq!(out.stats().lp_solves, 0);
}

#[test]
fn prelude_unified_error_and_indicator_macro_arrows_agree() {
    use milp::prelude::*;

    fn run() -> Result<Rational, milp::Error> {
        let mut m = Model::new();
        let b1 = m.bin_var()?;
        let b2 = m.bin_var()?;
        let x = m.int_var(0..=5)?;
        assert_eq!(constraint!(b1 == 1 <=> x >= 4), b1.is_one().iff(x.ge(4)));
        assert_eq!(constraint!(b2 == 1 <- x <= 2), b2.is_one().only_if(x.le(2)));
        m.constrain(constraint!(b1 + b2 <= 2))?;
        m.constrain(constraint!(b1 == 1 <=> x >= 4))?;
        m.constrain(constraint!(b2 == 1 <- x <= 2))?;
        m.maximize(10 * b1 + 7 * b2 + x)?;
        let built = m.build()?;
        let out = built.solve(&Options::default())?;
        check::check_outcome(&built, &out)?;
        match out {
            Outcome::Optimal(opt) => Ok(opt.objective().clone()),
            other => panic!("expected Optimal, got {other:?}"),
        }
    }

    assert_eq!(run().unwrap(), Rational::from(22));

    // Confirm unified `milp::Error` converts from public error types cleanly.
    let _: milp::Error = model::BuildError::NoObjective.into();
    let _: milp::Error = exact::NumericError::ZeroDenominator.into();
    let _: milp::Error = exact::ScalingError::InfiniteConstraint.into();
    let _: milp::Error = options::OptionsError::InvalidWorkUnits(0).into();
    let _: milp::Error = milp::exec::ExecError::Cancelled.into();
    let _: milp::Error = milp::lp::LpError::StaleMark.into();
    let _: milp::Error = milp::certificate::CertificateError::MultiLevelRequiresDirectory.into();
    #[cfg(feature = "mps")]
    let _: milp::Error = milp::mps::MpsError::Parse {
        message: String::from("bad"),
    }
    .into();
    let _: milp::Error = check::Violation::LengthMismatch {
        expected: 1,
        actual: 0,
    }
    .into();
}
