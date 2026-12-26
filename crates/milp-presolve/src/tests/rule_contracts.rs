//! Exact-equivalence property-based contract tests for [`crate::rule::PresolveRule`],
//! [`crate::rule::PresolveRuleRegistry`], and [`ablation::AblationOverrides`].

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use proptest::prelude::*;

use milp_core::{check, clock, domain, problem, space};
use milp_exact::number;
use milp_model::ablation;
use milp_model::policy;
use milp_testkit::oracle;

use crate::{emit, record, replay, working};

pub(super) fn test_clock() -> clock::DetClock {
    clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform())
}

/// [`milp_testkit::proptest_config`] without the reject cap that stops high `PROPTEST_CASES` runs.
pub(super) fn contract_config(cases: u32) -> proptest::test_runner::Config {
    proptest::test_runner::Config {
        max_local_rejects: u32::MAX,
        ..milp_testkit::proptest_config(cases)
    }
}

fn solo_ablation(active: ablation::PresolveRuleId) -> ablation::AblationOverrides {
    let mut overrides = ablation::AblationOverrides::default();
    for id in ablation::PresolveRuleId::ALL {
        if id != active {
            overrides.disable(ablation::ComponentId::Presolve(id));
        }
    }
    overrides
}

enum ExactIntOutcome {
    Infeasible,
    Optimal { obj: i128, point: Vec<i64> },
}

fn eval_problem_exact_int(prob: &problem::Problem) -> Option<ExactIntOutcome> {
    let cols: Vec<_> = prob.columns().iter().collect();
    if cols.iter().any(|(_, c)| {
        !matches!(c.integrality(), problem::column::Integrality::Integer)
            || !matches!(c.lower(), problem::column::Side::Finite(_))
            || !matches!(c.upper(), problem::column::Side::Finite(_))
    }) {
        return None;
    }
    let mut lo = Vec::with_capacity(cols.len());
    let mut hi = Vec::with_capacity(cols.len());
    let mut total = 1_u64;
    for (_, col) in &cols {
        let (problem::column::Side::Finite(l), problem::column::Side::Finite(u)) =
            (col.lower(), col.upper())
        else {
            return None;
        };
        if l > u {
            return Some(ExactIntOutcome::Infeasible);
        }
        let width = u64::try_from(i128::from(u) - i128::from(l) + 1).ok()?;
        total = total.checked_mul(width)?;
        if total > 4_096 {
            return None;
        }
        lo.push(l);
        hi.push(u);
    }

    let mut cur = lo.clone();
    let mut best: Option<(i128, Vec<i64>)> = None;

    loop {
        let rats: Vec<number::Rational> = cur.iter().map(|&v| number::Rational::from(v)).collect();
        if let Ok(levels) = check::check_problem(prob, &rats, check::CheckMode::Integral) {
            let val = levels
                .first()
                .and_then(|r| big_int_to_i128(&r.to_big_rational()))
                .unwrap_or(0);
            let better = match best.as_ref() {
                None => true,
                Some((prev, _)) => val < *prev,
            };
            if better {
                best = Some((val, cur.clone()));
            }
        }
        let mut advanced = false;
        for idx in (0_usize..cur.len()).rev() {
            let Some(&hi_val) = hi.get(idx) else {
                continue;
            };
            let should_inc = cur.get(idx).is_some_and(|&v| v < hi_val);
            if should_inc {
                if let Some(v) = cur.get_mut(idx) {
                    *v = v.saturating_add(1);
                }
                for (r_idx, r_val) in cur.iter_mut().enumerate().skip(idx.saturating_add(1)) {
                    if let Some(&lo_val) = lo.get(r_idx) {
                        *r_val = lo_val;
                    }
                }
                advanced = true;
                break;
            }
        }
        if !advanced {
            break;
        }
    }

    Some(match best {
        None => ExactIntOutcome::Infeasible,
        Some((obj, point)) => ExactIntOutcome::Optimal { obj, point },
    })
}

fn big_int_to_i128(value: &num_rational::BigRational) -> Option<i128> {
    if *value.denom() != num_bigint::BigInt::from(1_i32) {
        return None;
    }
    value.numer().to_string().parse::<i128>().ok()
}

pub(super) fn assert_pure_int_contract(
    prob: &problem::Problem,
    spec: &oracle::SmallMilp,
    ablation: &ablation::AblationOverrides,
    label: &str,
) {
    let oracle_out = oracle::BruteForce::with_limit(4_096).solve_pure_integer(spec);
    if matches!(oracle_out, oracle::OracleOutcome::Incomplete) {
        return;
    }

    let mut clk1 = test_clock();
    let out1 = crate::Presolve::run_with_ablation(
        prob,
        policy::PresolvePolicy::default(),
        space::Acceptance::Every,
        None,
        None,
        ablation,
        &mut clk1,
    )
    .unwrap_or_else(|e| panic!("{label}: presolve failed: {e}"));

    let mut clk2 = test_clock();
    let out2 = crate::Presolve::run_with_ablation(
        prob,
        policy::PresolvePolicy::default(),
        space::Acceptance::Every,
        None,
        None,
        ablation,
        &mut clk2,
    )
    .unwrap_or_else(|e| panic!("{label}: second presolve failed: {e}"));
    assert_eq!(
        clk1.spent_sub_ticks(),
        clk2.spent_sub_ticks(),
        "{label}: nondeterministic clock"
    );

    match (out1, out2) {
        (
            record::Outcome::Infeasible {
                contradiction: c1,
                records: r1,
                ..
            },
            record::Outcome::Infeasible {
                contradiction: c2,
                records: r2,
                ..
            },
        ) => {
            assert_eq!(c1, c2, "{label}: nondeterministic contradiction");
            assert_eq!(r1, r2, "{label}: nondeterministic records");
            assert_eq!(
                oracle_out,
                oracle::OracleOutcome::Infeasible,
                "{label}: presolve proved infeasible on feasible instance {spec:?}"
            );
            let mut rclk = test_clock();
            let rep = replay::verify_replay(prob, &r1, Some(&c1), &mut rclk)
                .unwrap_or_else(|e| panic!("{label}: contradiction replay failed: {e}"));
            assert!(
                rep.contradiction_confirmed,
                "{label}: contradiction was not confirmed by replay"
            );
        }
        (record::Outcome::Reduced(red1), record::Outcome::Reduced(red2)) => {
            assert_eq!(
                red1.records, red2.records,
                "{label}: nondeterministic records"
            );
            let mut rclk = test_clock();
            replay::verify_replay(prob, &red1.records, None, &mut rclk)
                .unwrap_or_else(|e| panic!("{label}: replay failed: {e}"));
            assert_reduced_matches_oracle(prob, &red1, &oracle_out, label);
        }
        (
            record::Outcome::Unchanged { postsolve: p1, .. },
            record::Outcome::Unchanged { postsolve: p2, .. },
        ) => {
            assert!(
                p1.is_identity() && p2.is_identity(),
                "{label}: unchanged not identity"
            );
        }
        (a, b) => panic!("{label}: mismatched repeat outcomes: {a:?} vs {b:?}"),
    }
}

fn assert_reduced_matches_oracle(
    prob: &problem::Problem,
    red: &record::Reduced,
    oracle_out: &oracle::OracleOutcome,
    label: &str,
) {
    let Some(red_res) = eval_problem_exact_int(&red.problem) else {
        return;
    };
    let Some(prob_res) = eval_problem_exact_int(prob) else {
        return;
    };
    match oracle_out {
        oracle::OracleOutcome::Infeasible => {
            assert!(
                matches!(prob_res, ExactIntOutcome::Infeasible),
                "{label}: canonical problem disagreed with oracle infeasibility"
            );
            assert!(
                matches!(red_res, ExactIntOutcome::Infeasible),
                "{label}: infeasible original produced feasible reduced solution"
            );
        }
        oracle::OracleOutcome::Optimal { objectives, .. } => {
            let Some(orig_obj) = objectives.first().and_then(big_int_to_i128) else {
                return;
            };
            let ExactIntOutcome::Optimal { obj: canon_obj, .. } = prob_res else {
                panic!("{label}: canonical problem infeasible while oracle is optimal");
            };
            let ExactIntOutcome::Optimal {
                obj: red_obj,
                point: red_pt,
            } = red_res
            else {
                panic!("{label}: feasible original became infeasible after presolve");
            };
            assert_eq!(
                red_obj, canon_obj,
                "{label}: canonical objective mismatch (red={red_obj} != canon={canon_obj})"
            );
            let orig_pt = red
                .postsolve
                .try_uncrush(&space::Point::new(red_pt))
                .unwrap_or_else(|e| panic!("{label}: postsolve uncrush failed: {e}"));
            let rats: Vec<number::Rational> = orig_pt
                .values()
                .iter()
                .map(|&v| number::Rational::from(v))
                .collect();
            let lvls = check::check_problem(prob, &rats, check::CheckMode::Integral)
                .unwrap_or_else(|e| panic!("{label}: uncrushed point infeasible: {e}"));
            let actual = lvls
                .first()
                .and_then(|r| big_int_to_i128(&r.to_big_rational()))
                .unwrap_or(0);
            assert_eq!(
                actual, canon_obj,
                "{label}: uncrushed witness objective {actual} != canonical {canon_obj}"
            );
            if let Ok(orig_lvls) =
                check::check_problem_original(prob, &rats, check::CheckMode::Integral)
            {
                let actual_orig = orig_lvls
                    .first()
                    .and_then(|r| big_int_to_i128(&r.to_big_rational()))
                    .unwrap_or(0);
                assert_eq!(
                    actual_orig, orig_obj,
                    "{label}: original-unit objective {actual_orig} != oracle {orig_obj}"
                );
            }
        }
        oracle::OracleOutcome::Incomplete => {}
    }
}

fn arb_range() -> impl Strategy<Value = domain::Range> {
    prop_oneof![
        (-4_i64..=8).prop_map(domain::Range::AtMost),
        (-2_i64..=6).prop_map(domain::Range::AtLeast),
        (-2_i64..=6).prop_map(domain::Range::Equal),
    ]
}

pub(super) fn arb_small_pure_int_milp() -> impl Strategy<Value = oracle::SmallMilp> {
    (3_usize..=5, 1_usize..=4, 0_usize..=2, 0_usize..=2).prop_flat_map(
        |(n_vars, n_rows, n_inds, n_cards)| {
            let cols_strat =
                prop::collection::vec(prop_oneof![Just((0, 1)), (0_i64..=1, 1_i64..=2)], n_vars)
                    .prop_map(|bounds| {
                        bounds
                            .into_iter()
                            .map(|(lower, upper)| oracle::ColumnSpec {
                                lower,
                                upper,
                                kind: problem::column::Integrality::Integer,
                            })
                            .collect::<Vec<_>>()
                    });
            let row_strat = prop::collection::vec(
                (
                    prop::collection::vec(
                        (0..n_vars, -2_i64..=3).prop_filter("nz", |(_, c)| *c != 0),
                        1..=3,
                    ),
                    arb_range(),
                ),
                n_rows,
            );
            let ind_strat = prop::collection::vec(
                (
                    0..n_vars,
                    prop_oneof![
                        Just(problem::constraint::ActiveOn::Zero),
                        Just(problem::constraint::ActiveOn::One)
                    ],
                    prop_oneof![
                        Just(problem::constraint::IndicatorMode::If),
                        Just(problem::constraint::IndicatorMode::OnlyIf),
                        Just(problem::constraint::IndicatorMode::Iff),
                    ],
                    prop::collection::vec(
                        (0..n_vars, -2_i64..=2).prop_filter("nz", |(_, c)| *c != 0),
                        1..=2,
                    ),
                    arb_range(),
                ),
                n_inds,
            );
            let card_strat = prop::collection::vec(
                (
                    prop::collection::btree_set(0..n_vars, 2..=n_vars.min(3)),
                    prop_oneof![
                        Just(problem::constraint::CardinalitySense::AtMost),
                        Just(problem::constraint::CardinalitySense::AtLeast),
                        Just(problem::constraint::CardinalitySense::Equal),
                    ],
                    0_u32..=2,
                ),
                n_cards,
            );
            let obj_strat = prop::collection::vec(-4_i64..=4, n_vars);
            (cols_strat, row_strat, ind_strat, card_strat, obj_strat).prop_map(
                |(mut columns, raw_rows, raw_inds, raw_cards, obj_coeffs)| {
                    // Ensure referenced indicator triggers and cardinality members are binary.
                    for (lit, _, _, _, _) in &raw_inds {
                        if let Some(col) = columns.get_mut(*lit) {
                            col.lower = 0;
                            col.upper = 1;
                        }
                    }
                    for (members, _, _) in &raw_cards {
                        for &m in members {
                            if let Some(col) = columns.get_mut(m) {
                                col.lower = 0;
                                col.upper = 1;
                            }
                        }
                    }
                    let rows = raw_rows
                        .into_iter()
                        .map(|(terms, range)| oracle::RowSpec { terms, range })
                        .collect();
                    let indicators = raw_inds
                        .into_iter()
                        .map(
                            |(literal, active_on, mode, terms, range)| oracle::IndicatorSpec {
                                literal,
                                active_on,
                                mode,
                                terms,
                                range,
                            },
                        )
                        .collect();
                    let cardinalities = raw_cards
                        .into_iter()
                        .map(|(members, sense, rhs)| oracle::CardinalitySpec {
                            vars: members.into_iter().collect(),
                            sense,
                            rhs,
                        })
                        .collect();
                    let obj_terms: Vec<(usize, i64)> = obj_coeffs
                        .into_iter()
                        .enumerate()
                        .filter(|&(_, c)| c != 0)
                        .collect();
                    oracle::SmallMilp {
                        name: "contract_pure_int".to_owned(),
                        columns,
                        rows,
                        indicators,
                        cardinalities,
                        objectives: vec![oracle::ObjectiveSpec {
                            sense: problem::objective::Sense::Minimize,
                            terms: obj_terms,
                            offset: 0,
                            hold: milp_testkit::oracle::HoldSpec::Exact,
                        }],
                        ties: Vec::new(),
                    }
                },
            )
        },
    )
}

pub(super) fn arb_small_mixed_milp() -> impl Strategy<Value = oracle::SmallMilp> {
    (2_usize..=4, 1_usize..=2, 1_usize..=3).prop_flat_map(|(n_bin, n_cont, n_rows)| {
        let total = n_bin + n_cont;
        let row_strat = prop::collection::vec(
            (
                prop::collection::vec(
                    (0..total, -2_i64..=3).prop_filter("nz", |(_, c)| *c != 0),
                    1..=3,
                ),
                arb_range(),
            ),
            n_rows,
        );
        let ind_strat = (
            0..n_bin,
            prop_oneof![
                Just(problem::constraint::ActiveOn::Zero),
                Just(problem::constraint::ActiveOn::One),
            ],
            prop::collection::vec(
                (0..total, -2_i64..=2).prop_filter("nz", |(_, c)| *c != 0),
                1..=2,
            ),
            arb_range(),
        );
        let card_strat = Just((n_bin > 1).then_some(1_u32));
        let obj_strat = prop::collection::vec(-3_i64..=3, total);
        (row_strat, ind_strat, card_strat, obj_strat).prop_map(
            move |(raw_rows, (lit, active_on, ind_terms, ind_range), rhs_opt, obj_coeffs)| {
                let mut columns = Vec::with_capacity(total);
                for _ in 0..n_bin {
                    columns.push(oracle::ColumnSpec {
                        lower: 0,
                        upper: 1,
                        kind: problem::column::Integrality::Integer,
                    });
                }
                for _ in 0..n_cont {
                    columns.push(oracle::ColumnSpec {
                        lower: 0,
                        upper: 3,
                        kind: problem::column::Integrality::Continuous,
                    });
                }
                let rows = raw_rows
                    .into_iter()
                    .map(|(terms, range)| oracle::RowSpec { terms, range })
                    .collect();
                let cardinalities = match rhs_opt {
                    Some(rhs) => vec![oracle::CardinalitySpec {
                        vars: (0..n_bin).collect(),
                        sense: problem::constraint::CardinalitySense::AtMost,
                        rhs,
                    }],
                    None => Vec::new(),
                };
                oracle::SmallMilp {
                    name: "contract_mixed".to_owned(),
                    columns,
                    rows,
                    indicators: vec![oracle::IndicatorSpec {
                        literal: lit,
                        active_on,
                        mode: problem::constraint::IndicatorMode::If,
                        terms: ind_terms,
                        range: ind_range,
                    }],
                    cardinalities,
                    objectives: vec![oracle::ObjectiveSpec {
                        sense: problem::objective::Sense::Minimize,
                        terms: obj_coeffs
                            .into_iter()
                            .enumerate()
                            .filter(|&(_, c)| c != 0)
                            .collect(),
                        offset: 0,
                        hold: milp_testkit::oracle::HoldSpec::Exact,
                    }],
                    ties: Vec::new(),
                }
            },
        )
    })
}

fn assert_mixed_replay_and_ablation(
    prob: &problem::Problem,
    ablation: &ablation::AblationOverrides,
    label: &str,
) {
    let mut clk = test_clock();
    let out = crate::Presolve::run_with_ablation(
        prob,
        policy::PresolvePolicy::default(),
        space::Acceptance::Every,
        None,
        None,
        ablation,
        &mut clk,
    )
    .unwrap_or_else(|e| panic!("{label}: mixed presolve failed: {e}"));
    match out {
        record::Outcome::Infeasible {
            contradiction,
            records,
            ..
        } => {
            let mut rclk = test_clock();
            let rep = replay::verify_replay(prob, &records, Some(&contradiction), &mut rclk)
                .unwrap_or_else(|e| panic!("{label}: mixed contradiction replay failed: {e}"));
            assert!(
                rep.contradiction_confirmed,
                "{label}: unconfirmed mixed contradiction"
            );
        }
        record::Outcome::Reduced(red) => {
            let mut rclk = test_clock();
            replay::verify_replay(prob, &red.records, None, &mut rclk)
                .unwrap_or_else(|e| panic!("{label}: mixed replay failed: {e}"));
            let width = red.problem.columns().len();
            assert_eq!(
                red.postsolve.reduced_width(),
                Some(width),
                "{label}: width mismatch"
            );
            assert_eq!(
                red.postsolve.original_width(),
                Some(prob.columns().len()),
                "{label}: original width mismatch"
            );
        }
        record::Outcome::Unchanged { postsolve, .. } => {
            assert!(
                postsolve.is_identity(),
                "{label}: unchanged postsolve not identity"
            );
        }
        record::Outcome::Stopped(_) => {}
    }
}

#[test]
fn registry_solo_rule_executes_every_rule_id_and_emits_replayable_output() {
    let prob = milp_testkit::test_model! {
        vars: {
            x0: bin,
            x1: bin,
            x2: bin,
            y: int(0, 3),
        },
        rows: [
            [(x0, 1), (x1, 1), (x2, 1)] == 1,
            [(x0, 1), (y, 1)] <= 3,
            [(x1, 2), (x2, 2)] >= 0,
        ],
        obj: min [(x0, 2), (x1, 3), (x2, 4), (y, 1)],
    };
    let registry = crate::PresolveRuleRegistry::standard();
    let policy = policy::PresolvePolicy::default();
    let ablation = ablation::AblationOverrides::default();

    for id in ablation::PresolveRuleId::ALL {
        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("working init");
        let mut cliques = None;
        let mut ctx = crate::RuleContext {
            problem: &prob,
            policy,
            acceptance: space::Acceptance::Every,
            cancel: None,
            clique_state: &mut cliques,
            decomposition: None,
        };
        if matches!(
            id,
            ablation::PresolveRuleId::LinkGubs | ablation::PresolveRuleId::ImplicationScc
        ) {
            let _ = registry
                .run_rule(
                    ablation::PresolveRuleId::Clique,
                    &mut ws,
                    &mut ctx,
                    &ablation,
                    16_777_216,
                    &mut clk,
                )
                .expect("clique setup");
        }
        let yld = registry
            .run_rule(id, &mut ws, &mut ctx, &ablation, 16_777_216, &mut clk)
            .expect("rule execution")
            .expect("rule enabled");
        assert!(
            !matches!(yld.status, crate::RuleStatus::Infeasible(_)),
            "feasible model became infeasible under solo rule {id}"
        );
        let emitted = emit::emit_reduced(&ws, &prob, cliques.as_ref(), &mut clk)
            .expect("emit reduced after solo rule");
        let mut rclk = test_clock();
        replay::verify_replay(&prob, &ws.log.records, None, &mut rclk)
            .unwrap_or_else(|e| panic!("solo rule {id} replay failed: {e}"));
        let red_res = eval_problem_exact_int(&emitted.problem).expect("reduced solvable");
        assert!(
            matches!(red_res, ExactIntOutcome::Optimal { .. }),
            "solo rule {id} broke feasibility"
        );
    }
}

#[test]
fn disabling_all_rules_returns_unchanged_and_effort_zero_matches_disabled() {
    let prob = milp_testkit::test_model! {
        vars: {
            x: int(0, 4),
            y: int(0, 4),
        },
        rows: [
            [(x, 2), (y, 2)] >= 8,
        ],
        obj: min [(x, 1), (y, 2)],
    };
    let mut all_off = ablation::AblationOverrides::default();
    let mut all_zero = ablation::AblationOverrides::default();
    for id in ablation::PresolveRuleId::ALL {
        all_off.disable(ablation::ComponentId::Presolve(id));
        all_zero.set_scale(ablation::ComponentId::Presolve(id), 0);
    }
    for (label, ov) in [("all_off", &all_off), ("all_zero", &all_zero)] {
        let mut clk = test_clock();
        let out = crate::Presolve::run_with_ablation(
            &prob,
            policy::PresolvePolicy::default(),
            space::Acceptance::Every,
            None,
            None,
            ov,
            &mut clk,
        )
        .expect("presolve ok");
        assert!(
            matches!(out, record::Outcome::Unchanged { .. }),
            "{label}: expected Unchanged when all rules disabled"
        );
    }
}

proptest! {
    #![proptest_config(contract_config(48))]

    #[test]
    fn pure_integer_combined_and_ablation_preserve_exact_optima(spec in arb_small_pure_int_milp()) {
        let Some(prob) = spec.to_problem() else {
            return Ok(());
        };
        assert_pure_int_contract(&prob, &spec, &ablation::AblationOverrides::default(), "full");

        // Disabling any single rule must still preserve exact optimum and replay soundness.
        for id in ablation::PresolveRuleId::ALL {
            let mut ov = ablation::AblationOverrides::default();
            ov.disable(ablation::ComponentId::Presolve(id));
            assert_pure_int_contract(&prob, &spec, &ov, &format!("disable:{id}"));
        }

        // Running each rule solo via AblationOverrides must preserve exact optimum and replay.
        for id in ablation::PresolveRuleId::ALL {
            let ov = solo_ablation(id);
            assert_pure_int_contract(&prob, &spec, &ov, &format!("solo:{id}"));
        }

        // Scaling effort down to 50% must stay exact and replayable.
        let mut half = ablation::AblationOverrides::default();
        for id in ablation::PresolveRuleId::ALL {
            half.set_scale(ablation::ComponentId::Presolve(id), 500);
        }
        assert_pure_int_contract(&prob, &spec, &half, "half_effort");
    }

    #[test]
    fn mixed_integer_indicator_cardinality_replay_and_ablation_sound(spec in arb_small_mixed_milp()) {
        let Some(prob) = spec.to_problem() else {
            return Ok(());
        };
        assert_mixed_replay_and_ablation(&prob, &ablation::AblationOverrides::default(), "mixed:full");
        for id in ablation::PresolveRuleId::ALL {
            let mut ov = ablation::AblationOverrides::default();
            ov.disable(ablation::ComponentId::Presolve(id));
            assert_mixed_replay_and_ablation(&prob, &ov, &format!("mixed:disable:{id}"));
        }
    }
}

#[test]
fn mixed_cardinality_reduced_replay_allows_subsequent_substitution() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().unwrap();
    let x1 = b.add_binary().unwrap();
    let x2 = b.add_continuous(0, 3).unwrap();
    let _x3 = b.add_continuous(0, 3).unwrap();
    let o = |t| problem::constraint::Origin::Model(problem::constraint::Tag::new(t));
    b.add_linear_domain(
        vec![(x2, 1), (x0, 1), (x1, -1)],
        domain::Range::Equal(3),
        o(1),
    )
    .unwrap();
    b.add_indicator(
        x0,
        problem::constraint::ActiveOn::Zero,
        problem::constraint::IndicatorMode::If,
        vec![(x1, 1)],
        problem::scalar::LinearRange::le(0),
        o(2),
    )
    .unwrap();
    b.add_cardinality(
        vec![x0, x1],
        problem::constraint::CardinalitySense::AtMost,
        1,
        o(3),
    )
    .unwrap();
    b.objective(vec![(x2, 1)]).unwrap();
    let prob = b.build().unwrap();

    let mut ov = ablation::AblationOverrides::default();
    ov.disable(ablation::ComponentId::Presolve(
        ablation::PresolveRuleId::Probing,
    ));
    assert_mixed_replay_and_ablation(&prob, &ov, "cardinality_reduced_replay");
}

#[test]
fn mixed_clique_scc_and_indicator_contradiction_replay_confirm() {
    // Case 1: Clique/SCC contradiction on binary column `x0` (`row: None`).
    let mut b1 = problem::builder::Builder::new();
    let x0 = b1.add_binary().unwrap();
    let x1 = b1.add_binary().unwrap();
    let x2 = b1.add_binary().unwrap();
    let x3 = b1.add_binary().unwrap();
    let _x4 = b1.add_continuous(0, 3).unwrap();
    let o = |t| problem::constraint::Origin::Model(problem::constraint::Tag::new(t));
    b1.add_linear_domain(
        vec![(x2, 2), (x0, -1), (x1, 2)],
        domain::Range::Equal(1),
        o(1),
    )
    .unwrap();
    b1.add_indicator(
        x0,
        problem::constraint::ActiveOn::Zero,
        problem::constraint::IndicatorMode::If,
        vec![(x1, 1)],
        problem::scalar::LinearRange::le(0),
        o(2),
    )
    .unwrap();
    b1.add_cardinality(
        vec![x0, x1, x2, x3],
        problem::constraint::CardinalitySense::AtMost,
        1,
        o(3),
    )
    .unwrap();
    b1.objective(vec![]).unwrap();
    let prob1 = b1.build().unwrap();
    assert_mixed_replay_and_ablation(
        &prob1,
        &ablation::AblationOverrides::default(),
        "scc_contradiction",
    );

    // Case 2: Indicator + cardinality contradiction with `Clean` disabled.
    let mut b2 = problem::builder::Builder::new();
    let y0 = b2.add_binary().unwrap();
    let y1 = b2.add_binary().unwrap();
    let y2 = b2.add_binary().unwrap();
    let _y3 = b2.add_continuous(0, 3).unwrap();
    b2.add_linear_domain(vec![(y1, 1), (y0, -1)], domain::Range::Equal(1), o(1))
        .unwrap();
    b2.add_indicator(
        y2,
        problem::constraint::ActiveOn::Zero,
        problem::constraint::IndicatorMode::If,
        vec![(y1, 1), (y0, 1)],
        problem::scalar::LinearRange::le(0),
        o(2),
    )
    .unwrap();
    b2.add_cardinality(
        vec![y0, y1, y2],
        problem::constraint::CardinalitySense::AtMost,
        1,
        o(3),
    )
    .unwrap();
    b2.objective(vec![]).unwrap();
    let prob2 = b2.build().unwrap();
    let mut no_clean = ablation::AblationOverrides::default();
    no_clean.disable(ablation::ComponentId::Presolve(
        ablation::PresolveRuleId::Clean,
    ));
    assert_mixed_replay_and_ablation(&prob2, &no_clean, "indicator_clean_disabled");
}

#[test]
fn mixed_slack_fold_after_clique_side_drop_replays_cleanly() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().unwrap();
    let x1 = b.add_binary().unwrap();
    let x2 = b.add_continuous(0, 3).unwrap();
    let o = |t| problem::constraint::Origin::Model(problem::constraint::Tag::new(t));
    b.add_linear_domain(vec![(x0, 1)], domain::Range::AtMost(0), o(1))
        .unwrap();
    b.add_linear_domain(
        vec![(x1, -1), (x0, 2), (x2, 1)],
        domain::Range::Equal(5),
        o(2),
    )
    .unwrap();
    b.add_linear_domain(vec![(x0, 1)], domain::Range::AtMost(0), o(3))
        .unwrap();
    b.add_indicator(
        x0,
        problem::constraint::ActiveOn::Zero,
        problem::constraint::IndicatorMode::If,
        vec![(x1, 1), (x1, 2)],
        problem::scalar::LinearRange::le(0),
        o(4),
    )
    .unwrap();
    b.add_cardinality(
        vec![x0, x1],
        problem::constraint::CardinalitySense::AtMost,
        1,
        o(5),
    )
    .unwrap();
    b.objective(vec![(x2, 1)]).unwrap();
    let prob = b.build().unwrap();
    let mut no_clean = ablation::AblationOverrides::default();
    no_clean.disable(ablation::ComponentId::Presolve(
        ablation::PresolveRuleId::Clean,
    ));
    assert_mixed_replay_and_ablation(&prob, &no_clean, "slack_fold_clique_side_drop");
}

#[test]
fn mixed_pairing_both_branches_infeasible_confirms_replay() {
    let o = |t| problem::constraint::Origin::Model(problem::constraint::Tag::new(t));
    let mut no_clean = ablation::AblationOverrides::default();
    no_clean.disable(ablation::ComponentId::Presolve(
        ablation::PresolveRuleId::Clean,
    ));

    // Case 1: 3*x0 - 2*x1 == 2 refutes both x1 = 0 and x1 = 1 during pairing.
    let mut b1 = problem::builder::Builder::new();
    let x0 = b1.add_binary().unwrap();
    let x1 = b1.add_binary().unwrap();
    let x2 = b1.add_binary().unwrap();
    let x3 = b1.add_continuous(0, 3).unwrap();
    b1.add_linear_domain(vec![(x3, 1)], domain::Range::AtLeast(0), o(1))
        .unwrap();
    b1.add_linear_domain(vec![(x0, 3), (x1, -2)], domain::Range::Equal(2), o(2))
        .unwrap();
    b1.add_linear_domain(vec![(x0, 1)], domain::Range::AtMost(0), o(3))
        .unwrap();
    b1.add_indicator(
        x1,
        problem::constraint::ActiveOn::Zero,
        problem::constraint::IndicatorMode::If,
        vec![(x2, -2)],
        problem::scalar::LinearRange::ge(0),
        o(4),
    )
    .unwrap();
    b1.add_cardinality(
        vec![x0, x1, x2],
        problem::constraint::CardinalitySense::AtMost,
        1,
        o(5),
    )
    .unwrap();
    b1.objective(vec![]).unwrap();
    let p1 = b1.build().unwrap();
    assert_mixed_replay_and_ablation(&p1, &no_clean, "pairing_both_infeasible_x1");

    // Case 2: x0 + x2 == 0 and 2*x0 + x2 >= 2 refute both x0 = 0 and x0 = 1 during pairing.
    let mut b2 = problem::builder::Builder::new();
    let y0 = b2.add_binary().unwrap();
    let y1 = b2.add_binary().unwrap();
    let y2 = b2.add_continuous(0, 3).unwrap();
    b2.add_linear_domain(vec![(y0, 1), (y2, 1)], domain::Range::Equal(0), o(1))
        .unwrap();
    b2.add_linear_domain(vec![(y0, 2), (y2, 1)], domain::Range::AtLeast(2), o(2))
        .unwrap();
    b2.add_indicator(
        y1,
        problem::constraint::ActiveOn::Zero,
        problem::constraint::IndicatorMode::If,
        vec![(y0, 1)],
        problem::scalar::LinearRange::le(0),
        o(3),
    )
    .unwrap();
    b2.add_cardinality(
        vec![y0, y1],
        problem::constraint::CardinalitySense::AtMost,
        1,
        o(4),
    )
    .unwrap();
    b2.objective(vec![]).unwrap();
    let p2 = b2.build().unwrap();
    assert_mixed_replay_and_ablation(&p2, &no_clean, "pairing_both_infeasible_x0");
}

#[test]
fn pure_int_clique_equal_cardinality_preserves_feasibility() {
    let spec = oracle::SmallMilp {
        name: "contract_pure_int_clique_card_eq".to_owned(),
        columns: vec![
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            };
            5
        ],
        rows: vec![oracle::RowSpec {
            terms: vec![(0, 1), (1, -1)],
            range: domain::Range::AtLeast(1),
        }],
        indicators: Vec::new(),
        cardinalities: vec![oracle::CardinalitySpec {
            vars: vec![0, 2, 3],
            sense: problem::constraint::CardinalitySense::Equal,
            rhs: 1,
        }],
        objectives: vec![oracle::ObjectiveSpec {
            sense: problem::objective::Sense::Minimize,
            terms: Vec::new(),
            offset: 0,
            hold: milp_testkit::oracle::HoldSpec::Exact,
        }],
        ties: Vec::new(),
    };
    let prob = spec.to_problem().expect("valid pure int spec");
    assert_pure_int_contract(
        &prob,
        &spec,
        &solo_ablation(ablation::PresolveRuleId::Clique),
        "solo:clique",
    );
    assert_pure_int_contract(
        &prob,
        &spec,
        &ablation::AblationOverrides::default(),
        "full",
    );
    let mut no_clean = ablation::AblationOverrides::default();
    no_clean.disable(ablation::ComponentId::Presolve(
        ablation::PresolveRuleId::Clean,
    ));
    assert_pure_int_contract(&prob, &spec, &no_clean, "disable:clean");
    let mut no_probing = ablation::AblationOverrides::default();
    no_probing.disable(ablation::ComponentId::Presolve(
        ablation::PresolveRuleId::Probing,
    ));
    assert_pure_int_contract(&prob, &spec, &no_probing, "disable:probing");
}

#[test]
fn mixed_indicator_cardinality_dual_fix_disabled_replays_cleanly() {
    let spec = oracle::SmallMilp {
        name: "contract_mixed_ind_card_replay".to_owned(),
        columns: vec![
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 3,
                kind: problem::column::Integrality::Continuous,
            },
        ],
        rows: vec![oracle::RowSpec {
            terms: vec![(1, 2), (0, 2), (2, 1)],
            range: domain::Range::AtLeast(2),
        }],
        indicators: vec![oracle::IndicatorSpec {
            literal: 1,
            active_on: problem::constraint::ActiveOn::Zero,
            mode: problem::constraint::IndicatorMode::If,
            terms: vec![(2, 2), (0, -1)],
            range: domain::Range::Equal(6),
        }],
        cardinalities: vec![oracle::CardinalitySpec {
            vars: vec![0, 1],
            sense: problem::constraint::CardinalitySense::AtMost,
            rhs: 1,
        }],
        objectives: vec![oracle::ObjectiveSpec {
            sense: problem::objective::Sense::Minimize,
            terms: Vec::new(),
            offset: 0,
            hold: milp_testkit::oracle::HoldSpec::Exact,
        }],
        ties: Vec::new(),
    };
    let prob = spec.to_problem().expect("valid mixed spec");
    assert_mixed_replay_and_ablation(&prob, &ablation::AblationOverrides::default(), "mixed:full");
    let mut no_dual_fix = ablation::AblationOverrides::default();
    no_dual_fix.disable(ablation::ComponentId::Presolve(
        ablation::PresolveRuleId::DualFix,
    ));
    assert_mixed_replay_and_ablation(&prob, &no_dual_fix, "mixed:disable:dual_fix");
}

#[test]
fn pure_int_indicator_fixed_trigger_contradiction_replay() {
    let spec = oracle::SmallMilp {
        name: "contract_pure_int_ind_fixed_trigger".to_owned(),
        columns: vec![
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            };
            3
        ],
        rows: vec![oracle::RowSpec {
            terms: vec![(2, -1), (0, -1)],
            range: domain::Range::Equal(0),
        }],
        indicators: vec![
            oracle::IndicatorSpec {
                literal: 0,
                active_on: problem::constraint::ActiveOn::Zero,
                mode: problem::constraint::IndicatorMode::If,
                terms: vec![(1, 1)],
                range: domain::Range::AtLeast(2),
            },
            oracle::IndicatorSpec {
                literal: 1,
                active_on: problem::constraint::ActiveOn::Zero,
                mode: problem::constraint::IndicatorMode::OnlyIf,
                terms: vec![(0, -1)],
                range: domain::Range::AtMost(-2),
            },
        ],
        cardinalities: Vec::new(),
        objectives: vec![oracle::ObjectiveSpec {
            sense: problem::objective::Sense::Minimize,
            terms: Vec::new(),
            offset: 0,
            hold: milp_testkit::oracle::HoldSpec::Exact,
        }],
        ties: Vec::new(),
    };
    let prob = spec.to_problem().expect("valid pure int spec");
    let mut no_clean = ablation::AblationOverrides::default();
    no_clean.disable(ablation::ComponentId::Presolve(
        ablation::PresolveRuleId::Clean,
    ));
    assert_pure_int_contract(&prob, &spec, &no_clean, "disable:clean");
    assert_pure_int_contract(
        &prob,
        &spec,
        &ablation::AblationOverrides::default(),
        "full",
    );
}

#[test]
fn pure_int_solo_trivial_components_only_if_contradiction_replay() {
    let spec = oracle::SmallMilp {
        name: "contract_pure_int_trivial_only_if".to_owned(),
        columns: vec![
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            };
            3
        ],
        rows: vec![oracle::RowSpec {
            terms: vec![(2, 1), (1, 1)],
            range: domain::Range::Equal(0),
        }],
        indicators: vec![
            oracle::IndicatorSpec {
                literal: 1,
                active_on: problem::constraint::ActiveOn::One,
                mode: problem::constraint::IndicatorMode::OnlyIf,
                terms: vec![(0, 1)],
                range: domain::Range::AtMost(0),
            },
            oracle::IndicatorSpec {
                literal: 0,
                active_on: problem::constraint::ActiveOn::Zero,
                mode: problem::constraint::IndicatorMode::OnlyIf,
                terms: vec![(1, 1)],
                range: domain::Range::AtMost(0),
            },
        ],
        cardinalities: Vec::new(),
        objectives: vec![oracle::ObjectiveSpec {
            sense: problem::objective::Sense::Minimize,
            terms: Vec::new(),
            offset: 0,
            hold: milp_testkit::oracle::HoldSpec::Exact,
        }],
        ties: Vec::new(),
    };
    let prob = spec.to_problem().expect("valid pure int spec");
    assert_pure_int_contract(
        &prob,
        &spec,
        &solo_ablation(ablation::PresolveRuleId::TrivialComponents),
        "solo:trivial_components",
    );
    assert_pure_int_contract(
        &prob,
        &spec,
        &ablation::AblationOverrides::default(),
        "full",
    );
}

#[test]
fn pure_int_disable_clean_iff_and_card_zero_replay() {
    let spec = oracle::SmallMilp {
        name: "contract_pure_int_iff_card_zero".to_owned(),
        columns: vec![
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            };
            3
        ],
        rows: vec![oracle::RowSpec {
            terms: vec![(0, 1)],
            range: domain::Range::Equal(0),
        }],
        indicators: vec![
            oracle::IndicatorSpec {
                literal: 2,
                active_on: problem::constraint::ActiveOn::Zero,
                mode: problem::constraint::IndicatorMode::Iff,
                terms: vec![(0, -1)],
                range: domain::Range::AtLeast(1),
            },
            oracle::IndicatorSpec {
                literal: 0,
                active_on: problem::constraint::ActiveOn::Zero,
                mode: problem::constraint::IndicatorMode::If,
                terms: vec![(2, 2), (1, 1)],
                range: domain::Range::Equal(2),
            },
        ],
        cardinalities: vec![oracle::CardinalitySpec {
            vars: vec![0, 1],
            sense: problem::constraint::CardinalitySense::AtMost,
            rhs: 0,
        }],
        objectives: vec![oracle::ObjectiveSpec {
            sense: problem::objective::Sense::Minimize,
            terms: Vec::new(),
            offset: 0,
            hold: milp_testkit::oracle::HoldSpec::Exact,
        }],
        ties: Vec::new(),
    };
    let prob = spec.to_problem().expect("valid pure int spec");
    let mut no_clean = ablation::AblationOverrides::default();
    no_clean.disable(ablation::ComponentId::Presolve(
        ablation::PresolveRuleId::Clean,
    ));
    assert_pure_int_contract(&prob, &spec, &no_clean, "disable:clean");
    assert_pure_int_contract(
        &prob,
        &spec,
        &ablation::AblationOverrides::default(),
        "full",
    );
}

#[test]
fn mixed_coeff_tighten_after_clique_side_drop_and_iff_compress_replay() {
    let spec6 = oracle::SmallMilp {
        name: "contract_mixed_coeff_side_drop".to_owned(),
        columns: vec![
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 3,
                kind: problem::column::Integrality::Continuous,
            },
        ],
        rows: vec![
            oracle::RowSpec {
                terms: vec![(0, -1)],
                range: domain::Range::AtMost(0),
            },
            oracle::RowSpec {
                terms: vec![(0, -1)],
                range: domain::Range::AtLeast(0),
            },
            oracle::RowSpec {
                terms: vec![(1, -1), (2, 1), (0, 3)],
                range: domain::Range::Equal(2),
            },
        ],
        indicators: vec![oracle::IndicatorSpec {
            literal: 1,
            active_on: problem::constraint::ActiveOn::One,
            mode: problem::constraint::IndicatorMode::If,
            terms: vec![(0, -2)],
            range: domain::Range::Equal(-2),
        }],
        cardinalities: vec![oracle::CardinalitySpec {
            vars: vec![0, 1],
            sense: problem::constraint::CardinalitySense::AtMost,
            rhs: 1,
        }],
        objectives: vec![oracle::ObjectiveSpec {
            sense: problem::objective::Sense::Minimize,
            terms: Vec::new(),
            offset: 0,
            hold: milp_testkit::oracle::HoldSpec::Exact,
        }],
        ties: Vec::new(),
    };
    let prob6 = spec6.to_problem().expect("valid mixed spec");
    let mut no_clean = ablation::AblationOverrides::default();
    no_clean.disable(ablation::ComponentId::Presolve(
        ablation::PresolveRuleId::Clean,
    ));
    assert_mixed_replay_and_ablation(&prob6, &no_clean, "coeff_tighten_clique_side_drop");
    assert_mixed_replay_and_ablation(
        &prob6,
        &ablation::AblationOverrides::default(),
        "mixed:full",
    );

    let spec7 = oracle::SmallMilp {
        name: "contract_pure_int_iff_compress_order".to_owned(),
        columns: vec![
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            };
            4
        ],
        rows: vec![
            oracle::RowSpec {
                terms: vec![(0, -1)],
                range: domain::Range::AtMost(0),
            },
            oracle::RowSpec {
                terms: vec![(0, 1)],
                range: domain::Range::AtLeast(0),
            },
        ],
        indicators: vec![
            oracle::IndicatorSpec {
                literal: 3,
                active_on: problem::constraint::ActiveOn::Zero,
                mode: problem::constraint::IndicatorMode::Iff,
                terms: vec![(0, 1)],
                range: domain::Range::AtLeast(2),
            },
            oracle::IndicatorSpec {
                literal: 2,
                active_on: problem::constraint::ActiveOn::Zero,
                mode: problem::constraint::IndicatorMode::Iff,
                terms: vec![(3, -1), (0, -1)],
                range: domain::Range::Equal(-1),
            },
        ],
        cardinalities: vec![
            oracle::CardinalitySpec {
                vars: vec![0, 1],
                sense: problem::constraint::CardinalitySense::AtMost,
                rhs: 0,
            },
            oracle::CardinalitySpec {
                vars: vec![0, 2],
                sense: problem::constraint::CardinalitySense::AtMost,
                rhs: 0,
            },
        ],
        objectives: vec![oracle::ObjectiveSpec {
            sense: problem::objective::Sense::Minimize,
            terms: vec![(2, 1)],
            offset: 0,
            hold: milp_testkit::oracle::HoldSpec::Exact,
        }],
        ties: Vec::new(),
    };
    let prob7 = spec7.to_problem().expect("valid pure int spec");
    assert_pure_int_contract(&prob7, &spec7, &no_clean, "iff_compress_order");
    assert_pure_int_contract(
        &prob7,
        &spec7,
        &ablation::AblationOverrides::default(),
        "full",
    );
}

#[test]
fn mixed_disable_clean_indicator_cardinality_replay_sound() {
    let spec = oracle::SmallMilp {
        name: "contract_mixed_disable_clean_replay".to_owned(),
        columns: vec![
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 3,
                kind: problem::column::Integrality::Continuous,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 3,
                kind: problem::column::Integrality::Continuous,
            },
        ],
        rows: vec![
            oracle::RowSpec {
                terms: vec![(2, -1), (4, 2), (0, 3)],
                range: domain::Range::AtMost(6),
            },
            oracle::RowSpec {
                terms: vec![(4, 1), (2, -1), (3, -1)],
                range: domain::Range::Equal(3),
            },
        ],
        indicators: vec![oracle::IndicatorSpec {
            literal: 3,
            active_on: problem::constraint::ActiveOn::One,
            mode: problem::constraint::IndicatorMode::If,
            terms: vec![(2, -2)],
            range: domain::Range::AtMost(-1),
        }],
        cardinalities: vec![oracle::CardinalitySpec {
            vars: vec![0, 1, 2, 3],
            sense: problem::constraint::CardinalitySense::AtMost,
            rhs: 1,
        }],
        objectives: vec![oracle::ObjectiveSpec {
            sense: problem::objective::Sense::Minimize,
            terms: Vec::new(),
            offset: 0,
            hold: milp_testkit::oracle::HoldSpec::Exact,
        }],
        ties: Vec::new(),
    };
    let prob = spec.to_problem().expect("valid mixed spec");
    let mut no_clean = ablation::AblationOverrides::default();
    no_clean.disable(ablation::ComponentId::Presolve(
        ablation::PresolveRuleId::Clean,
    ));
    assert_mixed_replay_and_ablation(&prob, &no_clean, "mixed:disable:clean");
    assert_mixed_replay_and_ablation(&prob, &ablation::AblationOverrides::default(), "mixed:full");
}

#[test]
fn pure_int_clique_cardinality_replay_sound() {
    let spec = oracle::SmallMilp {
        name: "contract_pure_int".to_owned(),
        columns: vec![
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 2,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
        ],
        rows: vec![
            oracle::RowSpec {
                terms: vec![(1, -1), (3, 3), (0, 1)],
                range: domain::Range::Equal(3),
            },
            oracle::RowSpec {
                terms: vec![(3, 1), (1, 3), (0, 1)],
                range: domain::Range::AtLeast(5),
            },
            oracle::RowSpec {
                terms: vec![(0, 1)],
                range: domain::Range::AtLeast(0),
            },
        ],
        indicators: vec![oracle::IndicatorSpec {
            literal: 2,
            active_on: problem::constraint::ActiveOn::Zero,
            mode: problem::constraint::IndicatorMode::If,
            terms: vec![(3, -1)],
            range: domain::Range::AtMost(0),
        }],
        cardinalities: vec![
            oracle::CardinalitySpec {
                vars: vec![2, 3],
                sense: problem::constraint::CardinalitySense::AtMost,
                rhs: 0,
            },
            oracle::CardinalitySpec {
                vars: vec![0, 2],
                sense: problem::constraint::CardinalitySense::AtMost,
                rhs: 0,
            },
        ],
        objectives: vec![oracle::ObjectiveSpec {
            sense: problem::objective::Sense::Minimize,
            terms: Vec::new(),
            offset: 0,
            hold: milp_testkit::oracle::HoldSpec::Exact,
        }],
        ties: Vec::new(),
    };
    let prob = spec.to_problem().expect("valid pure int spec");
    assert_pure_int_contract(
        &prob,
        &spec,
        &ablation::AblationOverrides::default(),
        "full",
    );
    for id in ablation::PresolveRuleId::ALL {
        let mut ov = ablation::AblationOverrides::default();
        ov.disable(ablation::ComponentId::Presolve(id));
        assert_pure_int_contract(&prob, &spec, &ov, &format!("disable:{id}"));
    }
    for id in ablation::PresolveRuleId::ALL {
        let ov = solo_ablation(id);
        assert_pure_int_contract(&prob, &spec, &ov, &format!("solo:{id}"));
    }
    let mut half = ablation::AblationOverrides::default();
    for id in ablation::PresolveRuleId::ALL {
        half.set_scale(ablation::ComponentId::Presolve(id), 500);
    }
    assert_pure_int_contract(&prob, &spec, &half, "half_effort");
}

#[test]
fn pure_int_disable_clean_indicator_contradiction_replay_sound() {
    let spec = oracle::SmallMilp {
        name: "contract_pure_int".to_owned(),
        columns: vec![
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            };
            3
        ],
        rows: vec![
            oracle::RowSpec {
                terms: vec![(2, -2), (1, 1), (2, 3)],
                range: domain::Range::AtMost(0),
            },
            oracle::RowSpec {
                terms: vec![(0, -1)],
                range: domain::Range::AtMost(0),
            },
        ],
        indicators: vec![
            oracle::IndicatorSpec {
                literal: 2,
                active_on: problem::constraint::ActiveOn::Zero,
                mode: problem::constraint::IndicatorMode::If,
                terms: vec![(1, 2)],
                range: domain::Range::AtLeast(1),
            },
            oracle::IndicatorSpec {
                literal: 1,
                active_on: problem::constraint::ActiveOn::Zero,
                mode: problem::constraint::IndicatorMode::OnlyIf,
                terms: vec![(0, 1)],
                range: domain::Range::AtMost(1),
            },
        ],
        cardinalities: Vec::new(),
        objectives: vec![oracle::ObjectiveSpec {
            sense: problem::objective::Sense::Minimize,
            terms: Vec::new(),
            offset: 0,
            hold: milp_testkit::oracle::HoldSpec::Exact,
        }],
        ties: Vec::new(),
    };
    let prob = spec.to_problem().expect("valid pure int spec");
    let mut no_clean = ablation::AblationOverrides::default();
    no_clean.disable(ablation::ComponentId::Presolve(
        ablation::PresolveRuleId::Clean,
    ));
    assert_pure_int_contract(&prob, &spec, &no_clean, "disable:clean");
    assert_pure_int_contract(
        &prob,
        &spec,
        &ablation::AblationOverrides::default(),
        "full",
    );
}

#[test]
fn mixed_indicator_cardinality_column_contradiction_replay_sound() {
    let spec = oracle::SmallMilp {
        name: "contract_mixed_col_replay".to_owned(),
        columns: vec![
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 3,
                kind: problem::column::Integrality::Continuous,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 3,
                kind: problem::column::Integrality::Continuous,
            },
        ],
        rows: vec![
            oracle::RowSpec {
                terms: vec![(0, -1)],
                range: domain::Range::AtMost(0),
            },
            oracle::RowSpec {
                terms: vec![(1, 3), (0, 1)],
                range: domain::Range::Equal(2),
            },
        ],
        indicators: vec![oracle::IndicatorSpec {
            literal: 1,
            active_on: problem::constraint::ActiveOn::Zero,
            mode: problem::constraint::IndicatorMode::If,
            terms: vec![(0, -1)],
            range: domain::Range::AtMost(0),
        }],
        cardinalities: vec![oracle::CardinalitySpec {
            vars: vec![0, 1, 2],
            sense: problem::constraint::CardinalitySense::AtMost,
            rhs: 1,
        }],
        objectives: vec![oracle::ObjectiveSpec {
            sense: problem::objective::Sense::Minimize,
            terms: Vec::new(),
            offset: 0,
            hold: milp_testkit::oracle::HoldSpec::Exact,
        }],
        ties: Vec::new(),
    };
    let prob = spec.to_problem().expect("valid mixed spec");
    assert_mixed_replay_and_ablation(&prob, &ablation::AblationOverrides::default(), "mixed:full");
    for id in ablation::PresolveRuleId::ALL {
        let mut ov = ablation::AblationOverrides::default();
        ov.disable(ablation::ComponentId::Presolve(id));
        assert_mixed_replay_and_ablation(&prob, &ov, &format!("mixed:disable:{id}"));
    }
}

#[test]
fn mixed_indicator_row_contradiction_replay_sound() {
    let spec = oracle::SmallMilp {
        name: "contract_mixed_row_ind_replay".to_owned(),
        columns: vec![
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 3,
                kind: problem::column::Integrality::Continuous,
            },
        ],
        rows: vec![oracle::RowSpec {
            terms: vec![(3, 1), (0, -1)],
            range: domain::Range::AtLeast(1),
        }],
        indicators: vec![oracle::IndicatorSpec {
            literal: 3,
            active_on: problem::constraint::ActiveOn::One,
            mode: problem::constraint::IndicatorMode::If,
            terms: vec![(0, -1), (4, 1)],
            range: domain::Range::Equal(4),
        }],
        cardinalities: vec![oracle::CardinalitySpec {
            vars: vec![0, 1, 2, 3],
            sense: problem::constraint::CardinalitySense::AtMost,
            rhs: 1,
        }],
        objectives: vec![oracle::ObjectiveSpec {
            sense: problem::objective::Sense::Minimize,
            terms: vec![(4, 1)],
            offset: 0,
            hold: milp_testkit::oracle::HoldSpec::Exact,
        }],
        ties: Vec::new(),
    };
    let prob = spec.to_problem().expect("valid mixed spec");
    assert_mixed_replay_and_ablation(&prob, &ablation::AblationOverrides::default(), "mixed:full");
    for id in ablation::PresolveRuleId::ALL {
        let mut ov = ablation::AblationOverrides::default();
        ov.disable(ablation::ComponentId::Presolve(id));
        assert_mixed_replay_and_ablation(&prob, &ov, &format!("mixed:disable:{id}"));
    }
}

#[test]
fn pure_int_gcd_infeasible_row_contradiction_replay_sound() {
    let spec = oracle::SmallMilp {
        name: "contract_pure_int".to_owned(),
        columns: vec![
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
        ],
        rows: vec![
            oracle::RowSpec {
                terms: vec![(0, 1)],
                range: domain::Range::AtMost(1),
            },
            oracle::RowSpec {
                terms: vec![(1, 3), (0, 3)],
                range: domain::Range::Equal(1),
            },
            oracle::RowSpec {
                terms: vec![(0, 1), (1, 1)],
                range: domain::Range::AtLeast(1),
            },
        ],
        indicators: Vec::new(),
        cardinalities: Vec::new(),
        objectives: vec![oracle::ObjectiveSpec {
            sense: problem::objective::Sense::Minimize,
            terms: Vec::new(),
            offset: 0,
            hold: oracle::HoldSpec::Exact,
        }],
        ties: Vec::new(),
    };
    let prob = spec.to_problem().expect("valid pure int spec");
    assert_pure_int_contract(
        &prob,
        &spec,
        &ablation::AblationOverrides::default(),
        "full",
    );
    for id in ablation::PresolveRuleId::ALL {
        let mut ov = ablation::AblationOverrides::default();
        ov.disable(ablation::ComponentId::Presolve(id));
        assert_pure_int_contract(&prob, &spec, &ov, &format!("disable:{id}"));
    }
    for id in ablation::PresolveRuleId::ALL {
        let ov = solo_ablation(id);
        assert_pure_int_contract(&prob, &spec, &ov, &format!("solo:{id}"));
    }
}

#[test]
fn mixed_gcd_infeasible_row_contradiction_replay_sound() {
    let spec = oracle::SmallMilp {
        name: "contract_mixed".to_owned(),
        columns: vec![
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 3,
                kind: problem::column::Integrality::Continuous,
            },
        ],
        rows: vec![oracle::RowSpec {
            terms: vec![(0, 1), (1, -2), (0, 1)],
            range: domain::Range::Equal(1),
        }],
        indicators: vec![oracle::IndicatorSpec {
            literal: 0,
            active_on: problem::constraint::ActiveOn::Zero,
            mode: problem::constraint::IndicatorMode::If,
            terms: vec![(2, -1)],
            range: domain::Range::AtMost(-1),
        }],
        cardinalities: vec![oracle::CardinalitySpec {
            vars: vec![0, 1],
            sense: problem::constraint::CardinalitySense::AtMost,
            rhs: 1,
        }],
        objectives: vec![oracle::ObjectiveSpec {
            sense: problem::objective::Sense::Minimize,
            terms: Vec::new(),
            offset: 0,
            hold: oracle::HoldSpec::Exact,
        }],
        ties: Vec::new(),
    };
    let prob = spec.to_problem().expect("valid mixed spec");
    assert_mixed_replay_and_ablation(&prob, &ablation::AblationOverrides::default(), "mixed:full");
    for id in ablation::PresolveRuleId::ALL {
        let mut ov = ablation::AblationOverrides::default();
        ov.disable(ablation::ComponentId::Presolve(id));
        assert_mixed_replay_and_ablation(&prob, &ov, &format!("mixed:disable:{id}"));
    }
}

#[test]
fn mixed_row_least_gt_most_replay_sound() {
    let spec = oracle::SmallMilp {
        name: "contract_mixed".to_owned(),
        columns: vec![
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 3,
                kind: problem::column::Integrality::Continuous,
            },
        ],
        rows: vec![oracle::RowSpec {
            terms: vec![(1, 2), (2, -2)],
            range: domain::Range::Equal(1),
        }],
        indicators: vec![oracle::IndicatorSpec {
            literal: 0,
            active_on: problem::constraint::ActiveOn::Zero,
            mode: problem::constraint::IndicatorMode::If,
            terms: vec![(2, 1)],
            range: domain::Range::AtMost(-1),
        }],
        cardinalities: vec![oracle::CardinalitySpec {
            vars: vec![0, 1],
            sense: problem::constraint::CardinalitySense::AtMost,
            rhs: 1,
        }],
        objectives: vec![oracle::ObjectiveSpec {
            sense: problem::objective::Sense::Minimize,
            terms: Vec::new(),
            offset: 0,
            hold: oracle::HoldSpec::Exact,
        }],
        ties: Vec::new(),
    };
    let prob = spec.to_problem().expect("valid mixed spec");
    assert_mixed_replay_and_ablation(&prob, &ablation::AblationOverrides::default(), "mixed:full");
}

#[test]
fn pure_int_disable_clean_column_contradiction_replay_sound() {
    let spec = oracle::SmallMilp {
        name: "contract_pure_int".to_owned(),
        columns: vec![
            oracle::ColumnSpec {
                lower: 0,
                upper: 2,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
        ],
        rows: vec![
            oracle::RowSpec {
                terms: vec![(1, 1), (0, 3)],
                range: domain::Range::Equal(2),
            },
            oracle::RowSpec {
                terms: vec![(1, -2)],
                range: domain::Range::AtLeast(0),
            },
        ],
        indicators: vec![oracle::IndicatorSpec {
            literal: 1,
            active_on: problem::constraint::ActiveOn::Zero,
            mode: problem::constraint::IndicatorMode::If,
            terms: vec![(2, -1)],
            range: domain::Range::AtMost(-2),
        }],
        cardinalities: Vec::new(),
        objectives: vec![oracle::ObjectiveSpec {
            sense: problem::objective::Sense::Minimize,
            terms: Vec::new(),
            offset: 0,
            hold: oracle::HoldSpec::Exact,
        }],
        ties: Vec::new(),
    };
    let prob = spec.to_problem().expect("valid pure int spec");
    let mut ov = ablation::AblationOverrides::default();
    ov.disable(ablation::ComponentId::Presolve(
        ablation::PresolveRuleId::Clean,
    ));
    assert_pure_int_contract(&prob, &spec, &ov, "disable:clean");
}

#[test]
fn pure_int_disable_clean_clique_row_contradiction_replay_sound() {
    let spec = oracle::SmallMilp {
        name: "contract_pure_int".to_owned(),
        columns: vec![
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
        ],
        rows: vec![
            oracle::RowSpec {
                terms: vec![(1, 3), (2, -1), (0, 2)],
                range: domain::Range::Equal(3),
            },
            oracle::RowSpec {
                terms: vec![(0, -1)],
                range: domain::Range::AtMost(0),
            },
            oracle::RowSpec {
                terms: vec![(0, 1)],
                range: domain::Range::AtMost(0),
            },
            oracle::RowSpec {
                terms: vec![(1, -1), (0, 1), (2, -2)],
                range: domain::Range::AtMost(-3),
            },
        ],
        indicators: Vec::new(),
        cardinalities: vec![
            oracle::CardinalitySpec {
                vars: vec![0, 1],
                sense: problem::constraint::CardinalitySense::AtMost,
                rhs: 0,
            },
            oracle::CardinalitySpec {
                vars: vec![0, 1],
                sense: problem::constraint::CardinalitySense::AtMost,
                rhs: 0,
            },
        ],
        objectives: vec![oracle::ObjectiveSpec {
            sense: problem::objective::Sense::Minimize,
            terms: Vec::new(),
            offset: 0,
            hold: oracle::HoldSpec::Exact,
        }],
        ties: Vec::new(),
    };
    let prob = spec.to_problem().expect("valid pure int spec");
    let mut ov = ablation::AblationOverrides::default();
    ov.disable(ablation::ComponentId::Presolve(
        ablation::PresolveRuleId::Clean,
    ));
    assert_pure_int_contract(&prob, &spec, &ov, "disable:clean");
}

#[test]
fn mixed_disable_clean_duplicate_term_row_contradiction_replay_sound() {
    let spec = oracle::SmallMilp {
        name: "contract_mixed".to_owned(),
        columns: vec![
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 3,
                kind: problem::column::Integrality::Continuous,
            },
        ],
        rows: vec![
            oracle::RowSpec {
                terms: vec![(0, 1)],
                range: domain::Range::AtMost(0),
            },
            oracle::RowSpec {
                terms: vec![(0, -2), (0, 3)],
                range: domain::Range::Equal(1),
            },
        ],
        indicators: vec![oracle::IndicatorSpec {
            literal: 0,
            active_on: problem::constraint::ActiveOn::One,
            mode: problem::constraint::IndicatorMode::If,
            terms: vec![(1, -1)],
            range: domain::Range::AtLeast(1),
        }],
        cardinalities: vec![oracle::CardinalitySpec {
            vars: vec![0, 1],
            sense: problem::constraint::CardinalitySense::AtMost,
            rhs: 1,
        }],
        objectives: vec![oracle::ObjectiveSpec {
            sense: problem::objective::Sense::Minimize,
            terms: Vec::new(),
            offset: 0,
            hold: oracle::HoldSpec::Exact,
        }],
        ties: Vec::new(),
    };
    let prob = spec.to_problem().expect("valid mixed spec");
    let mut ov = ablation::AblationOverrides::default();
    ov.disable(ablation::ComponentId::Presolve(
        ablation::PresolveRuleId::Clean,
    ));
    assert_mixed_replay_and_ablation(&prob, &ov, "mixed:disable:clean");
    assert_mixed_replay_and_ablation(&prob, &ablation::AblationOverrides::default(), "mixed:full");
}

#[test]
fn pure_int_iff_indicator_and_cardinalities_replay_sound() {
    let spec = oracle::SmallMilp {
        name: "contract_pure_int".to_owned(),
        columns: vec![
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            };
            3
        ],
        rows: vec![oracle::RowSpec {
            terms: vec![(0, -1)],
            range: domain::Range::AtLeast(0),
        }],
        indicators: vec![oracle::IndicatorSpec {
            literal: 2,
            active_on: problem::constraint::ActiveOn::One,
            mode: problem::constraint::IndicatorMode::Iff,
            terms: vec![(1, -2)],
            range: domain::Range::AtLeast(0),
        }],
        cardinalities: vec![
            oracle::CardinalitySpec {
                vars: vec![1, 2],
                sense: problem::constraint::CardinalitySense::Equal,
                rhs: 1,
            },
            oracle::CardinalitySpec {
                vars: vec![0, 2],
                sense: problem::constraint::CardinalitySense::AtLeast,
                rhs: 0,
            },
        ],
        objectives: vec![oracle::ObjectiveSpec {
            sense: problem::objective::Sense::Minimize,
            terms: Vec::new(),
            offset: 0,
            hold: oracle::HoldSpec::Exact,
        }],
        ties: Vec::new(),
    };
    let prob = spec.to_problem().expect("valid pure int spec");
    assert_pure_int_contract(
        &prob,
        &spec,
        &ablation::AblationOverrides::default(),
        "full",
    );
}

#[test]
fn mixed_bound_substituted_fixed_column_with_unfolded_row_replays() {
    let spec = oracle::SmallMilp {
        name: "mixed_bound_subst_fixed".to_owned(),
        columns: vec![
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 3,
                kind: problem::column::Integrality::Continuous,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 3,
                kind: problem::column::Integrality::Continuous,
            },
        ],
        rows: vec![
            oracle::RowSpec {
                terms: vec![(2, 1), (4, 2)],
                range: domain::Range::AtMost(5),
            },
            oracle::RowSpec {
                terms: vec![(1, 2)],
                range: domain::Range::AtLeast(1),
            },
        ],
        indicators: vec![oracle::IndicatorSpec {
            literal: 0,
            active_on: problem::constraint::ActiveOn::Zero,
            mode: problem::constraint::IndicatorMode::If,
            terms: vec![(1, -1), (2, 1)],
            range: domain::Range::Equal(0),
        }],
        cardinalities: vec![oracle::CardinalitySpec {
            vars: vec![0, 1, 2, 3],
            sense: problem::constraint::CardinalitySense::AtMost,
            rhs: 1,
        }],
        objectives: vec![oracle::ObjectiveSpec {
            sense: problem::objective::Sense::Minimize,
            terms: Vec::new(),
            offset: 0,
            hold: oracle::HoldSpec::Exact,
        }],
        ties: Vec::new(),
    };
    let prob = spec.to_problem().expect("valid mixed spec");
    assert_mixed_replay_and_ablation(&prob, &ablation::AblationOverrides::default(), "mixed:full");
    for id in ablation::PresolveRuleId::ALL {
        let mut ov = ablation::AblationOverrides::default();
        ov.disable(ablation::ComponentId::Presolve(id));
        assert_mixed_replay_and_ablation(&prob, &ov, &format!("mixed:disable:{id}"));
    }

    // Also lock down direct replay of a BoundSubstituted record on a fixed column, which needs the
    // logged fold of its companion linear row.
    let mut records = vec![
        record::Record::ColumnFixed {
            column: problem::column::Id::new(1),
            value: 1,
            fixing: record::Fixing::SingletonRow,
            witness: Some(problem::constraint::Id::new(1)),
        },
        record::Record::RowRemoved {
            row: problem::constraint::Id::new(1),
        },
        record::Record::ColumnFixed {
            column: problem::column::Id::new(0),
            value: 0,
            fixing: record::Fixing::IndicatorOrCardinality,
            witness: Some(problem::constraint::Id::new(3)),
        },
        record::Record::ColumnFixed {
            column: problem::column::Id::new(2),
            value: 0,
            fixing: record::Fixing::IndicatorOrCardinality,
            witness: Some(problem::constraint::Id::new(3)),
        },
        record::Record::ColumnFixed {
            column: problem::column::Id::new(3),
            value: 0,
            fixing: record::Fixing::IndicatorOrCardinality,
            witness: Some(problem::constraint::Id::new(3)),
        },
        record::Record::CardinalityReduced {
            constraint: problem::constraint::Id::new(3),
        },
        record::Record::ColumnFixed {
            column: problem::column::Id::new(5),
            value: 0,
            fixing: record::Fixing::Dual,
            witness: None,
        },
        record::Record::IndicatorReduced {
            constraint: problem::constraint::Id::new(2),
        },
        record::Record::RowFolded {
            row: record::RowRef::Original(problem::constraint::Id::new(0)),
        },
        record::Record::BoundSubstituted {
            column: problem::column::Id::new(2),
            row: problem::constraint::Id::new(2),
        },
    ];
    let contradiction = record::Contradiction::Row {
        row: record::RowRef::Original(problem::constraint::Id::new(2)),
        least: 0,
        most: 0,
    };
    let mut rclk = test_clock();
    let rep = replay::verify_replay(&prob, &records, Some(&contradiction), &mut rclk)
        .expect("logged fold of the companion row lets BoundSubstituted replay");
    assert!(rep.contradiction_confirmed);
    records.remove(8);
    assert_eq!(
        replay::verify_replay(&prob, &records, Some(&contradiction), &mut rclk),
        Err(replay::ReplayError::InvalidRecord { index: 8 })
    );
}

#[test]
fn mixed_complementary_pairing_checks_column_bounds_against_branch_implications() {
    let spec = oracle::SmallMilp {
        name: "mixed_pairing_domain_conflict".to_owned(),
        columns: vec![
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 3,
                kind: problem::column::Integrality::Continuous,
            },
        ],
        rows: vec![
            oracle::RowSpec {
                terms: vec![(0, -1)],
                range: domain::Range::AtMost(0),
            },
            oracle::RowSpec {
                terms: vec![(0, 1)],
                range: domain::Range::AtMost(0),
            },
            oracle::RowSpec {
                terms: vec![(2, 1), (1, 1), (0, 1)],
                range: domain::Range::AtMost(1),
            },
        ],
        indicators: vec![oracle::IndicatorSpec {
            literal: 0,
            active_on: problem::constraint::ActiveOn::Zero,
            mode: problem::constraint::IndicatorMode::If,
            terms: vec![(2, -1), (1, 1)],
            range: domain::Range::Equal(2),
        }],
        cardinalities: vec![oracle::CardinalitySpec {
            vars: vec![0, 1, 2],
            sense: problem::constraint::CardinalitySense::AtMost,
            rhs: 1,
        }],
        objectives: vec![oracle::ObjectiveSpec {
            sense: problem::objective::Sense::Minimize,
            terms: Vec::new(),
            offset: 0,
            hold: oracle::HoldSpec::Exact,
        }],
        ties: Vec::new(),
    };
    let prob = spec.to_problem().expect("valid mixed spec");
    assert_mixed_replay_and_ablation(&prob, &ablation::AblationOverrides::default(), "mixed:full");
    for id in ablation::PresolveRuleId::ALL {
        let mut ov = ablation::AblationOverrides::default();
        ov.disable(ablation::ComponentId::Presolve(id));
        assert_mixed_replay_and_ablation(&prob, &ov, &format!("mixed:disable:{id}"));
    }
}

#[test]
fn mixed_clique_contradiction_replay_folds_fixed_terms_after_scaled_substitution() {
    let spec = oracle::SmallMilp {
        name: "mixed_clique_scaled_subst".to_owned(),
        columns: vec![
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: problem::column::Integrality::Integer,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 3,
                kind: problem::column::Integrality::Continuous,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 3,
                kind: problem::column::Integrality::Continuous,
            },
        ],
        rows: vec![oracle::RowSpec {
            terms: vec![(0, 2), (2, 3), (4, 3)],
            range: domain::Range::Equal(2),
        }],
        indicators: vec![oracle::IndicatorSpec {
            literal: 2,
            active_on: problem::constraint::ActiveOn::Zero,
            mode: problem::constraint::IndicatorMode::If,
            terms: vec![(1, 2), (4, -2)],
            range: domain::Range::AtLeast(3),
        }],
        cardinalities: vec![oracle::CardinalitySpec {
            vars: vec![0, 1, 2],
            sense: problem::constraint::CardinalitySense::AtMost,
            rhs: 1,
        }],
        objectives: vec![oracle::ObjectiveSpec {
            sense: problem::objective::Sense::Minimize,
            terms: Vec::new(),
            offset: 0,
            hold: oracle::HoldSpec::Exact,
        }],
        ties: Vec::new(),
    };
    let prob = spec.to_problem().expect("valid mixed spec");
    assert_mixed_replay_and_ablation(&prob, &ablation::AblationOverrides::default(), "mixed:full");
    for id in ablation::PresolveRuleId::ALL {
        let mut ov = ablation::AblationOverrides::default();
        ov.disable(ablation::ComponentId::Presolve(id));
        assert_mixed_replay_and_ablation(&prob, &ov, &format!("mixed:disable:{id}"));
    }
}

pub(super) fn small_spec(
    columns: &[(i64, i64, problem::column::Integrality)],
    rows: Vec<(Vec<(usize, i64)>, domain::Range)>,
    indicators: Vec<oracle::IndicatorSpec>,
    cardinalities: Vec<(Vec<usize>, problem::constraint::CardinalitySense, u32)>,
    objective: Vec<(usize, i64)>,
) -> oracle::SmallMilp {
    oracle::SmallMilp {
        name: "replay_regression".to_owned(),
        columns: columns
            .iter()
            .map(|&(lower, upper, kind)| oracle::ColumnSpec { lower, upper, kind })
            .collect(),
        rows: rows
            .into_iter()
            .map(|(terms, range)| oracle::RowSpec { terms, range })
            .collect(),
        indicators,
        cardinalities: cardinalities
            .into_iter()
            .map(|(vars, sense, rhs)| oracle::CardinalitySpec { vars, sense, rhs })
            .collect(),
        objectives: vec![oracle::ObjectiveSpec {
            sense: problem::objective::Sense::Minimize,
            terms: objective,
            offset: 0,
            hold: oracle::HoldSpec::Exact,
        }],
        ties: Vec::new(),
    }
}

const BIN: (i64, i64, problem::column::Integrality) = (0, 1, problem::column::Integrality::Integer);

fn without_rule(id: ablation::PresolveRuleId) -> ablation::AblationOverrides {
    let mut ov = ablation::AblationOverrides::default();
    ov.disable(ablation::ComponentId::Presolve(id));
    ov
}

#[test]
fn row_merge_replay_folds_only_terms_outside_the_common_support() {
    // `x0` is folded before the merge, `x1 = x2 = 0` only after it: folding all three empties
    // both rows.
    let spec = small_spec(
        &[(0, 2, problem::column::Integrality::Integer), BIN, BIN],
        vec![
            (vec![(1, -1), (2, 1), (0, 3)], domain::Range::AtLeast(6)),
            (vec![(2, -2), (0, 1), (1, 2)], domain::Range::Equal(2)),
        ],
        vec![
            oracle::IndicatorSpec {
                literal: 1,
                active_on: problem::constraint::ActiveOn::Zero,
                mode: problem::constraint::IndicatorMode::Iff,
                terms: vec![(2, 1)],
                range: domain::Range::AtMost(1),
            },
            oracle::IndicatorSpec {
                literal: 1,
                active_on: problem::constraint::ActiveOn::Zero,
                mode: problem::constraint::IndicatorMode::If,
                terms: vec![(0, -1)],
                range: domain::Range::AtMost(0),
            },
        ],
        Vec::new(),
        Vec::new(),
    );
    let prob = spec.to_problem().expect("valid spec");
    assert_pure_int_contract(
        &prob,
        &spec,
        &ablation::AblationOverrides::default(),
        "full",
    );
}

#[test]
fn row_merge_replay_keeps_fixed_common_term_for_scaled_substitution() {
    // The kept row still carries the fixed `x0` when `3*x2 = 3 - x0` is substituted; folding it
    // during the merge would reduce the recorded denominator from 3 to 1.
    let spec = small_spec(
        &[BIN, BIN, (0, 3, problem::column::Integrality::Continuous)],
        vec![
            (vec![(0, 1), (2, 3)], domain::Range::Equal(3)),
            (vec![(1, 2), (1, 2)], domain::Range::AtMost(0)),
            (vec![(0, 1), (2, 3), (1, 1)], domain::Range::AtMost(3)),
        ],
        vec![oracle::IndicatorSpec {
            literal: 0,
            active_on: problem::constraint::ActiveOn::One,
            mode: problem::constraint::IndicatorMode::If,
            terms: vec![(1, -1)],
            range: domain::Range::AtLeast(1),
        }],
        vec![(vec![0, 1], problem::constraint::CardinalitySense::AtMost, 1)],
        vec![(1, 1), (2, 3)],
    );
    let prob = spec.to_problem().expect("valid spec");
    assert_mixed_replay_and_ablation(&prob, &ablation::AblationOverrides::default(), "full");
}

#[test]
fn synthetic_row_merge_replay_folds_only_terms_outside_the_common_support() {
    let spec = small_spec(
        &[BIN; 4],
        vec![(vec![(0, 3), (2, 3), (3, 3)], domain::Range::AtLeast(4))],
        vec![oracle::IndicatorSpec {
            literal: 2,
            active_on: problem::constraint::ActiveOn::Zero,
            mode: problem::constraint::IndicatorMode::Iff,
            terms: vec![(0, 2)],
            range: domain::Range::Equal(1),
        }],
        vec![(vec![2, 3], problem::constraint::CardinalitySense::AtMost, 1)],
        Vec::new(),
    );
    let prob = spec.to_problem().expect("valid spec");
    assert_pure_int_contract(
        &prob,
        &spec,
        &without_rule(ablation::PresolveRuleId::Probing),
        "disable:probing",
    );
}

#[test]
fn clique_row_contradiction_replays_past_synthetic_equivalence_rows() {
    // The equivalence rows logged by the contradicting clique pass add cliques that weaken the
    // row's activity bound when cliques are extracted again after them.
    let spec = small_spec(
        &[BIN; 3],
        vec![
            (vec![(2, 3)], domain::Range::AtLeast(2)),
            (vec![(0, 3), (1, 3), (2, 3)], domain::Range::Equal(0)),
        ],
        vec![oracle::IndicatorSpec {
            literal: 0,
            active_on: problem::constraint::ActiveOn::Zero,
            mode: problem::constraint::IndicatorMode::If,
            terms: vec![(1, 2), (2, -1)],
            range: domain::Range::Equal(2),
        }],
        vec![
            (vec![1, 2], problem::constraint::CardinalitySense::Equal, 1),
            (vec![0, 1], problem::constraint::CardinalitySense::Equal, 1),
        ],
        vec![(0, 1), (1, 4), (2, 3)],
    );
    let prob = spec.to_problem().expect("valid spec");
    assert_pure_int_contract(
        &prob,
        &spec,
        &without_rule(ablation::PresolveRuleId::Clean),
        "disable:clean",
    );
}

#[test]
fn clique_row_contradiction_replays_past_implication_fixings() {
    // The pass fixes clique members before contradicting on the clique that contained them, so
    // the clique no longer exists afterwards even without the synthetic rows.
    let spec = small_spec(
        &[BIN; 6],
        vec![
            (vec![(0, 1), (1, 1), (3, 3)], domain::Range::Equal(1)),
            (vec![(0, -1), (4, 3), (5, -2)], domain::Range::Equal(1)),
            (vec![(0, 1), (4, -2), (5, 1)], domain::Range::Equal(0)),
        ],
        Vec::new(),
        vec![(
            vec![0, 1, 5],
            problem::constraint::CardinalitySense::Equal,
            1,
        )],
        Vec::new(),
    );
    let prob = spec.to_problem().expect("valid spec");
    assert_pure_int_contract(
        &prob,
        &spec,
        &without_rule(ablation::PresolveRuleId::Clean),
        "disable:clean",
    );
}

#[test]
fn clique_column_contradiction_replays_past_implication_fixings() {
    let spec = small_spec(
        &[BIN; 6],
        vec![
            (vec![(0, 1), (2, 1)], domain::Range::AtMost(0)),
            (vec![(3, 3), (5, 3)], domain::Range::Equal(4)),
        ],
        Vec::new(),
        vec![(
            vec![0, 1, 5],
            problem::constraint::CardinalitySense::Equal,
            1,
        )],
        Vec::new(),
    );
    let prob = spec.to_problem().expect("valid spec");
    assert_pure_int_contract(
        &prob,
        &spec,
        &solo_ablation(ablation::PresolveRuleId::Clique),
        "solo:clique",
    );
}

#[test]
fn coefficient_tightening_replays_when_both_row_sides_became_redundant() {
    // The upper side is dropped while only it is redundant; fixing `x1` later makes the lower
    // side redundant too, so replay must consider dropping either side.
    let spec = small_spec(
        &[BIN, BIN, (0, 3, problem::column::Integrality::Continuous)],
        vec![(vec![(1, -1), (0, -2), (2, -1)], domain::Range::Equal(-2))],
        vec![oracle::IndicatorSpec {
            literal: 1,
            active_on: problem::constraint::ActiveOn::One,
            mode: problem::constraint::IndicatorMode::If,
            terms: vec![(0, 1)],
            range: domain::Range::AtLeast(1),
        }],
        vec![(vec![0, 1], problem::constraint::CardinalitySense::AtMost, 1)],
        Vec::new(),
    );
    let prob = spec.to_problem().expect("valid spec");
    assert_mixed_replay_and_ablation(
        &prob,
        &without_rule(ablation::PresolveRuleId::Clean),
        "disable:clean",
    );
}

#[test]
fn forged_witnesses_after_clique_records_are_rejected_on_a_feasible_model() {
    let spec = small_spec(
        &[BIN; 3],
        vec![(vec![(0, 1), (1, 1), (2, 1)], domain::Range::AtMost(2))],
        Vec::new(),
        vec![
            (vec![0, 1], problem::constraint::CardinalitySense::Equal, 1),
            (vec![1, 2], problem::constraint::CardinalitySense::Equal, 1),
        ],
        Vec::new(),
    );
    let prob = spec.to_problem().expect("valid spec");
    let mut clk = test_clock();
    let out = crate::Presolve::run_with_ablation(
        &prob,
        policy::PresolvePolicy::default(),
        space::Acceptance::Every,
        None,
        None,
        &solo_ablation(ablation::PresolveRuleId::Clique),
        &mut clk,
    )
    .expect("presolve");
    let record::Outcome::Reduced(red) = out else {
        panic!("expected equivalences to be logged, got {out:?}");
    };
    assert!(
        matches!(
            red.records.last(),
            Some(record::Record::BinaryEquivalent { .. })
        ),
        "log must end in clique records: {:?}",
        red.records
    );
    let rows = (0..3).map(|id| record::Contradiction::Row {
        row: record::RowRef::Original(problem::constraint::Id::new(id)),
        least: 3,
        most: 6,
    });
    let columns = (0..3).map(|id| record::Contradiction::Column {
        column: problem::column::Id::new(id),
        row: None,
    });
    for forged in rows.chain(columns) {
        let mut rclk = test_clock();
        assert_eq!(
            replay::verify_replay(&prob, &red.records, Some(&forged), &mut rclk),
            Err(replay::ReplayError::UnconfirmedContradiction(
                forged.clone()
            ))
        );
    }
}
