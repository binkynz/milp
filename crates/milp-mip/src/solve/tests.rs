//! Unit tests for single-level and multi-level solve coordination.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use milp_core::clock;
use milp_core::domain;
use milp_core::exec;
use milp_core::model::{builder, column, level, problem, row, tie};
use milp_core::row_origin;
use milp_core::space::{node as space_node, point, validity};
use milp_core::{raw, scale};
use milp_cuts::{cut, pool, scheduler as cut_scheduler};
use milp_exact::number;
use milp_lp::{basis, node as lp_node, structure};
use milp_presolve::postsolve;

use crate::config;
use crate::config::types;
use crate::metrics;
use crate::node::{candidate, conflict, pseudocost, reduced_costs, state, store, worker};
use crate::primal::dive;
use crate::schedule::{self, heuristics, restart};
use crate::solve::{self, barrier, holds, level_state, node_tasks};
#[cfg(feature = "vipr")]
use crate::vipr;

#[test]
fn hold_table_enforces_drop_cascade_and_no_stale_cut_leakage() {
    let mut table = holds::HoldTable::new(3, 2);
    let l0 = level::Id::new(0);
    let l1 = level::Id::new(1);
    let l2 = level::Id::new(2);

    // Exact hold requires Optimal.
    assert!(
        table
            .install_hold(
                0,
                level::Rule::Exact,
                holds::LevelStatus::Feasible,
                holds::Combination::Max,
                &[
                    (
                        Some(number::Rational::from(3)),
                        holds::Participation::Taking
                    ),
                    (Some(number::Rational::from(9)), holds::Participation::Idle),
                ],
                None,
            )
            .is_err()
    );

    // Max combination holds both components at max over Taking components (3).
    let r0 = table
        .install_hold(
            0,
            level::Rule::Exact,
            holds::LevelStatus::Optimal,
            holds::Combination::Max,
            &[
                (
                    Some(number::Rational::from(3)),
                    holds::Participation::Taking,
                ),
                (Some(number::Rational::from(9)), holds::Participation::Idle),
            ],
            None,
        )
        .unwrap();
    assert_eq!(r0.kind, holds::HoldKind::Exact);
    assert_eq!(
        r0.limits,
        vec![number::Rational::from(3), number::Rational::from(3)]
    );

    table
        .install_hold(
            1,
            level::Rule::Absolute { amount: 2 },
            holds::LevelStatus::Feasible,
            holds::Combination::Sum,
            &[
                (
                    Some(number::Rational::from(4)),
                    holds::Participation::Taking,
                ),
                (
                    Some(number::Rational::from(5)),
                    holds::Participation::Taking,
                ),
            ],
            None,
        )
        .unwrap();

    let after_0 = level::View::new(l0, level::Position::Earlier).after();
    let after_1 = level::View::new(l1, level::Position::Earlier).after();
    assert!(table.is_valid_at(after_0, l2, None));
    assert!(table.is_valid_at(after_1, l2, None));

    // Dropping hold 0 cascades Drop to hold 1 and invalidates both After(0) and After(1).
    table.drop_hold(0, 2);
    assert!(!table.is_valid_at(after_0, l2, None));
    assert!(!table.is_valid_at(after_1, l2, None));

    // BasisSnapshot handoff rejects stale After(0) validity fail-closed, while preserving
    // CrossoverSnapshot unconditionally.
    let mut handoff = holds::WarmStartHandoff::new();
    handoff.capture(None, after_0, None);
    let (b, _) = handoff.for_level(&table, l2);
    assert!(b.is_none());
    let _ = (validity::Region::Global, space_node::Lineage::default());
}

#[test]
fn lex_orchestrator_solves_two_level_mip_with_exact_hold() {
    // min x + y s.t. x + y >= 1 (x, y binary), then min y (unique opt: x=1, y=0).
    let mut b = builder::Builder::new();
    let x = b.add_column(column::Column::binary().unwrap()).unwrap();
    let y = b.add_column(column::Column::binary().unwrap()).unwrap();
    b.add_row(row::Row::at_least(
        vec![(x, 1), (y, 1)],
        1,
        row::Origin::Model(row::Tag::new(0)),
    ))
    .unwrap();
    let obj0 = b.objective(vec![(x, 1), (y, 1)]).unwrap();
    let obj1 = b.objective(vec![(y, 1)]).unwrap();
    b.level(level::Level::new(
        obj0,
        0,
        Some(1),
        level::Rule::Exact,
        None,
        level::Position::Earlier,
    ))
    .unwrap();
    b.level(level::Level::new(
        obj1,
        0,
        Some(1),
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    let problem = Arc::new(b.build());

    let cfg = config::EngineConfig::default();
    let outcome = solve::LexOrchestrator::new()
        .solve(problem, &cfg, &solve::SolveOptions::new())
        .unwrap();
    assert_eq!(outcome.levels.level_values.len(), 2);
    assert_eq!(
        outcome.levels.level_values.first(),
        Some(&number::Rational::from(1))
    );
    assert_eq!(
        outcome.levels.level_values.get(1),
        Some(&number::Rational::from(0))
    );
}

#[test]
fn restart_root_accounts_for_represolve_clock_delta() {
    let mut b = builder::Builder::new();
    let x = b.add_column(column::Column::binary().unwrap()).unwrap();
    let y = b.add_column(column::Column::binary().unwrap()).unwrap();
    b.add_row(row::Row::at_least(
        vec![(x, 1), (y, 1)],
        1,
        row::Origin::Model(row::Tag::new(0)),
    ))
    .unwrap();
    b.add_row(row::Row::at_most(
        vec![(x, 2), (y, 3)],
        4,
        row::Origin::Model(row::Tag::new(1)),
    ))
    .unwrap();
    let obj = b.objective(vec![(x, 1), (y, 2)]).unwrap();
    b.level(level::Level::new(
        obj,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    let prob = Arc::new(b.build());
    let l0 = level::Id::new(0);
    let ctx = state::LevelContext::new(
        Arc::clone(&prob),
        prob,
        Arc::new(postsolve::Postsolve::identity()),
        &structure::Structure::new(),
        l0,
        Vec::new(),
    );
    let cfg = config::EngineConfig::default();
    let mut shared = state::SharedState::new(ctx.problems.problem.columns().len(), &cfg);
    shared
        .tree
        .global_fixings
        .push(reduced_costs::GlobalFixing {
            column: x,
            side: domain::Side::Lower,
            value: 1,
            validity: ctx.problems.problem.validity(),
        });

    let out = restart::execute_restart(
        types::RestartScope::RestartRoot,
        &cfg,
        &ctx,
        &mut shared,
        None,
        None,
    );
    match out {
        restart::RestartOutcome::Restarted {
            presolve_raw,
            clock_delta,
            ..
        }
        | restart::RestartOutcome::ProvenInfeasible {
            presolve_raw,
            clock_delta,
        } => {
            assert!(presolve_raw > 0);
            assert_eq!(clock_delta.raw_units(), presolve_raw);
        }
    }
}

#[test]
fn hold_table_enforces_exact_rational_limits_without_i128_loss() {
    let huge = number::Rational::from(1_i128 << 80) * number::Rational::from(1_i128 << 80);
    let frac = number::Rational::new(1, 2).unwrap();
    let val = huge.clone() + frac;

    let mut table = holds::HoldTable::new(2, 1);
    let rec = table
        .install_hold(
            0,
            level::Rule::Exact,
            holds::LevelStatus::Optimal,
            holds::Combination::Sum,
            &[(Some(val.clone()), holds::Participation::Taking)],
            None,
        )
        .unwrap();
    assert_eq!(rec.limits.first(), Some(&val));

    let exact_pairs = table.active_exact_holds_for_component(0, 1);
    assert_eq!(exact_pairs.len(), 1);
    assert_eq!(exact_pairs.first().map(|(_, limit)| limit), Some(&val));

    // Negative exact overflow below i128::MIN preserves exact rational held limit.
    let mut neg_table = holds::HoldTable::new(2, 1);
    let neg_val = -huge.clone() - number::Rational::from(5);
    let neg_rec = neg_table
        .install_hold(
            0,
            level::Rule::Absolute { amount: 2 },
            holds::LevelStatus::Optimal,
            holds::Combination::Sum,
            &[(Some(neg_val.clone()), holds::Participation::Taking)],
            None,
        )
        .unwrap();
    let expected_limit = neg_val + number::Rational::from(2);
    assert_eq!(neg_rec.limits.first(), Some(&expected_limit));
    let neg_pairs = neg_table.active_exact_holds_for_component(0, 1);
    assert_eq!(
        neg_pairs.first().map(|(_, limit)| limit),
        Some(&expected_limit)
    );

    // BigRational fallback on Tolerance also avoids integer flooring past i128.
    let mut tol_table = holds::HoldTable::new(2, 1);
    let tol_val = huge + number::Rational::new(1, 3).unwrap();
    let tol_rec = tol_table
        .install_hold(
            0,
            level::Rule::Tolerance {
                numerator: 1,
                denominator: 10,
            },
            holds::LevelStatus::Optimal,
            holds::Combination::Sum,
            &[(Some(tol_val.clone()), holds::Participation::Taking)],
            None,
        )
        .unwrap();
    let expected_tol = tol_val.clone() + tol_val * number::Rational::new(1, 10).unwrap();
    assert_eq!(tol_rec.limits.first(), Some(&expected_tol));
}

#[test]
fn apply_exact_holds_tightens_fractional_limit_onto_grid() {
    let mut b = builder::Builder::new();
    let x = b
        .add_column(column::Column::new(
            domain::Bounds::new(0, 10).unwrap(),
            column::Integrality::Integer,
        ))
        .unwrap();
    let hold_row = b
        .row_domain(
            vec![(x, 2)],
            domain::Range::AtMost(20),
            row::Origin::Model(row::Tag::new(0)),
        )
        .unwrap();
    let obj0 = b.objective(vec![(x, 2)]).unwrap();
    let l0 = b
        .level(level::Level::new(
            obj0,
            1,
            Some(2),
            level::Rule::Exact,
            Some(hold_row),
            level::Position::Earlier,
        ))
        .unwrap();
    let obj1 = b.objective(vec![(x, 1)]).unwrap();
    b.level(level::Level::new(
        obj1,
        0,
        Some(1),
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    let prob = b.build();

    // Limit = 15/2 = 7.5 with grid = 2 and offset = 1.
    // Largest grid point <= 7.5 is floor(7.5 / 2) * 2 = 6; RHS on 2*x is 6 - 1 = 5.
    // Note: without grid-floor tightening, ceil(7.5) - 1 = 7 would allow 2*x <= 7.
    let lowered =
        holds::apply_exact_holds_to_problem(&prob, &[(l0, number::Rational::new(15, 2).unwrap())])
            .unwrap();
    assert_eq!(lowered.rows().len(), prob.rows().len());
    let updated = lowered.rows().get(hold_row).unwrap();
    assert_eq!(updated.bounds(), (None, Some(5)));
}

#[test]
fn apply_exact_holds_checks_coeff_rhs_and_clipped_activity_limits_without_ceil_fallback() {
    let build_cont = |lo: i64, hi: i64, coeff: i64, offset: i128| {
        let mut b = builder::Builder::new();
        let x = b
            .add_column(column::Column::new(
                domain::Bounds::new(lo, hi).unwrap(),
                column::Integrality::Continuous,
            ))
            .unwrap();
        let obj0 = b.objective(vec![(x, coeff)]).unwrap();
        let l0 = b
            .level(level::Level::new(
                obj0,
                offset,
                None,
                level::Rule::Exact,
                None,
                level::Position::Earlier,
            ))
            .unwrap();
        let obj1 = b.objective(vec![(x, 1)]).unwrap();
        b.level(level::Level::new(
            obj1,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        (b.build(), l0)
    };

    // 1. Coefficient limit exceeded: coeff = 2^45, limit = 1/4 => q*coeff = 2^47 > COEFFICIENT_LIMIT.
    let (prob_coeff, l0_coeff) = build_cont(0, 10, 1_i64 << 45, 0);
    assert_eq!(
        holds::apply_exact_holds_to_problem(
            &prob_coeff,
            &[(l0_coeff, number::Rational::new(1, 4).unwrap())],
        ),
        Err(holds::HoldError::Overflow)
    );

    // 2. RHS limit exceeded: offset = 2^52, limit = 1/4 => p - q*offset = 1 - 2^54 < -BOUND_LIMIT.
    let (prob_rhs, l0_rhs) = build_cont(0, 10, 1, 1_i128 << 52);
    assert_eq!(
        holds::apply_exact_holds_to_problem(
            &prob_rhs,
            &[(l0_rhs, number::Rational::new(1, 4).unwrap())],
        ),
        Err(holds::HoldError::Overflow)
    );

    // 3. Clipped finite activity exceeded: x in [-2^52, 2^52], coeff = 1, limit = 1/4 =>
    //    act_lower = -2^54 < -BOUND_LIMIT.
    let (prob_act, l0_act) = build_cont(-(1_i64 << 52), 1_i64 << 52, 1, 0);
    assert_eq!(
        holds::apply_exact_holds_to_problem(
            &prob_act,
            &[(l0_act, number::Rational::new(1, 4).unwrap())],
        ),
        Err(holds::HoldError::Overflow)
    );

    // 4. Valid scaled fractional row: x in [0, 10], coeff = 1, limit = 7/2 => 2*x <= 7.
    let (prob_ok, l0_ok) = build_cont(0, 10, 1, 0);
    let lowered_ok = holds::apply_exact_holds_to_problem(
        &prob_ok,
        &[(l0_ok, number::Rational::new(7, 2).unwrap())],
    )
    .unwrap();
    let added = lowered_ok.rows().iter().last().unwrap().1;
    assert_eq!(added.bounds(), (None, Some(7)));
    assert_eq!(added.terms().first().map(|&(_, c)| c), Some(2));
}

#[test]
fn absolute_ratio_rule_lowers_on_integer_grid_and_continuous_grid_levels() {
    let quarter = level::Rule::AbsoluteRatio {
        numerator: 1,
        denominator: 4,
    };

    // Integer-grid level: grid = 2, offset = 1, achieved value = 3 (2*x + 1 = 3 at x = 1).
    // Installing AbsoluteRatio(1/4) records 13/4, then lowering tightens to largest grid point <= 13/4:
    // floor((13/4) / 2) * 2 = 2, so row 2*x <= 2 - 1 = 1.
    let mut b_int = builder::Builder::new();
    let x_int = b_int
        .add_column(column::Column::new(
            domain::Bounds::new(0, 10).unwrap(),
            column::Integrality::Integer,
        ))
        .unwrap();
    let hold_row = b_int
        .row_domain(
            vec![(x_int, 2)],
            domain::Range::AtMost(20),
            row::Origin::Model(row::Tag::new(0)),
        )
        .unwrap();
    let int_obj0 = b_int.objective(vec![(x_int, 2)]).unwrap();
    let int_l0 = b_int
        .level(level::Level::new(
            int_obj0,
            1,
            Some(2),
            quarter,
            Some(hold_row),
            level::Position::Earlier,
        ))
        .unwrap();
    let int_obj1 = b_int.objective(vec![(x_int, 1)]).unwrap();
    b_int
        .level(level::Level::new(
            int_obj1,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
    let int_prob = b_int.build();

    let mut int_table = holds::HoldTable::new(2, 1);
    let int_rec = int_table
        .install_hold(
            0,
            quarter,
            holds::LevelStatus::Optimal,
            holds::Combination::Sum,
            &[(
                Some(number::Rational::from(3)),
                holds::Participation::Taking,
            )],
            None,
        )
        .unwrap();
    assert_eq!(int_rec.kind, holds::HoldKind::Relative);
    assert_eq!(
        int_rec.limits.first(),
        Some(&number::Rational::new(13, 4).unwrap())
    );
    let int_lowered = holds::apply_exact_holds_to_problem(
        &int_prob,
        &int_table.active_exact_holds_for_component(0, 1),
    )
    .unwrap();
    assert_eq!(
        int_lowered.rows().get(hold_row).unwrap().bounds(),
        (None, Some(1))
    );

    // Continuous-grid level (grid = None): offset = 1, achieved value = 3/2.
    // Installing AbsoluteRatio(1/4) records 7/4, lowering scales row (4 * 1)*x <= 7 - 4*1 = 3.
    let mut b_cont = builder::Builder::new();
    let x_cont = b_cont
        .add_column(column::Column::new(
            domain::Bounds::new(0, 10).unwrap(),
            column::Integrality::Continuous,
        ))
        .unwrap();
    let cont_obj0 = b_cont.objective(vec![(x_cont, 1)]).unwrap();
    let _cont_l0 = b_cont
        .level(level::Level::new(
            cont_obj0,
            1,
            None,
            quarter,
            None,
            level::Position::Earlier,
        ))
        .unwrap();
    let cont_obj1 = b_cont.objective(vec![(x_cont, -1)]).unwrap();
    b_cont
        .level(level::Level::new(
            cont_obj1,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
    let cont_prob = b_cont.build();

    let mut cont_table = holds::HoldTable::new(2, 1);
    let cont_rec = cont_table
        .install_hold(
            0,
            quarter,
            holds::LevelStatus::Optimal,
            holds::Combination::Sum,
            &[(
                Some(number::Rational::new(3, 2).unwrap()),
                holds::Participation::Taking,
            )],
            None,
        )
        .unwrap();
    assert_eq!(cont_rec.kind, holds::HoldKind::Relative);
    assert_eq!(
        cont_rec.limits.first(),
        Some(&number::Rational::new(7, 4).unwrap())
    );
    let cont_lowered = holds::apply_exact_holds_to_problem(
        &cont_prob,
        &cont_table.active_exact_holds_for_component(0, 1),
    )
    .unwrap();
    let added = cont_lowered.rows().iter().last().unwrap().1;
    assert_eq!(added.bounds(), (None, Some(3)));
    assert_eq!(added.terms(), &[(x_cont, 4)]);
    let _ = int_l0;
}

#[test]
fn lex_orchestrator_objective_rescale_invariance_across_sigma_constant_and_sense() {
    use milp_exact::decimal;

    let build_raw_pair = |sense: raw::RawSense, sigma: i64, constant: i64| {
        let dec = |v: i64| decimal::Decimal::integer(v);
        let raw_cols = vec![
            raw::RawColumn::new(
                "x",
                raw::RawVarKind::Integer,
                raw::RawBounds::new(Some(dec(0)), Some(dec(1))),
            ),
            raw::RawColumn::new(
                "c",
                raw::RawVarKind::Continuous,
                raw::RawBounds::new(Some(dec(0)), Some(dec(5))),
            ),
        ];
        // L0: sense (10*x + c + constant), L1: minimize (10*x + c).
        let raw_objs = vec![
            raw::RawObjective::new("l0", sense, vec![(0, dec(10)), (1, dec(1))], dec(constant)),
            raw::RawObjective::minimize("l1", vec![(0, dec(10)), (1, dec(1))]),
        ];
        let raw_model =
            Arc::new(raw::RawModel::new("invariance", raw_cols, Vec::new(), raw_objs).unwrap());

        let sign = match sense {
            raw::RawSense::Minimize => 1_i64,
            raw::RawSense::Maximize => -1_i64,
        };
        let mut b = builder::Builder::new();
        let x = b.add_column(column::Column::binary().unwrap()).unwrap();
        let c = b
            .add_column(column::Column::new(
                domain::Bounds::new(0, 5).unwrap(),
                column::Integrality::Continuous,
            ))
            .unwrap();
        let obj0 = b
            .objective(vec![(x, 10 * sign * sigma), (c, sign * sigma)])
            .unwrap();
        let obj1 = b.objective(vec![(x, 10), (c, 1)]).unwrap();
        b.level(level::Level::new(
            obj0,
            0,
            None,
            level::Rule::Tolerance {
                numerator: 1,
                denominator: 10,
            },
            None,
            level::Position::Earlier,
        ))
        .unwrap();
        b.level(level::Level::new(
            obj1,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = Arc::new(b.build());
        let rescale = Arc::new(scale::Rescale::new(
            vec![number::Rational::one(), number::Rational::one()],
            vec![
                scale::ObjectiveRescale::new(
                    sense,
                    number::Rational::from(sigma),
                    number::Rational::from(constant),
                ),
                scale::ObjectiveRescale::new(
                    raw::RawSense::Minimize,
                    number::Rational::one(),
                    number::Rational::zero(),
                ),
            ],
        ));

        (problem, raw_model, rescale)
    };

    let cfg = config::EngineConfig::default();

    // Maximize 10*x + c + 5 (opt z0 = 20, 10% tol = 2 -> hold z0 >= 18 -> L1 min = 13).
    // Compare sigma = 1 vs sigma = 100: unscaled L0 and L1 optima must match identically.
    let (p_max_1, rm_max_1, rs_max_1) = build_raw_pair(raw::RawSense::Maximize, 1, 5);
    let (p_max_100, rm_max_100, rs_max_100) = build_raw_pair(raw::RawSense::Maximize, 100, 5);
    let out_max_1 = solve::LexOrchestrator::new()
        .solve(
            p_max_1,
            &cfg,
            &solve::SolveOptions::new().with_raw(rm_max_1, Arc::clone(&rs_max_1)),
        )
        .unwrap();
    let out_max_100 = solve::LexOrchestrator::new()
        .solve(
            p_max_100,
            &cfg,
            &solve::SolveOptions::new().with_raw(rm_max_100, Arc::clone(&rs_max_100)),
        )
        .unwrap();
    assert_eq!(out_max_1.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(out_max_100.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(
        rs_max_1
            .unscale_objective(0, out_max_1.levels.level_values.first().unwrap())
            .unwrap(),
        number::Rational::from(18)
    );
    assert_eq!(
        rs_max_100
            .unscale_objective(0, out_max_100.levels.level_values.first().unwrap())
            .unwrap(),
        number::Rational::from(18)
    );
    assert_eq!(
        out_max_1.levels.level_values.get(1),
        Some(&number::Rational::from(13))
    );
    assert_eq!(
        out_max_100.levels.level_values.get(1),
        Some(&number::Rational::from(13))
    );

    // Minimize 10*x + c + 15 (opt z0 = 15, 10% tol = 3/2 -> hold z0 <= 33/2)
    // vs sigma = 100: unscaled optima must match identically.
    let (p_min_1, rm_min_1, rs_min_1) = build_raw_pair(raw::RawSense::Minimize, 1, 15);
    let (p_min_100, rm_min_100, rs_min_100) = build_raw_pair(raw::RawSense::Minimize, 100, 15);
    let out_min_1 = solve::LexOrchestrator::new()
        .solve(
            p_min_1,
            &cfg,
            &solve::SolveOptions::new().with_raw(rm_min_1, Arc::clone(&rs_min_1)),
        )
        .unwrap();
    let out_min_100 = solve::LexOrchestrator::new()
        .solve(
            p_min_100,
            &cfg,
            &solve::SolveOptions::new().with_raw(rm_min_100, Arc::clone(&rs_min_100)),
        )
        .unwrap();
    assert_eq!(
        rs_min_1
            .unscale_objective(0, out_min_1.levels.level_values.first().unwrap())
            .unwrap(),
        rs_min_100
            .unscale_objective(0, out_min_100.levels.level_values.first().unwrap())
            .unwrap()
    );
}

#[cfg(feature = "vipr")]
#[test]
fn budget_capped_vipr_emission_reports_budget_capped_without_error() {
    let mut b = builder::Builder::new();
    let x = b.add_column(column::Column::binary().unwrap()).unwrap();
    let obj = b.objective(vec![(x, 1)]).unwrap();
    b.level(level::Level::new(
        obj,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    let problem = b.build();

    let cfg = config::EngineConfig::certified_with_cap(8);
    let mut rec = vipr::ViprRecorder::new(
        &problem,
        level::Id::new(0),
        &cfg,
        &exec::Execution::Inline,
        None,
    )
    .unwrap();
    let mut res = solve::LevelResult::new(
        solve::LevelVerdict::Unknown,
        solve::StopReason::WorkLimit,
        metrics::SearchMetrics::default(),
    );
    super::level_state::emit_vipr_into_result(&mut rec, None, None, None, &mut res).unwrap();
    assert_eq!(res.vipr_status, vipr::ViprStatus::BudgetCapped);
    assert!(res.vipr_proof.is_none());
}

fn three_var_fractional_problem() -> (Arc<problem::MipProblem>, level::Id, [column::Id; 3]) {
    let mut b = builder::Builder::new();
    let x = b.add_column(column::Column::binary().unwrap()).unwrap();
    let y = b.add_column(column::Column::binary().unwrap()).unwrap();
    let z = b.add_column(column::Column::binary().unwrap()).unwrap();
    b.add_row(row::Row::at_most(
        vec![(x, 1), (y, 1)],
        1,
        row::Origin::Model(row::Tag::new(0)),
    ))
    .unwrap();
    b.add_row(row::Row::at_most(
        vec![(y, 1), (z, 1)],
        1,
        row::Origin::Model(row::Tag::new(1)),
    ))
    .unwrap();
    b.add_row(row::Row::at_most(
        vec![(x, 1), (z, 1)],
        1,
        row::Origin::Model(row::Tag::new(2)),
    ))
    .unwrap();
    let obj = b.objective(vec![(x, -1), (y, -1), (z, -1)]).unwrap();
    let lvl = b
        .level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
    (Arc::new(b.build()), lvl, [x, y, z])
}

fn build_test_epoch_input(
    ctx: Arc<state::LevelContext>,
    cfg: Arc<config::EngineConfig>,
    pseudocosts: pseudocost::PseudocostTable,
    tasks: Vec<schedule::EpochTask>,
) -> barrier::EpochInput {
    barrier::EpochInput {
        env: barrier::EpochEnv {
            ctx,
            cfg,
            effective_workers: tasks.len().max(1),
            runtime: barrier::EpochRuntimeControls::default(),
        },
        snapshot: barrier::SearchSnapshot {
            state: barrier::EpochSharedState {
                metrics: metrics::SearchMetrics::default(),
                committed_mem_bytes: 0,
                incumbent_bound: None,
                incumbent_values: None,
            },
            tables: barrier::EpochTableSnapshot {
                pseudocosts: Arc::new(pseudocosts),
                conflict_clauses: Arc::new(conflict::ConflictClauseStore::new(0, 0)),
                clauses_rev: 0,
                global_fixings: Arc::new(Vec::new()),
                root_primals: None,
            },
            cuts: barrier::EpochCutSnapshot {
                cut_pool: Arc::new(pool::CutPool::new()),
                cut_scheduler: cut_scheduler::CutScheduler::new(0),
                shared_cuts: Arc::new(Vec::new()),
                cuts_rev: 0,
            },
            policy: barrier::EpochPolicySnapshot {
                heur_mgr: heuristics::HeuristicManager::new(),
                dive_strategy: dive::DiveStrategy::Fractional,
                #[cfg(feature = "vipr")]
                vipr_snapshot: None,
            },
        },
        plan: barrier::EpochDispatchPlan {
            tasks,
            allow_shallow_sb: schedule::ShallowSbDirective::Eligible,
            effective_node_cuts: 0,
        },
    }
}

#[test]
fn strong_branch_probe_task_stops_when_probing_work_budget_expires() {
    let (prob, lvl, _cols) = three_var_fractional_problem();
    let ctx = Arc::new(state::LevelContext::new(
        Arc::clone(&prob),
        Arc::clone(&prob),
        Arc::new(postsolve::Postsolve::identity()),
        &structure::Structure::new(),
        lvl,
        Vec::new(),
    ));
    let mut cfg = config::EngineConfig::default();
    cfg.search.branch.probing.budget.work = types::PositiveWork::new(1).unwrap();
    let cfg = Arc::new(cfg);

    let mut ws = worker::WorkerState::new(&ctx, clock::WorkerId::MAIN, 0, &cfg).unwrap();
    let out = ws
        .relaxation
        .node_lp
        .solve_with_cancel(
            lp_node::NodeSolveRequest::default(),
            &mut ws.runtime.clock,
            None,
        )
        .unwrap();
    let parent_obj = match out {
        lp_node::NodeOutcome::Optimal {
            objective_approx, ..
        } => objective_approx,
        other => panic!("expected root LP optimal, got {other:?}"),
    };
    let parent_basis = ws
        .relaxation
        .node_lp
        .save_basis(basis::WeightRetention::Keep);
    let cands = {
        let iter = ws.relaxation.node_lp.iterate().unwrap();
        ws.policies
            .branch_scheduler
            .collect_candidates(&prob, &iter, &ws.relaxation.trail)
    };
    assert_eq!(cands.len(), 3);

    let pc = pseudocost::PseudocostTable::new(prob.columns().len());
    let budget = ws
        .policies
        .branch_scheduler
        .budget_for_depth(&cfg.search.branch, 0, 0, 0, 16_384);
    let input = build_test_epoch_input(
        Arc::clone(&ctx),
        Arc::clone(&cfg),
        pc,
        vec![schedule::EpochTask::StrongBranchProbe {
            context: schedule::ProbeTaskContext {
                lineage: space_node::Lineage::default(),
                deltas: Vec::new(),
                depth: 0,
                parent_basis,
                parent_obj,
            },
            candidates: cands,
            budget,
        }],
    );

    let slot = Arc::new(Mutex::new(barrier::WorkerSlot::new(ws)));
    let res =
        barrier::execute_worker_task(clock::WorkerId::MAIN, &input, &[Arc::clone(&slot)]).unwrap();
    assert_eq!(res.side.probe_results.len(), 1);
    assert_eq!(slot.lock().unwrap().state.runtime.clock.frame_depth(), 0);
}

#[test]
fn single_candidate_shallow_sb_branches_inline_without_pausing() {
    let (prob, lvl, [_, y, z]) = three_var_fractional_problem();
    let ctx = Arc::new(state::LevelContext::new(
        Arc::clone(&prob),
        Arc::clone(&prob),
        Arc::new(postsolve::Postsolve::identity()),
        &structure::Structure::new(),
        lvl,
        Vec::new(),
    ));
    let cfg = Arc::new(config::EngineConfig::default());

    let mut pc = pseudocost::PseudocostTable::new(prob.columns().len());
    let rel = cfg.search.branch.reliability.get();
    for col in [y, z] {
        for _ in 0..rel {
            pc.observe(col, pseudocost::BranchDirection::Down, 0.5, 0.25);
            pc.observe(col, pseudocost::BranchDirection::Up, 0.5, 0.25);
        }
    }

    let node_id = store::NodeId::new(clock::WorkerId::MAIN, 1);
    let node = store::NodeRecord::new(
        node_id,
        None,
        f64::NEG_INFINITY,
        0,
        0,
        space_node::Lineage::default(),
        Vec::new(),
    );
    let options = schedule::NodeTaskOptions {
        shallow_sb: schedule::ShallowSbDirective::Eligible,
        ..schedule::NodeTaskOptions::default()
    };
    let input = build_test_epoch_input(
        Arc::clone(&ctx),
        Arc::clone(&cfg),
        pc,
        vec![
            schedule::EpochTask::ProcessNode { node, options },
            schedule::EpochTask::Idle,
        ],
    );

    let ws = worker::WorkerState::new(&ctx, clock::WorkerId::MAIN, 0, &cfg).unwrap();
    let slot = Arc::new(Mutex::new(barrier::WorkerSlot::new(ws)));
    let res = barrier::execute_worker_task(clock::WorkerId::MAIN, &input, &[slot]).unwrap();

    assert!(res.output.nodes.paused_task.is_none());
    assert!(res.side.pending_sb.is_none());
    assert_eq!(res.output.nodes.completed, vec![node_id]);
    assert_eq!(res.output.nodes.spawned.len(), 2);
}

#[test]
fn parallel_local_subtree_separates_tree_cuts_on_descendants_when_budget_allows() {
    // 4-variable knapsack: 2x0 + 2x1 + 2x2 + 2x3 <= 5, min -(x0 + x1 + x2 + x3).
    let mut b = builder::Builder::new();
    let x0 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let x1 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let x2 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let x3 = b.add_column(column::Column::binary().unwrap()).unwrap();
    b.add_row(row::Row::at_most(
        vec![(x0, 2), (x1, 2), (x2, 2), (x3, 2)],
        5,
        row::Origin::Model(row::Tag::new(0)),
    ))
    .unwrap();
    let obj = b
        .objective(vec![(x0, -1), (x1, -1), (x2, -1), (x3, -1)])
        .unwrap();
    let lvl = b
        .level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
    let prob = Arc::new(b.build());
    let ctx = Arc::new(state::LevelContext::new(
        Arc::clone(&prob),
        Arc::clone(&prob),
        Arc::new(postsolve::Postsolve::identity()),
        &structure::Structure::new(),
        lvl,
        Vec::new(),
    ));
    let mut cfg = config::EngineConfig::default();
    cfg.relaxation.cuts.schedule.node_min_processed = types::NodeCount::new(1).unwrap();
    let cfg = Arc::new(cfg);

    let root_id = store::NodeId::new(clock::WorkerId::MAIN, 1);
    let root_node = store::NodeRecord::new(
        root_id,
        None,
        f64::NEG_INFINITY,
        0,
        0,
        space_node::Lineage::default(),
        Vec::new(),
    );
    let options = schedule::NodeTaskOptions {
        tree_cuts: schedule::TreeCutDirective::Skip,
        shallow_sb: schedule::ShallowSbDirective::Disabled,
        ..schedule::NodeTaskOptions::default()
    };
    let mut input = build_test_epoch_input(
        Arc::clone(&ctx),
        Arc::clone(&cfg),
        pseudocost::PseudocostTable::new(prob.columns().len()),
        vec![
            schedule::EpochTask::ProcessNode {
                node: root_node,
                options,
            },
            schedule::EpochTask::Idle,
        ],
    );
    input.snapshot.state.incumbent_bound = Some(number::Rational::from(0));
    input.plan.effective_node_cuts = schedule::effective_cut_families(
        &cfg.relaxation.cuts,
        &prob,
        &ctx.problems.structure,
        schedule::CutScope::Node,
    );

    let ws = worker::WorkerState::new(&ctx, clock::WorkerId::MAIN, 0, &cfg).unwrap();
    let slot = Arc::new(Mutex::new(barrier::WorkerSlot::new(ws)));
    let res = barrier::execute_worker_task(clock::WorkerId::MAIN, &input, &[slot]).unwrap();

    assert!(
        res.output.metrics.tree.processed > 1,
        "expected process_parallel_local_subtree to process descendant nodes"
    );
    assert!(
        res.output
            .metrics
            .work
            .phase_raw
            .get(metrics::Phase::TreeCuts.index())
            .copied()
            .unwrap_or(0)
            > 0
            || res.output.metrics.cuts.generated > 0,
        "expected tree cut separation on local_nodes_run > 0 once node_min_processed is met"
    );
}

#[test]
fn subtree_cut_cleanup_deactivates_sibling_cuts_and_sync_retains_existing_pool_refs() {
    let (prob, lvl, [x, y, _]) = three_var_fractional_problem();
    let ctx = Arc::new(state::LevelContext::new(
        Arc::clone(&prob),
        Arc::clone(&prob),
        Arc::new(postsolve::Postsolve::identity()),
        &structure::Structure::new(),
        lvl,
        Vec::new(),
    ));
    let cfg = Arc::new(config::EngineConfig::default());

    let mut cut_pool = pool::CutPool::new();
    let global_cut = cut::Cut::new(
        vec![(x, 1)],
        1,
        cut::SeparatorSlot::Mir,
        cut::CutProof::combined(
            prob.validity(),
            cut::CombinedProof::new(Vec::new(), Vec::new(), 1, cut::RoundMode::Exact),
        ),
    )
    .unwrap();
    let global_rref = cut_pool.commit_cut(global_cut.clone(), None, 0).unwrap();

    let n_left = space_node::NodeId::new(0, 1);
    let n_right = space_node::NodeId::new(0, 2);
    let n_left_child = space_node::NodeId::new(0, 3);
    let lin_left = space_node::Lineage::root(n_left);
    let lin_right = space_node::Lineage::root(n_right);
    let lin_left_child = lin_left.child(n_left_child);
    let local_rref = row_origin::RowRef::Local(row_origin::LocalRef::new(0));
    let local_validity = validity::Validity::below(n_left);

    let ws = worker::WorkerState::new(&ctx, clock::WorkerId::MAIN, 0, &cfg).unwrap();
    let mut slot = barrier::WorkerSlot::new(ws);
    slot.state
        .relaxation
        .node_lp
        .append_cut(
            global_cut.terms(),
            global_cut.upper(),
            global_cut.validity(),
            global_rref,
        )
        .unwrap();
    slot.state
        .relaxation
        .node_lp
        .append_cut(&[(y, 1)], 1, local_validity, local_rref)
        .unwrap();

    let mut deactivated_batch_cuts = BTreeMap::new();
    super::node_tasks::sync_subtree_node_cuts(
        &mut slot.state.relaxation.node_lp,
        lvl,
        &lin_right,
        &mut deactivated_batch_cuts,
    );
    assert_eq!(
        slot.state.relaxation.node_lp.is_cut_deactivated(local_rref),
        Some(true),
        "subtree cut below left sibling must deactivate before solving right sibling"
    );
    assert_eq!(
        slot.state
            .relaxation
            .node_lp
            .is_cut_deactivated(global_rref),
        Some(false)
    );

    super::node_tasks::sync_subtree_node_cuts(
        &mut slot.state.relaxation.node_lp,
        lvl,
        &lin_left_child,
        &mut deactivated_batch_cuts,
    );
    assert_eq!(
        slot.state.relaxation.node_lp.is_cut_deactivated(local_rref),
        Some(false),
        "previously deactivated batch cut must reactivate on left descendant"
    );

    // Only newly minted LocalRef (not existing global PoolRef) is tracked for end-of-epoch forgetting.
    let applied_cut_refs = vec![global_rref, local_rref];
    for rref in applied_cut_refs {
        let is_local_only = match rref {
            row_origin::RowRef::Local(_) => true,
            row_origin::RowRef::Pool(pref) => cut_pool.get(pref).is_none(),
            row_origin::RowRef::Conflict(_) | _ => false,
        };
        if is_local_only {
            slot.cuts.local_cut_refs.insert(rref);
        }
    }
    super::node_tasks::sync_worker_cuts(
        &mut slot,
        lvl,
        &[(global_rref, global_cut)],
        1,
        &lin_right,
    )
    .unwrap();
    assert_eq!(
        slot.state.relaxation.node_lp.is_cut_deactivated(local_rref),
        None,
        "newly minted local cut must be forgotten across epochs"
    );
    assert_eq!(
        slot.state
            .relaxation
            .node_lp
            .is_cut_deactivated(global_rref),
        Some(false),
        "existing global PoolRef must remain active in node_lp without forgetting"
    );
}

#[test]
fn sync_worker_cuts_keeps_parked_and_evicted_globals_inactive() {
    let (prob, lvl, [x, _, _]) = three_var_fractional_problem();
    let ctx = Arc::new(state::LevelContext::new(
        Arc::clone(&prob),
        Arc::clone(&prob),
        Arc::new(postsolve::Postsolve::identity()),
        &structure::Structure::new(),
        lvl,
        Vec::new(),
    ));
    let cfg = Arc::new(config::EngineConfig::default());

    let mut cut_pool = pool::CutPool::new();
    let global_cut = cut::Cut::new(
        vec![(x, 1)],
        1,
        cut::SeparatorSlot::Mir,
        cut::CutProof::combined(
            prob.validity(),
            cut::CombinedProof::new(Vec::new(), Vec::new(), 1, cut::RoundMode::Exact),
        ),
    )
    .unwrap();
    let global_rref = cut_pool.commit_cut(global_cut.clone(), None, 0).unwrap();

    let n_left = space_node::NodeId::new(0, 1);
    let lin_left = space_node::Lineage::root(n_left);
    let ws = worker::WorkerState::new(&ctx, clock::WorkerId::MAIN, 0, &cfg).unwrap();
    let mut slot = barrier::WorkerSlot::new(ws);
    slot.state
        .relaxation
        .node_lp
        .append_cut(
            global_cut.terms(),
            global_cut.upper(),
            global_cut.validity(),
            global_rref,
        )
        .unwrap();

    // Simulate worker aging/parking the global cut in its LP and marking it locally deactivated.
    slot.state
        .relaxation
        .node_lp
        .deactivate_cuts(&[global_rref])
        .unwrap();
    slot.cuts.locally_deactivated_globals.push(global_rref);

    // Even while still present in `shared_cuts` across a new `cuts_rev`, it stays inactive.
    super::node_tasks::sync_worker_cuts(
        &mut slot,
        lvl,
        &[(global_rref, global_cut.clone())],
        1,
        &lin_left,
    )
    .unwrap();
    assert_eq!(
        slot.state
            .relaxation
            .node_lp
            .is_cut_deactivated(global_rref),
        Some(true),
        "locally parked global cut must remain deactivated even if still in shared_cuts"
    );
    assert_eq!(slot.cuts.locally_deactivated_globals, vec![global_rref]);

    // Once coordinator drops the cut from `shared_cuts` and bumps `cuts_rev`, local tracking clears.
    super::node_tasks::sync_worker_cuts(&mut slot, lvl, &[], 2, &lin_left).unwrap();
    assert!(
        slot.cuts.locally_deactivated_globals.is_empty(),
        "stale local parking marker must clear once coordinator drops the cut from shared_cuts"
    );

    // Later coordinator re-offer in `shared_cuts` reactivates the global cut cleanly.
    super::node_tasks::sync_worker_cuts(&mut slot, lvl, &[(global_rref, global_cut)], 3, &lin_left)
        .unwrap();
    assert_eq!(
        slot.state
            .relaxation
            .node_lp
            .is_cut_deactivated(global_rref),
        Some(false),
        "re-offered global cut must reactivate after coordinator re-adds it"
    );
}

fn two_level_knapsack_with_incumbent(
    level0_rule: level::Rule,
) -> (
    Arc<problem::MipProblem>,
    level::Id,
    level::Id,
    state::IncumbentState,
) {
    let mut b = builder::Builder::new();
    let weights = [
        7_i64, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 33, 35, 37, 39, 41, 43, 45,
    ];
    let profits = [
        11_i64, 14, 17, 19, 23, 25, 29, 31, 35, 37, 41, 43, 47, 49, 53, 55, 59, 61, 65, 67,
    ];
    let vars: Vec<column::Id> = (0..weights.len())
        .map(|_| b.add_column(column::Column::binary().unwrap()).unwrap())
        .collect();
    b.add_row(row::Row::at_most(
        vars.iter().copied().zip(weights).collect(),
        173,
        row::Origin::Model(row::Tag::new(0)),
    ))
    .unwrap();
    let obj0 = b
        .objective(
            vars.iter()
                .copied()
                .zip(profits)
                .map(|(c, p)| (c, -p))
                .collect(),
        )
        .unwrap();
    let x0 = *vars.first().unwrap();
    let obj1 = b.objective(vec![(x0, 1)]).unwrap();
    let l0 = b
        .level(level::Level::new(
            obj0,
            0,
            None,
            level0_rule,
            None,
            level::Position::Earlier,
        ))
        .unwrap();
    let l1 = b
        .level(level::Level::new(
            obj1,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
    let problem = Arc::new(b.build());

    let mut clock = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let evaluator = candidate::CandidateEvaluator::new();
    let zeros = vec![0_i64; problem.columns().len()];
    let acc = match evaluator.evaluate_original(
        &problem,
        l0,
        candidate::CandidatePoint::OriginalIntegral(point::Point::new(zeros)),
        &mut clock,
        None,
    ) {
        candidate::EvaluationOutcome::Accepted { candidate, .. } => candidate,
        other => panic!("expected zero incumbent to be accepted, got {other:?}"),
    };
    let inc = state::IncumbentState::from_accepted(&problem, acc);

    (problem, l0, l1, inc)
}

#[test]
fn lex_unsettled_exact_policy_stops_by_default_and_advances_only_on_drop_hold() {
    let (problem, l0, l1, inc) = two_level_knapsack_with_incumbent(level::Rule::Exact);
    let cfg = config::EngineConfig::default().with_work_limit(Some(100_000));

    let stop_opts = solve::SolveOptions::new()
        .with_initial_incumbent(inc.clone())
        .with_level_override(l0, holds::LevelOptions::new().with_work_limit(Some(1)));
    let stop_out = solve::LexOrchestrator::new()
        .solve(Arc::clone(&problem), &cfg, &stop_opts)
        .unwrap();
    assert_eq!(stop_out.status.verdict, solve::LevelVerdict::Feasible);
    assert_eq!(stop_out.status.stop_reason, solve::StopReason::WorkLimit);
    assert_eq!(stop_out.levels.records.len(), 1);
    let stop_r0 = stop_out.levels.records.first().unwrap();
    assert_eq!(stop_r0.status.level, l0);
    assert_eq!(stop_r0.status.hold_kind, holds::HoldKind::None);
    assert_eq!(stop_r0.status.stop_reason, solve::StopReason::WorkLimit);

    let drop_opts = solve::SolveOptions::new()
        .with_initial_incumbent(inc)
        .with_level_override(
            l0,
            holds::LevelOptions::new()
                .with_work_limit(Some(1))
                .with_unsettled_exact(holds::UnsettledExactPolicy::DropHold),
        );
    let drop_out = solve::LexOrchestrator::new()
        .solve(problem, &cfg, &drop_opts)
        .unwrap();
    assert_eq!(drop_out.status.verdict, solve::LevelVerdict::Feasible);
    assert_eq!(drop_out.status.stop_reason, solve::StopReason::WorkLimit);
    assert_eq!(drop_out.levels.records.len(), 2);
    let drop_r0 = drop_out.levels.records.first().unwrap();
    let drop_r1 = drop_out.levels.records.get(1).unwrap();
    assert_eq!(drop_r0.status.level, l0);
    assert_eq!(drop_r0.status.hold_kind, holds::HoldKind::Drop);
    assert_eq!(drop_r0.status.stop_reason, solve::StopReason::WorkLimit);
    assert_eq!(drop_r1.status.level, l1);
    assert_eq!(drop_r1.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(drop_r1.status.hold_kind, holds::HoldKind::None);
    assert_eq!(drop_r1.status.stop_reason, solve::StopReason::Completed);
}

#[test]
fn lex_unsettled_relative_hold_followed_by_optimal_last_level_preserves_work_limit_stop() {
    let (problem, l0, l1, inc) =
        two_level_knapsack_with_incumbent(level::Rule::Absolute { amount: 5 });
    let cfg = config::EngineConfig::default().with_work_limit(Some(100_000));
    let opts = solve::SolveOptions::new()
        .with_initial_incumbent(inc)
        .with_level_override(l0, holds::LevelOptions::new().with_work_limit(Some(1)));

    let outcome = solve::LexOrchestrator::new()
        .solve(problem, &cfg, &opts)
        .unwrap();
    assert_eq!(outcome.status.verdict, solve::LevelVerdict::Feasible);
    assert_eq!(outcome.status.stop_reason, solve::StopReason::WorkLimit);
    assert_eq!(outcome.levels.records.len(), 2);
    let r0 = outcome.levels.records.first().unwrap();
    let r1 = outcome.levels.records.get(1).unwrap();
    assert_eq!(r0.status.level, l0);
    assert_eq!(r0.status.verdict, solve::LevelVerdict::Feasible);
    assert_eq!(r0.status.hold_kind, holds::HoldKind::Relative);
    assert_eq!(r0.status.stop_reason, solve::StopReason::WorkLimit);
    assert_eq!(r1.status.level, l1);
    assert_eq!(r1.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(r1.status.hold_kind, holds::HoldKind::None);
    assert_eq!(r1.status.stop_reason, solve::StopReason::Completed);
}

#[test]
fn lex_global_work_limit_clamps_level_override_and_blocks_unsettled_advance() {
    let (problem, l0, l1, inc) = two_level_knapsack_with_incumbent(level::Rule::Exact);

    // Level 0 override has a larger limit than global budget: global budget wins and blocks DropHold advance.
    let tight_global_cfg = config::EngineConfig::default().with_work_limit(Some(1));
    let wide_l0_opts = solve::SolveOptions::new()
        .with_initial_incumbent(inc.clone())
        .with_level_override(
            l0,
            holds::LevelOptions::new()
                .with_work_limit(Some(50_000))
                .with_unsettled_exact(holds::UnsettledExactPolicy::DropHold),
        );
    let clamped_out = solve::LexOrchestrator::new()
        .solve(Arc::clone(&problem), &tight_global_cfg, &wide_l0_opts)
        .unwrap();
    assert_eq!(clamped_out.status.verdict, solve::LevelVerdict::Feasible);
    assert_eq!(clamped_out.status.stop_reason, solve::StopReason::WorkLimit);
    assert_eq!(clamped_out.levels.records.len(), 1);
    assert_eq!(
        clamped_out.levels.records.first().unwrap().status.hold_kind,
        holds::HoldKind::None
    );

    // When level 0 settles Optimal and level 1 has an Unlimited (u64::MAX) override, global budget
    // still clamps level 1 to remaining global work.
    let mut easy_then_hard = builder::Builder::new();
    let weights = [
        7_i64, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 33, 35, 37, 39, 41, 43, 45,
    ];
    let profits = [
        11_i64, 14, 17, 19, 23, 25, 29, 31, 35, 37, 41, 43, 47, 49, 53, 55, 59, 61, 65, 67,
    ];
    let vars: Vec<column::Id> = (0..weights.len())
        .map(|_| {
            easy_then_hard
                .add_column(column::Column::binary().unwrap())
                .unwrap()
        })
        .collect();
    easy_then_hard
        .add_row(row::Row::at_most(
            vars.iter().copied().zip(weights).collect(),
            173,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
    let y0 = *vars.first().unwrap();
    let easy_obj0 = easy_then_hard.objective(vec![(y0, 1)]).unwrap();
    let hard_obj1 = easy_then_hard
        .objective(
            vars.iter()
                .copied()
                .zip(profits)
                .map(|(c, p)| (c, -p))
                .collect(),
        )
        .unwrap();
    let easy_l0 = easy_then_hard
        .level(level::Level::new(
            easy_obj0,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Earlier,
        ))
        .unwrap();
    let hard_l1 = easy_then_hard
        .level(level::Level::new(
            hard_obj1,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
    let easy_hard_prob = Arc::new(easy_then_hard.build());

    let l0_only_out = solve::LexOrchestrator::new()
        .solve(
            Arc::clone(&easy_hard_prob),
            &config::EngineConfig::default(),
            &solve::SolveOptions::new()
                .with_level_override(hard_l1, holds::LevelOptions::new().with_work_limit(Some(1))),
        )
        .unwrap();
    let l0_work = l0_only_out
        .levels
        .records
        .first()
        .unwrap()
        .metrics
        .total_raw();
    let global_cap = l0_work.saturating_add(5);
    let unlimited_l1_opts = solve::SolveOptions::new().with_level_override(
        hard_l1,
        holds::LevelOptions::new().with_work_limit(Some(u64::MAX)),
    );
    let clamped_l1_out = solve::LexOrchestrator::new()
        .solve(
            easy_hard_prob,
            &config::EngineConfig::default().with_work_limit(Some(global_cap)),
            &unlimited_l1_opts,
        )
        .unwrap();
    assert_eq!(
        clamped_l1_out.status.stop_reason,
        solve::StopReason::WorkLimit
    );
    assert_eq!(clamped_l1_out.levels.records.len(), 2);
    assert_eq!(
        clamped_l1_out.levels.records.first().unwrap().status.level,
        easy_l0
    );
    assert_eq!(
        clamped_l1_out
            .levels
            .records
            .first()
            .unwrap()
            .status
            .hold_kind,
        holds::HoldKind::Exact
    );
    assert_eq!(
        clamped_l1_out.levels.records.get(1).unwrap().status.level,
        hard_l1
    );
    assert_eq!(
        clamped_l1_out
            .levels
            .records
            .get(1)
            .unwrap()
            .status
            .stop_reason,
        solve::StopReason::WorkLimit
    );
    let _ = (l1, inc);
}

#[test]
fn single_worker_tree_cuts_ignore_epoch_slice_and_advance_cut_scheduler() {
    let (prob, lvl, [x, y, z]) = three_var_fractional_problem();
    let ctx = Arc::new(state::LevelContext::new(
        Arc::clone(&prob),
        Arc::clone(&prob),
        Arc::new(postsolve::Postsolve::identity()),
        &structure::Structure::new(),
        lvl,
        Vec::new(),
    ));
    let mut cfg = config::EngineConfig::default();
    cfg.relaxation.cuts.schedule.node_min_processed = types::NodeCount::new(0).unwrap();
    cfg.control.work.slice.epoch_slice = types::PositiveWork::new(1).unwrap();
    let cfg = Arc::new(cfg);

    let mut shared_state = state::SharedState::new(prob.columns().len(), &cfg);
    let mut cache = level_state::SharedArcCache::new(&shared_state);
    cache.refresh_cuts(&shared_state, lvl);

    let root_node = store::NodeRecord::new(
        store::NodeId::ROOT,
        None,
        f64::NEG_INFINITY,
        0,
        0,
        space_node::Lineage::default(),
        Vec::new(),
    );
    let ws = worker::WorkerState::new(&ctx, clock::WorkerId::MAIN, 0, &cfg).unwrap();
    let mut slot = barrier::WorkerSlot::new(ws);

    let options = schedule::NodeTaskOptions {
        tree_cuts: schedule::TreeCutDirective::Separate,
        shallow_sb: schedule::ShallowSbDirective::Disabled,
        ..schedule::NodeTaskOptions::default()
    };
    let effective_node_cuts = schedule::effective_cut_families(
        &cfg.relaxation.cuts,
        &prob,
        &ctx.problems.structure,
        schedule::CutScope::Node,
    );
    let view = barrier::NodeEpochView {
        env: barrier::EpochEnvView {
            ctx: &ctx,
            cfg: &cfg,
            cancel: None,
            single_work_remaining: None,
            concurrency: barrier::EpochConcurrency::Inline,
        },
        snapshot: barrier::EpochSnapshotView {
            committed_mem_bytes: 0,
            metrics: &shared_state.metrics,
            incumbent_bound: None,
            incumbent_values: None,
            pseudocosts: &shared_state.tree.pseudocosts,
            conflict_clauses: &shared_state.cuts.conflict_clauses,
            clauses_rev: cache.learning.clauses_rev,
            global_fixings: &shared_state.tree.global_fixings,
            root_primals: None,
        },
        cuts: barrier::EpochCutView {
            pool: &cache.cuts.cut_pool,
            cut_scheduler: &shared_state.cuts.cut_scheduler,
            shared: &cache.cuts.shared_cuts,
            rev: cache.cuts.cuts_rev,
            effective_node_cuts,
        },
        policy: barrier::EpochPolicyView {
            allow_shallow_sb: schedule::ShallowSbDirective::Disabled,
            heur_mgr: &heuristics::HeuristicManager::new(),
            dive_strategy: dive::DiveStrategy::Fractional,
            #[cfg(feature = "vipr")]
            vipr_snapshot: None,
        },
    };
    let res = node_tasks::process_node_in_epoch(&mut slot, root_node, options, &view).unwrap();
    shared_state.commit_epoch_barrier(vec![res.output], &ctx, &cfg);
    let stats = shared_state.cuts.cut_scheduler.epoch_stats();
    assert!(
        stats.total_generated >= 1 && stats.total_applied >= 1,
        "single-worker node must run tree cuts despite epoch_slice=1 and advance cut_scheduler: {stats:?}"
    );
    let _ = (x, y, z);
}

#[test]
fn root_dual_polish_closes_non_dyadic_mixed_problem_at_root() {
    let mut b = builder::Builder::new();
    let x0 = b
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    let x1 = b
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    let z = b.add_column(column::Column::binary().unwrap()).unwrap();
    b.add_row(row::Row::at_most(
        vec![(x0, 4), (x1, 3), (z, -1)],
        6,
        row::Origin::Model(row::Tag::new(0)),
    ))
    .unwrap();
    b.add_row(row::Row::at_most(
        vec![(x0, 3), (x1, 4), (z, -1)],
        6,
        row::Origin::Model(row::Tag::new(1)),
    ))
    .unwrap();
    let obj = b.objective(vec![(x0, -150), (x1, -159), (z, 10)]).unwrap();
    b.level(level::Level::new(
        obj,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    let prob = Arc::new(b.build());

    let mut cfg = config::EngineConfig::default();
    cfg.relaxation.presolve.enabled = types::FeatureSwitch::Off;
    let outcome = solve::solve(prob, &cfg).unwrap();
    assert_eq!(outcome.verdict(), solve::LevelVerdict::Optimal);
    let inc = outcome.incumbent().expect("optimal incumbent expected");
    assert_eq!(inc.candidate.active_value, number::Rational::from(-299));
    assert_eq!(
        outcome.levels.dual_bounds.first().and_then(Option::as_ref),
        Some(&number::Rational::from(-299))
    );
    assert_eq!(outcome.metrics.tree.nodes.processed, 0);
}

#[test]
fn barrier_inline_node_resets_stale_heur_delta_between_nodes() {
    let (prob, lvl, [x, y, z]) = three_var_fractional_problem();
    let ctx = Arc::new(state::LevelContext::new(
        Arc::clone(&prob),
        Arc::clone(&prob),
        Arc::new(postsolve::Postsolve::identity()),
        &structure::Structure::new(),
        lvl,
        Vec::new(),
    ));
    let cfg = Arc::new(config::EngineConfig::default());

    let shared_state = state::SharedState::new(prob.columns().len(), &cfg);
    let mut cache = level_state::SharedArcCache::new(&shared_state);
    cache.refresh_cuts(&shared_state, lvl);

    let mut runner = barrier::BarrierRunner::new(
        exec::Execution::Inline,
        exec::SolveId::new(1),
        &ctx,
        0,
        &cfg,
    )
    .unwrap();
    if let Some(slot_arc) = runner.slots.first() {
        let mut slot = slot_arc.lock().unwrap();
        if let Some(l) = slot
            .heur_delta
            .ledgers
            .get_mut(heuristics::HeuristicId::Diving.index())
        {
            l.record_in_stage(
                heuristics::ExecutionStage::Tree,
                12_345,
                100,
                heuristics::HeuristicOutcome::NoProgress,
            );
        }
    }

    let root_node = store::NodeRecord::new(
        store::NodeId::ROOT,
        None,
        f64::NEG_INFINITY,
        0,
        0,
        space_node::Lineage::default(),
        Vec::new(),
    );
    let view = barrier::NodeEpochView {
        env: barrier::EpochEnvView {
            ctx: &ctx,
            cfg: &cfg,
            cancel: None,
            single_work_remaining: None,
            concurrency: barrier::EpochConcurrency::Inline,
        },
        snapshot: barrier::EpochSnapshotView {
            committed_mem_bytes: 0,
            metrics: &shared_state.metrics,
            incumbent_bound: None,
            incumbent_values: None,
            pseudocosts: &shared_state.tree.pseudocosts,
            conflict_clauses: &shared_state.cuts.conflict_clauses,
            clauses_rev: cache.learning.clauses_rev,
            global_fixings: &shared_state.tree.global_fixings,
            root_primals: None,
        },
        cuts: barrier::EpochCutView {
            pool: &cache.cuts.cut_pool,
            cut_scheduler: &shared_state.cuts.cut_scheduler,
            shared: &cache.cuts.shared_cuts,
            rev: cache.cuts.cuts_rev,
            effective_node_cuts: 0,
        },
        policy: barrier::EpochPolicyView {
            allow_shallow_sb: schedule::ShallowSbDirective::Disabled,
            heur_mgr: &heuristics::HeuristicManager::new(),
            dive_strategy: dive::DiveStrategy::Fractional,
            #[cfg(feature = "vipr")]
            vipr_snapshot: None,
        },
    };
    let out = runner
        .run_inline_node(&view, root_node, schedule::NodeTaskOptions::default())
        .unwrap();
    let diving = out
        .heuristics
        .heur_delta
        .ledgers
        .get(heuristics::HeuristicId::Diving.index())
        .expect("diving ledger present");
    assert_eq!(diving.counts.tree_calls, 0);
    assert_eq!(diving.work.tree_work_raw, 0);
    let _ = (x, y, z, &mut runner);
}

#[test]
fn two_worker_root_dispatch_runs_all_roles_without_overshoot_and_cutoff_saves_primals() {
    let mut b = builder::Builder::new();
    let x0 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let x1 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let x2 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let x3 = b.add_column(column::Column::binary().unwrap()).unwrap();
    b.add_row(row::Row::at_least(
        vec![(x0, 2), (x1, 2), (x2, 2), (x3, 2)],
        3,
        row::Origin::Model(row::Tag::new(0)),
    ))
    .unwrap();
    let obj = b
        .objective(vec![(x0, 2), (x1, 2), (x2, 3), (x3, 4)])
        .unwrap();
    b.level(level::Level::new(
        obj,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    let problem = Arc::new(b.build());
    let (lvl, _) = problem.objectives().levels().next().unwrap();

    let mut cfg = config::EngineConfig::default().with_execution(types::ExecutionMode::Dedicated(
        types::WorkerCount::new(2).unwrap(),
    ));
    cfg.control.work.parallel_threshold = types::ParallelThreshold::AlwaysParallel;
    cfg.search.heur.pace.root_no_inc_floor = types::WorkUnits::new(65_536).unwrap();

    let ctx = Arc::new(state::LevelContext::new(
        Arc::clone(&problem),
        Arc::clone(&problem),
        Arc::new(postsolve::Postsolve::identity()),
        &structure::Structure::new(),
        lvl,
        Vec::new(),
    ));
    let mut shared_state = state::SharedState::new(problem.columns().len(), &cfg);
    shared_state.tree.node_store.push_frontier(
        store::NodeRecord::new(
            store::NodeId::ROOT,
            None,
            0.0,
            0,
            0,
            space_node::Lineage::default(),
            Vec::new(),
        ),
        &cfg.control.memory,
    );
    let mut d0 = metrics::MetricsDelta::new(clock::WorkerId::MAIN);
    d0.record_phase(metrics::Phase::RootLp, 10_000);
    d0.record_node_lp(10_000);
    shared_state.commit_epoch_barrier(Vec::new(), &ctx, &cfg);
    shared_state.metrics.merge_delta(d0);

    let cache = level_state::SharedArcCache::new(&shared_state);
    let mut st = level_state::LevelState {
        shared: level_state::SharedSearchState {
            ctx: Arc::clone(&ctx),
            state: shared_state,
            cache,
        },
        root: level_state::RootSearchState {
            primals: Some(vec![0.5, 0.5, 0.5, 0.0]),
            last_node_primals: None,
            warm: level_state::LevelRootWarm::default(),
            status: level_state::RootStatusFlags::default(),
            observers: level_state::ObserverWatermarks::default(),
        },
        scheduler: level_state::SearchSchedulerState {
            policy: schedule::PolicyState::new(),
            paused_nodes: BTreeMap::new(),
            pending_sb: None,
            generation: 0,
            nodes_at_generation_start: 0,
        },
        proof: level_state::LevelProofState {
            #[cfg(feature = "vipr")]
            recorder: None,
            #[cfg(feature = "vipr")]
            root_claim: None,
        },
    };
    let mut runner = barrier::BarrierRunner::new(
        exec::Execution::Dedicated(exec::WorkerCount::new(2).unwrap()),
        exec::SolveId::new(0),
        &ctx,
        0,
        &cfg,
    )
    .unwrap();
    {
        let slot_arc = runner.slots.first().unwrap();
        let mut slot = slot_arc.lock().unwrap();
        st.root.warm.basis = Some(
            slot.state
                .relaxation
                .node_lp
                .save_basis(basis::WeightRetention::Keep),
        );
    }

    let req = solve::SolveRequest::new(Arc::clone(&problem), lvl);
    let spec = solve::LevelSpec::from_request(
        &req,
        Arc::new(cfg),
        exec::Execution::Dedicated(exec::WorkerCount::new(2).unwrap()),
        exec::SolveId::new(0),
    );
    let mut runtime = solve::LevelRuntime {
        observer: None,
        cancel: None,
        prior_work: 0,
    };
    crate::solve::root_heuristics::run_root_heuristics(&spec, &mut st, &mut runner, &mut runtime)
        .unwrap();
    let rens_calls = st
        .scheduler
        .policy
        .heur_mgr
        .ledger(heuristics::HeuristicId::Rens)
        .counts
        .calls;
    assert!(
        rens_calls >= 1,
        "2-worker root heuristics must not drop Rens (rens_calls={rens_calls})"
    );
    let root_heur_spent = st
        .shared
        .state
        .metrics
        .phase_raw(metrics::Phase::RootHeuristics)
        .saturating_add(st.shared.state.metrics.phase_raw(metrics::Phase::SubMip));
    assert!(
        root_heur_spent
            <= cfg
                .search
                .heur
                .pace
                .root_no_inc_floor
                .get()
                .saturating_mul(2),
        "2-worker root heuristic budget must remain bounded, spent={root_heur_spent}"
    );

    // Also test pre-incumbent 2-worker dispatch directly with [LpFreeWalk, Rens] and tight cap
    // (`phase_cap = 32_768` < `2 * root_parallel_worker_floor`) to verify neither `Rens` is
    // dropped nor `phase_cap` overshot by `W`.
    let mut shared_pre = state::SharedState::new(problem.columns().len(), &cfg);
    shared_pre.tree.node_store.push_frontier(
        store::NodeRecord::new(
            store::NodeId::ROOT,
            None,
            0.0,
            0,
            0,
            space_node::Lineage::default(),
            Vec::new(),
        ),
        &cfg.control.memory,
    );
    let mut d_pre = metrics::MetricsDelta::new(clock::WorkerId::MAIN);
    d_pre.record_phase(metrics::Phase::RootLp, 10_000);
    d_pre.record_node_lp(10_000);
    shared_pre.commit_epoch_barrier(Vec::new(), &ctx, &cfg);
    shared_pre.metrics.merge_delta(d_pre);
    let cache_pre = level_state::SharedArcCache::new(&shared_pre);
    let mut st_pre = level_state::LevelState {
        shared: level_state::SharedSearchState {
            ctx: Arc::clone(&ctx),
            state: shared_pre,
            cache: cache_pre,
        },
        root: level_state::RootSearchState {
            primals: Some(vec![0.5, 0.5, 0.5, 0.0]),
            last_node_primals: None,
            warm: level_state::LevelRootWarm {
                basis: st.root.warm.basis.clone(),
                ..level_state::LevelRootWarm::default()
            },
            status: level_state::RootStatusFlags::default(),
            observers: level_state::ObserverWatermarks::default(),
        },
        scheduler: level_state::SearchSchedulerState {
            policy: schedule::PolicyState::new(),
            paused_nodes: BTreeMap::new(),
            pending_sb: None,
            generation: 0,
            nodes_at_generation_start: 0,
        },
        proof: level_state::LevelProofState {
            #[cfg(feature = "vipr")]
            recorder: None,
            #[cfg(feature = "vipr")]
            root_claim: None,
        },
    };
    let tight_plan = schedule::RootHeurPlan {
        roles: vec![
            schedule::RootHeurRole::LpFreeWalk,
            schedule::RootHeurRole::Rens,
        ],
        phase_cap: 32_768,
        stop_policy: schedule::RootHeurStopPolicy::RunAllWorkers,
        deferred_stage: schedule::DeferredRootTransition::KeepPending,
    };
    crate::solve::root_heuristics::dispatch_root_plan(
        &spec,
        &mut st_pre,
        &mut runner,
        &tight_plan,
        None,
    )
    .unwrap();
    assert!(
        st_pre
            .scheduler
            .policy
            .heur_mgr
            .ledger(heuristics::HeuristicId::Rens)
            .counts
            .calls
            >= 1,
        "2-worker pre-incumbent dispatch must run Rens alongside LpFreeWalk"
    );
    let pre_spent = st_pre
        .shared
        .state
        .metrics
        .phase_raw(metrics::Phase::RootHeuristics)
        .saturating_add(
            st_pre
                .shared
                .state
                .metrics
                .phase_raw(metrics::Phase::SubMip),
        );
    assert!(
        pre_spent <= tight_plan.phase_cap.saturating_add(8_192),
        "2-worker pre-incumbent dispatch must divide phase_cap across active roles (spent={pre_spent}, cap={})",
        tight_plan.phase_cap
    );
}

#[test]
fn non_closing_root_cutoff_populates_primals_and_warm_basis() {
    let mut b = builder::Builder::new();
    let x0 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let x1 = b.add_column(column::Column::binary().unwrap()).unwrap();
    b.add_row(row::Row::at_least(
        vec![(x0, 1), (x1, 1)],
        1,
        row::Origin::Model(row::Tag::new(0)),
    ))
    .unwrap();
    let obj = b.objective(vec![(x0, 2), (x1, 2)]).unwrap();
    b.level(level::Level::new(
        obj,
        0,
        Some(2),
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    b.tie(tie::Entry::new(tie::Coordinate::new(0), x0, 1))
        .unwrap();
    let problem = Arc::new(b.build());
    let (lvl, _) = problem.objectives().levels().next().unwrap();

    let mut cfg = config::EngineConfig::default();
    cfg.relaxation.presolve.enabled = types::FeatureSwitch::Off;
    let inc = state::IncumbentState::from_accepted(
        &problem,
        candidate::AcceptedCandidate {
            values: vec![number::Rational::from(0), number::Rational::from(1)],
            raw_values: None,
            level_values: vec![number::Rational::from(2)],
            raw_objectives: None,
            active_value: number::Rational::from(2),
            optimality: milp_core::certificate::Optimality::Proved,
        },
    );
    let ctx = Arc::new(state::LevelContext::new(
        Arc::clone(&problem),
        Arc::clone(&problem),
        Arc::new(postsolve::Postsolve::identity()),
        &structure::Structure::new(),
        lvl,
        Vec::new(),
    ));
    let mut shared_state = state::SharedState::new(problem.columns().len(), &cfg);
    shared_state.offer_incumbent(inc);
    let cache = level_state::SharedArcCache::new(&shared_state);
    let mut st = level_state::LevelState {
        shared: level_state::SharedSearchState {
            ctx: Arc::clone(&ctx),
            state: shared_state,
            cache,
        },
        root: level_state::RootSearchState {
            primals: None,
            last_node_primals: None,
            warm: level_state::LevelRootWarm::default(),
            status: level_state::RootStatusFlags::default(),
            observers: level_state::ObserverWatermarks::default(),
        },
        scheduler: level_state::SearchSchedulerState {
            policy: schedule::PolicyState::new(),
            paused_nodes: BTreeMap::new(),
            pending_sb: None,
            generation: 0,
            nodes_at_generation_start: 0,
        },
        proof: level_state::LevelProofState {
            #[cfg(feature = "vipr")]
            recorder: None,
            #[cfg(feature = "vipr")]
            root_claim: None,
        },
    };
    let mut runner = barrier::BarrierRunner::new(
        exec::Execution::Inline,
        exec::SolveId::new(1),
        &ctx,
        0,
        &cfg,
    )
    .unwrap();
    let req = solve::SolveRequest::new(Arc::clone(&problem), lvl);
    let spec = solve::LevelSpec::from_request(
        &req,
        Arc::new(cfg),
        exec::Execution::Inline,
        exec::SolveId::new(1),
    );
    let mut runtime = solve::LevelRuntime {
        observer: None,
        cancel: None,
        prior_work: 0,
    };
    let mut root_node = store::NodeRecord::new(
        store::NodeId::ROOT,
        None,
        0.0,
        0,
        0,
        space_node::Lineage::default(),
        Vec::new(),
    );
    let early = crate::solve::root::handle_root_cutoff_outcome(
        &spec,
        &mut st,
        &mut runner,
        &mut runtime,
        &mut root_node,
        number::Rational::from(2),
    );
    assert!(early.is_none());
    assert!(st.root.primals.is_some());
    assert!(st.root.warm.basis.is_some());
    assert!(st.shared.cache.root_primals.is_some());
}

#[test]
fn repeated_exact_hold_lowering_with_level_placeholder_and_tie_is_idempotent() {
    // 1. Partial-fixing idempotency: placeholder row holds `x0 + x1 + x2 <= 10`, face-fixing fixes
    // `x0 = 2`, first lowering rewrites the placeholder to `x1 + x2 <= 3`. Re-applying `(L0, 5)`
    // must keep `x1 + x2 <= 3` without double-subtracting `fixed_sum = 2`.
    let mut b = builder::Builder::new();
    let bounds03 = domain::Bounds::new(0, 3).unwrap();
    let x0 = b
        .add_column(column::Column::from_domain(
            bounds03,
            column::Integrality::Integer,
        ))
        .unwrap();
    let x1 = b
        .add_column(column::Column::from_domain(
            bounds03,
            column::Integrality::Integer,
        ))
        .unwrap();
    let x2 = b
        .add_column(column::Column::from_domain(
            bounds03,
            column::Integrality::Integer,
        ))
        .unwrap();
    let l0 = level::Id::new(0);
    b.add_row(row::Row::at_least(
        vec![(x1, 1), (x2, 1)],
        3,
        row::Origin::Model(row::Tag::new(0)),
    ))
    .unwrap();
    b.add_row(row::Row::at_least(
        vec![(x0, 1)],
        2,
        row::Origin::Model(row::Tag::new(1)),
    ))
    .unwrap();
    let hold_row = b
        .add_row(row::Row::at_most(
            vec![(x0, 1), (x1, 1), (x2, 1)],
            10,
            row::Origin::Level(l0),
        ))
        .unwrap();
    let obj0 = b.objective(vec![(x0, 1), (x1, 1), (x2, 1)]).unwrap();
    let obj1 = b.objective(vec![(x1, 1)]).unwrap();
    b.level(level::Level::new(
        obj0,
        0,
        Some(1),
        level::Rule::Exact,
        Some(hold_row),
        level::Position::Earlier,
    ))
    .unwrap();
    b.level(level::Level::new(
        obj1,
        0,
        Some(1),
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    b.tie(tie::Entry::new(tie::Coordinate::new(0), x2, 1))
        .unwrap();
    let prob = Arc::new(b.build());

    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let first = holds::apply_exact_holds_and_face_fixings(
        &prob,
        &[(l0, number::Rational::from(5))],
        &[(x0, domain::Side::Upper, 2)],
        &mut clk,
    )
    .unwrap();
    let updated_row = first.rows().get(hold_row).unwrap();
    assert_eq!(updated_row.terms(), &[(x1, 1), (x2, 1)]);
    assert_eq!(updated_row.bounds(), (None, Some(3)));

    let second =
        holds::apply_exact_holds_to_problem(&first, &[(l0, number::Rational::from(5))]).unwrap();
    let second_row = second.rows().get(hold_row).unwrap();
    assert_eq!(second_row.terms(), &[(x1, 1), (x2, 1)]);
    assert_eq!(second_row.bounds(), (None, Some(3)));

    // 2. Elided placeholder idempotency: fixing x0 = 5 with hold `x0 <= 5` elides the placeholder to
    // `[] <= 0`; re-applying `(l0, 5)` must stay feasible instead of reading `0 - 5 < 0`.
    let mut b_elide = builder::Builder::new();
    let y0 = b_elide
        .add_column(column::Column::bounded(5, 5, column::Integrality::Integer).unwrap())
        .unwrap();
    let y_hold = b_elide
        .add_row(row::Row::at_most(vec![(y0, 1)], 10, row::Origin::Level(l0)))
        .unwrap();
    let y_obj0 = b_elide.objective(vec![(y0, 1)]).unwrap();
    let y_obj1 = b_elide.objective(Vec::new()).unwrap();
    b_elide
        .level(level::Level::new(
            y_obj0,
            0,
            Some(1),
            level::Rule::Exact,
            Some(y_hold),
            level::Position::Earlier,
        ))
        .unwrap();
    b_elide
        .level(level::Level::new(
            y_obj1,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
    let elide_prob = b_elide.build();
    let elided_once =
        holds::apply_exact_holds_to_problem(&elide_prob, &[(l0, number::Rational::from(5))])
            .unwrap();
    assert!(elided_once.rows().get(y_hold).unwrap().terms().is_empty());
    let elided_twice =
        holds::apply_exact_holds_to_problem(&elided_once, &[(l0, number::Rational::from(5))])
            .unwrap();
    assert!(elided_twice.rows().get(y_hold).unwrap().terms().is_empty());

    // 3. Full LexOrchestrator solve exercises tie_passes re-lowering after bake & sweep.
    let mut bare_cfg = config::EngineConfig::without_heuristics();
    bare_cfg.relaxation.presolve = config::PresolveConfig::off();
    bare_cfg.relaxation.cuts = config::CutConfig::off();
    let orch = solve::LexOrchestrator::new();
    let out_def = orch
        .solve(
            Arc::clone(&prob),
            &config::EngineConfig::default(),
            &solve::SolveOptions::default(),
        )
        .unwrap();
    let out_bare = orch
        .solve(
            Arc::clone(&prob),
            &bare_cfg,
            &solve::SolveOptions::default(),
        )
        .unwrap();
    assert_eq!(out_def.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(out_bare.status.verdict, solve::LevelVerdict::Optimal);
    assert_eq!(out_def.levels.level_values, out_bare.levels.level_values);
    assert_eq!(
        out_def.witnesses.incumbent.as_ref().unwrap().exact_tie,
        out_bare.witnesses.incumbent.as_ref().unwrap().exact_tie
    );
}

#[test]
fn scale_fractional_hold_row_factors_gcd_before_denom_multiplication() {
    // 1. Continuous level with coeff = 3 * 2^44, offset = 1, limit = 7/4 (rem = 3/4):
    // factoring common_d = gcd(3 * 2^44, 3) = 3 BEFORE multiplying by q = 4 yields (2^46)*x <= 1,
    // staying within COEFFICIENT_LIMIT instead of overflowing 3 * 2^46.
    let mut b_cont = builder::Builder::new();
    let x = b_cont
        .add_column(column::Column::new(
            domain::Bounds::new(0, 10).unwrap(),
            column::Integrality::Continuous,
        ))
        .unwrap();
    let hold_row = b_cont
        .add_row(row::Row::at_most(
            vec![(x, 3 * (1_i64 << 44))],
            30 * (1_i64 << 44),
            row::Origin::Level(level::Id::new(0)),
        ))
        .unwrap();
    let obj0 = b_cont.objective(vec![(x, 3 * (1_i64 << 44))]).unwrap();
    let l0 = b_cont
        .level(level::Level::new(
            obj0,
            1,
            None,
            level::Rule::Exact,
            Some(hold_row),
            level::Position::Earlier,
        ))
        .unwrap();
    let obj1 = b_cont.objective(vec![(x, 1)]).unwrap();
    b_cont
        .level(level::Level::new(
            obj1,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
    let prob_cont = b_cont.build();

    let lowered_cont = holds::apply_exact_holds_to_problem(
        &prob_cont,
        &[(l0, number::Rational::new(7, 4).unwrap())],
    )
    .expect("GCD reduction before denom multiplication must prevent COEFFICIENT_LIMIT overflow");
    assert_eq!(lowered_cont.rows().len(), prob_cont.rows().len());
    let updated = lowered_cont.rows().get(hold_row).unwrap();
    assert_eq!(updated.terms(), &[(x, 1_i64 << 46)]);
    assert_eq!(updated.bounds(), (None, Some(1)));

    // 2. Integer-only unfixed terms with grid=None and fractional limit 15/2:
    // 4*a + 8*b <= 15/2 factors gcd(4, 8)=4 and floors to a + 2*b <= 1 without q=2 scaling.
    let mut b_int = builder::Builder::new();
    let a = b_int
        .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
        .unwrap();
    let b_var = b_int
        .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
        .unwrap();
    let int_obj0 = b_int.objective(vec![(a, 4), (b_var, 8)]).unwrap();
    let int_l0 = b_int
        .level(level::Level::new(
            int_obj0,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Earlier,
        ))
        .unwrap();
    let int_obj1 = b_int.objective(vec![(a, -1)]).unwrap();
    b_int
        .level(level::Level::new(
            int_obj1,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
    let prob_int = b_int.build();

    let lowered_int = holds::apply_exact_holds_to_problem(
        &prob_int,
        &[(int_l0, number::Rational::new(15, 2).unwrap())],
    )
    .unwrap();
    let added = lowered_int.rows().iter().last().unwrap().1;
    assert_eq!(added.terms(), &[(a, 1), (b_var, 2)]);
    assert_eq!(added.bounds(), (None, Some(1)));
}
