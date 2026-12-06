//! Unit tests for single-level and multi-level solve coordination.

use std::sync::Arc;

use milp_core::domain;
#[cfg(feature = "vipr")]
use milp_core::exec;
use milp_core::model::{builder, column, level, row};
use milp_core::space::{node as space_node, validity};
use milp_exact::number;
use milp_lp::structure;
use milp_presolve::postsolve;

use crate::config;
use crate::config::types;
#[cfg(feature = "vipr")]
use crate::metrics;
use crate::node::{reduced_costs, state};
use crate::schedule::restart;
use crate::solve::{self, holds};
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
        )
        .unwrap();
    assert_eq!(rec.limits.first(), Some(&val));

    let exact_pairs = table.active_exact_holds_for_component(0, 1);
    assert_eq!(exact_pairs.len(), 1);
    assert_eq!(exact_pairs.first().map(|(_, limit)| limit), Some(&val));

    // Negative exact overflow below i128::MIN preserves exact rational held limit.
    let mut neg_table = holds::HoldTable::new(2, 1);
    let neg_val = -huge - number::Rational::from(5);
    let neg_rec = neg_table
        .install_hold(
            0,
            level::Rule::Absolute { amount: 2 },
            holds::LevelStatus::Optimal,
            holds::Combination::Sum,
            &[(Some(neg_val.clone()), holds::Participation::Taking)],
        )
        .unwrap();
    let expected_limit = neg_val + number::Rational::from(2);
    assert_eq!(neg_rec.limits.first(), Some(&expected_limit));
    let neg_pairs = neg_table.active_exact_holds_for_component(0, 1);
    assert_eq!(
        neg_pairs.first().map(|(_, limit)| limit),
        Some(&expected_limit)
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
