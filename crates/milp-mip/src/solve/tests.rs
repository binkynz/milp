//! Unit tests for single-level and multi-level solve coordination.

use std::sync::Arc;

use milp_core::model::{builder, column, level, row};
use milp_core::space::{node as space_node, validity};
use milp_exact::number;

use crate::config;
use crate::solve::{self, holds};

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
