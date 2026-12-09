//! Unit tests for shared search state, global fixings, and worker state.

use std::sync::Arc;

use milp_core::certificate;
use milp_core::model::{builder, column, level, row};
use milp_core::space::{node as space_node, validity};
use milp_core::{clock, domain};
use milp_exact::number;
use milp_lp::{node as lp_node, structure};
use milp_presolve::postsolve;

use crate::config;
use crate::node::{candidate, reduced_costs, state, store, worker};

#[test]
fn level_context_filters_stale_structure_and_shared_barrier_is_order_independent() {
    let mut b = builder::Builder::new();
    let x = b.add_column(column::Column::binary().unwrap()).unwrap();
    let obj = b.objective(vec![(x, 1)]).unwrap();
    b.level(level::Level::new(
        obj,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Earlier,
    ))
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

    let l0 = level::Id::new(0);
    let l1 = level::Id::new(1);
    let mut raw_struct = structure::Structure::new();
    raw_struct
        .cliques
        .insert(structure::graph::CliqueRecord::new(
            vec![structure::graph::BinaryLiteral::new(
                x,
                structure::graph::LiteralPolarity::Positive,
            )],
            structure::graph::CliqueSense::AtMostOne,
            None,
            level::View::new(l0, level::Position::Earlier).at_cutoff(),
        ));
    raw_struct
        .cliques
        .insert(structure::graph::CliqueRecord::new(
            vec![structure::graph::BinaryLiteral::new(
                x,
                structure::graph::LiteralPolarity::Positive,
            )],
            structure::graph::CliqueSense::AtMostOne,
            None,
            level::View::new(l0, level::Position::Earlier).after(),
        ));

    let ctx = Arc::new(state::LevelContext::new(
        Arc::clone(&problem),
        Arc::clone(&problem),
        Arc::new(postsolve::Postsolve::identity()),
        &raw_struct,
        l1,
        Vec::new(),
    ));
    // Only the After(0) clique survives at level 1; Level(0) cutoff clique was filtered out.
    assert_eq!(ctx.problems.structure.cliques.records().len(), 1);

    let cfg = config::EngineConfig::default();
    let mut w0 = worker::WorkerState::new(&ctx, clock::WorkerId::new(0), 0, &cfg).unwrap();
    let mut w1 = worker::WorkerState::new(&ctx, clock::WorkerId::new(1), 0, &cfg).unwrap();
    let _ = (validity::Region::Global, row::Id::new(0));

    w0.runtime.clock.record(clock::CounterFamily::Engine, 32);
    w1.runtime.clock.record(clock::CounterFamily::Cut, 16);
    let mut out0 = w0.flush_epoch_output();
    let mut out1 = w1.flush_epoch_output();
    out0.nodes.spawned.push(store::NodeRecord::new(
        w0.runtime.node_allocator.next_id(),
        Some(number::Rational::from(2)),
        2.0,
        1,
        0,
        space_node::Lineage::default(),
        Vec::new(),
    ));
    out1.incumbent = Some(state::IncumbentState::from_accepted(
        &problem,
        candidate::AcceptedCandidate {
            values: vec![number::Rational::from(1)],
            raw_values: None,
            level_values: vec![number::Rational::from(1), number::Rational::from(1)],
            raw_objectives: None,
            active_value: number::Rational::from(1),
            optimality: certificate::Optimality::Proved,
        },
    ));

    let mut s_fwd = state::SharedState::new(1, &cfg);
    s_fwd.commit_epoch_barrier(vec![out0.clone(), out1.clone()], &ctx, &cfg);

    let mut s_rev = state::SharedState::new(1, &cfg);
    s_rev.commit_epoch_barrier(vec![out1, out0], &ctx, &cfg);

    assert_eq!(s_fwd.incumbent_objective(), s_rev.incumbent_objective());
    assert_eq!(
        s_fwd.tree.node_store.global_lower_bound(),
        s_rev.tree.node_store.global_lower_bound()
    );
    assert_eq!(s_fwd.metrics.total_raw(), s_rev.metrics.total_raw());
    assert_eq!(s_fwd.metrics.node_lp_raw(), s_rev.metrics.node_lp_raw());
}

#[test]
fn cutoff_config_adds_offset_and_tightens_integer_grid() {
    let cfg = state::LevelCutoffConfig {
        objective_offset: 10,
        grid: Some(2),
        position: level::Position::Earlier,
        rule: level::Rule::Exact,
        at_cutoff_validity: level::View::new(level::Id::new(0), level::Position::Earlier)
            .at_cutoff(),
    };
    let slightly_below_neg_three =
        number::Rational::new(-3_000_000_000_001, 1_000_000_000_000).unwrap();
    let cfg_unit = state::LevelCutoffConfig {
        objective_offset: 0,
        grid: Some(1),
        ..cfg
    };
    assert_eq!(
        cfg_unit.bound_from_safe(&slightly_below_neg_three),
        number::Rational::from(-3)
    );
    // -13/2 + 10 = +7/2 = 3.5 -> ceil = 4 -> multiple of 2 is 4.
    let half = number::Rational::new(-13, 2).unwrap();
    assert_eq!(cfg.bound_from_safe(&half), number::Rational::from(4));
    // -27/2 + 10 = -7/2 = -3.5 -> ceil = -3 -> aligned up to multiple of 2 is -2.
    let neg_half = number::Rational::new(-27, 2).unwrap();
    assert_eq!(cfg.bound_from_safe(&neg_half), number::Rational::from(-2));
    // Cutoff subtracts offset (10) and step (2) at Earlier position.
    assert_eq!(cfg.safe_lp_cutoff(&number::Rational::from(14)), Some(2));
}

#[test]
fn safe_reduced_cost_table_fixes_within_exact_rational_gap() {
    let mut b = builder::Builder::new();
    let x0 = b
        .add_column(column::Column::bounded(0, 5, column::Integrality::Integer).unwrap())
        .unwrap();
    let x1 = b
        .add_column(column::Column::bounded(0, 3, column::Integrality::Integer).unwrap())
        .unwrap();
    let obj = b.objective(vec![(x0, 2), (x1, -3)]).unwrap();
    b.level(level::Level::new(
        obj,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    let l0 = level::Id::new(0);
    let prob = b.build();

    let cutoff_last = state::LevelCutoffConfig::from_problem(&prob, l0);
    let safe_lb = number::Rational::new(21, 2).unwrap(); // 10.5
    let rcs = vec![
        lp_node::SafeReducedCost::new(x0, number::Rational::from(2)),
        lp_node::SafeReducedCost::new(x1, number::Rational::from(-3)),
    ];
    let mut tbl = reduced_costs::SafeReducedCostTable::from_root_outcome(
        l0,
        &prob,
        cutoff_last,
        prob.validity(),
        &safe_lb,
        &rcs,
        &[],
    )
    .unwrap();

    // At inc = 14.5, gap = 4.0: x0 step k<=2 (0..=2), x1 step k<=1 (2..=3).
    let fixes = tbl.derive_fixings(&number::Rational::new(29, 2).unwrap());
    assert_eq!(fixes.len(), 2);
    assert_eq!(
        fixes.first().map(|f| (f.column, f.side, f.value)),
        Some((x0, domain::Side::Upper, 2))
    );
    assert_eq!(
        fixes.get(1).map(|f| (f.column, f.side, f.value)),
        Some((x1, domain::Side::Lower, 2))
    );
    // Repeating with same incumbent produces no duplicates.
    assert!(
        tbl.derive_fixings(&number::Rational::new(29, 2).unwrap())
            .is_empty()
    );

    // Under Position::Earlier with exact gap = 4.0 and rc = 2, k=2 yields obj==inc (pruned), so x0<=1.
    let mut cutoff_earlier = cutoff_last;
    cutoff_earlier.position = level::Position::Earlier;
    let mut tbl_early = reduced_costs::SafeReducedCostTable::from_root_outcome(
        l0,
        &prob,
        cutoff_earlier,
        prob.validity(),
        &safe_lb,
        &rcs,
        &[],
    )
    .unwrap();
    let early_fixes = tbl_early.derive_fixings(&number::Rational::new(29, 2).unwrap());
    assert_eq!(early_fixes.first().map(|f| f.value), Some(1));

    // Zero-gap optimal-face fixings ignore mutable `opposite_bound` cursors consumed by `derive_fixings`.
    assert!(
        tbl.exact_zero_gap_fixings(&number::Rational::new(22, 2).unwrap())
            .is_empty()
    );
    assert!(
        !tbl.derive_fixings(&number::Rational::new(21, 2).unwrap())
            .is_empty()
    );
    assert!(
        tbl.derive_fixings(&number::Rational::new(21, 2).unwrap())
            .is_empty()
    );
    assert_eq!(
        tbl.exact_zero_gap_fixings(&number::Rational::new(21, 2).unwrap()),
        vec![(x0, domain::Side::Upper, 0), (x1, domain::Side::Lower, 3)]
    );

    // At inc = 12 (raw_lp_lb = 10.5, gap = 1.5):
    // - x0 has abs_rc = 2 > 1.5 -> k_max = 0 -> fixed to Upper 0
    // - x1 has abs_rc = 3 > 1.5 -> k_max = 0 -> fixed to Lower 3
    // Even under Position::Earlier, exact_optimal_face_fixings preserves ties (at inc = 12.5,
    // gap = 2.0 == rc(x0), so k_max = 1 -> x0 <= 1 rather than pruning x0 = 1).
    assert_eq!(
        tbl_early.exact_optimal_face_fixings(&number::Rational::from(12)),
        vec![(x0, domain::Side::Upper, 0), (x1, domain::Side::Lower, 3)]
    );
    assert_eq!(
        tbl_early.exact_optimal_face_fixings(&number::Rational::new(25, 2).unwrap()),
        vec![(x0, domain::Side::Upper, 1), (x1, domain::Side::Lower, 3)]
    );
}

#[test]
fn incumbent_exact_comparison_beats_truncated_i128_and_handles_negative_overflow() {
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
    let prob = b.build();

    let huge = number::Rational::from(1_i128 << 80) * number::Rational::from(1_i128 << 80);
    let tiny = number::Rational::new(1, 1_i128 << 100).unwrap();

    // Two candidates differing by 2^(-100) above 2^160 (far past i128 Value precision).
    let worse_hi = state::IncumbentState::from_accepted(
        &prob,
        candidate::AcceptedCandidate::new(
            vec![number::Rational::from(1)],
            vec![huge.clone() + tiny.clone() + tiny.clone()],
            huge.clone() + tiny.clone() + tiny,
            certificate::Optimality::Proved,
        ),
    );
    let better_hi = state::IncumbentState::from_accepted(
        &prob,
        candidate::AcceptedCandidate::new(
            vec![number::Rational::from(1)],
            vec![huge.clone() + number::Rational::new(1, 1_i128 << 100).unwrap()],
            huge + number::Rational::new(1, 1_i128 << 100).unwrap(),
            certificate::Optimality::Proved,
        ),
    );
    assert!(better_hi.is_better_than(&worse_hi));
    assert!(!worse_hi.is_better_than(&better_hi));

    // Negative overflow beyond i128::MIN stays ordered against large negative values.
    let very_neg = state::IncumbentState::from_accepted(
        &prob,
        candidate::AcceptedCandidate::new(
            vec![number::Rational::from(0)],
            vec![-(number::Rational::from(1_i128 << 80) * number::Rational::from(1_i128 << 80))],
            -(number::Rational::from(1_i128 << 80) * number::Rational::from(1_i128 << 80)),
            certificate::Optimality::Proved,
        ),
    );
    let mod_neg = state::IncumbentState::from_accepted(
        &prob,
        candidate::AcceptedCandidate::new(
            vec![number::Rational::from(0)],
            vec![number::Rational::from(i128::MIN + 1)],
            number::Rational::from(i128::MIN + 1),
            certificate::Optimality::Proved,
        ),
    );
    assert!(very_neg.is_better_than(&mod_neg));
    assert!(!mod_neg.is_better_than(&very_neg));
}

#[test]
fn shared_state_offer_incumbent_prefers_active_level_improvement_over_held_earlier_level() {
    let mut b = builder::Builder::new();
    let x = b.add_column(column::Column::binary().unwrap()).unwrap();
    let obj0 = b.objective(vec![(x, -3)]).unwrap();
    let _l0 = b
        .level(level::Level::new(
            obj0,
            0,
            None,
            level::Rule::Tolerance {
                numerator: 1,
                denominator: 1,
            },
            None,
            level::Position::Earlier,
        ))
        .unwrap();
    let obj1 = b.objective(vec![(x, 3)]).unwrap();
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
    let prob = b.build();

    let cfg = config::EngineConfig::default();
    let mut shared = state::SharedState::new(1, &cfg).with_active_level(l1);

    // At level 1 (with level 0 held within tolerance), candidate with active_value=6 beats
    // incumbent with active_value=9 even though level 0 worsened from -11 to -8.
    let weaker_active = state::IncumbentState::from_accepted(
        &prob,
        candidate::AcceptedCandidate::new(
            vec![number::Rational::from(1)],
            vec![number::Rational::from(-11), number::Rational::from(9)],
            number::Rational::from(9),
            certificate::Optimality::Proved,
        ),
    );
    let better_active = state::IncumbentState::from_accepted(
        &prob,
        candidate::AcceptedCandidate::new(
            vec![number::Rational::from(0)],
            vec![number::Rational::from(-8), number::Rational::from(6)],
            number::Rational::from(6),
            certificate::Optimality::Proved,
        ),
    );

    assert!(shared.offer_incumbent(weaker_active));
    assert!(shared.offer_incumbent(better_active));
    assert_eq!(
        shared.incumbent_objective(),
        Some(&number::Rational::from(6))
    );
}
