//! Unit tests for hybrid pseudocost branching and parallel probing.

use std::sync::Arc;

use milp_core::clock;
use milp_core::model::{builder, column, level, row};
use milp_core::space::node as space_node;
use milp_lp::{basis, node as lp_node, solver};

use crate::config;
use crate::config::types;
use crate::node::{branch, branch_select, pseudocost, trail};

#[test]
fn pseudocost_hybrid_scoring_and_canonical_tie_break() {
    let mut pc = pseudocost::PseudocostTable::new(3);
    let c0 = column::Id::new(0);
    let c1 = column::Id::new(1);

    // Both unobserved: conflict bump on c1 breaks tie strictly in favor of c1.
    pc.bump_conflict(c1, 2.0);
    let s0 = pc.hybrid_score(
        c0,
        1.0,
        1.0,
        0.5,
        0.5,
        types::HybridBranchMode::UnobservedOnly,
    );
    let s1 = pc.hybrid_score(
        c1,
        1.0,
        1.0,
        0.5,
        0.5,
        types::HybridBranchMode::UnobservedOnly,
    );
    assert!(s1 > s0);

    // Once both sides are observed, UnobservedOnly uses pure product score.
    pc.observe(c1, pseudocost::BranchDirection::Down, 0.5, 2.0);
    pc.observe(c1, pseudocost::BranchDirection::Up, 0.5, 2.0);
    assert!(!pc.is_reliable(c1, 4));
    let pure = pc.hybrid_score(
        c1,
        2.0,
        2.0,
        0.5,
        0.5,
        types::HybridBranchMode::UnobservedOnly,
    );
    assert!((pure - 4.0).abs() < 1e-12);
}

#[test]
fn strong_branching_and_parallel_batch_selection_work_end_to_end() {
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

    let mut nlp = lp_node::NodeLp::new(Arc::clone(&problem), solver::LpOptions::default()).unwrap();
    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let out = nlp
        .solve_with_cancel(lp_node::NodeSolveRequest::default(), &mut clk, None)
        .unwrap();
    let obj_approx = match out {
        lp_node::NodeOutcome::Optimal {
            objective_approx, ..
        } => objective_approx,
        other => panic!("expected root LP optimal, got {other:?}"),
    };
    let parent_basis = nlp.save_basis(basis::WeightRetention::Keep);
    let trail = trail::DomainTrail::from_problem(&problem);
    let sched = branch::BranchScheduler::new();
    let cands = {
        let iter = nlp.iterate().unwrap();
        sched.collect_candidates(&problem, &iter, &trail)
    };
    assert!(!cands.is_empty());

    let cfg = config::BranchConfig::default();
    let mut pc = pseudocost::PseudocostTable::new(3);
    let budget = sched.budget_for_depth(&cfg, 0, 0, 0, 16_384);
    let ordered = sched.order_candidates(&cands, &pc, cfg.hybrid);
    let batch = sched.prepare_probe_batch(&cfg, &ordered, &pc, 0, budget);
    assert_eq!(batch.len(), cands.len());

    let lineage = space_node::Lineage::default();
    let req = branch::BranchRequest::new(&cfg, obj_approx, level::Id::new(0), &lineage, budget)
        .with_parent_basis(Some(&parent_basis));
    let choice = sched.select_branch(&mut nlp, &cands, &req, &mut pc, &mut clk);
    assert!(choice.is_some());
}

#[test]
fn select_branch_ordered_into_delta_matches_select_branch_into_delta() {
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

    let mut nlp_a =
        lp_node::NodeLp::new(Arc::clone(&problem), solver::LpOptions::default()).unwrap();
    let mut clk_a = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let out_a = nlp_a
        .solve_with_cancel(lp_node::NodeSolveRequest::default(), &mut clk_a, None)
        .unwrap();
    let obj_approx = match out_a {
        lp_node::NodeOutcome::Optimal {
            objective_approx, ..
        } => objective_approx,
        other => panic!("expected root LP optimal, got {other:?}"),
    };
    let parent_basis_a = nlp_a.save_basis(basis::WeightRetention::Keep);

    let mut nlp_b =
        lp_node::NodeLp::new(Arc::clone(&problem), solver::LpOptions::default()).unwrap();
    let mut clk_b = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let _ = nlp_b
        .solve_with_cancel(lp_node::NodeSolveRequest::default(), &mut clk_b, None)
        .unwrap();
    let parent_basis_b = nlp_b.save_basis(basis::WeightRetention::Keep);
    assert_eq!(clk_a.spent_raw(), clk_b.spent_raw());

    let trail = trail::DomainTrail::from_problem(&problem);
    let sched = branch::BranchScheduler::new();
    let cands = {
        let iter = nlp_a.iterate().unwrap();
        sched.collect_candidates(&problem, &iter, &trail)
    };
    assert!(cands.len() > 1);

    let cfg = config::BranchConfig::default();
    let pc = pseudocost::PseudocostTable::new(3);
    let budget = sched.budget_for_depth(&cfg, 0, 0, 0, 16_384);
    let ordered = sched.order_candidates(&cands, &pc, cfg.hybrid);

    let lineage = space_node::Lineage::default();
    let req_a = branch::BranchRequest::new(&cfg, obj_approx, level::Id::new(0), &lineage, budget)
        .with_parent_basis(Some(&parent_basis_a));
    let req_b = branch::BranchRequest::new(&cfg, obj_approx, level::Id::new(0), &lineage, budget)
        .with_parent_basis(Some(&parent_basis_b));

    let mut delta_a = pseudocost::PseudocostDelta::default();
    let mut delta_b = pseudocost::PseudocostDelta::default();

    let (choice_a, witness_a, probes_a) =
        sched.select_branch_into_delta(&mut nlp_a, &cands, &req_a, &pc, &mut delta_a, &mut clk_a);
    let (choice_b, witness_b, probes_b) = sched.select_branch_ordered_into_delta(
        &mut nlp_b,
        &ordered,
        &req_b,
        &pc,
        branch_select::BranchLearningSink {
            pseudocosts: &mut delta_b,
            learned_clauses: None,
        },
        &mut clk_b,
    );

    assert!(choice_a.is_some());
    assert_eq!(choice_a, choice_b);
    assert_eq!(witness_a, witness_b);
    assert_eq!(probes_a, probes_b);
    assert_eq!(delta_a, delta_b);
    assert_eq!(clk_a.spent_raw(), clk_b.spent_raw());
}
