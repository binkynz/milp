//! Demonstrates exact cutting-plane separation over `NodeLp`, cross-node persistence in
//! `CutScheduler`, and validity-scoped management in `CutPool`.

use std::error::Error;
use std::sync::Arc;

use milp_core::model::{builder, column, level, row};
use milp_core::space::{node as space_node, validity};
use milp_core::{clock, domain};
use milp_cuts::{cut, pool, round, scheduler, settings};
use milp_lp::{node, solver, structure};

fn main() -> Result<(), Box<dyn Error>> {
    // 2*x0 + 2*x1 <= 3 with binary (x0, x1) minimizing -3*x0 - 2*x1.
    // LP relaxation optimum is (1.0, 0.5) with objective -4.
    let mut pb = builder::Builder::new();
    let x0 = pb.add_column(column::Column::bounded(0, 1, column::Integrality::Integer)?)?;
    let x1 = pb.add_column(column::Column::bounded(0, 1, column::Integrality::Integer)?)?;
    pb.add_row(row::Row::at_most(
        vec![(x0, 2), (x1, 2)],
        3,
        row::Origin::Model(row::Tag::new(0)),
    ))?;
    let obj = pb.objective(vec![(x0, -3), (x1, -2)])?;
    pb.level(level::Level::new(
        obj,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))?;
    let problem = Arc::new(pb.build());
    let root_level = level::Id::new(0);

    let mut lp = node::NodeLp::new(Arc::clone(&problem), solver::LpOptions::default())?;
    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let initial = lp.solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)?;
    println!("Initial root LP: {initial:?}");

    let mut cut_pool = pool::CutPool::new();
    let mut cut_scheduler = scheduler::CutScheduler::new(16);
    let stores = structure::Structure::new();
    let driver = round::CutRound::new();

    // Node 1 (root): separate cuts with standard families.
    let round1 = driver.run(
        &mut lp,
        &mut cut_pool,
        &mut cut_scheduler,
        &mut clk,
        round::RoundRequest::new(
            root_level,
            problem.validity(),
            &stores,
            settings::CutSettings::standard(),
        ),
    )?;
    println!(
        "Root cut round generated={}, applied={}, refs={:?}",
        round1.stats.total_generated(),
        round1.stats.total_applied(),
        round1.applied_refs,
    );

    // Re-solve root LP after appending the cut and settle pool/scheduler state.
    let after_root = lp.solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)?;
    println!("Post-cut root LP: {after_root:?}");
    let _parked = driver.settle_post_resolve(
        &mut lp,
        &mut cut_pool,
        &mut cut_scheduler,
        &round1.applied_refs,
        settings::PurgeConfig::default(),
        scheduler::RoundOutcomeSummary::new(12, 1.0, 2.0, scheduler::GridStep::Stepped),
    )?;

    // Node 2 (child subtree): reuse the SAME persistent CutScheduler across nodes!
    let child_node = space_node::NodeId::new(0, 1);
    let mut branch_pb = builder::Builder::new();
    let bx0 = branch_pb.add_column(column::Column::bounded(0, 1, column::Integrality::Integer)?)?;
    let bx1 = branch_pb.add_column(column::Column::bounded(0, 1, column::Integrality::Integer)?)?;
    branch_pb.add_row(row::Row::at_most(
        vec![(bx0, 2), (bx1, 2)],
        3,
        row::Origin::Model(row::Tag::new(0)),
    ))?;
    let bobj = branch_pb.objective(vec![(bx0, -3), (bx1, -2)])?;
    branch_pb.level(level::Level::new(
        bobj,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))?;
    let branch_prob = Arc::new(branch_pb.build());
    let mut child_lp = node::NodeLp::new(Arc::clone(&branch_prob), solver::LpOptions::default())?;
    let _ = child_lp.tighten(bx1, domain::Side::Lower, 0)?;
    let _ = child_lp.solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)?;

    cut_scheduler.enter_node(scheduler::ContextMode::TreeNode);
    let round2 = driver.run(
        &mut child_lp,
        &mut cut_pool,
        &mut cut_scheduler,
        &mut clk,
        round::RoundRequest::new(
            root_level,
            validity::Validity::below(child_node),
            &stores,
            settings::CutSettings::new(),
        ),
    )?;
    let _ = driver.settle_post_resolve(
        &mut child_lp,
        &mut cut_pool,
        &mut cut_scheduler,
        &round2.applied_refs,
        settings::PurgeConfig::default(),
        scheduler::RoundOutcomeSummary::new(8, 0.5, 1.0, scheduler::GridStep::None),
    )?;

    let epoch = cut_scheduler.epoch_stats();
    println!(
        "Scheduler epoch across nodes: nodes={}, rounds={}, generated={}, applied={}, pool_live={}",
        epoch.nodes_visited,
        epoch.rounds_completed,
        epoch.total_generated,
        epoch.total_applied,
        cut_pool.live_count(),
    );
    for slot in [
        cut::SeparatorSlot::Knapsack,
        cut::SeparatorSlot::Mir,
        cut::SeparatorSlot::Gomory,
    ] {
        let stats = cut_scheduler.family_stats(slot);
        println!(
            "  slot {:?}: generated={}, applied={}, state={:?}",
            slot,
            stats.cuts_generated(),
            stats.cuts_applied(),
            stats.state(),
        );
    }

    Ok(())
}
