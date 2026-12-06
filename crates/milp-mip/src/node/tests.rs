//! Unit tests for unified search-tree node execution and spawning.

use std::sync::Arc;

use milp_core::clock;
use milp_core::model::{builder, column, level, row};
use milp_core::space::node as space_node;
use milp_exact::number;
use milp_lp::structure;
use milp_presolve::postsolve;

use crate::config;
use crate::node::{self, eval, spawn, state, store, worker};

#[test]
fn unified_node_step_solves_and_branches_root_node() {
    let mut b = builder::Builder::new();
    let x = b.add_column(column::Column::binary().unwrap()).unwrap();
    let y = b.add_column(column::Column::binary().unwrap()).unwrap();
    b.row_domain(
        vec![(x, 2), (y, 2)],
        milp_core::domain::Range::AtLeast(1),
        row::Origin::Model(row::Tag::new(0)),
    )
    .unwrap();
    let obj = b.objective(vec![(x, 3), (y, 5)]).unwrap();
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
    let ps = Arc::new(postsolve::Postsolve::identity());
    let raw_struct = structure::Structure::new();
    let ctx = Arc::new(state::LevelContext::new(
        Arc::clone(&prob),
        prob,
        ps,
        &raw_struct,
        level::Id::new(0),
        Vec::new(),
    ));

    let cfg = config::EngineConfig::default();
    let mut worker = worker::WorkerState::new(&ctx, clock::WorkerId::MAIN, 0, &cfg).unwrap();
    let mut shared = state::SharedState::new(ctx.problems.problem.columns().len(), &cfg);
    let mut root = store::NodeRecord::new(
        store::NodeId::ROOT,
        number::Rational::zero(),
        0.0,
        0,
        0,
        space_node::Lineage::default(),
        Vec::new(),
    );

    let spec = node::NodeRunSpec {
        ctx: &ctx,
        cfg: &cfg,
        shared: node::NodeSharedSlice {
            global_fixings: &shared.tree.global_fixings,
            incumbent_bound: None,
            parallel_workers: false,
        },
        limits: node::NodeRunLimits {
            chunked_slice: false,
            run_tree_cuts: false,
            effective_cut_families: 0,
            single_work_remaining: None,
        },
    };
    let mut tables = node::NodeSolveTables {
        pseudocosts: &shared.tree.pseudocosts,
        clauses: Some(&mut shared.cuts.conflict_clauses),
        cut_pool: Some(&mut shared.cuts.cut_pool),
        cancel: None,
    };
    let out = node::run_node_step(
        &spec,
        &mut root,
        &mut worker,
        &mut tables,
        |w, s, n, f, t| {
            let budget = w.policies.branch_scheduler.budget_for_depth(
                &s.cfg.search.branch,
                n.tree.depth,
                0,
                0,
                16_384,
            );
            let (children, _pruned_cand) =
                spawn::branch_fractional_inline(s, n, f, w, t.pseudocosts, budget, None);
            Ok(node::FractionalResolution::Branched {
                children,
                incumbent: None,
                emitted_cuts: Vec::new(),
            })
        },
    )
    .unwrap();

    match out.kind {
        node::NodeStepKind::FractionalResolved { resolution, .. } if matches!(*resolution, node::FractionalResolution::Branched { ref children, .. } if children.len() == 2) =>
            {}
        node::NodeStepKind::IntegralAccepted { .. } => {}
        _ => panic!("unexpected root node outcome"),
    }
}

#[test]
fn fallback_or_pause_resolves_all_fixed_integer_node_instead_of_looping() {
    let mut b = builder::Builder::new();
    let x = b.add_column(column::Column::binary().unwrap()).unwrap();
    let y = b.add_column(column::Column::binary().unwrap()).unwrap();
    b.row_domain(
        vec![(x, 1), (y, 1)],
        milp_core::domain::Range::AtLeast(1),
        row::Origin::Model(row::Tag::new(0)),
    )
    .unwrap();
    let obj = b.objective(vec![(x, 3), (y, 5)]).unwrap();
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
    let ps = Arc::new(postsolve::Postsolve::identity());
    let raw_struct = structure::Structure::new();
    let ctx = Arc::new(state::LevelContext::new(
        Arc::clone(&prob),
        prob,
        ps,
        &raw_struct,
        level::Id::new(0),
        Vec::new(),
    ));

    let cfg = config::EngineConfig::default();
    let mut worker = worker::WorkerState::new(&ctx, clock::WorkerId::MAIN, 0, &cfg).unwrap();
    let shared = state::SharedState::new(ctx.problems.problem.columns().len(), &cfg);
    assert_ne!(
        worker.relaxation.trail.tighten(
            x,
            milp_core::domain::Side::Lower,
            1,
            1,
            crate::node::trail::TrailReason::Branch,
            ctx.objective.base_validity,
        ),
        crate::node::trail::TightenOutcome::Empty
    );
    assert_ne!(
        worker.relaxation.trail.tighten(
            y,
            milp_core::domain::Side::Upper,
            0,
            1,
            crate::node::trail::TrailReason::Branch,
            ctx.objective.base_validity,
        ),
        crate::node::trail::TightenOutcome::Empty
    );
    let fixed_node = store::NodeRecord::new(
        store::NodeId::new(clock::WorkerId::MAIN, 1),
        number::Rational::zero(),
        0.0,
        1,
        0,
        space_node::Lineage::default(),
        Vec::new(),
    );
    let spec = node::NodeRunSpec {
        ctx: &ctx,
        cfg: &cfg,
        shared: node::NodeSharedSlice {
            global_fixings: &shared.tree.global_fixings,
            incumbent_bound: None,
            parallel_workers: false,
        },
        limits: node::NodeRunLimits {
            chunked_slice: false,
            run_tree_cuts: false,
            effective_cut_families: 0,
            single_work_remaining: None,
        },
    };
    let mut cuts = Vec::new();
    let out = eval::fallback_or_pause_node(
        &spec,
        &fixed_node,
        &mut worker,
        None,
        number::Rational::zero(),
        &mut cuts,
    );
    assert!(matches!(
        out,
        node::NodeStepKind::IntegralAccepted {
            incumbent: Some(_),
            ..
        }
    ));
}
