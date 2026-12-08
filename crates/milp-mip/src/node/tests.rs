//! Unit tests for unified search-tree node execution and spawning.

use std::sync::Arc;

use milp_core::model::{builder, column, level, row, value as model_value};
use milp_core::space::node as space_node;
use milp_core::{clock, domain};
use milp_exact::number;
use milp_lp::{node as lp_node, structure};
use milp_presolve::postsolve;

use crate::config::{self, types};
use crate::node::{self, candidate, eval, reduced_costs, spawn, state, store, worker};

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
        Some(number::Rational::zero()),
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
            topology: node::ExecutionTopology::SingleWorker,
            nodes_processed: 0,
        },
        limits: node::NodeRunLimits {
            slice_mode: node::SliceMode::Whole,
            tree_cuts: node::TreeCutsMode::Off,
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
            let (children, _pruned_cand) = spawn::branch_fractional_inline(
                spawn::InlineBranchInput {
                    spec: s,
                    node: n,
                    frac: f,
                    pseudocosts: t.pseudocosts,
                    budget,
                    ordered: None,
                    cancel: None,
                },
                w,
            );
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
        Some(number::Rational::zero()),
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
            topology: node::ExecutionTopology::SingleWorker,
            nodes_processed: 0,
        },
        limits: node::NodeRunLimits {
            slice_mode: node::SliceMode::Whole,
            tree_cuts: node::TreeCutsMode::Off,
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
        Some(number::Rational::zero()),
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

#[test]
fn integral_node_with_rejection_and_unfixed_integers_branches_instead_of_fathoming() {
    let mut b = builder::Builder::new();
    let x = b.add_column(column::Column::binary().unwrap()).unwrap();
    let y = b.add_column(column::Column::binary().unwrap()).unwrap();
    b.row_domain(
        vec![(x, 1), (y, 1)],
        milp_core::domain::Range::AtLeast(1),
        row::Origin::Model(row::Tag::new(0)),
    )
    .unwrap();
    let obj = b.objective(vec![(x, 3), (y, 2)]).unwrap();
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
    let node_rec = store::NodeRecord::new(
        store::NodeId::new(clock::WorkerId::MAIN, 2),
        Some(number::Rational::from(2)),
        5.0,
        1,
        0,
        space_node::Lineage::default(),
        Vec::new(),
    );
    let inc_bound = number::Rational::from(4);
    let spec = node::NodeRunSpec {
        ctx: &ctx,
        cfg: &cfg,
        shared: node::NodeSharedSlice {
            global_fixings: &shared.tree.global_fixings,
            incumbent_bound: Some(&inc_bound),
            topology: node::ExecutionTopology::SingleWorker,
            nodes_processed: 0,
        },
        limits: node::NodeRunLimits {
            slice_mode: node::SliceMode::Whole,
            tree_cuts: node::TreeCutsMode::Off,
            effective_cut_families: 0,
            single_work_remaining: None,
        },
    };
    let mut cuts = Vec::new();
    let lb = Some(number::Rational::from(2));
    // Primals (1, 1) give obj = 5 > inc_bound (4) -> Cutoff rejection, yet y/x are unfixed!
    // Must branch around the vertex instead of returning IntegralRejected.
    let out = super::evaluate_integral_node(
        &spec,
        &node_rec,
        &mut worker,
        None,
        lb.as_ref(),
        &[1.0, 1.0],
        &mut cuts,
    );
    assert!(matches!(
        out,
        node::NodeStepKind::FallbackBranched { ref children } if children.len() == 2
    ));

    assert!(!eval::is_exact_integral_rejection(
        types::CertifiedMode::Off,
        Some(&candidate::RejectionReason::PostsolveFailed)
    ));
    assert!(!eval::is_exact_integral_rejection(
        types::CertifiedMode::Off,
        None
    ));
    assert!(eval::is_exact_integral_rejection(
        config::EngineConfig::certified().runtime.certified,
        Some(&candidate::RejectionReason::Cutoff)
    ));
}

#[test]
fn infeasible_node_step_emits_short_farkas_clause() {
    let mut b = builder::Builder::new();
    let x = b.add_column(column::Column::binary().unwrap()).unwrap();
    let y = b.add_column(column::Column::binary().unwrap()).unwrap();
    let z = b.add_column(column::Column::binary().unwrap()).unwrap();
    let w = b.add_column(column::Column::binary().unwrap()).unwrap();
    let u = b.add_column(column::Column::binary().unwrap()).unwrap();
    // Odd-set LP infeasibility at x=1, y=1 with unit slack on every row so single-row
    // activity propagation tightens zero bounds while LP Farkas proves x + y <= 1.
    b.add_row(row::Row::at_most(
        vec![(z, 1), (w, 1)],
        1,
        row::Origin::Model(row::Tag::new(0)),
    ))
    .unwrap();
    b.add_row(row::Row::at_most(
        vec![(z, 1), (u, 1)],
        1,
        row::Origin::Model(row::Tag::new(1)),
    ))
    .unwrap();
    b.add_row(row::Row::at_most(
        vec![(w, 1), (u, 1)],
        1,
        row::Origin::Model(row::Tag::new(2)),
    ))
    .unwrap();
    b.add_row(row::Row::at_most(
        vec![(x, 1), (y, 1), (z, -1), (w, -1), (u, -1)],
        0,
        row::Origin::Model(row::Tag::new(3)),
    ))
    .unwrap();
    let obj = b
        .objective(vec![(x, 1), (y, 1), (z, 1), (w, 1), (u, 1)])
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
    let mut leaf = store::NodeRecord::new(
        store::NodeId::new(clock::WorkerId::MAIN, 1),
        Some(number::Rational::zero()),
        0.0,
        2,
        0,
        space_node::Lineage::default(),
        vec![
            store::NodeBoundDelta::new(x, milp_core::domain::Side::Lower, 1),
            store::NodeBoundDelta::new(y, milp_core::domain::Side::Lower, 1),
        ],
    );
    let spec = node::NodeRunSpec {
        ctx: &ctx,
        cfg: &cfg,
        shared: node::NodeSharedSlice {
            global_fixings: &shared.tree.global_fixings,
            incumbent_bound: None,
            topology: node::ExecutionTopology::SingleWorker,
            nodes_processed: 0,
        },
        limits: node::NodeRunLimits {
            slice_mode: node::SliceMode::Whole,
            tree_cuts: node::TreeCutsMode::Off,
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
        &mut leaf,
        &mut worker,
        &mut tables,
        |_, _, _, _, _| panic!("node is LP infeasible"),
    )
    .unwrap();
    assert!(matches!(out.kind, node::NodeStepKind::ClosedInfeasible));
    assert_eq!(worker.pending.learned_clauses.len(), 1);
    let rec = worker.pending.learned_clauses.first().unwrap();
    assert_eq!(
        rec.lits,
        vec![
            crate::node::trail::Literal::new(x, milp_core::domain::Side::Upper, 0),
            crate::node::trail::Literal::new(y, milp_core::domain::Side::Upper, 0),
        ]
    );
    assert_eq!(rec.lbd, 2);
}

#[test]
fn tighten_node_domain_records_per_decision_level_trail_depths() {
    let mut b = builder::Builder::new();
    let g = b.add_column(column::Column::binary().unwrap()).unwrap();
    let r = b.add_column(column::Column::binary().unwrap()).unwrap();
    let x1 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let p1 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let x2 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let p2 = b.add_column(column::Column::binary().unwrap()).unwrap();
    let x3 = b.add_column(column::Column::binary().unwrap()).unwrap();

    // g >= 1 -> r >= 1 (root depth 0 propagation: r - g >= 0)
    b.add_row(row::Row::at_least(
        vec![(r, 1), (g, -1)],
        0,
        row::Origin::Model(row::Tag::new(0)),
    ))
    .unwrap();
    // x1 >= 1 -> p1 >= 1 (depth 1 propagation: p1 - x1 >= 0)
    b.add_row(row::Row::at_least(
        vec![(p1, 1), (x1, -1)],
        0,
        row::Origin::Model(row::Tag::new(1)),
    ))
    .unwrap();
    // p1 >= 1 && x2 >= 1 -> p2 >= 1 (depth max(1, 2) = 2 propagation: p2 - p1 - x2 >= -1)
    b.add_row(row::Row::at_least(
        vec![(p2, 1), (p1, -1), (x2, -1)],
        -1,
        row::Origin::Model(row::Tag::new(2)),
    ))
    .unwrap();

    let obj = b
        .objective(vec![
            (g, 1),
            (r, 1),
            (x1, 1),
            (p1, 1),
            (x2, 1),
            (p2, 1),
            (x3, 1),
        ])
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
    let prob = Arc::new(b.build());
    let ps = Arc::new(postsolve::Postsolve::identity());
    let raw_struct = structure::Structure::new();
    let ctx = Arc::new(state::LevelContext::new(
        Arc::clone(&prob),
        Arc::clone(&prob),
        ps,
        &raw_struct,
        level::Id::new(0),
        Vec::new(),
    ));

    let cfg = config::EngineConfig::default();
    let mut worker = worker::WorkerState::new(&ctx, clock::WorkerId::MAIN, 0, &cfg).unwrap();
    let mut shared = state::SharedState::new(ctx.problems.problem.columns().len(), &cfg);
    shared
        .tree
        .global_fixings
        .push(reduced_costs::GlobalFixing {
            column: g,
            side: domain::Side::Lower,
            value: 1,
            validity: prob.validity(),
        });

    let node = store::NodeRecord::new(
        store::NodeId::new(clock::WorkerId::MAIN, 1),
        Some(number::Rational::zero()),
        0.0,
        3,
        0,
        space_node::Lineage::default(),
        vec![
            store::NodeBoundDelta::new(x1, domain::Side::Lower, 1).with_depth(1),
            store::NodeBoundDelta::new(x2, domain::Side::Lower, 1).with_depth(2),
            store::NodeBoundDelta::new(x3, domain::Side::Lower, 1).with_depth(3),
        ],
    );
    let spec = node::NodeRunSpec {
        ctx: &ctx,
        cfg: &cfg,
        shared: node::NodeSharedSlice {
            global_fixings: &shared.tree.global_fixings,
            incumbent_bound: None,
            topology: node::ExecutionTopology::SingleWorker,
            nodes_processed: 0,
        },
        limits: node::NodeRunLimits {
            slice_mode: node::SliceMode::Whole,
            tree_cuts: node::TreeCutsMode::Off,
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

    let outcome = super::tighten_node_domain(&spec, &node, &mut worker, &mut tables);
    assert_eq!(outcome, super::TightenDomainOutcome::Open);

    let entries = worker.relaxation.trail.entries();
    let depth_of = |col: milp_core::model::column::Id| -> Option<u32> {
        entries
            .iter()
            .find(|e| e.column == col && e.side == domain::Side::Lower && e.new_value == 1)
            .map(|e| e.depth)
    };
    assert_eq!(depth_of(g), Some(0));
    assert_eq!(depth_of(r), Some(0));
    assert_eq!(depth_of(x1), Some(1));
    assert_eq!(depth_of(p1), Some(1));
    assert_eq!(depth_of(x2), Some(2));
    assert_eq!(depth_of(p2), Some(2));
    assert_eq!(depth_of(x3), Some(3));
}

#[test]
fn dual_polish_trigger_gate_and_monotone_update() {
    let inc_zero = number::Rational::zero();
    let inc_neg309 = number::Rational::from(-309);
    let tiny_below = number::Rational::new(-309_000_000_000_001, 1_000_000_000_000).unwrap();
    let exact_tol_at_zero = number::Rational::new(-1, 10_000_000).unwrap();
    let over_tol_at_zero = number::Rational::new(-2, 10_000_000).unwrap();
    let scaled_tol_at_neg309 =
        number::Rational::from(-309) - number::Rational::new(309, 10_000_000).unwrap();
    let over_scaled_tol =
        number::Rational::from(-309) - number::Rational::new(310, 10_000_000).unwrap();

    assert!(!eval::should_polish_dual_bound(
        config::EngineConfig::certified().runtime.certified,
        Some(&inc_neg309),
        Some(&tiny_below),
    ));
    assert!(!eval::should_polish_dual_bound(
        types::CertifiedMode::Off,
        None,
        Some(&tiny_below),
    ));
    assert!(!eval::should_polish_dual_bound(
        types::CertifiedMode::Off,
        Some(&inc_neg309),
        None,
    ));
    assert!(!eval::should_polish_dual_bound(
        types::CertifiedMode::Off,
        Some(&inc_neg309),
        Some(&inc_neg309),
    ));
    assert!(!eval::should_polish_dual_bound(
        types::CertifiedMode::Off,
        Some(&inc_neg309),
        Some(&number::Rational::from(-308)),
    ));
    assert!(eval::should_polish_dual_bound(
        types::CertifiedMode::Off,
        Some(&inc_zero),
        Some(&exact_tol_at_zero),
    ));
    assert!(!eval::should_polish_dual_bound(
        types::CertifiedMode::Off,
        Some(&inc_zero),
        Some(&over_tol_at_zero),
    ));
    assert!(eval::should_polish_dual_bound(
        types::CertifiedMode::Off,
        Some(&inc_neg309),
        Some(&tiny_below),
    ));
    assert!(eval::should_polish_dual_bound(
        types::CertifiedMode::Off,
        Some(&inc_neg309),
        Some(&scaled_tol_at_neg309),
    ));
    assert!(!eval::should_polish_dual_bound(
        types::CertifiedMode::Off,
        Some(&inc_neg309),
        Some(&over_scaled_tol),
    ));

    let pol = eval::DualPolishOutcome {
        polished_raw: Some(number::Rational::from(-309)),
        polished_lb: Some(number::Rational::from(-309)),
        spent_raw: 10,
    };
    let mut raw_sb = Some(number::Rational::from(-308));
    let mut node_lb = Some(number::Rational::from(-308));
    pol.apply_monotone(Some(&mut raw_sb), &mut node_lb);
    assert_eq!(raw_sb, Some(number::Rational::from(-308)));
    assert_eq!(node_lb, Some(number::Rational::from(-308)));
}

#[test]
fn run_node_step_polishes_near_zero_gap_non_dyadic_basis_and_closes_dominated() {
    let mut b = builder::Builder::new();
    let x0 = b
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    let x1 = b
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    let z = b.add_column(column::Column::binary().unwrap()).unwrap();
    b.add_row(row::Row::at_most(
        vec![(x0, 4), (x1, 3)],
        7,
        row::Origin::Model(row::Tag::new(0)),
    ))
    .unwrap();
    b.add_row(row::Row::at_most(
        vec![(x0, 3), (x1, 4)],
        7,
        row::Origin::Model(row::Tag::new(1)),
    ))
    .unwrap();
    let obj = b.objective(vec![(x0, -150), (x1, -159)]).unwrap();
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
    let _ = z;

    let cfg = config::EngineConfig::default();
    let mut worker = worker::WorkerState::new(&ctx, clock::WorkerId::MAIN, 0, &cfg).unwrap();
    let shared = state::SharedState::new(ctx.problems.problem.columns().len(), &cfg);
    let mut node_rec = store::NodeRecord::new(
        store::NodeId::ROOT,
        None,
        0.0,
        0,
        0,
        space_node::Lineage::default(),
        Vec::new(),
    );
    let inc_bound = number::Rational::from(-309);
    let spec = node::NodeRunSpec {
        ctx: &ctx,
        cfg: &cfg,
        shared: node::NodeSharedSlice {
            global_fixings: &shared.tree.global_fixings,
            incumbent_bound: Some(&inc_bound),
            topology: node::ExecutionTopology::SingleWorker,
            nodes_processed: 0,
        },
        limits: node::NodeRunLimits {
            slice_mode: node::SliceMode::Whole,
            tree_cuts: node::TreeCutsMode::Off,
            effective_cut_families: 0,
            single_work_remaining: None,
        },
    };
    let mut tables = node::NodeSolveTables {
        pseudocosts: &shared.tree.pseudocosts,
        clauses: None,
        cut_pool: None,
        cancel: None,
    };

    let out = node::run_node_step(
        &spec,
        &mut node_rec,
        &mut worker,
        &mut tables,
        |_, _, _, _, _| panic!("polished non-dyadic node must close as dominated"),
    )
    .unwrap();
    assert!(matches!(out.kind, node::NodeStepKind::ClosedDominated));

    let certified_cfg = config::EngineConfig::certified();
    let mut cert_worker =
        worker::WorkerState::new(&ctx, clock::WorkerId::MAIN, 0, &certified_cfg).unwrap();
    let cert_spec = node::NodeRunSpec {
        ctx: &ctx,
        cfg: &certified_cfg,
        shared: node::NodeSharedSlice {
            global_fixings: &shared.tree.global_fixings,
            incumbent_bound: Some(&inc_bound),
            topology: node::ExecutionTopology::SingleWorker,
            nodes_processed: 0,
        },
        limits: node::NodeRunLimits {
            slice_mode: node::SliceMode::Whole,
            tree_cuts: node::TreeCutsMode::Off,
            effective_cut_families: 0,
            single_work_remaining: None,
        },
    };
    let cert_out = node::run_node_step(
        &cert_spec,
        &mut node_rec,
        &mut cert_worker,
        &mut tables,
        |_, _, _, _, _| panic!("expected integral candidate, not fractional"),
    )
    .unwrap();
    assert!(
        !matches!(cert_out.kind, node::NodeStepKind::ClosedDominated),
        "certified mode must not trigger exact_dual_polish"
    );
}

#[test]
fn evaluate_integral_node_polishes_bound_for_newly_found_incumbent() {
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
    let mut node_rec = store::NodeRecord::new(
        store::NodeId::ROOT,
        None,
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
            topology: node::ExecutionTopology::SingleWorker,
            nodes_processed: 0,
        },
        limits: node::NodeRunLimits {
            slice_mode: node::SliceMode::Whole,
            tree_cuts: node::TreeCutsMode::Off,
            effective_cut_families: 0,
            single_work_remaining: None,
        },
    };
    let mut tables = node::NodeSolveTables {
        pseudocosts: &shared.tree.pseudocosts,
        clauses: None,
        cut_pool: None,
        cancel: None,
    };

    let out = node::run_node_step(
        &spec,
        &mut node_rec,
        &mut worker,
        &mut tables,
        |_, _, _, _, _| panic!("expected integral node, not fractional"),
    )
    .unwrap();
    match out.kind {
        node::NodeStepKind::IntegralAccepted {
            children,
            incumbent: Some(inc),
            ..
        } => {
            assert_eq!(inc.candidate.active_value, number::Rational::from(-299));
            assert!(
                children.is_empty(),
                "exact dual polish must close newly found incumbent without fallback branching"
            );
        }
        _ => panic!("expected IntegralAccepted with closed children"),
    }
}

fn unsolved_budget(bound: Option<(i128, i128)>) -> lp_node::NodeOutcome {
    let safe_bound = bound.map(|(n, d)| number::Rational::new(n, d).unwrap());
    let safe_value = bound.and_then(|(n, d)| model_value::Value::ratio(n, d));

    lp_node::NodeOutcome::Unsolved {
        cause: lp_node::NodeUnsolvedCause::Budget,
        safe_bound,
        safe_value,
    }
}

#[test]
fn chunk_bound_tracker_retains_monotonic_best_across_refused_and_weaker_chunks() {
    // Sequence: certified (10) -> certified (3043/2) -> refused (None) -> weaker (1500) ->
    // final refused (None) must return 3043/2.
    let mut tracker = eval::ChunkBoundTracker::default();
    tracker.record(&unsolved_budget(Some((10, 1))));
    tracker.record(&unsolved_budget(Some((3043, 2))));
    tracker.record(&unsolved_budget(None));
    tracker.record(&unsolved_budget(Some((1500, 1))));
    let final_refused = lp_node::NodeOutcome::Unsolved {
        cause: lp_node::NodeUnsolvedCause::Budget,
        safe_bound: None,
        safe_value: None,
    };
    tracker.record(&final_refused);

    let out = tracker.finalize(
        final_refused,
        eval::ReducedCostBoundPairing::PreserveWhenPresent,
    );
    match out {
        lp_node::NodeOutcome::Unsolved {
            cause: lp_node::NodeUnsolvedCause::Budget,
            safe_bound,
            safe_value,
        } => {
            assert_eq!(safe_bound, Some(number::Rational::new(3043, 2).unwrap()));
            assert_eq!(safe_value, model_value::Value::ratio(3043, 2));
        }
        other => panic!("expected Unsolved with retained 3043/2 bound, got {other:?}"),
    }

    // Cancelled final chunk also retains the earlier certified bound.
    let mut cancel_tracker = eval::ChunkBoundTracker::default();
    cancel_tracker.record(&unsolved_budget(Some((19811, 10))));
    let cancelled = lp_node::NodeOutcome::Unsolved {
        cause: lp_node::NodeUnsolvedCause::Cancelled,
        safe_bound: None,
        safe_value: None,
    };
    cancel_tracker.record(&cancelled);
    match cancel_tracker.finalize(cancelled, eval::ReducedCostBoundPairing::MonotonicAll) {
        lp_node::NodeOutcome::Unsolved {
            cause: lp_node::NodeUnsolvedCause::Cancelled,
            safe_bound,
            safe_value,
        } => {
            assert_eq!(safe_bound, Some(number::Rational::new(19811, 10).unwrap()));
            assert_eq!(safe_value, model_value::Value::ratio(19811, 10));
        }
        other => panic!("expected Cancelled with retained 19811/10 bound, got {other:?}"),
    }

    // Optimal with safe_bound: None recovers best_unsolved, while Optimal with non-empty
    // reduced_costs preserves its own safe_bound under PreserveWhenPresent.
    let mut opt_none_tracker = eval::ChunkBoundTracker::default();
    opt_none_tracker.record(&unsolved_budget(Some((15, 1))));
    let opt_none = lp_node::NodeOutcome::Optimal {
        objective_approx: 15.0,
        safe_bound: None,
        safe_value: None,
        primals_approx: Vec::new(),
        reduced_costs: Vec::new(),
    };
    match opt_none_tracker.finalize(opt_none, eval::ReducedCostBoundPairing::PreserveWhenPresent) {
        lp_node::NodeOutcome::Optimal {
            safe_bound,
            safe_value,
            ..
        } => {
            assert_eq!(safe_bound, Some(number::Rational::from(15)));
            assert_eq!(safe_value, model_value::Value::ratio(15, 1));
        }
        other => panic!("expected Optimal with retained bound, got {other:?}"),
    }

    let mut rc_tracker = eval::ChunkBoundTracker::default();
    rc_tracker.record(&unsolved_budget(Some((16, 1))));
    let opt_with_rc = lp_node::NodeOutcome::Optimal {
        objective_approx: 15.0,
        safe_bound: Some(number::Rational::from(15)),
        safe_value: model_value::Value::ratio(15, 1),
        primals_approx: Vec::new(),
        reduced_costs: vec![lp_node::SafeReducedCost::new(
            column::Id::new(0),
            number::Rational::from(2),
        )],
    };
    match rc_tracker.clone().finalize(
        opt_with_rc.clone(),
        eval::ReducedCostBoundPairing::PreserveWhenPresent,
    ) {
        lp_node::NodeOutcome::Optimal { safe_bound, .. } => {
            assert_eq!(safe_bound, Some(number::Rational::from(15)));
        }
        other => panic!("expected Optimal preserving reduced-cost bound, got {other:?}"),
    }
    match rc_tracker.finalize(opt_with_rc, eval::ReducedCostBoundPairing::MonotonicAll) {
        lp_node::NodeOutcome::Optimal { safe_bound, .. } => {
            assert_eq!(safe_bound, Some(number::Rational::from(16)));
        }
        other => panic!("expected Optimal upgrading under MonotonicAll, got {other:?}"),
    }
}

#[test]
fn corrector_throttle_cadence_backs_off_deterministically_on_expensive_refusals() {
    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut throttle = eval::CorrectorThrottle::new();

    // Chunk 0 always uses Each; zero correction work keeps stride 1.
    assert_eq!(
        throttle.policy_for_chunk(eval::FinalChunk::No),
        lp_node::BoundEvaluationPolicy::Each
    );
    let m0 = eval::CorrectorThrottle::snapshot_clock(&clk);
    clk.record(clock::CounterFamily::Engine, 100_000);
    throttle.finish_chunk(
        lp_node::BoundEvaluationPolicy::Each,
        &unsolved_budget(Some((10, 1))),
        m0,
        &clk,
    );

    // Chunk 1 uses Each; cheap succeeding correction (corr <= simplex) keeps stride 1.
    assert_eq!(
        throttle.policy_for_chunk(eval::FinalChunk::No),
        lp_node::BoundEvaluationPolicy::Each
    );
    let m1 = eval::CorrectorThrottle::snapshot_clock(&clk);
    clk.record(clock::CounterFamily::Engine, 100_000);
    clk.record(clock::CounterFamily::Correction384, 5_000);
    throttle.finish_chunk(
        lp_node::BoundEvaluationPolicy::Each,
        &unsolved_budget(Some((20, 1))),
        m1,
        &clk,
    );

    // Chunk 2 uses Each and hits expensive refusal -> backs off to stride 4 (chunks 3,4,5 Direct).
    assert_eq!(
        throttle.policy_for_chunk(eval::FinalChunk::No),
        lp_node::BoundEvaluationPolicy::Each
    );
    let m2 = eval::CorrectorThrottle::snapshot_clock(&clk);
    clk.record(clock::CounterFamily::Engine, 100_000);
    clk.record(clock::CounterFamily::Correction384, 20_000_000);
    throttle.finish_chunk(
        lp_node::BoundEvaluationPolicy::Each,
        &unsolved_budget(None),
        m2,
        &clk,
    );

    for chunk in 3..6 {
        assert_eq!(
            throttle.policy_for_chunk(eval::FinalChunk::No),
            lp_node::BoundEvaluationPolicy::Direct,
            "chunk {chunk} must use Direct"
        );
        // Final pivot-cap chunk always overrides throttling to Each.
        assert_eq!(
            throttle.policy_for_chunk(eval::FinalChunk::Yes),
            lp_node::BoundEvaluationPolicy::Each
        );
        let m = eval::CorrectorThrottle::snapshot_clock(&clk);
        clk.record(clock::CounterFamily::Engine, 100_000);
        throttle.finish_chunk(
            lp_node::BoundEvaluationPolicy::Direct,
            &unsolved_budget(None),
            m,
            &clk,
        );
    }

    // Chunk 6 probes Each again; another refusal doubles stride to 8 (chunks 7..13 Direct).
    assert_eq!(
        throttle.policy_for_chunk(eval::FinalChunk::No),
        lp_node::BoundEvaluationPolicy::Each
    );
    let m6 = eval::CorrectorThrottle::snapshot_clock(&clk);
    clk.record(clock::CounterFamily::Engine, 100_000);
    clk.record(clock::CounterFamily::Correction384, 20_000_000);
    throttle.finish_chunk(
        lp_node::BoundEvaluationPolicy::Each,
        &unsolved_budget(None),
        m6,
        &clk,
    );
    for chunk in 7..14 {
        assert_eq!(
            throttle.policy_for_chunk(eval::FinalChunk::No),
            lp_node::BoundEvaluationPolicy::Direct,
            "chunk {chunk} must use Direct"
        );
        let m = eval::CorrectorThrottle::snapshot_clock(&clk);
        clk.record(clock::CounterFamily::Engine, 100_000);
        throttle.finish_chunk(
            lp_node::BoundEvaluationPolicy::Direct,
            &unsolved_budget(None),
            m,
            &clk,
        );
    }
    assert_eq!(
        throttle.policy_for_chunk(eval::FinalChunk::No),
        lp_node::BoundEvaluationPolicy::Each
    );
}
