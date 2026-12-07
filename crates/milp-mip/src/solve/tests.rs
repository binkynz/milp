//! Unit tests for single-level and multi-level solve coordination.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use milp_core::clock;
use milp_core::domain;
#[cfg(feature = "vipr")]
use milp_core::exec;
use milp_core::model::{builder, column, level, problem, row};
use milp_core::row_origin;
use milp_core::space::{node as space_node, validity};
use milp_cuts::{cut, pool, scheduler as cut_scheduler};
use milp_exact::number;
use milp_lp::{basis, node as lp_node, structure};
use milp_presolve::postsolve;

use crate::config;
use crate::config::types;
use crate::metrics;
use crate::node::{conflict, pseudocost, reduced_costs, state, store, worker};
use crate::primal::dive;
use crate::schedule::{self, heuristics, restart};
use crate::solve::{self, barrier, holds};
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
    input.plan.effective_node_cuts =
        schedule::effective_cut_families(&cfg.relaxation.cuts, &prob, schedule::CutScope::Node);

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
