//! Single-level `EpochCoordinator` loop driving Node 0 -> B&C epochs -> Restarts -> Solution Polish.

use std::sync::Arc;

use milp_core::{clock, exec, problem, proof, space};
use milp_exact::number;

use crate::branch::reduced_costs;
use crate::cert;
use crate::cuts::pool;
use crate::heur;
use crate::kernel::{conflict, metrics};
use crate::lp_bridge::basis;
use crate::policy;
use crate::presolve::{postsolve, record as presolve_record};
use crate::search;
use crate::search::{barrier, commit, epoch, holds, pure_lp, restart, root};
use crate::symmetry::{self, graph as sym_graph};

/// Single-level solve request built by `levels` and executed by [`solve_single_level`].
pub(crate) struct SingleLevelInput {
    pub(crate) clone_state: holds::LexWorkingClone,
    pub(crate) active_level: problem::objective::LevelId,
    pub(crate) held_limits: Vec<space::hold::Hold>,
    pub(crate) exact_held: Vec<number::Rational>,
    pub(crate) warm_start_points: Vec<Vec<number::Rational>>,
    pub(crate) historical_sub_ticks: u64,
    pub(crate) historical_stats: clock::UnweightedStats,
}

/// Complete single-level solve result carrying artifacts for `LexWorkingClone`.
pub(crate) struct SingleLevelResult {
    pub(crate) outcome: search::LevelOutcome,
    pub(crate) incumbent: Option<search::IncumbentRecord>,
    pub(crate) ray: Option<proof::Ray>,
    pub(crate) optimality: Option<proof::Optimality>,
    pub(crate) final_basis: Option<basis::BasisState>,
    pub(crate) surviving_cuts: pool::CutPool,
    pub(crate) surviving_clauses: conflict::ConflictStore,
    pub(crate) surviving_fixings: Vec<reduced_costs::GlobalFixing>,
    pub(crate) surviving_pseudocosts: Option<crate::branch::pseudocost::PendingPseudocostUpdates>,
    pub(crate) heuristics: heur::HeuristicLedger,
    pub(crate) metrics: metrics::Metrics,
    pub(crate) cumulative_sub_ticks: u64,
    pub(crate) cumulative_stats: clock::UnweightedStats,
    pub(crate) vipr_status: cert::ViprStatus,
    #[cfg(feature = "vipr")]
    pub(crate) vipr_proof: Option<cert::EmittedProof>,
    pub(crate) root_postsolve: Option<Arc<postsolve::Postsolve>>,
    pub(crate) root_reduced_costs: Option<reduced_costs::SafeReducedCostTable>,
}

/// Runs presolve, pure-LP fast path, Node 0 root stage, epoch B&C loop, restarts, and optional
/// solution polishing for one objective level under strict anytime guarantees.
pub(crate) fn solve_single_level(
    mut input: SingleLevelInput,
    mip_policy: &policy::MipPolicy,
    execution: &exec::Execution,
    cancel: Option<&clock::CancelToken>,
    observer: &mut dyn search::SearchObserver,
) -> Result<SingleLevelResult, search::SearchError> {
    let prob = Arc::new(input.clone_state.current_problem.clone());
    let active_level = input.active_level;
    let mut global_clock = clock::GlobalClock::with_historical(
        mip_policy.execution.family_weights(),
        input.historical_sub_ticks,
        input.historical_stats,
    );
    let mut global_metrics = metrics::Metrics::new();
    let mut heur_ledger = heur::HeuristicLedger::new();
    let is_vipr = mip_policy.cert.mode == policy::CertifiedMode::Vipr;

    #[cfg(feature = "vipr")]
    let mut vipr_recorder = if is_vipr {
        Some(cert::ViprRecorder::new(
            &prob,
            active_level,
            mip_policy,
            cert::DEFAULT_PROOF_CAP_BYTES,
        )?)
    } else {
        None
    };

    if let clock::CheckOutcome::Stop(reason) =
        search::check_budget(mip_policy, &global_clock, cancel)
    {
        return Ok(restart::finalize_early_result(
            active_level,
            search::SolveStatus::UnsettledStopped { reason },
            input,
            heur_ledger,
            global_metrics,
            &global_clock,
            is_vipr,
        ));
    }

    if pure_lp::is_pure_lp_eligible(&prob, mip_policy, &input.held_limits) {
        let lp_res = pure_lp::solve_pure_lp(
            &prob,
            active_level,
            mip_policy,
            input.clone_state.carried_basis.as_ref(),
            cancel,
            &mut global_clock,
            &mut global_metrics,
        )?;
        let surviving_cuts = input.clone_state.carried_cuts;
        let surviving_clauses = input.clone_state.carried_clauses;
        let surviving_fixings = input.clone_state.carried_fixings;
        let surviving_pseudocosts = input.clone_state.carried_pseudocosts;
        return Ok(SingleLevelResult {
            outcome: lp_res.outcome,
            incumbent: lp_res.incumbent,
            ray: lp_res.ray,
            optimality: lp_res.optimality,
            final_basis: lp_res.basis,
            surviving_cuts,
            surviving_clauses,
            surviving_fixings,
            surviving_pseudocosts,
            heuristics: heur_ledger,
            metrics: global_metrics,
            cumulative_sub_ticks: global_clock.cumulative_sub_ticks(),
            cumulative_stats: global_clock.cumulative_stats(),
            vipr_status: cert::ViprStatus::NotRequested,
            #[cfg(feature = "vipr")]
            vipr_proof: None,
            root_postsolve: Some(Arc::new(postsolve::Postsolve::identity())),
            root_reduced_costs: lp_res.reduced_costs,
        });
    }

    observer.on_event(&search::SearchEvent::StageEntered {
        stage: search::DriverStage::Presolve,
        level: active_level,
    });
    let mut pre_clk =
        clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
    let acceptance = if prob.families().is_empty() {
        space::Acceptance::Every
    } else {
        space::Acceptance::Refusing
    };
    let mut presolve_pol = mip_policy.presolve;
    if is_vipr {
        presolve_pol.enabled = policy::Switch::Off;
    }
    let (presolve_out, pre_spent) = restart::run_bounded_presolve(
        &prob,
        presolve_pol,
        acceptance,
        mip_policy,
        (&mut global_clock, &mut pre_clk),
        cancel,
    )?;
    global_metrics.record_phase(metrics::Phase::Presolve, pre_spent);

    let mut level_ctx = match presolve_out {
        presolve_record::Outcome::Infeasible { .. } => {
            #[cfg(feature = "vipr")]
            let (vipr_proof, vipr_status) = match vipr_recorder.as_mut() {
                Some(rec) => {
                    restart::emit_root_vipr_claim(rec, &prob, active_level, mip_policy, None)?
                }
                None => (None, cert::ViprStatus::NotRequested),
            };
            #[cfg(not(feature = "vipr"))]
            let vipr_status = if is_vipr {
                cert::ViprStatus::NotProven
            } else {
                cert::ViprStatus::NotRequested
            };
            return Ok(SingleLevelResult {
                outcome: search::LevelOutcome {
                    level: active_level,
                    status: search::SolveStatus::Infeasible,
                    best_dual_bound: None,
                    best_incumbent: None,
                    hold_state: search::HoldState::None,
                    nodes_explored: 0,
                    work_spent_sub_ticks: global_clock.level_sub_ticks(),
                },
                incumbent: None,
                ray: None,
                optimality: None,
                final_basis: input.clone_state.carried_basis,
                surviving_cuts: input.clone_state.carried_cuts,
                surviving_clauses: input.clone_state.carried_clauses,
                surviving_fixings: input.clone_state.carried_fixings,
                surviving_pseudocosts: input.clone_state.carried_pseudocosts,
                heuristics: heur_ledger,
                metrics: global_metrics,
                cumulative_sub_ticks: global_clock.cumulative_sub_ticks(),
                cumulative_stats: global_clock.cumulative_stats(),
                vipr_status,
                #[cfg(feature = "vipr")]
                vipr_proof,
                root_postsolve: None,
                root_reduced_costs: None,
            });
        }
        presolve_record::Outcome::Reduced(reduced) => restart::build_level_ctx(
            Arc::new(reduced.problem),
            Arc::clone(&prob),
            reduced.postsolve,
            reduced.structure,
            active_level.slot(),
        )?,
        presolve_record::Outcome::Stopped(stopped) => restart::build_level_ctx(
            Arc::new(stopped.partial.problem),
            Arc::clone(&prob),
            stopped.partial.postsolve,
            stopped.partial.structure,
            active_level.slot(),
        )?,
        presolve_record::Outcome::Unchanged {
            postsolve: ps,
            structure: st,
            ..
        } => restart::build_level_ctx(
            Arc::clone(&prob),
            Arc::clone(&prob),
            *ps,
            *st,
            active_level.slot(),
        )?,
    };

    if mip_policy.symmetry.enabled.is_on()
        && !is_vipr
        && mip_policy.symmetry.trigger == policy::SymmetryTrigger::Root
        && matches!(
            search::check_budget(mip_policy, &global_clock, cancel),
            clock::CheckOutcome::Continue
        )
    {
        let rem_sym = search::remaining_work_sub_ticks(mip_policy, &global_clock);
        let sym_det = run_bounded_symmetry(
            &level_ctx.problems.problem,
            mip_policy,
            rem_sym,
            cancel,
            &mut pre_clk,
        )?;
        let sd = pre_clk.take_delta();
        global_metrics.record_phase(metrics::Phase::PropagationConflict, sd.sub_ticks());
        global_clock.merge_deltas([sd]);
        if !sym_det.propagator.is_empty() {
            level_ctx.symmetry = Some(Arc::new(sym_det.propagator));
        }
    }

    let initial_postsolve = Arc::clone(&level_ctx.problems.postsolve);
    let mut ctx_arc = Arc::new(level_ctx);
    let mut fixings_table = reduced_costs::GlobalFixingTable::new();
    if ctx_arc.problems.postsolve.is_identity() {
        let _ = fixings_table.merge_fixings(&input.clone_state.carried_fixings);
    } else {
        input.clone_state.carried_cuts = pool::CutPool::with_capacity(
            usize::try_from(mip_policy.cuts.pool_capacity.get()).unwrap_or(4_096),
        );
        input.clone_state.carried_basis = None;
        if let Some(fates) = ctx_arc.problems.postsolve.column_fates() {
            let mapped: Vec<_> = input
                .clone_state
                .carried_fixings
                .iter()
                .filter_map(|fix| {
                    let &postsolve::Fate::Kept(red_col) = fates.get(fix.column.slot())? else {
                        return None;
                    };
                    (ctx_arc.problems.postsolve.unmerged_original_column(red_col)
                        == Some(fix.column))
                    .then(|| {
                        reduced_costs::GlobalFixing::new(red_col, fix.side, fix.value, fix.validity)
                    })
                })
                .collect();
            let _ = fixings_table.merge_fixings(&mapped);
        }
    }

    let initial_incumbent = commit::verify_carried_or_warm_incumbent(
        &ctx_arc,
        mip_policy,
        input.clone_state.carried_incumbent.take(),
        &input.warm_start_points,
        &input.exact_held,
        cancel,
        &mut pre_clk,
    );
    let wd = pre_clk.take_delta();
    global_clock.merge_deltas([wd]);
    if let Some(ref inc) = initial_incumbent {
        observer.on_event(&search::SearchEvent::IncumbentAccepted {
            level: active_level,
            objective: inc.point.objective.clone(),
            source: inc.point.source,
        });
    }
    if let clock::CheckOutcome::Stop(reason) =
        search::check_budget(mip_policy, &global_clock, cancel)
    {
        let status = commit::strict_anytime_stop_status(initial_incumbent.as_ref(), reason);
        let inc_obj = initial_incumbent
            .as_ref()
            .map(|i| i.point.objective.clone());
        let keep_reduced = ctx_arc.problems.postsolve.is_identity();
        let surviving = select_surviving_tables(
            keep_reduced,
            input.clone_state,
            &fixings_table,
            active_level,
        );
        return Ok(SingleLevelResult {
            outcome: search::LevelOutcome {
                level: active_level,
                status,
                best_dual_bound: None,
                best_incumbent: inc_obj,
                hold_state: search::HoldState::None,
                nodes_explored: 0,
                work_spent_sub_ticks: global_clock.level_sub_ticks(),
            },
            incumbent: initial_incumbent,
            ray: None,
            optimality: None,
            final_basis: surviving.final_basis,
            surviving_cuts: surviving.surviving_cuts,
            surviving_clauses: surviving.surviving_clauses,
            surviving_fixings: surviving.surviving_fixings,
            surviving_pseudocosts: surviving.surviving_pseudocosts,
            heuristics: heur_ledger,
            metrics: global_metrics,
            cumulative_sub_ticks: global_clock.cumulative_sub_ticks(),
            cumulative_stats: global_clock.cumulative_stats(),
            vipr_status: if is_vipr {
                cert::ViprStatus::NotProven
            } else {
                cert::ViprStatus::NotRequested
            },
            #[cfg(feature = "vipr")]
            vipr_proof: None,
            root_postsolve: Some(Arc::clone(&initial_postsolve)),
            root_reduced_costs: None,
        });
    }

    let root_out = root::run_root_stage(
        root::RootStageRequest {
            ctx: &ctx_arc,
            mip_policy,
            execution,
            carried_incumbent: initial_incumbent.clone(),
            warm_basis: input.clone_state.carried_basis.as_ref(),
            is_restart: false,
            cancel,
        },
        root::RootStageTargets {
            cut_pool: &mut input.clone_state.carried_cuts,
            fixings: &mut fixings_table,
            global_clock: &mut global_clock,
            global_metrics: &mut global_metrics,
            heur_ledger: &mut heur_ledger,
            observer,
        },
    )?;

    let (
        frontier,
        root_basis,
        root_primals,
        root_lb,
        root_inc,
        root_reduced_costs,
        should_restart_root,
        zero_root_flags,
    ) = match root_out {
        root::RootStageOutcome::Infeasible => {
            #[cfg(feature = "vipr")]
            let (vipr_proof, vipr_status) = match vipr_recorder.as_mut() {
                Some(rec) => {
                    restart::emit_root_vipr_claim(rec, &prob, active_level, mip_policy, None)?
                }
                None => (None, cert::ViprStatus::NotRequested),
            };
            #[cfg(not(feature = "vipr"))]
            let vipr_status = if is_vipr {
                cert::ViprStatus::NotProven
            } else {
                cert::ViprStatus::NotRequested
            };
            let mut res = restart::finalize_early_result(
                active_level,
                search::SolveStatus::Infeasible,
                input,
                heur_ledger,
                global_metrics,
                &global_clock,
                is_vipr,
            );
            res.vipr_status = vipr_status;
            #[cfg(feature = "vipr")]
            {
                res.vipr_proof = vipr_proof;
            }
            return Ok(res);
        }
        root::RootStageOutcome::Unbounded { ray } => {
            return Ok(SingleLevelResult {
                outcome: search::LevelOutcome {
                    level: active_level,
                    status: search::SolveStatus::Unbounded,
                    best_dual_bound: None,
                    best_incumbent: initial_incumbent
                        .as_ref()
                        .map(|i| i.point.objective.clone()),
                    hold_state: search::HoldState::None,
                    nodes_explored: global_metrics.nodes_processed().max(1),
                    work_spent_sub_ticks: global_clock.level_sub_ticks(),
                },
                incumbent: initial_incumbent,
                ray,
                optimality: None,
                final_basis: input.clone_state.carried_basis,
                surviving_cuts: input.clone_state.carried_cuts,
                surviving_clauses: input.clone_state.carried_clauses,
                surviving_fixings: fixings_table.active_slice(active_level, None),
                surviving_pseudocosts: input.clone_state.carried_pseudocosts,
                heuristics: heur_ledger,
                metrics: global_metrics,
                cumulative_sub_ticks: global_clock.cumulative_sub_ticks(),
                cumulative_stats: global_clock.cumulative_stats(),
                vipr_status: if is_vipr {
                    cert::ViprStatus::NotProven
                } else {
                    cert::ViprStatus::NotRequested
                },
                #[cfg(feature = "vipr")]
                vipr_proof: None,
                root_postsolve: None,
                root_reduced_costs: None,
            });
        }
        root::RootStageOutcome::Optimal {
            incumbent,
            dual_bound,
            root_reduced_costs,
        } => {
            let final_inc = commit::maybe_run_polish(commit::PolishCallContext {
                ctx: &ctx_arc,
                mip_policy,
                current_incumbent: Some(incumbent),
                best_dual: Some(&dual_bound),
                global_metrics: &mut global_metrics,
                solutions_found: 1,
                global_clock: &mut global_clock,
                heur_ledger: &mut heur_ledger,
                cancel,
                observer,
            });
            let opt_w = final_inc.as_ref().and_then(|inc| {
                commit::build_opt_witness(&ctx_arc.problems.original_problem, inc, active_level)
            });
            #[cfg(feature = "vipr")]
            let (vipr_proof, vipr_status) = match vipr_recorder.as_mut() {
                Some(rec) => restart::emit_root_vipr_claim(
                    rec,
                    &prob,
                    active_level,
                    mip_policy,
                    final_inc.as_ref(),
                )?,
                None => (None, cert::ViprStatus::NotRequested),
            };
            #[cfg(not(feature = "vipr"))]
            let vipr_status = if is_vipr {
                cert::ViprStatus::NotProven
            } else {
                cert::ViprStatus::NotRequested
            };
            let inc_obj = final_inc.as_ref().map(|i| i.point.objective.clone());
            let keep_reduced = ctx_arc.problems.postsolve.is_identity();
            let surviving = select_surviving_tables(
                keep_reduced,
                input.clone_state,
                &fixings_table,
                active_level,
            );
            return Ok(SingleLevelResult {
                outcome: search::LevelOutcome {
                    level: active_level,
                    status: search::SolveStatus::Optimal,
                    best_dual_bound: inc_obj.clone().or(Some(dual_bound)),
                    best_incumbent: inc_obj,
                    hold_state: search::HoldState::None,
                    nodes_explored: global_metrics.nodes_processed().max(1),
                    work_spent_sub_ticks: global_clock.level_sub_ticks(),
                },
                incumbent: final_inc,
                ray: None,
                optimality: opt_w,
                final_basis: surviving.final_basis,
                surviving_cuts: surviving.surviving_cuts,
                surviving_clauses: surviving.surviving_clauses,
                surviving_fixings: surviving.surviving_fixings,
                surviving_pseudocosts: surviving.surviving_pseudocosts,
                heuristics: heur_ledger,
                metrics: global_metrics,
                cumulative_sub_ticks: global_clock.cumulative_sub_ticks(),
                cumulative_stats: global_clock.cumulative_stats(),
                vipr_status,
                #[cfg(feature = "vipr")]
                vipr_proof,
                root_postsolve: Some(initial_postsolve),
                root_reduced_costs,
            });
        }
        root::RootStageOutcome::Stopped {
            reason,
            best_dual_bound,
            incumbent,
            root_reduced_costs,
        } => {
            let merged_inc = commit::merge_inc(initial_incumbent, incumbent);
            let sol_count = u32::from(merged_inc.is_some());
            let final_inc = commit::maybe_run_polish(commit::PolishCallContext {
                ctx: &ctx_arc,
                mip_policy,
                current_incumbent: merged_inc,
                best_dual: best_dual_bound.as_ref(),
                global_metrics: &mut global_metrics,
                solutions_found: sol_count,
                global_clock: &mut global_clock,
                heur_ledger: &mut heur_ledger,
                cancel,
                observer,
            });
            let root_lazy_frac = ctx_arc
                .problems
                .original_problem
                .families()
                .iter()
                .any(|f| f.capabilities() == space::lazy::Capabilities::Fractional);
            let gap_closed = !root_lazy_frac
                && match (&best_dual_bound, &final_inc) {
                    (Some(lb), Some(inc)) => *lb >= inc.point.objective,
                    _ => false,
                };
            let status = if gap_closed {
                search::SolveStatus::Optimal
            } else {
                commit::strict_anytime_stop_status(final_inc.as_ref(), reason)
            };
            let opt_w = if gap_closed && let Some(ref inc) = final_inc {
                commit::build_opt_witness(&ctx_arc.problems.original_problem, inc, active_level)
            } else {
                None
            };
            let inc_obj = final_inc.as_ref().map(|i| i.point.objective.clone());
            let final_dual = if gap_closed {
                inc_obj.clone().or(best_dual_bound)
            } else {
                best_dual_bound
            };
            #[cfg(feature = "vipr")]
            let (vipr_proof, vipr_status) = if gap_closed {
                match vipr_recorder.as_mut() {
                    Some(rec) => restart::emit_root_vipr_claim(
                        rec,
                        &prob,
                        active_level,
                        mip_policy,
                        final_inc.as_ref(),
                    )?,
                    None => (None, cert::ViprStatus::NotRequested),
                }
            } else {
                (
                    None,
                    if is_vipr {
                        cert::ViprStatus::NotProven
                    } else {
                        cert::ViprStatus::NotRequested
                    },
                )
            };
            #[cfg(not(feature = "vipr"))]
            let vipr_status = if is_vipr {
                cert::ViprStatus::NotProven
            } else {
                cert::ViprStatus::NotRequested
            };
            let keep_reduced = ctx_arc.problems.postsolve.is_identity();
            let surviving = select_surviving_tables(
                keep_reduced,
                input.clone_state,
                &fixings_table,
                active_level,
            );
            return Ok(SingleLevelResult {
                outcome: search::LevelOutcome {
                    level: active_level,
                    status,
                    best_dual_bound: final_dual,
                    best_incumbent: inc_obj,
                    hold_state: search::HoldState::None,
                    nodes_explored: global_metrics.nodes_processed().max(1),
                    work_spent_sub_ticks: global_clock.level_sub_ticks(),
                },
                incumbent: final_inc,
                ray: None,
                optimality: opt_w,
                final_basis: surviving.final_basis,
                surviving_cuts: surviving.surviving_cuts,
                surviving_clauses: surviving.surviving_clauses,
                surviving_fixings: surviving.surviving_fixings,
                surviving_pseudocosts: surviving.surviving_pseudocosts,
                heuristics: heur_ledger,
                metrics: global_metrics,
                cumulative_sub_ticks: global_clock.cumulative_sub_ticks(),
                cumulative_stats: global_clock.cumulative_stats(),
                vipr_status,
                #[cfg(feature = "vipr")]
                vipr_proof,
                root_postsolve: gap_closed.then_some(initial_postsolve),
                root_reduced_costs: if gap_closed { root_reduced_costs } else { None },
            });
        }
        root::RootStageOutcome::ReadyForTree(ready) => (
            ready.frontier,
            ready.root_basis,
            ready.root_primals,
            ready.best_dual_bound,
            ready.incumbent,
            ready.root_reduced_costs,
            ready.should_restart_root,
            ready.zero_root_flags,
        ),
    };

    observer.on_event(&search::SearchEvent::StageEntered {
        stage: search::DriverStage::EpochTreeSearch,
        level: active_level,
    });

    let root_inc_kernel = root_inc
        .as_ref()
        .and_then(|inc| commit::crush_incumbent_for_pool(&ctx_arc, inc));
    let mut coord = commit::CoordinatorState::new(commit::CoordinatorInit {
        mip_policy: *mip_policy,
        frontier,
        cut_pool: input.clone_state.carried_cuts,
        fixings: fixings_table,
        incumbent: root_inc,
        incumbent_kernel_cand: root_inc_kernel,
        best_dual_bound: root_lb.clone(),
        held_limits: input.exact_held,
        root_primals,
    });
    let solve_id = exec::SolveId::new(1);
    let mut barrier_runner =
        barrier::BarrierRunner::new(execution.clone(), solve_id, &ctx_arc, mip_policy, 0)?;
    if zero_root_flags {
        barrier_runner.reset_root_cut_flags(mip_policy.cuts.strategy);
    }

    let mut restarts_done = 0_u32;
    let initial_root_dual = root_lb;
    let mut stop_reason_opt: Option<clock::StopReason> = None;
    let mut proved_infeasible_during_search = false;

    if should_restart_root
        && mip_policy.cert.mode != policy::CertifiedMode::Vipr
        && mip_policy.search.epoch.restarts_max.get() > 0
        && let Some(res) = restart::apply_root_restart(
            &mut coord,
            &mut ctx_arc,
            &mut barrier_runner,
            mip_policy,
            cancel,
            (&mut global_clock, &mut global_metrics),
        )?
    {
        if res {
            restarts_done = restarts_done.saturating_add(1);
        } else {
            proved_infeasible_during_search = true;
        }
    }
    let lazy_has_frac = ctx_arc
        .problems
        .original_problem
        .families()
        .iter()
        .any(|f| f.capabilities() == space::lazy::Capabilities::Fractional);

    let mut symmetry_first_branch_done = false;
    let mut symmetry_next_periodic_nodes = 0_u64;

    loop {
        if proved_infeasible_during_search {
            break;
        }
        if coord.frontier.is_empty() && coord.paused_tasks.is_empty() {
            break;
        }
        if let (Some(lb), Some(inc)) = (&coord.best_dual_bound, &coord.incumbent)
            && *lb >= inc.point.objective
            && !lazy_has_frac
        {
            break;
        }
        if let clock::CheckOutcome::Stop(reason) =
            search::check_budget(mip_policy, &global_clock, cancel)
        {
            stop_reason_opt = Some(reason);
            break;
        }
        let est_mem = (coord.frontier.len() as u64).saturating_mul(2_048);
        if est_mem >= mip_policy.search.epoch.tree_memory_limit.get() {
            stop_reason_opt = Some(clock::StopReason::MemoryLimit);
            break;
        }
        if let Some(node_cap) = mip_policy.search.budgets.node_limit
            && global_metrics.nodes_processed() >= node_cap.get()
        {
            stop_reason_opt = Some(clock::StopReason::WorkLimit);
            break;
        }
        if let Some(sol_cap) = mip_policy.search.budgets.solution_limit
            && coord.solutions_found >= sol_cap.get()
        {
            stop_reason_opt = Some(clock::StopReason::WorkLimit);
            break;
        }

        let should_run_sym = if mip_policy.symmetry.enabled.is_on() && !is_vipr {
            match mip_policy.symmetry.trigger {
                policy::SymmetryTrigger::Root => false,
                policy::SymmetryTrigger::FirstBranch => !symmetry_first_branch_done,
                policy::SymmetryTrigger::Periodic => {
                    !symmetry_first_branch_done
                        || global_metrics.nodes_processed() >= symmetry_next_periodic_nodes
                }
            }
        } else {
            false
        };
        if should_run_sym {
            symmetry_first_branch_done = true;
            if mip_policy.symmetry.trigger == policy::SymmetryTrigger::Periodic {
                symmetry_next_periodic_nodes = global_metrics
                    .nodes_processed()
                    .saturating_add(u64::from(mip_policy.symmetry.detection_nodes.get()));
            }
            let mut sym_clk =
                clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
            let rem_sym = search::remaining_work_sub_ticks(mip_policy, &global_clock);
            let sym_det = run_bounded_symmetry(
                &ctx_arc.problems.problem,
                mip_policy,
                rem_sym,
                cancel,
                &mut sym_clk,
            )?;
            let sd = sym_clk.take_delta();
            global_metrics.record_phase(metrics::Phase::PropagationConflict, sd.sub_ticks());
            global_clock.merge_deltas([sd]);
            if !sym_det.propagator.is_empty() {
                let mut cloned_ctx = (*ctx_arc).clone();
                cloned_ctx.symmetry = Some(Arc::new(sym_det.propagator));
                ctx_arc = Arc::new(cloned_ctx);
            }
            if let clock::CheckOutcome::Stop(reason) =
                search::check_budget(mip_policy, &global_clock, cancel)
            {
                stop_reason_opt = Some(reason);
                break;
            }
        }

        let plan = epoch::plan_epoch(epoch::EpochPlanInput {
            epoch_index: coord.epoch_index,
            num_workers: barrier_runner.num_workers(),
            frontier: &mut coord.frontier,
            paused_tasks: &mut coord.paused_tasks,
            best_incumbent: coord.incumbent.as_ref(),
            best_dual_bound: coord.best_dual_bound.as_ref(),
            search_metrics: &global_metrics,
            heur_ledger: &heur_ledger,
            mip_policy,
        });
        if plan.assignments.is_empty() {
            break;
        }

        let view = barrier_runner.build_epoch_view(barrier::EpochViewInput {
            coord: &coord,
            ctx: &ctx_arc,
            mip_policy,
            metrics: &global_metrics,
            heur_ledger: &heur_ledger,
            global_clock: &global_clock,
            #[cfg(feature = "vipr")]
            plan: &plan,
            #[cfg(feature = "vipr")]
            vipr_rec: vipr_recorder.as_ref(),
        })?;

        let results = barrier_runner.run_epoch(&plan, &view, cancel)?;
        if results.is_empty() && clock::CancelToken::any_cancelled(cancel) {
            stop_reason_opt = Some(clock::StopReason::Cancelled);
            break;
        }

        let summary = commit::commit_barrier_epoch(
            &mut coord,
            &ctx_arc,
            mip_policy,
            results,
            commit::CommitTargets {
                global_clock: &mut global_clock,
                global_metrics: &mut global_metrics,
                heur_ledger: &mut heur_ledger,
                #[cfg(feature = "vipr")]
                vipr_rec: vipr_recorder.as_mut(),
                observer,
            },
        )?;
        if summary.dual_bound_improved {
            barrier_runner.notify_dual_bound_improved();
        }
        let _ = summary.incumbent_improved;

        if let restart::RestartDecision::RestartRoot = restart::evaluate_restart(
            &coord,
            &ctx_arc,
            &global_metrics,
            mip_policy,
            restarts_done,
            initial_root_dual.as_ref(),
        ) && let Some(applied) = restart::apply_root_restart(
            &mut coord,
            &mut ctx_arc,
            &mut barrier_runner,
            mip_policy,
            cancel,
            (&mut global_clock, &mut global_metrics),
        )? {
            if applied {
                restarts_done = restarts_done.saturating_add(1);
                symmetry_first_branch_done = false;
                symmetry_next_periodic_nodes = global_metrics.nodes_processed();
            } else {
                proved_infeasible_during_search = true;
                break;
            }
        }
    }

    restart::finalize_tree_search(
        restart::TreeFinalizeInput {
            ctx: &ctx_arc,
            #[cfg(feature = "vipr")]
            prob: &prob,
            active_level,
            mip_policy,
            root_basis,
            root_postsolve: Some(initial_postsolve),
            root_reduced_costs,
            proved_infeasible: proved_infeasible_during_search,
            stop_reason: stop_reason_opt,
            #[cfg(not(feature = "vipr"))]
            is_vipr,
            cancel,
        },
        coord,
        global_clock,
        global_metrics,
        heur_ledger,
        #[cfg(feature = "vipr")]
        vipr_recorder.as_mut(),
        observer,
    )
}

struct SurvivingTables {
    final_basis: Option<basis::BasisState>,
    surviving_cuts: pool::CutPool,
    surviving_clauses: conflict::ConflictStore,
    surviving_fixings: Vec<reduced_costs::GlobalFixing>,
    surviving_pseudocosts: Option<crate::branch::pseudocost::PendingPseudocostUpdates>,
}

fn select_surviving_tables(
    keep_reduced: bool,
    clone_state: holds::LexWorkingClone,
    fixings_table: &reduced_costs::GlobalFixingTable,
    active_level: problem::objective::LevelId,
) -> SurvivingTables {
    if keep_reduced {
        SurvivingTables {
            final_basis: clone_state.carried_basis,
            surviving_cuts: clone_state.carried_cuts,
            surviving_clauses: clone_state.carried_clauses,
            surviving_fixings: fixings_table.active_slice(active_level, None),
            surviving_pseudocosts: clone_state.carried_pseudocosts,
        }
    } else {
        SurvivingTables {
            final_basis: None,
            surviving_cuts: pool::CutPool::with_capacity(0),
            surviving_clauses: conflict::ConflictStore::with_limits(1, 1),
            surviving_fixings: Vec::new(),
            surviving_pseudocosts: None,
        }
    }
}

fn run_bounded_symmetry(
    problem: &problem::Problem,
    mip_policy: &policy::MipPolicy,
    remaining_cap: Option<u64>,
    cancel: Option<&clock::CancelToken>,
    clk: &mut clock::DetClock,
) -> Result<symmetry::SymmetryDetection, search::SearchError> {
    if let Some(cap) = remaining_cap {
        let mut frame = clk.push_frame_sub_ticks(cap.max(1));
        let det = symmetry::detect_symmetries(
            problem,
            mip_policy.symmetry,
            sym_graph::DetectionContext::default(),
            cancel,
            frame.clock_mut(),
        )?;
        let _ = frame.finish();
        Ok(det)
    } else {
        Ok(symmetry::detect_symmetries(
            problem,
            mip_policy.symmetry,
            sym_graph::DetectionContext::default(),
            cancel,
            clk,
        )?)
    }
}
