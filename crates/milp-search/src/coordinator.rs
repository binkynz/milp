//! Single-level `EpochCoordinator` loop driving Node 0 -> B&C epochs -> Restarts -> Solution Polish.

use std::sync::Arc;

use milp_core::{clock, domain, exec, problem, proof, space};
use milp_cuts::pool;
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::{cert_policy, conflict, cut, metrics};
use milp_model::lp_bridge::{basis, direct};
use milp_model::policy;
use milp_presolve::{postsolve, record as presolve_record};

use crate::branch::{self, pseudocost, reduced_costs, state};
#[cfg(feature = "vipr")]
use crate::vipr_bridge;

mod metrics_merge;
mod root_helpers;
mod slice_policy;
mod tree_loop;

#[cfg(test)]
mod tests;

pub(crate) use self::metrics_merge::merge_into_metrics;
use self::root_helpers::{
    RootStopAccounting, RootStopPayload, emit_static_lex_cuts_into_coord,
    finalize_root_stop_result, map_pseudocosts_to_reduced, run_root_restart,
};
use self::slice_policy::{RestartStep, retain_tables, root_init_policy};
use self::tree_loop::{TreeResumeEnv, resume_tree_search, run_tree_search_loop};
use crate::{self as search, barrier, commit, holds, pure_lp, restart, root};

/// Execution phase mode for a single-level solve invocation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum SolvePhaseMode {
    /// Full Node 0 + branch-and-cut tree search.
    #[default]
    Full,
    /// Root-only initialization pass: presolve, root LP, and cheap constructive/rounding
    /// initialization without cuts, strong branching, sub-MIPs, or tree search.
    RootInit,
    /// Bounded tree-search quantum slice across decoupled blocks: suspends cleanly on
    /// stop without running end-of-search solution polishing.
    TreeQuantum,
}

/// Reduced-space formulation and persistent tree-search tables preserved across quantum
/// slices of the same block within one lexicographic objective level.
#[derive(Clone)]
pub(crate) struct CachedReducedState {
    pub(crate) ctx: Arc<state::LevelContext>,
    pub(crate) pseudocost_table: Option<Arc<branch::PseudocostTable>>,
    pub(crate) orig_fixings: Vec<reduced_costs::GlobalFixing>,
}

/// Suspended Node 0 root-stage state preserved across quantum slices.
pub(crate) struct ResumableRootStageState {
    pub(crate) suspended: root::SuspendedRootStage,
    pub(crate) prior_metrics: metrics::Metrics,
    pub(crate) prior_heur: heur::scheduler::HeurScheduler,
}

/// Completed Node 0 [`root::RootReadyState`] preserved between `RootInit` and `EpochTreeSearch`.
pub(crate) struct ResumableReadyState {
    pub(crate) ready: root::RootReadyState,
    pub(crate) prior_metrics: metrics::Metrics,
    pub(crate) prior_heur: heur::scheduler::HeurScheduler,
}

/// Whether static pairwise binary lex cuts for the active formulation have been emitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StaticLexEmission {
    Pending,
    Emitted,
}

pub(crate) struct DeferredRootPolish {
    lowered: Arc<direct::LoweredModel>,
    basis: basis::BasisState,
    deltas: Vec<(problem::column::Id, domain::Side, i64)>,
    cuts: Vec<(pool::StampedRowRef, cut::Cut)>,
}

mod records;
pub(crate) use self::records::{
    LevelCarryover, LevelCertResult, LevelTelemetry, PriorTreeState, ReducedCostHandoff,
    RestartRuntime, RootCarryover, SymmetryRuntime, is_column_identity, remap_pending_pseudocosts,
    run_bounded_symmetry,
};
use self::records::{
    RootStopCarryover, RootStopCert, RootStopOutcomeState, select_surviving_tables,
};

/// Suspended `EpochTreeSearch` state preserved across `TreeQuantum` slices.
pub(crate) struct ResumableTreeState {
    pub(crate) ctx_arc: Arc<state::LevelContext>,
    pub(crate) coord: commit::CoordinatorState,
    pub(crate) barrier_runner: barrier::BarrierRunner,
    pub(crate) steering: pseudocost::SteeringTable,
    pub(crate) root: RootCarryover,
    pub(crate) rc_handoff: ReducedCostHandoff,
    pub(crate) symmetry: SymmetryRuntime,
    pub(crate) restart: RestartRuntime,
    pub(crate) prior: PriorTreeState,
}

/// Resumable single-block execution state conserved across `MULTI_BLOCK_PASSES`.
pub(crate) enum ResumableBlockState {
    RootStage(Box<ResumableRootStageState>),
    ReadyForTree(Box<ResumableReadyState>),
    TreeSearch(Box<ResumableTreeState>),
}

impl ResumableBlockState {
    /// Extracts persistent working-space tables before transitioning across lexicographic levels.
    pub(crate) fn extract_working_tables(
        self,
        clone_state: &mut holds::LexWorkingClone,
        cached_reduced: &mut Option<CachedReducedState>,
    ) {
        match self {
            Self::RootStage(_) | Self::ReadyForTree(_) => {}
            Self::TreeSearch(tree) => {
                clone_state.carried_basis = tree.root.basis;
                clone_state.carried_cuts = Arc::unwrap_or_clone(tree.coord.tables.cuts.table);
                clone_state.carried_clauses = Arc::unwrap_or_clone(tree.coord.tables.clauses.table);
                clone_state.carried_fixings = tree
                    .coord
                    .fixings
                    .table
                    .active_slice(tree.ctx_arc.objective.active_level, None);
                clone_state.carried_pseudocosts = Some(tree.coord.tables.pending_pseudocosts);
                if tree.coord.primal_dual.incumbent.is_some() {
                    clone_state.carried_incumbent = tree.coord.primal_dual.incumbent;
                }
                *cached_reduced = Some(CachedReducedState {
                    ctx: tree.ctx_arc,
                    pseudocost_table: Some(tree.coord.tables.pseudocosts.table),
                    orig_fixings: tree.coord.fixings.orig_fixings,
                });
            }
        }
    }
}

/// Quantum-slice execution controls passed into [`solve_single_level_with_control`].
pub(crate) struct SliceControl {
    pub(crate) mode: SolvePhaseMode,
    pub(crate) cached_reduced: Option<CachedReducedState>,
    pub(crate) table_retention: restart::TableRetention,
    pub(crate) resumable: Option<ResumableBlockState>,
}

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
    pub(crate) carryover: LevelCarryover,
    pub(crate) heur_delta: heur::scheduler::SchedulerDelta,
    pub(crate) telemetry: LevelTelemetry,
    pub(crate) cert: LevelCertResult,
}

/// Result returned by [`solve_single_level_with_control`] carrying optional suspended state.
pub(crate) struct ControlledSliceResult {
    pub(crate) result: SingleLevelResult,
    pub(crate) resumable: Option<ResumableBlockState>,
}

/// Runs presolve, pure-LP fast path, Node 0 root stage, epoch B&C loop, restarts, and optional
/// solution polishing for one objective level under strict anytime guarantees.
pub(crate) fn solve_single_level(
    input: SingleLevelInput,
    mip_policy: &policy::MipPolicy,
    execution: &exec::Execution,
    cancel: Option<&clock::CancelToken>,
    observer: &mut dyn search::SearchObserver,
) -> Result<SingleLevelResult, search::SearchError> {
    let controlled = solve_single_level_with_control(
        input,
        SliceControl {
            mode: SolvePhaseMode::Full,
            cached_reduced: None,
            table_retention: restart::TableRetention::OnlyWhenIdentity,
            resumable: None,
        },
        mip_policy,
        execution,
        cancel,
        observer,
    )?;

    Ok(controlled.result)
}

/// Runs one full or root-init slice of a single objective level while optionally reusing a
/// cached reduced-space formulation and preserving working-space tables across quantum slices.
pub(crate) fn solve_single_level_with_control(
    mut input: SingleLevelInput,
    mut control: SliceControl,
    mip_policy: &policy::MipPolicy,
    execution: &exec::Execution,
    cancel: Option<&clock::CancelToken>,
    observer: &mut dyn search::SearchObserver,
) -> Result<ControlledSliceResult, search::SearchError> {
    let prob = Arc::new(input.clone_state.current_problem.clone());
    let active_level = input.active_level;
    let mut global_clock = clock::GlobalClock::with_historical(
        mip_policy.execution.family_weights(),
        input.historical_sub_ticks,
        input.historical_stats,
    );
    let mut global_metrics = metrics::Metrics::new();
    let mut heur_scheduler = match &control.resumable {
        Some(ResumableBlockState::RootStage(s)) => s.prior_heur.clone(),
        Some(ResumableBlockState::ReadyForTree(s)) => s.prior_heur.clone(),
        Some(ResumableBlockState::TreeSearch(s)) => s.prior.heur.clone(),
        None => heur::scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur),
    };
    let mut heur_delta = heur::scheduler::SchedulerDelta::new();
    let cert_pol = cert_policy::CertificationPolicy::from_policy(mip_policy.cert);

    if let clock::CheckOutcome::Stop(reason) =
        search::check_budget(mip_policy, &global_clock, cancel)
    {
        let mut res = restart::finalize_early_result(
            active_level,
            search::SolveStatus::UnsettledStopped { reason },
            input,
            heur_delta,
            global_metrics,
            &global_clock,
            cert_pol,
        );
        res.carryover.cached_reduced = control.cached_reduced;
        return Ok(ControlledSliceResult {
            result: res,
            resumable: control.resumable,
        });
    }

    if matches!(control.resumable, Some(ResumableBlockState::TreeSearch(_)))
        && let Some(ResumableBlockState::TreeSearch(tree)) = control.resumable.take()
    {
        return resume_tree_search(
            *tree,
            TreeResumeEnv {
                #[cfg(feature = "vipr")]
                prob: &prob,
                active_level,
                mode: control.mode,
                table_retention: control.table_retention,
                mip_policy,
                cancel,
                #[cfg(not(feature = "vipr"))]
                cert_pol,
            },
            global_clock,
            global_metrics,
            heur_scheduler,
            heur_delta,
            observer,
        );
    }

    #[cfg(feature = "vipr")]
    let mut vipr_recorder =
        vipr_bridge::init_tree_vipr_state(cert_pol, &prob, active_level, mip_policy)?;

    if control.resumable.is_none()
        && pure_lp::is_pure_lp_eligible(&prob, mip_policy, &input.held_limits)
    {
        let held_ids: Vec<problem::objective::LevelId> =
            input.held_limits.iter().map(|h| h.level()).collect();
        let lp_res = pure_lp::solve_pure_lp_with_held_levels(
            &prob,
            active_level,
            proof::HeldLevels::Only(&held_ids),
            mip_policy,
            input.clone_state.carried_basis.as_ref(),
            (cancel, &mut global_clock, &mut global_metrics),
        )?;
        let stopped_by_work_limit = matches!(
            lp_res.outcome.status,
            search::SolveStatus::FeasibleStopped {
                reason: clock::StopReason::WorkLimit
            } | search::SolveStatus::UnsettledStopped {
                reason: clock::StopReason::WorkLimit
            }
        );
        if !stopped_by_work_limit {
            search::report_dual_bound(
                observer,
                active_level,
                lp_res.outcome.best_dual_bound.as_ref(),
                lp_res.incumbent.as_ref().map(|i| &i.point.objective),
                global_clock.cumulative_sub_ticks(),
            );
        }
        if let Some(inc) = lp_res.incumbent.as_ref() {
            commit::announce_incumbent(
                observer,
                active_level,
                inc,
                global_clock.cumulative_sub_ticks(),
            );
        }
        let surviving_cuts = input.clone_state.carried_cuts;
        let surviving_clauses = input.clone_state.carried_clauses;
        let surviving_fixings = input.clone_state.carried_fixings;
        let surviving_pseudocosts = input.clone_state.carried_pseudocosts;
        return Ok(ControlledSliceResult {
            result: SingleLevelResult {
                outcome: lp_res.outcome,
                incumbent: lp_res.incumbent,
                ray: lp_res.ray,
                optimality: lp_res.optimality,
                carryover: LevelCarryover {
                    final_basis: lp_res.basis,
                    surviving_cuts,
                    surviving_clauses,
                    surviving_fixings,
                    surviving_pseudocosts,
                    root_postsolve: Some(Arc::new(postsolve::Postsolve::identity())),
                    root_reduced_costs: lp_res.reduced_costs,
                    cached_reduced: control.cached_reduced,
                },
                heur_delta,
                telemetry: LevelTelemetry {
                    metrics: global_metrics,
                    cumulative_sub_ticks: global_clock.cumulative_sub_ticks(),
                    cumulative_stats: global_clock.cumulative_stats(),
                },
                cert: LevelCertResult {
                    vipr_status: crate::ViprStatus::NotRequested,
                    #[cfg(feature = "vipr")]
                    vipr_proof: None,
                },
            },
            resumable: None,
        });
    }

    let mut pre_clk =
        clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
    let mut fixings_table = reduced_costs::GlobalFixingTable::new();
    let (ctx_arc, carried_pseudocost_table, carried_orig_fixings) = if let Some(cached) =
        control.cached_reduced
    {
        let _ = fixings_table.merge_fixings(&input.clone_state.carried_fixings);
        (cached.ctx, cached.pseudocost_table, cached.orig_fixings)
    } else {
        observer.on_event(&search::SearchEvent::StageEntered {
            stage: search::DriverStage::Presolve,
            level: active_level,
        });
        let acceptance = if prob.families().is_empty() {
            space::Acceptance::Every
        } else {
            space::Acceptance::Refusing
        };
        let mut presolve_pol = mip_policy.presolve;
        if cert_pol.emit_vipr_certificate {
            presolve_pol.enabled = policy::Switch::Off;
        }
        let (presolve_out, pre_spent) = restart::run_bounded_presolve(
            &prob,
            presolve_pol,
            acceptance,
            mip_policy,
            heur_scheduler.ablation_overrides(),
            (&mut global_clock, &mut pre_clk),
            cancel,
        )?;
        global_metrics.record_phase(metrics::Phase::Presolve, pre_spent);

        let mut level_ctx = match presolve_out {
            presolve_record::Outcome::Infeasible { .. } => {
                #[cfg(feature = "vipr")]
                let (vipr_proof, vipr_status) = vipr_bridge::emit_root_vipr_opt(
                    vipr_recorder
                        .as_mut()
                        .and_then(vipr_bridge::TreeViprState::as_active_mut),
                    &prob,
                    active_level,
                    mip_policy,
                    None,
                    &mut global_clock,
                )?;
                #[cfg(not(feature = "vipr"))]
                let vipr_status = if cert_pol.emit_vipr_certificate {
                    crate::ViprStatus::NotProven
                } else {
                    crate::ViprStatus::NotRequested
                };
                return Ok(ControlledSliceResult {
                    result: SingleLevelResult {
                        outcome: search::LevelOutcome {
                            level: active_level,
                            status: search::SolveStatus::Infeasible,
                            best_dual_bound: None,
                            best_incumbent: None,
                            hold_state: search::HoldState::None,
                            nodes_explored: 0,
                            work_spent_sub_ticks: global_clock.level_sub_ticks(),
                            incumbent_trail: search::IncumbentTrail::default(),
                        },
                        incumbent: None,
                        ray: None,
                        optimality: None,
                        carryover: LevelCarryover {
                            final_basis: input.clone_state.carried_basis,
                            surviving_cuts: input.clone_state.carried_cuts,
                            surviving_clauses: input.clone_state.carried_clauses,
                            surviving_fixings: input.clone_state.carried_fixings,
                            surviving_pseudocosts: input.clone_state.carried_pseudocosts,
                            root_postsolve: None,
                            root_reduced_costs: None,
                            cached_reduced: None,
                        },
                        heur_delta,
                        telemetry: LevelTelemetry {
                            metrics: global_metrics,
                            cumulative_sub_ticks: global_clock.cumulative_sub_ticks(),
                            cumulative_stats: global_clock.cumulative_stats(),
                        },
                        cert: LevelCertResult {
                            vipr_status,
                            #[cfg(feature = "vipr")]
                            vipr_proof,
                        },
                    },
                    resumable: None,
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

        if cert_pol.permits_symmetry(mip_policy.symmetry.enabled)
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

        let built_ctx = Arc::new(level_ctx);
        if built_ctx.problems.postsolve.is_identity() {
            let _ = fixings_table.merge_fixings(&input.clone_state.carried_fixings);
        } else {
            input.clone_state.carried_cuts = pool::CutPool::with_capacity(
                usize::try_from(mip_policy.cuts.pool_capacity.get()).unwrap_or(4_096),
            );
            if !is_column_identity(&built_ctx.problems.postsolve) {
                input.clone_state.carried_basis = None;
            }
            input.clone_state.carried_clauses =
                conflict::ConflictStore::from_policy(&mip_policy.kernel);
            input.clone_state.carried_pseudocosts = input
                .clone_state
                .carried_pseudocosts
                .take()
                .and_then(|pending| {
                    map_pseudocosts_to_reduced(pending, &built_ctx.problems.postsolve)
                });
            if let Some(fates) = built_ctx.problems.postsolve.column_fates() {
                let mapped: Vec<_> = input
                    .clone_state
                    .carried_fixings
                    .iter()
                    .filter_map(|fix| {
                        let &postsolve::Fate::Kept(red_col) = fates.get(fix.column.slot())? else {
                            return None;
                        };
                        (built_ctx
                            .problems
                            .postsolve
                            .unmerged_original_column(red_col)
                            == Some(fix.column))
                        .then(|| {
                            reduced_costs::GlobalFixing::new(
                                red_col,
                                fix.side,
                                fix.value,
                                fix.validity,
                            )
                        })
                    })
                    .collect();
                let _ = fixings_table.merge_fixings(&mapped);
            }
        }
        (built_ctx, None, Vec::new())
    };

    let initial_postsolve = Arc::clone(&ctx_arc.problems.postsolve);

    let (ready, prior_metrics, prior_heur) = match control.resumable.take() {
        Some(ResumableBlockState::ReadyForTree(mut ready_state)) => {
            ready_state.ready.bounds.incumbent = commit::merge_inc(
                input.clone_state.carried_incumbent.take(),
                ready_state.ready.bounds.incumbent,
            );
            (
                ready_state.ready,
                ready_state.prior_metrics,
                ready_state.prior_heur,
            )
        }
        other_resumable => {
            let (resume_root, mut prior_metrics, prior_heur, initial_incumbent) =
                match other_resumable {
                    Some(ResumableBlockState::RootStage(root_state)) => {
                        let inc = commit::merge_inc(
                            input.clone_state.carried_incumbent.take(),
                            root_state.suspended.incumbent.clone(),
                        );
                        (
                            Some(Box::new(root_state.suspended)),
                            root_state.prior_metrics,
                            root_state.prior_heur,
                            inc,
                        )
                    }
                    _ => {
                        let inc = commit::verify_carried_or_warm_incumbent(
                            &ctx_arc,
                            mip_policy,
                            commit::StartOffers {
                                carried: input.clone_state.carried_incumbent.take(),
                                warm_starts: &input.warm_start_points,
                                discovery: search::Discovery::new(
                                    heur::ExecutionStage::PreLp,
                                    metrics::Phase::RootHeuristics,
                                    global_clock.cumulative_sub_ticks(),
                                ),
                            },
                            &input.exact_held,
                            cancel,
                            &mut pre_clk,
                        );
                        let wd = pre_clk.take_delta();
                        global_clock.merge_deltas([wd]);
                        if let Some(ref inc_rec) = inc {
                            observer.on_event(&search::SearchEvent::IncumbentAccepted {
                                level: active_level,
                                objective: inc_rec.point.objective.clone(),
                                source: inc_rec.point.source,
                                cumulative_sub_ticks: global_clock.cumulative_sub_ticks(),
                            });
                        }
                        (None, metrics::Metrics::new(), heur_scheduler.clone(), inc)
                    }
                };

            if let clock::CheckOutcome::Stop(reason) =
                search::check_budget(mip_policy, &global_clock, cancel)
            {
                let status = commit::strict_anytime_stop_status(initial_incumbent.as_ref(), reason);
                let inc_obj = initial_incumbent
                    .as_ref()
                    .map(|i| i.point.objective.clone());
                let keep_reduced = retain_tables(control.table_retention, &ctx_arc);
                let surviving = select_surviving_tables(
                    keep_reduced,
                    input.clone_state,
                    &fixings_table,
                    active_level,
                );
                let cached_reduced = Some(CachedReducedState {
                    ctx: ctx_arc,
                    pseudocost_table: keep_reduced.then_some(carried_pseudocost_table).flatten(),
                    orig_fixings: if keep_reduced {
                        carried_orig_fixings
                    } else {
                        Vec::new()
                    },
                });
                let resumable = resume_root.map(|suspended| {
                    ResumableBlockState::RootStage(Box::new(ResumableRootStageState {
                        suspended: *suspended,
                        prior_metrics,
                        prior_heur: heur_scheduler.clone(),
                    }))
                });
                return Ok(ControlledSliceResult {
                    result: SingleLevelResult {
                        outcome: search::LevelOutcome {
                            level: active_level,
                            status,
                            best_dual_bound: None,
                            best_incumbent: inc_obj,
                            hold_state: search::HoldState::None,
                            nodes_explored: 0,
                            work_spent_sub_ticks: global_clock.level_sub_ticks(),
                            incumbent_trail: search::IncumbentTrail::default(),
                        },
                        incumbent: initial_incumbent,
                        ray: None,
                        optimality: None,
                        carryover: LevelCarryover {
                            final_basis: surviving.final_basis,
                            surviving_cuts: surviving.surviving_cuts,
                            surviving_clauses: surviving.surviving_clauses,
                            surviving_fixings: surviving.surviving_fixings,
                            surviving_pseudocosts: surviving.surviving_pseudocosts,
                            root_postsolve: Some(Arc::clone(&initial_postsolve)),
                            root_reduced_costs: None,
                            cached_reduced,
                        },
                        heur_delta,
                        telemetry: LevelTelemetry {
                            metrics: global_metrics,
                            cumulative_sub_ticks: global_clock.cumulative_sub_ticks(),
                            cumulative_stats: global_clock.cumulative_stats(),
                        },
                        cert: LevelCertResult {
                            vipr_status: if cert_pol.emit_vipr_certificate {
                                crate::ViprStatus::NotProven
                            } else {
                                crate::ViprStatus::NotRequested
                            },
                            #[cfg(feature = "vipr")]
                            vipr_proof: None,
                        },
                    },
                    resumable,
                });
            }

            let prior_root_lp_sub_ticks = prior_metrics.phase_sub_ticks(metrics::Phase::RootLp);
            let root_policy = match control.mode {
                SolvePhaseMode::Full | SolvePhaseMode::TreeQuantum => *mip_policy,
                SolvePhaseMode::RootInit => root_init_policy(mip_policy),
            };
            let cut_schedule = if control.mode == SolvePhaseMode::RootInit
                && mip_policy.cuts.enabled.is_on()
                && !cert_pol.require_certified_cuts
                && mip_policy.cuts.root_rounds.get() > 0
                && mip_policy.search.cut_loop.adaptive_root_pass_base.get() > 0
            {
                root::RootCutSchedule::DeferToNextSlice
            } else if control.mode == SolvePhaseMode::TreeQuantum {
                root::RootCutSchedule::RunInStage3Resumable
            } else {
                root::RootCutSchedule::RunInStage3
            };
            let held_level_ids: Vec<problem::objective::LevelId> =
                input.held_limits.iter().map(|h| h.level()).collect();
            let root_out = root::run_root_stage(
                root::RootStageRequest {
                    ctx: &ctx_arc,
                    mip_policy: &root_policy,
                    execution,
                    carried_incumbent: initial_incumbent.clone(),
                    exact_held: &input.exact_held,
                    held_levels: proof::HeldLevels::Only(&held_level_ids),
                    cancel,
                    state: root::RootStageResume {
                        warm_basis: input.clone_state.carried_basis.as_ref(),
                        resume: resume_root,
                        prior_root_lp_sub_ticks,
                        prior_lp_cost: prior_metrics.lp_cost(),
                    },
                    schedule: root::RootStageSchedule {
                        cut_schedule,
                        pre_lp_cap: mip_policy.search.budgets.root_stage_cap,
                    },
                },
                root::RootStageTargets {
                    cut_pool: &mut input.clone_state.carried_cuts,
                    fixings: &mut fixings_table,
                    global_clock: &mut global_clock,
                    global_metrics: &mut global_metrics,
                    heur_scheduler: &mut heur_scheduler,
                    heur_delta: &mut heur_delta,
                    observer,
                },
            )?;

            match root_out {
                root::RootStageOutcome::Infeasible => {
                    #[cfg(feature = "vipr")]
                    let (vipr_proof, vipr_status) = vipr_bridge::emit_root_vipr_opt(
                        vipr_recorder
                            .as_mut()
                            .and_then(vipr_bridge::TreeViprState::as_active_mut),
                        &prob,
                        active_level,
                        mip_policy,
                        None,
                        &mut global_clock,
                    )?;
                    #[cfg(not(feature = "vipr"))]
                    let vipr_status = if cert_pol.emit_vipr_certificate {
                        crate::ViprStatus::NotProven
                    } else {
                        crate::ViprStatus::NotRequested
                    };
                    let mut res = restart::finalize_early_result(
                        active_level,
                        search::SolveStatus::Infeasible,
                        input,
                        heur_delta,
                        global_metrics,
                        &global_clock,
                        cert_pol,
                    );
                    res.cert.vipr_status = vipr_status;
                    #[cfg(feature = "vipr")]
                    {
                        res.cert.vipr_proof = vipr_proof;
                    }
                    return Ok(ControlledSliceResult {
                        result: res,
                        resumable: None,
                    });
                }
                root::RootStageOutcome::Unbounded { ray, incumbent } => {
                    let final_inc = commit::merge_inc(initial_incumbent, incumbent);
                    let orig_prob = &ctx_arc.problems.original_problem;
                    let base_pt = final_inc.as_ref().map(|inc| inc.point.values.as_slice());
                    let held_ids: Vec<problem::objective::LevelId> =
                        input.held_limits.iter().map(|h| h.level()).collect();
                    // The root's ray lives in the presolved columns; the result's in this block's.
                    // Without one verified at a feasible point (or indicator/lazy-free linear
                    // ray), the level never claims unboundedness.
                    let mut ray_clock = clock::DetClock::new(
                        clock::WorkerId::MAIN,
                        mip_policy.execution.family_weights(),
                    );
                    let ray = pure_lp::original_ray_at_with_held_levels(
                        ray,
                        orig_prob,
                        active_level,
                        proof::HeldLevels::Only(&held_ids),
                        base_pt,
                        (mip_policy, cancel),
                        &mut ray_clock,
                    );
                    global_clock.merge_deltas([ray_clock.take_delta()]);
                    let valid_at_orig = base_pt.is_some()
                        || !search::recession::has_unfixed_indicators_or_families(orig_prob);
                    let (status, verified_ray) = match ray {
                        Ok(r) if final_inc.is_some() && valid_at_orig => {
                            (search::SolveStatus::Unbounded, Some(r))
                        }
                        Ok(r) if final_inc.is_none() => {
                            (search::SolveStatus::InfeasibleOrUnbounded, Some(r))
                        }
                        Ok(_) => (
                            commit::strict_anytime_stop_status(
                                final_inc.as_ref(),
                                clock::StopReason::Fault,
                            ),
                            None,
                        ),
                        Err(reason) => (
                            commit::strict_anytime_stop_status(final_inc.as_ref(), reason),
                            None,
                        ),
                    };
                    return Ok(ControlledSliceResult {
                        result: SingleLevelResult {
                            outcome: search::LevelOutcome {
                                level: active_level,
                                status,
                                best_dual_bound: None,
                                best_incumbent: final_inc
                                    .as_ref()
                                    .map(|i| i.point.objective.clone()),
                                hold_state: search::HoldState::None,
                                nodes_explored: global_metrics.nodes_processed().max(1),
                                work_spent_sub_ticks: global_clock.level_sub_ticks(),
                                incumbent_trail: search::IncumbentTrail::default(),
                            },
                            incumbent: final_inc,
                            ray: verified_ray,
                            optimality: None,
                            carryover: LevelCarryover {
                                final_basis: input.clone_state.carried_basis,
                                surviving_cuts: input.clone_state.carried_cuts,
                                surviving_clauses: input.clone_state.carried_clauses,
                                surviving_fixings: fixings_table.active_slice(active_level, None),
                                surviving_pseudocosts: input.clone_state.carried_pseudocosts,
                                root_postsolve: None,
                                root_reduced_costs: None,
                                cached_reduced: None,
                            },
                            heur_delta,
                            telemetry: LevelTelemetry {
                                metrics: global_metrics,
                                cumulative_sub_ticks: global_clock.cumulative_sub_ticks(),
                                cumulative_stats: global_clock.cumulative_stats(),
                            },
                            cert: LevelCertResult {
                                vipr_status: if cert_pol.emit_vipr_certificate {
                                    crate::ViprStatus::NotProven
                                } else {
                                    crate::ViprStatus::NotRequested
                                },
                                #[cfg(feature = "vipr")]
                                vipr_proof: None,
                            },
                        },
                        resumable: None,
                    });
                }
                root::RootStageOutcome::Optimal {
                    incumbent,
                    dual_bound,
                    root_reduced_costs,
                } => {
                    search::report_dual_bound(
                        observer,
                        active_level,
                        Some(&dual_bound),
                        Some(&incumbent.point.objective),
                        global_clock.cumulative_sub_ticks(),
                    );
                    let final_inc = commit::maybe_run_polish(commit::PolishCallContext {
                        ctx: &ctx_arc,
                        mip_policy: &root_policy,
                        current_incumbent: Some(incumbent),
                        held_limits: &input.exact_held,
                        best_dual: Some(&dual_bound),
                        global_metrics: &mut global_metrics,
                        solutions_found: 1,
                        global_clock: &mut global_clock,
                        heur_scheduler: &mut heur_scheduler,
                        heur_delta: &mut heur_delta,
                        cancel,
                        observer,
                    });
                    let opt_w = final_inc.as_ref().and_then(|inc| {
                        commit::build_opt_witness(
                            &ctx_arc.problems.original_problem,
                            inc,
                            active_level,
                        )
                    });
                    #[cfg(feature = "vipr")]
                    let (vipr_proof, vipr_status) = vipr_bridge::emit_root_vipr_opt(
                        vipr_recorder
                            .as_mut()
                            .and_then(vipr_bridge::TreeViprState::as_active_mut),
                        &prob,
                        active_level,
                        mip_policy,
                        final_inc.as_ref(),
                        &mut global_clock,
                    )?;
                    #[cfg(not(feature = "vipr"))]
                    let vipr_status = if cert_pol.emit_vipr_certificate {
                        crate::ViprStatus::NotProven
                    } else {
                        crate::ViprStatus::NotRequested
                    };
                    let inc_obj = final_inc.as_ref().map(|i| i.point.objective.clone());
                    let keep_reduced = retain_tables(control.table_retention, &ctx_arc);
                    let surviving = select_surviving_tables(
                        keep_reduced,
                        input.clone_state,
                        &fixings_table,
                        active_level,
                    );
                    let cached_reduced = Some(CachedReducedState {
                        ctx: ctx_arc,
                        pseudocost_table: keep_reduced
                            .then_some(carried_pseudocost_table)
                            .flatten(),
                        orig_fixings: if keep_reduced {
                            carried_orig_fixings
                        } else {
                            Vec::new()
                        },
                    });
                    return Ok(ControlledSliceResult {
                        result: SingleLevelResult {
                            outcome: search::LevelOutcome {
                                level: active_level,
                                status: search::SolveStatus::Optimal,
                                best_dual_bound: inc_obj.clone().or(Some(dual_bound)),
                                best_incumbent: inc_obj,
                                hold_state: search::HoldState::None,
                                nodes_explored: global_metrics.nodes_processed().max(1),
                                work_spent_sub_ticks: global_clock.level_sub_ticks(),
                                incumbent_trail: search::IncumbentTrail::default(),
                            },
                            incumbent: final_inc,
                            ray: None,
                            optimality: opt_w,
                            carryover: LevelCarryover {
                                final_basis: surviving.final_basis,
                                surviving_cuts: surviving.surviving_cuts,
                                surviving_clauses: surviving.surviving_clauses,
                                surviving_fixings: surviving.surviving_fixings,
                                surviving_pseudocosts: surviving.surviving_pseudocosts,
                                root_postsolve: Some(initial_postsolve),
                                root_reduced_costs,
                                cached_reduced,
                            },
                            heur_delta,
                            telemetry: LevelTelemetry {
                                metrics: global_metrics,
                                cumulative_sub_ticks: global_clock.cumulative_sub_ticks(),
                                cumulative_stats: global_clock.cumulative_stats(),
                            },
                            cert: LevelCertResult {
                                vipr_status,
                                #[cfg(feature = "vipr")]
                                vipr_proof,
                            },
                        },
                        resumable: None,
                    });
                }
                root::RootStageOutcome::Stopped {
                    reason,
                    best_dual_bound,
                    incumbent,
                    root_reduced_costs,
                    suspended,
                    candidate_ray,
                } => {
                    let merged_inc = commit::merge_inc(initial_incumbent, incumbent);
                    let final_inc = if control.mode == SolvePhaseMode::Full
                        && !matches!(
                            reason,
                            clock::StopReason::WorkLimit | clock::StopReason::Cancelled
                        ) {
                        let sol_count = u32::from(merged_inc.is_some());
                        commit::maybe_run_polish(commit::PolishCallContext {
                            ctx: &ctx_arc,
                            mip_policy: &root_policy,
                            current_incumbent: merged_inc,
                            held_limits: &input.exact_held,
                            best_dual: best_dual_bound.as_ref(),
                            global_metrics: &mut global_metrics,
                            solutions_found: sol_count,
                            global_clock: &mut global_clock,
                            heur_scheduler: &mut heur_scheduler,
                            heur_delta: &mut heur_delta,
                            cancel,
                            observer,
                        })
                    } else {
                        merged_inc
                    };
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
                    let resumable = if control.mode != SolvePhaseMode::Full && !gap_closed {
                        suspended.map(|mut susp| {
                            susp.incumbent = commit::merge_inc(susp.incumbent, final_inc.clone());
                            if let root::RootResumePoint::ParRoot {
                                root_basis: Some(ref bas),
                                ..
                            }
                            | root::RootResumePoint::RootCuts {
                                root_basis: Some(ref bas),
                                ..
                            }
                            | root::RootResumePoint::Stage4 {
                                root_basis: Some(ref bas),
                                ..
                            } = susp.point
                            {
                                input.clone_state.carried_basis = Some(bas.clone());
                            }
                            merge_into_metrics(&mut prior_metrics, &global_metrics);
                            ResumableBlockState::RootStage(Box::new(ResumableRootStageState {
                                suspended: *susp,
                                prior_metrics,
                                prior_heur: heur_scheduler.clone(),
                            }))
                        })
                    } else {
                        None
                    };
                    let inf_or_unb_ray = if final_inc.is_none()
                        && resumable.is_none()
                        && reason != clock::StopReason::Cancelled
                        && let Some(ray) = candidate_ray
                    {
                        let held_ids: Vec<problem::objective::LevelId> =
                            input.held_limits.iter().map(|h| h.level()).collect();
                        let mut ray_clock = clock::DetClock::new(
                            clock::WorkerId::MAIN,
                            mip_policy.execution.family_weights(),
                        );
                        let orig = pure_lp::original_ray_at_with_held_levels(
                            Some(ray),
                            &ctx_arc.problems.original_problem,
                            active_level,
                            proof::HeldLevels::Only(&held_ids),
                            None,
                            (mip_policy, cancel),
                            &mut ray_clock,
                        )
                        .ok();
                        global_clock.merge_deltas([ray_clock.take_delta()]);
                        orig
                    } else {
                        None
                    };
                    return finalize_root_stop_result(
                        RootStopPayload {
                            active_level,
                            outcome: RootStopOutcomeState {
                                reason,
                                best_dual_bound,
                                final_inc,
                                infeasible_or_unbounded_ray: inf_or_unb_ray,
                                root_reduced_costs,
                            },
                            carryover: RootStopCarryover {
                                initial_postsolve,
                                table_retention: control.table_retention,
                                carried_pseudocost_table,
                                carried_orig_fixings,
                            },
                            resumable,
                            cert: RootStopCert {
                                cert_pol,
                                #[cfg(feature = "vipr")]
                                prob: &prob,
                                #[cfg(feature = "vipr")]
                                mip_policy,
                                #[cfg(feature = "vipr")]
                                vipr_recorder: vipr_recorder
                                    .as_mut()
                                    .and_then(vipr_bridge::TreeViprState::as_active_mut),
                                #[cfg(not(feature = "vipr"))]
                                _marker: std::marker::PhantomData,
                            },
                        },
                        ctx_arc,
                        input.clone_state,
                        &fixings_table,
                        RootStopAccounting {
                            global_metrics,
                            heur_delta,
                            global_clock,
                        },
                    );
                }
                root::RootStageOutcome::ReadyForTree(ready) => {
                    if control.mode == SolvePhaseMode::RootInit {
                        input.clone_state.carried_basis = ready.model.root_basis.clone();
                        let root_lazy_frac = ctx_arc
                            .problems
                            .original_problem
                            .families()
                            .iter()
                            .any(|f| f.capabilities() == space::lazy::Capabilities::Fractional);
                        let gap_closed = !root_lazy_frac
                            && match (&ready.bounds.best_dual_bound, &ready.bounds.incumbent) {
                                (Some(lb), Some(inc)) => *lb >= inc.point.objective,
                                _ => false,
                            };
                        let best_dual_bound = ready.bounds.best_dual_bound.clone();
                        let final_inc = ready.bounds.incumbent.clone();
                        let root_reduced_costs = if gap_closed {
                            ready.model.root_reduced_costs.clone()
                        } else {
                            None
                        };
                        let resumable = if !gap_closed {
                            merge_into_metrics(&mut prior_metrics, &global_metrics);
                            Some(ResumableBlockState::ReadyForTree(Box::new(
                                ResumableReadyState {
                                    ready: *ready,
                                    prior_metrics,
                                    prior_heur: heur_scheduler.clone(),
                                },
                            )))
                        } else {
                            None
                        };
                        return finalize_root_stop_result(
                            RootStopPayload {
                                active_level,
                                outcome: RootStopOutcomeState {
                                    reason: clock::StopReason::WorkLimit,
                                    best_dual_bound,
                                    final_inc,
                                    infeasible_or_unbounded_ray: None,
                                    root_reduced_costs,
                                },
                                carryover: RootStopCarryover {
                                    initial_postsolve,
                                    table_retention: control.table_retention,
                                    carried_pseudocost_table,
                                    carried_orig_fixings,
                                },
                                resumable,
                                cert: RootStopCert {
                                    cert_pol,
                                    #[cfg(feature = "vipr")]
                                    prob: &prob,
                                    #[cfg(feature = "vipr")]
                                    mip_policy,
                                    #[cfg(feature = "vipr")]
                                    vipr_recorder: vipr_recorder
                                        .as_mut()
                                        .and_then(vipr_bridge::TreeViprState::as_active_mut),
                                    #[cfg(not(feature = "vipr"))]
                                    _marker: std::marker::PhantomData,
                                },
                            },
                            ctx_arc,
                            input.clone_state,
                            &fixings_table,
                            RootStopAccounting {
                                global_metrics,
                                heur_delta,
                                global_clock,
                            },
                        );
                    }
                    (*ready, prior_metrics, prior_heur)
                }
            }
        }
    };

    let lowered = ready.model.lowered;
    let frontier = ready.frontier;
    let root_basis = ready.model.root_basis;
    let root_primals = ready.model.root_primals;
    let root_lb = ready.bounds.best_dual_bound;
    let root_inc = ready.bounds.incumbent;
    let root_reduced_costs = ready.model.root_reduced_costs;
    let zero_root_flags = ready.handoff.zero_root_flags;
    let root_deltas = ready.handoff.root_deltas;
    let root_cuts = ready.handoff.root_cuts;
    let initial_worker0_lp = ready.handoff.initial_worker0_lp;
    let root_completion = ready.completion;
    let candidate_ray = ready.bounds.candidate_ray;

    let mut initial_kernel_pool = Vec::new();
    for vi in &ready.bounds.verified_incumbents {
        if let Some(crushed) = commit::crush_incumbent_for_pool(&ctx_arc, vi) {
            initial_kernel_pool.push(crushed);
        }
    }
    if let Some(ref inc) = root_inc
        && let Some(crushed) = commit::crush_incumbent_for_pool(&ctx_arc, inc)
    {
        initial_kernel_pool.push(crushed);
    }
    let mut coord = commit::CoordinatorState::new(commit::CoordinatorInit {
        mip_policy: *mip_policy,
        frontier,
        cut_pool: input.clone_state.carried_cuts,
        fixings: fixings_table,
        incumbent: root_inc,
        incumbent_kernel_pool: initial_kernel_pool,
        best_dual_bound: root_lb.clone(),
        held_limits: input.exact_held,
        root_primals,
    });
    coord.primal_dual.held_level_ids = input
        .held_limits
        .iter()
        .map(space::hold::Hold::level)
        .collect();
    coord.primal_dual.candidate_ray = candidate_ray;
    if input.clone_state.carried_clauses.unit_count() > 0
        || input.clone_state.carried_clauses.live_multi_count() > 0
    {
        coord.tables.clauses.table = Arc::new(input.clone_state.carried_clauses);
        coord.tables.clauses.rev = coord.tables.clauses.rev.saturating_add(1);
    }
    if let Some(ps_table) = carried_pseudocost_table {
        coord.tables.pseudocosts.table = ps_table;
        coord.tables.pseudocosts.rev = coord.tables.pseudocosts.rev.saturating_add(1);
    } else if let Some(mut pending) = input.clone_state.carried_pseudocosts.clone()
        && (!pending.observations.is_empty()
            || !pending.sb_rounds.is_empty()
            || pending.cooldown_steps > 0)
    {
        pending.flush_into(
            Arc::make_mut(&mut coord.tables.pseudocosts.table),
            mip_policy.branch.scoring,
            mip_policy.branch.sb_backoff,
        );
        coord.tables.pseudocosts.rev = coord.tables.pseudocosts.rev.saturating_add(1);
    }
    if let Some(pending) = input.clone_state.carried_pseudocosts {
        coord.tables.pending_pseudocosts = pending;
    }
    if !carried_orig_fixings.is_empty() {
        coord.fixings.orig_fixings = carried_orig_fixings;
    }
    if coord.primal_dual.incumbent.is_some() {
        let _ = commit::apply_incumbent_reduced_cost_fixings(
            &mut coord,
            &ctx_arc,
            mip_policy,
            root_reduced_costs.as_ref(),
        );
    }
    let solve_id = exec::SolveId::new(1);
    let mut barrier_runner = barrier::BarrierRunner::new_with_lowered(
        execution.clone(),
        solve_id,
        &ctx_arc,
        Arc::clone(&lowered),
        root_basis.as_ref(),
        mip_policy,
        0,
    )?;
    if let Some((init_lp, init_cuts)) = initial_worker0_lp {
        barrier_runner = barrier_runner.with_initial_worker0_lp(init_lp, init_cuts);
    }
    barrier_runner = barrier_runner.with_root_completion(root_completion);
    if zero_root_flags {
        barrier_runner.reset_root_cut_flags(mip_policy.cuts.strategy);
    }

    let mut steering = pseudocost::SteeringTable::new();
    steering.apply_pending(&coord.tables.pending_pseudocosts);

    let initial_root_dual = root_lb;
    barrier_runner.sync_steering(&mut steering);

    let root_sub_mip_sub_ticks = prior_metrics
        .phase_sub_ticks(metrics::Phase::SubMip)
        .saturating_add(global_metrics.phase_sub_ticks(metrics::Phase::SubMip));
    let restart_monitor = restart::RestartMonitor::new(
        prior_metrics
            .phase_sub_ticks(metrics::Phase::NodeLp)
            .saturating_add(global_metrics.phase_sub_ticks(metrics::Phase::NodeLp)),
        coord.primal_dual.best_dual_bound.as_ref(),
        coord.primal_dual.incumbent.as_ref(),
    );
    let deferred_root_polish = if !cert_pol.emit_vipr_certificate {
        root_basis.as_ref().map(|bas| DeferredRootPolish {
            lowered: Arc::clone(&lowered),
            basis: bas.clone(),
            deltas: root_deltas,
            cuts: root_cuts,
        })
    } else {
        None
    };
    let mut tree_state = ResumableTreeState {
        ctx_arc,
        coord,
        barrier_runner,
        steering,
        root: RootCarryover {
            basis: root_basis,
            deferred_polish: deferred_root_polish,
            initial_postsolve,
            initial_root_dual,
            sub_mip_sub_ticks: root_sub_mip_sub_ticks,
        },
        rc_handoff: ReducedCostHandoff {
            root: root_reduced_costs,
            entry: None,
        },
        symmetry: SymmetryRuntime::default(),
        restart: RestartRuntime {
            restarts_done: 0,
            monitor: restart_monitor,
            pending_root: None,
        },
        prior: PriorTreeState {
            metrics: prior_metrics,
            heur: prior_heur,
            #[cfg(feature = "vipr")]
            vipr_recorder,
        },
    };
    if tree_state.ctx_arc.symmetry.is_some() {
        let mut root_sym_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
        emit_static_lex_cuts_into_coord(
            &mut tree_state.coord,
            &tree_state.ctx_arc,
            mip_policy,
            &mut root_sym_clk,
        );
        let sd = root_sym_clk.take_delta();
        global_metrics.record_phase(metrics::Phase::PropagationConflict, sd.sub_ticks());
        global_clock.merge_deltas([sd]);
        tree_state.symmetry.lex_cuts = StaticLexEmission::Emitted;
    }
    let env = TreeResumeEnv {
        #[cfg(feature = "vipr")]
        prob: &prob,
        active_level,
        mode: control.mode,
        table_retention: control.table_retention,
        mip_policy,
        cancel,
        #[cfg(not(feature = "vipr"))]
        cert_pol,
    };

    let initial_restart = if restart::should_restart_at_tree_entry(
        &tree_state.coord,
        &tree_state.ctx_arc,
        mip_policy,
        tree_state.restart.restarts_done,
    ) {
        run_root_restart(
            &mut tree_state,
            None,
            &env,
            (
                &mut global_clock,
                &mut global_metrics,
                &mut heur_scheduler,
                &mut heur_delta,
            ),
            observer,
        )?
    } else {
        RestartStep::Continue
    };

    run_tree_search_loop(
        tree_state,
        initial_restart,
        env,
        global_clock,
        global_metrics,
        (heur_scheduler, heur_delta),
        observer,
    )
}
