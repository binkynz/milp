//! Single-level `EpochCoordinator` loop driving Node 0 -> B&C epochs -> Restarts -> Solution Polish.

use std::sync::Arc;

use milp_core::{clock, domain, exec, problem, proof, space};
use milp_exact::number;

use crate::branch::{self, eval, pseudocost, reduced_costs, state, store};
use crate::cert;
use crate::cuts::{cut, pool};
use crate::heur;
use crate::kernel::{conflict, metrics, regime, trail};
use crate::lp_bridge::{basis, direct, session};
use crate::policy;
use crate::presolve::{postsolve, record as presolve_record};
use crate::search;
use crate::search::{barrier, commit, epoch, holds, pure_lp, restart, root};
use crate::symmetry::{self, graph as sym_graph};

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

/// Suspended `EpochTreeSearch` state preserved across `TreeQuantum` slices.
pub(crate) struct ResumableTreeState {
    pub(crate) ctx_arc: Arc<state::LevelContext>,
    pub(crate) coord: commit::CoordinatorState,
    pub(crate) barrier_runner: barrier::BarrierRunner,
    pub(crate) steering: pseudocost::SteeringTable,
    pub(crate) root_basis: Option<basis::BasisState>,
    pub(crate) deferred_root_polish: Option<DeferredRootPolish>,
    pub(crate) initial_postsolve: Arc<postsolve::Postsolve>,
    pub(crate) root_reduced_costs: Option<reduced_costs::SafeReducedCostTable>,
    /// Entry root's table, kept after a root restart for the next level (see
    /// [`handoff_reduced_costs`]).
    pub(crate) entry_reduced_costs: Option<reduced_costs::SafeReducedCostTable>,
    pub(crate) restarts_done: u32,
    pub(crate) initial_root_dual: Option<number::Rational>,
    pub(crate) symmetry_first_branch_done: bool,
    pub(crate) symmetry_lex_cuts: StaticLexEmission,
    pub(crate) symmetry_next_periodic_nodes: u64,
    pub(crate) restart_monitor: restart::RestartMonitor,
    pub(crate) prior_metrics: metrics::Metrics,
    pub(crate) prior_heur: heur::scheduler::HeurScheduler,
    pub(crate) root_sub_mip_sub_ticks: u64,
    /// Restarted root stage a slice budget stopped, resumed before the next tree epoch.
    pub(crate) pending_root: Option<restart::SuspendedRestartRoot>,
    #[cfg(feature = "vipr")]
    pub(crate) vipr_recorder: Option<cert::ViprRecorder>,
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
                clone_state.carried_basis = tree.root_basis;
                clone_state.carried_cuts = Arc::unwrap_or_clone(tree.coord.cut_pool);
                clone_state.carried_clauses = Arc::unwrap_or_clone(tree.coord.conflict_store);
                clone_state.carried_fixings = tree
                    .coord
                    .global_fixings
                    .active_slice(tree.ctx_arc.objective.active_level, None);
                clone_state.carried_pseudocosts = Some(tree.coord.pseudocosts);
                if tree.coord.incumbent.is_some() {
                    clone_state.carried_incumbent = tree.coord.incumbent;
                }
                *cached_reduced = Some(CachedReducedState {
                    ctx: tree.ctx_arc,
                    pseudocost_table: Some(tree.coord.pseudocost_table),
                    orig_fixings: tree.coord.orig_fixings,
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
    pub(crate) final_basis: Option<basis::BasisState>,
    pub(crate) surviving_cuts: pool::CutPool,
    pub(crate) surviving_clauses: conflict::ConflictStore,
    pub(crate) surviving_fixings: Vec<reduced_costs::GlobalFixing>,
    pub(crate) surviving_pseudocosts: Option<crate::branch::pseudocost::PendingPseudocostUpdates>,
    pub(crate) heur_delta: heur::scheduler::SchedulerDelta,
    pub(crate) metrics: metrics::Metrics,
    pub(crate) cumulative_sub_ticks: u64,
    pub(crate) cumulative_stats: clock::UnweightedStats,
    pub(crate) vipr_status: cert::ViprStatus,
    #[cfg(feature = "vipr")]
    pub(crate) vipr_proof: Option<cert::EmittedProof>,
    pub(crate) root_postsolve: Option<Arc<postsolve::Postsolve>>,
    pub(crate) root_reduced_costs: Option<reduced_costs::SafeReducedCostTable>,
    pub(crate) cached_reduced: Option<CachedReducedState>,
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
        Some(ResumableBlockState::TreeSearch(s)) => s.prior_heur.clone(),
        None => heur::scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur),
    };
    let mut heur_delta = heur::scheduler::SchedulerDelta::new();
    let is_vipr = mip_policy.cert.mode == policy::CertifiedMode::Vipr;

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
            is_vipr,
        );
        res.cached_reduced = control.cached_reduced;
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
                is_vipr,
            },
            global_clock,
            global_metrics,
            heur_scheduler,
            heur_delta,
            observer,
        );
    }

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
                final_basis: lp_res.basis,
                surviving_cuts,
                surviving_clauses,
                surviving_fixings,
                surviving_pseudocosts,
                heur_delta,
                metrics: global_metrics,
                cumulative_sub_ticks: global_clock.cumulative_sub_ticks(),
                cumulative_stats: global_clock.cumulative_stats(),
                vipr_status: cert::ViprStatus::NotRequested,
                #[cfg(feature = "vipr")]
                vipr_proof: None,
                root_postsolve: Some(Arc::new(postsolve::Postsolve::identity())),
                root_reduced_costs: lp_res.reduced_costs,
                cached_reduced: control.cached_reduced,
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
                        final_basis: input.clone_state.carried_basis,
                        surviving_cuts: input.clone_state.carried_cuts,
                        surviving_clauses: input.clone_state.carried_clauses,
                        surviving_fixings: input.clone_state.carried_fixings,
                        surviving_pseudocosts: input.clone_state.carried_pseudocosts,
                        heur_delta,
                        metrics: global_metrics,
                        cumulative_sub_ticks: global_clock.cumulative_sub_ticks(),
                        cumulative_stats: global_clock.cumulative_stats(),
                        vipr_status,
                        #[cfg(feature = "vipr")]
                        vipr_proof,
                        root_postsolve: None,
                        root_reduced_costs: None,
                        cached_reduced: None,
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
            ready_state.ready.incumbent = commit::merge_inc(
                input.clone_state.carried_incumbent.take(),
                ready_state.ready.incumbent,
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
                        final_basis: surviving.final_basis,
                        surviving_cuts: surviving.surviving_cuts,
                        surviving_clauses: surviving.surviving_clauses,
                        surviving_fixings: surviving.surviving_fixings,
                        surviving_pseudocosts: surviving.surviving_pseudocosts,
                        heur_delta,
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
                        cached_reduced,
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
                && mip_policy.cert.mode != policy::CertifiedMode::Vipr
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
                    warm_basis: input.clone_state.carried_basis.as_ref(),
                    cancel,
                    resume: resume_root,
                    prior_root_lp_sub_ticks,
                    prior_lp_cost: prior_metrics.lp_cost(),
                    cut_schedule,
                    pre_lp_cap: mip_policy.search.budgets.root_stage_cap,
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
                    let (vipr_proof, vipr_status) = match vipr_recorder.as_mut() {
                        Some(rec) => restart::emit_root_vipr_claim(
                            rec,
                            &prob,
                            active_level,
                            mip_policy,
                            None,
                        )?,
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
                        heur_delta,
                        global_metrics,
                        &global_clock,
                        is_vipr,
                    );
                    res.vipr_status = vipr_status;
                    #[cfg(feature = "vipr")]
                    {
                        res.vipr_proof = vipr_proof;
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
                            final_basis: input.clone_state.carried_basis,
                            surviving_cuts: input.clone_state.carried_cuts,
                            surviving_clauses: input.clone_state.carried_clauses,
                            surviving_fixings: fixings_table.active_slice(active_level, None),
                            surviving_pseudocosts: input.clone_state.carried_pseudocosts,
                            heur_delta,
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
                            cached_reduced: None,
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
                            final_basis: surviving.final_basis,
                            surviving_cuts: surviving.surviving_cuts,
                            surviving_clauses: surviving.surviving_clauses,
                            surviving_fixings: surviving.surviving_fixings,
                            surviving_pseudocosts: surviving.surviving_pseudocosts,
                            heur_delta,
                            metrics: global_metrics,
                            cumulative_sub_ticks: global_clock.cumulative_sub_ticks(),
                            cumulative_stats: global_clock.cumulative_stats(),
                            vipr_status,
                            #[cfg(feature = "vipr")]
                            vipr_proof,
                            root_postsolve: Some(initial_postsolve),
                            root_reduced_costs,
                            cached_reduced,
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
                            reason,
                            best_dual_bound,
                            final_inc,
                            infeasible_or_unbounded_ray: inf_or_unb_ray,
                            root_reduced_costs,
                            initial_postsolve,
                            table_retention: control.table_retention,
                            carried_pseudocost_table,
                            carried_orig_fixings,
                            resumable,
                            is_vipr,
                            #[cfg(feature = "vipr")]
                            prob: &prob,
                            #[cfg(feature = "vipr")]
                            mip_policy,
                            #[cfg(feature = "vipr")]
                            vipr_recorder: vipr_recorder.as_mut(),
                            #[cfg(not(feature = "vipr"))]
                            _marker: std::marker::PhantomData,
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
                        input.clone_state.carried_basis = ready.root_basis.clone();
                        let root_lazy_frac = ctx_arc
                            .problems
                            .original_problem
                            .families()
                            .iter()
                            .any(|f| f.capabilities() == space::lazy::Capabilities::Fractional);
                        let gap_closed = !root_lazy_frac
                            && match (&ready.best_dual_bound, &ready.incumbent) {
                                (Some(lb), Some(inc)) => *lb >= inc.point.objective,
                                _ => false,
                            };
                        let best_dual_bound = ready.best_dual_bound.clone();
                        let final_inc = ready.incumbent.clone();
                        let root_reduced_costs = if gap_closed {
                            ready.root_reduced_costs.clone()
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
                                reason: clock::StopReason::WorkLimit,
                                best_dual_bound,
                                final_inc,
                                infeasible_or_unbounded_ray: None,
                                root_reduced_costs,
                                initial_postsolve,
                                table_retention: control.table_retention,
                                carried_pseudocost_table,
                                carried_orig_fixings,
                                resumable,
                                is_vipr,
                                #[cfg(feature = "vipr")]
                                prob: &prob,
                                #[cfg(feature = "vipr")]
                                mip_policy,
                                #[cfg(feature = "vipr")]
                                vipr_recorder: vipr_recorder.as_mut(),
                                #[cfg(not(feature = "vipr"))]
                                _marker: std::marker::PhantomData,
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

    let lowered = ready.lowered;
    let frontier = ready.frontier;
    let root_basis = ready.root_basis;
    let root_primals = ready.root_primals;
    let root_lb = ready.best_dual_bound;
    let root_inc = ready.incumbent;
    let root_reduced_costs = ready.root_reduced_costs;
    let zero_root_flags = ready.zero_root_flags;
    let root_deltas = ready.root_deltas;
    let root_cuts = ready.root_cuts;
    let initial_worker0_lp = ready.initial_worker0_lp;
    let root_completion = ready.completion;
    let candidate_ray = ready.candidate_ray;

    let mut initial_kernel_pool = Vec::new();
    for vi in &ready.verified_incumbents {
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
    coord.held_level_ids = input
        .held_limits
        .iter()
        .map(space::hold::Hold::level)
        .collect();
    coord.candidate_ray = candidate_ray;
    if input.clone_state.carried_clauses.unit_count() > 0
        || input.clone_state.carried_clauses.live_multi_count() > 0
    {
        coord.conflict_store = Arc::new(input.clone_state.carried_clauses);
        coord.clauses_rev = coord.clauses_rev.saturating_add(1);
    }
    if let Some(ps_table) = carried_pseudocost_table {
        coord.pseudocost_table = ps_table;
        coord.pseudocost_rev = coord.pseudocost_rev.saturating_add(1);
    } else if let Some(mut pending) = input.clone_state.carried_pseudocosts.clone()
        && (!pending.observations.is_empty()
            || !pending.sb_rounds.is_empty()
            || pending.cooldown_steps > 0)
    {
        pending.flush_into(
            Arc::make_mut(&mut coord.pseudocost_table),
            mip_policy.branch.scoring,
            mip_policy.branch.sb_backoff,
        );
        coord.pseudocost_rev = coord.pseudocost_rev.saturating_add(1);
    }
    if let Some(pending) = input.clone_state.carried_pseudocosts {
        coord.pseudocosts = pending;
    }
    if !carried_orig_fixings.is_empty() {
        coord.orig_fixings = carried_orig_fixings;
    }
    if coord.incumbent.is_some() {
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
    steering.apply_pending(&coord.pseudocosts);

    let initial_root_dual = root_lb;
    barrier_runner.sync_steering(&mut steering);

    let root_sub_mip_sub_ticks = prior_metrics
        .phase_sub_ticks(metrics::Phase::SubMip)
        .saturating_add(global_metrics.phase_sub_ticks(metrics::Phase::SubMip));
    let restart_monitor = restart::RestartMonitor::new(
        prior_metrics
            .phase_sub_ticks(metrics::Phase::NodeLp)
            .saturating_add(global_metrics.phase_sub_ticks(metrics::Phase::NodeLp)),
        coord.best_dual_bound.as_ref(),
        coord.incumbent.as_ref(),
    );
    let deferred_root_polish = if mip_policy.cert.mode != policy::CertifiedMode::Vipr {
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
        root_basis,
        deferred_root_polish,
        initial_postsolve,
        root_reduced_costs,
        entry_reduced_costs: None,
        restarts_done: 0,
        initial_root_dual,
        symmetry_first_branch_done: false,
        symmetry_lex_cuts: StaticLexEmission::Pending,
        symmetry_next_periodic_nodes: 0,
        restart_monitor,
        prior_metrics,
        prior_heur,
        root_sub_mip_sub_ticks,
        pending_root: None,
        #[cfg(feature = "vipr")]
        vipr_recorder,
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
        tree_state.symmetry_lex_cuts = StaticLexEmission::Emitted;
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
        is_vipr,
    };

    let proved_infeasible_during_search = restart::should_restart_at_tree_entry(
        &tree_state.coord,
        &tree_state.ctx_arc,
        mip_policy,
        tree_state.restarts_done,
    ) && run_root_restart(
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
    )? == RestartStep::Infeasible;

    run_tree_search_loop(
        tree_state,
        proved_infeasible_during_search,
        env,
        global_clock,
        global_metrics,
        (heur_scheduler, heur_delta),
        observer,
    )
}

/// Whether the tree still searches the level's entry formulation or a restarted one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Formulation {
    Entry,
    Restarted,
}

impl Formulation {
    fn of(ctx: &state::LevelContext, initial_postsolve: &Arc<postsolve::Postsolve>) -> Self {
        if Arc::ptr_eq(&ctx.problems.postsolve, initial_postsolve) {
            Self::Entry
        } else {
            Self::Restarted
        }
    }
}

/// The table that prices the entry formulation, the one the next level's optimal-face fixings
/// read through the entry postsolve. A restarted root's table prices the fixed formulation,
/// whose cutoff fixings exclude the optimal face, so the entry table outlives the restart.
fn handoff_reduced_costs<T>(
    formulation: Formulation,
    current: Option<T>,
    entry: Option<T>,
) -> Option<T> {
    match formulation {
        Formulation::Entry => current,
        Formulation::Restarted => entry,
    }
}

/// Effect of [`run_root_restart`] on the tree loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RestartStep {
    Continue,
    Infeasible,
}

/// Restarts the root on the committed global fixings, or resumes the restarted root stage a
/// previous slice suspended, and resets the tree's root-derived state to the result.
fn run_root_restart(
    tree: &mut ResumableTreeState,
    resume: Option<restart::SuspendedRestartRoot>,
    env: &TreeResumeEnv<'_>,
    accounting: (
        &mut clock::GlobalClock,
        &mut metrics::Metrics,
        &mut heur::scheduler::HeurScheduler,
        &mut heur::scheduler::SchedulerDelta,
    ),
    observer: &mut dyn search::SearchObserver,
) -> Result<RestartStep, search::SearchError> {
    let (global_clock, global_metrics, heur_scheduler, heur_delta) = accounting;
    let cut_schedule = if env.mode == SolvePhaseMode::TreeQuantum {
        root::RootCutSchedule::RunInStage3Resumable
    } else {
        root::RootCutSchedule::RunInStage3
    };
    let fresh = resume.is_none();
    let formulation = Formulation::of(&tree.ctx_arc, &tree.initial_postsolve);
    let hooks = restart::RootRestartHooks {
        global_clock: &mut *global_clock,
        global_metrics: &mut *global_metrics,
        heur_scheduler,
        heur_delta,
        observer: &mut *observer,
    };
    let outcome = match resume {
        None => restart::apply_root_restart(
            &mut tree.coord,
            &mut tree.ctx_arc,
            &mut tree.barrier_runner,
            env.mip_policy,
            env.cancel,
            hooks,
            cut_schedule,
        )?,
        Some(pending) => restart::run_restarted_root(
            &mut tree.coord,
            &mut tree.ctx_arc,
            &mut tree.barrier_runner,
            env.mip_policy,
            env.cancel,
            hooks,
            restart::RestartRootResume::Suspended {
                pending,
                cut_schedule,
            },
        )?,
    };
    search::report_dual_bound(
        observer,
        env.active_level,
        tree.coord.best_dual_bound.as_ref(),
        tree.coord.incumbent.as_ref().map(|i| &i.point.objective),
        global_clock.cumulative_sub_ticks(),
    );
    let (restarted, sym_status) = match outcome {
        restart::RootRestartOutcome::Skipped | restart::RootRestartOutcome::Closed => {
            return Ok(RestartStep::Continue);
        }
        restart::RootRestartOutcome::Infeasible => return Ok(RestartStep::Infeasible),
        restart::RootRestartOutcome::Restarted(restarted) => {
            let sym_status = restarted.symmetry_status;
            (Some(restarted), sym_status)
        }
        restart::RootRestartOutcome::Suspended(pending) => {
            let sym_status = pending.symmetry_status;
            // Only a stop the loop's own budget check repeats is resumed; any other leaves the
            // bare restarted root on the frontier.
            if matches!(
                search::check_budget(env.mip_policy, global_clock, env.cancel),
                clock::CheckOutcome::Stop(_)
            ) {
                tree.pending_root = Some(pending);
            }
            (None, sym_status)
        }
    };

    let nodes = tree
        .prior_metrics
        .nodes_processed()
        .saturating_add(global_metrics.nodes_processed());
    let node_lp_now = tree
        .prior_metrics
        .phase_sub_ticks(metrics::Phase::NodeLp)
        .saturating_add(global_metrics.phase_sub_ticks(metrics::Phase::NodeLp));
    let sym_checked = matches!(sym_status, restart::SymmetryDetectionStatus::Checked);
    tree.symmetry_first_branch_done = sym_checked;
    if fresh {
        tree.restarts_done = tree.restarts_done.saturating_add(1);
        tree.symmetry_next_periodic_nodes = if sym_checked {
            nodes.saturating_add(u64::from(env.mip_policy.symmetry.detection_nodes.get()))
        } else {
            nodes
        };
        tree.restart_monitor.on_restart(
            node_lp_now,
            tree.coord.best_dual_bound.as_ref(),
            tree.coord.incumbent.as_ref(),
        );
    }
    tree.coord.nodes_processed_at_restart = nodes;
    tree.coord.node_lp_at_restart = node_lp_now;
    tree.initial_root_dual = tree.coord.best_dual_bound.clone();
    tree.root_basis = None;
    tree.deferred_root_polish = None;
    tree.entry_reduced_costs = handoff_reduced_costs(
        formulation,
        tree.root_reduced_costs.take(),
        tree.entry_reduced_costs.take(),
    );
    let has_restarted = restarted.is_some();
    if let Some(r) = restarted {
        tree.root_basis = r.root_basis;
        tree.root_reduced_costs = r.root_reduced_costs;
    }
    tree.steering = pseudocost::SteeringTable::new();
    tree.steering.apply_pending(&tree.coord.pseudocosts);
    tree.barrier_runner.sync_steering(&mut tree.steering);
    tree.barrier_runner
        .sync_symmetry(tree.ctx_arc.symmetry.as_ref());
    if has_restarted {
        tree.symmetry_lex_cuts = StaticLexEmission::Pending;
        if sym_checked && tree.ctx_arc.symmetry.is_some() {
            let mut restart_sym_clk = clock::DetClock::new(
                clock::WorkerId::MAIN,
                env.mip_policy.execution.family_weights(),
            );
            emit_static_lex_cuts_into_coord(
                &mut tree.coord,
                &tree.ctx_arc,
                env.mip_policy,
                &mut restart_sym_clk,
            );
            let sd = restart_sym_clk.take_delta();
            global_metrics.record_phase(metrics::Phase::PropagationConflict, sd.sub_ticks());
            global_clock.merge_deltas([sd]);
            tree.symmetry_lex_cuts = StaticLexEmission::Emitted;
        }
    }

    Ok(RestartStep::Continue)
}

struct TreeResumeEnv<'a> {
    #[cfg(feature = "vipr")]
    prob: &'a problem::Problem,
    active_level: problem::objective::LevelId,
    mode: SolvePhaseMode,
    table_retention: restart::TableRetention,
    mip_policy: &'a policy::MipPolicy,
    cancel: Option<&'a clock::CancelToken>,
    #[cfg(not(feature = "vipr"))]
    is_vipr: bool,
}

fn resume_tree_search(
    tree_state: ResumableTreeState,
    env: TreeResumeEnv<'_>,
    global_clock: clock::GlobalClock,
    global_metrics: metrics::Metrics,
    heur_scheduler: heur::scheduler::HeurScheduler,
    heur_delta: heur::scheduler::SchedulerDelta,
    observer: &mut dyn search::SearchObserver,
) -> Result<ControlledSliceResult, search::SearchError> {
    run_tree_search_loop(
        tree_state,
        false,
        env,
        global_clock,
        global_metrics,
        (heur_scheduler, heur_delta),
        observer,
    )
}

fn run_tree_search_loop(
    mut tree: ResumableTreeState,
    mut proved_infeasible_during_search: bool,
    env: TreeResumeEnv<'_>,
    mut global_clock: clock::GlobalClock,
    mut global_metrics: metrics::Metrics,
    heur: (
        heur::scheduler::HeurScheduler,
        heur::scheduler::SchedulerDelta,
    ),
    observer: &mut dyn search::SearchObserver,
) -> Result<ControlledSliceResult, search::SearchError> {
    let (mut heur_scheduler, mut heur_delta) = heur;
    let mip_policy = env.mip_policy;
    let cancel = env.cancel;
    let active_level = env.active_level;
    #[cfg(feature = "vipr")]
    let is_vipr = mip_policy.cert.mode == policy::CertifiedMode::Vipr;
    #[cfg(not(feature = "vipr"))]
    let is_vipr = env.is_vipr;

    observer.on_event(&search::SearchEvent::StageEntered {
        stage: search::DriverStage::EpochTreeSearch,
        level: active_level,
    });

    let lazy_has_frac = tree
        .ctx_arc
        .problems
        .original_problem
        .families()
        .iter()
        .any(|f| f.capabilities() == space::lazy::Capabilities::Fractional);

    let mut stop_reason_opt: Option<clock::StopReason> = None;

    loop {
        if proved_infeasible_during_search {
            break;
        }
        if tree.coord.frontier.is_empty() && tree.coord.paused_tasks.is_empty() {
            break;
        }
        if let (Some(lb), Some(inc)) = (&tree.coord.best_dual_bound, &tree.coord.incumbent)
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
        if let Some(pending) = tree.pending_root.take() {
            if run_root_restart(
                &mut tree,
                Some(pending),
                &env,
                (
                    &mut global_clock,
                    &mut global_metrics,
                    &mut heur_scheduler,
                    &mut heur_delta,
                ),
                observer,
            )? == RestartStep::Infeasible
            {
                proved_infeasible_during_search = true;
                break;
            }
            continue;
        }
        let est_mem = (tree.coord.frontier.len() as u64).saturating_mul(2_048);
        if est_mem >= mip_policy.search.epoch.tree_memory_limit.get() {
            stop_reason_opt = Some(clock::StopReason::MemoryLimit);
            break;
        }

        let mut combined_metrics = tree.prior_metrics.clone();
        merge_into_metrics(&mut combined_metrics, &global_metrics);

        if let Some(node_cap) = mip_policy.search.budgets.node_limit
            && combined_metrics.nodes_processed() >= node_cap.get()
        {
            stop_reason_opt = Some(clock::StopReason::WorkLimit);
            break;
        }
        if let Some(sol_cap) = mip_policy.search.budgets.solution_limit
            && tree.coord.solutions_found >= sol_cap.get()
        {
            stop_reason_opt = Some(clock::StopReason::WorkLimit);
            break;
        }

        let should_run_sym = if mip_policy.symmetry.enabled.is_on() && !is_vipr {
            match mip_policy.symmetry.trigger {
                policy::SymmetryTrigger::Root => false,
                policy::SymmetryTrigger::FirstBranch => !tree.symmetry_first_branch_done,
                policy::SymmetryTrigger::Periodic => {
                    !tree.symmetry_first_branch_done
                        || combined_metrics.nodes_processed() >= tree.symmetry_next_periodic_nodes
                }
            }
        } else {
            false
        };
        if should_run_sym {
            tree.symmetry_first_branch_done = true;
            if mip_policy.symmetry.trigger == policy::SymmetryTrigger::Periodic {
                tree.symmetry_next_periodic_nodes = combined_metrics
                    .nodes_processed()
                    .saturating_add(u64::from(mip_policy.symmetry.detection_nodes.get()));
            }
            let mut sym_clk =
                clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
            let rem_sym = search::remaining_work_sub_ticks(mip_policy, &global_clock);
            let sym_det = run_bounded_symmetry(
                &tree.ctx_arc.problems.problem,
                mip_policy,
                rem_sym,
                cancel,
                &mut sym_clk,
            )?;
            if !sym_det.propagator.is_empty() {
                let mut cloned_ctx = (*tree.ctx_arc).clone();
                cloned_ctx.symmetry = Some(Arc::new(sym_det.propagator));
                tree.ctx_arc = Arc::new(cloned_ctx);
                tree.barrier_runner
                    .sync_symmetry(tree.ctx_arc.symmetry.as_ref());
                if tree.symmetry_lex_cuts == StaticLexEmission::Pending {
                    emit_static_lex_cuts_into_coord(
                        &mut tree.coord,
                        &tree.ctx_arc,
                        mip_policy,
                        &mut sym_clk,
                    );
                    tree.symmetry_lex_cuts = StaticLexEmission::Emitted;
                }
            }
            let sd = sym_clk.take_delta();
            global_metrics.record_phase(metrics::Phase::PropagationConflict, sd.sub_ticks());
            combined_metrics.record_phase(metrics::Phase::PropagationConflict, sd.sub_ticks());
            global_clock.merge_deltas([sd]);
            if let clock::CheckOutcome::Stop(reason) =
                search::check_budget(mip_policy, &global_clock, cancel)
            {
                stop_reason_opt = Some(reason);
                break;
            }
        }

        let paused_progress_before = (!tree.coord.paused_tasks.is_empty()).then(|| {
            tree.coord
                .paused_tasks
                .iter()
                .map(|p| {
                    (
                        p.node.id,
                        p.node.payload.deltas.len(),
                        p.node.bound.lower.clone(),
                        p.node
                            .payload
                            .basis
                            .as_ref()
                            .map(|b| Arc::clone(&b.snapshot)),
                        p.node
                            .payload
                            .completion_basis
                            .as_ref()
                            .map(|b| Arc::clone(&b.snapshot)),
                    )
                })
                .collect::<Vec<_>>()
        });
        let frontier_len_before_epoch = tree.coord.frontier.len();
        let nodes_before_epoch = global_metrics.nodes_processed();
        let pivots_before_epoch = global_metrics.simplex_pivots();
        let inc_rev_before_epoch = tree.coord.incumbent_rev;
        let fix_rev_before_epoch = tree.coord.global_fixings_rev;
        let pool_rev_before_epoch = tree.coord.pool_rev;

        let barrier_regime = regime::SearchRegime::from_epoch_state(
            tree.coord.incumbent.as_ref(),
            tree.coord.best_dual_bound.as_ref(),
            &combined_metrics,
            heur_scheduler.global_consecutive_misses(),
            regime::RegimeConfig::default(),
        );
        heur_scheduler.refresh_credits(
            &combined_metrics,
            &barrier_regime,
            &mip_policy.heur,
            tree.root_sub_mip_sub_ticks,
            tree.coord.incumbent_kernel_pool.len(),
            tree.barrier_runner.num_workers(),
        );
        tree.coord.frontier.sync_regime(barrier_regime);
        tree.barrier_runner.sync_regime(barrier_regime);
        tree.coord
            .frontier
            .sync_selection_context(store::SelectionContext {
                incumbent_obj: tree
                    .coord
                    .incumbent
                    .as_ref()
                    .map(|inc| inc.point.objective.to_f64_lossy()),
                best_dual_bound: tree
                    .coord
                    .best_dual_bound
                    .as_ref()
                    .map(number::Rational::to_f64_lossy),
                nodes_processed: combined_metrics.nodes_processed(),
                dual_stall_epochs: tree.restart_monitor.dual_stall_epochs(),
            });

        let plan = epoch::plan_epoch(epoch::EpochPlanInput {
            epoch_index: tree.coord.epoch_index,
            num_workers: tree.barrier_runner.num_workers(),
            frontier: &mut tree.coord.frontier,
            paused_tasks: &mut tree.coord.paused_tasks,
            best_incumbent: tree.coord.incumbent.as_ref(),
            best_dual_bound: tree.coord.best_dual_bound.as_ref(),
            incumbent_pool_len: tree.coord.incumbent_kernel_pool.len(),
            search_regime: barrier_regime,
            search_metrics: &combined_metrics,
            heur_scheduler: &heur_scheduler,
            has_fresh_tree_frac_snapshot: tree.coord.last_frac_snapshot_rev
                > tree.coord.last_rens_frac_snapshot_rev,
            mip_policy,
            rule_costs: epoch::TreeRuleCosts::for_model(
                &tree.ctx_arc.problems.kernel_model,
                mip_policy.execution.family_weights(),
            ),
        });
        if plan.assignments.is_empty() {
            break;
        }

        let view = tree
            .barrier_runner
            .build_epoch_view(barrier::EpochViewInput {
                coord: &tree.coord,
                ctx: &tree.ctx_arc,
                mip_policy,
                metrics: &combined_metrics,
                heur_scheduler: &heur_scheduler,
                search_regime: barrier_regime,
                global_clock: &global_clock,
                #[cfg(feature = "vipr")]
                plan: &plan,
                #[cfg(feature = "vipr")]
                vipr_rec: tree.vipr_recorder.as_ref(),
            })?;

        let results = tree.barrier_runner.run_epoch(&plan, &view, cancel)?;
        if results.is_empty() && clock::CancelToken::any_cancelled(cancel) {
            stop_reason_opt = Some(clock::StopReason::Cancelled);
            break;
        }

        let summary = commit::commit_barrier_epoch(
            &mut tree.coord,
            &tree.ctx_arc,
            mip_policy,
            results,
            commit::CommitTargets {
                global_clock: &mut global_clock,
                global_metrics: &mut global_metrics,
                heur_scheduler: &mut heur_scheduler,
                #[cfg(feature = "vipr")]
                vipr_rec: tree.vipr_recorder.as_mut(),
                observer,
            },
        )?;
        heur_delta.merge(&summary.heur_delta);
        if summary.dual_bound_improved {
            heur_scheduler.notify_dual_bound_improved(&mip_policy.heur.submip);
            tree.barrier_runner
                .notify_dual_bound_improved(&mip_policy.heur.submip);
        }
        if summary.incumbent_improved {
            let _ = commit::apply_incumbent_reduced_cost_fixings(
                &mut tree.coord,
                &tree.ctx_arc,
                mip_policy,
                tree.root_reduced_costs.as_ref(),
            );
            maybe_polish_deferred_root_dual_bound(
                &mut tree,
                mip_policy,
                cancel,
                &mut global_clock,
                &mut global_metrics,
            );
        }
        tree.barrier_runner.sync_steering(&mut tree.steering);

        let mut post_commit_metrics = tree.prior_metrics.clone();
        merge_into_metrics(&mut post_commit_metrics, &global_metrics);
        let post_commit_regime = regime::SearchRegime::from_epoch_state(
            tree.coord.incumbent.as_ref(),
            tree.coord.best_dual_bound.as_ref(),
            &post_commit_metrics,
            heur_scheduler.global_consecutive_misses(),
            regime::RegimeConfig::default(),
        );
        let ref_work_sub = post_commit_metrics
            .phase_sub_ticks(metrics::Phase::RootLp)
            .max(
                post_commit_metrics
                    .lp_cost()
                    .effective_resolve_sub_ticks(tree.ctx_arc.problems.kernel_model.total_nnz())
                    .unwrap_or(0),
            )
            .max(mip_policy.search.epoch.epoch_work_budget.sub_ticks());
        tree.restart_monitor.sync_regime(post_commit_regime);
        tree.restart_monitor.record_epoch(
            post_commit_metrics.phase_sub_ticks(metrics::Phase::NodeLp),
            tree.coord.best_dual_bound.as_ref(),
            tree.coord.incumbent.as_ref(),
            restart::EpochProgress::from_summary(&summary),
            ref_work_sub,
        );
        tree.coord.frontier.sync_regime(post_commit_regime);
        tree.barrier_runner.sync_regime(post_commit_regime);
        tree.coord
            .frontier
            .sync_selection_context(store::SelectionContext {
                incumbent_obj: tree
                    .coord
                    .incumbent
                    .as_ref()
                    .map(|inc| inc.point.objective.to_f64_lossy()),
                best_dual_bound: tree
                    .coord
                    .best_dual_bound
                    .as_ref()
                    .map(number::Rational::to_f64_lossy),
                nodes_processed: post_commit_metrics.nodes_processed(),
                dual_stall_epochs: tree.restart_monitor.dual_stall_epochs(),
            });
        let restart_decision = restart::evaluate_restart(
            &tree.coord,
            &tree.ctx_arc,
            &post_commit_metrics,
            mip_policy,
            tree.restarts_done,
            tree.initial_root_dual.as_ref(),
            Some(&tree.restart_monitor),
        );
        match restart_decision {
            restart::RestartDecision::None => {}
            restart::RestartDecision::CleanFrontier => {
                if let Some(applied) = restart::apply_clean_frontier_restart(
                    &mut tree.coord,
                    &tree.ctx_arc,
                    tree.root_basis.as_ref(),
                    mip_policy,
                    &mut global_metrics,
                ) {
                    if applied {
                        tree.restarts_done = tree.restarts_done.saturating_add(1);
                        tree.coord.nodes_processed_at_restart = tree
                            .prior_metrics
                            .nodes_processed()
                            .saturating_add(global_metrics.nodes_processed());
                        tree.coord.node_lp_at_restart = tree
                            .prior_metrics
                            .phase_sub_ticks(metrics::Phase::NodeLp)
                            .saturating_add(global_metrics.phase_sub_ticks(metrics::Phase::NodeLp));
                        tree.restart_monitor.on_restart(
                            tree.coord.node_lp_at_restart,
                            tree.coord.best_dual_bound.as_ref(),
                            tree.coord.incumbent.as_ref(),
                        );
                        let epoch_gen = u32::try_from(tree.coord.generation).unwrap_or(u32::MAX);
                        tree.barrier_runner.clean_frontier_epoch_sync(epoch_gen);
                    } else {
                        proved_infeasible_during_search = true;
                        break;
                    }
                }
            }
            restart::RestartDecision::RestartRoot => {
                if run_root_restart(
                    &mut tree,
                    None,
                    &env,
                    (
                        &mut global_clock,
                        &mut global_metrics,
                        &mut heur_scheduler,
                        &mut heur_delta,
                    ),
                    observer,
                )? == RestartStep::Infeasible
                {
                    proved_infeasible_during_search = true;
                    break;
                }
            }
        }
        let prev_paused_count =
            u64::try_from(paused_progress_before.as_ref().map_or(0, Vec::len)).unwrap_or(u64::MAX);
        if let Some(prev_paused) = paused_progress_before
            && matches!(restart_decision, restart::RestartDecision::None)
            && tree.coord.frontier.len() == frontier_len_before_epoch
            && !summary.incumbent_improved
            && !summary.dual_bound_improved
            && global_metrics.simplex_pivots() == pivots_before_epoch
            && global_metrics.nodes_processed()
                <= nodes_before_epoch.saturating_add(prev_paused_count)
            && tree.coord.incumbent_rev == inc_rev_before_epoch
            && tree.coord.global_fixings_rev == fix_rev_before_epoch
            && tree.coord.pool_rev == pool_rev_before_epoch
        {
            let after_paused: Vec<_> = tree
                .coord
                .paused_tasks
                .iter()
                .map(|p| {
                    (
                        p.node.id,
                        p.node.payload.deltas.len(),
                        p.node.bound.lower.clone(),
                        p.node
                            .payload
                            .basis
                            .as_ref()
                            .map(|b| Arc::clone(&b.snapshot)),
                        p.node
                            .payload
                            .completion_basis
                            .as_ref()
                            .map(|b| Arc::clone(&b.snapshot)),
                    )
                })
                .collect();
            if after_paused == prev_paused {
                stop_reason_opt = Some(clock::StopReason::WorkLimit);
                break;
            }
        }
    }

    if let Some(reason) = stop_reason_opt
        && env.mode == SolvePhaseMode::TreeQuantum
    {
        let status = commit::strict_anytime_stop_status(tree.coord.incumbent.as_ref(), reason);
        let inc_obj = tree
            .coord
            .incumbent
            .as_ref()
            .map(|i| i.point.objective.clone());
        let inc_clone = tree.coord.incumbent.clone();
        let best_dual_bound = tree.coord.best_dual_bound.clone();
        let final_basis = tree.root_basis.clone();
        let root_postsolve = Some(Arc::clone(&tree.initial_postsolve));
        let nodes_explored = global_metrics.nodes_processed();
        merge_into_metrics(&mut tree.prior_metrics, &global_metrics);
        tree.prior_heur = heur_scheduler.clone();

        return Ok(ControlledSliceResult {
            result: SingleLevelResult {
                outcome: search::LevelOutcome {
                    level: active_level,
                    status,
                    best_dual_bound,
                    best_incumbent: inc_obj,
                    hold_state: search::HoldState::None,
                    nodes_explored,
                    work_spent_sub_ticks: global_clock.level_sub_ticks(),
                    incumbent_trail: search::IncumbentTrail::default(),
                },
                incumbent: inc_clone,
                ray: None,
                optimality: None,
                final_basis,
                surviving_cuts: pool::CutPool::with_capacity(0),
                surviving_clauses: conflict::ConflictStore::with_limits(1, 1),
                surviving_fixings: Vec::new(),
                surviving_pseudocosts: None,
                heur_delta,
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
                root_postsolve,
                root_reduced_costs: None,
                cached_reduced: None,
            },
            resumable: Some(ResumableBlockState::TreeSearch(Box::new(tree))),
        });
    }

    #[cfg(feature = "vipr")]
    let mut vipr_recorder = tree.vipr_recorder;
    let candidate_ray = tree.coord.candidate_ray.take();

    let result = restart::finalize_tree_search(
        restart::TreeFinalizeInput {
            ctx: &tree.ctx_arc,
            #[cfg(feature = "vipr")]
            prob: env.prob,
            active_level,
            mip_policy,
            root_basis: tree.root_basis,
            root_reduced_costs: handoff_reduced_costs(
                Formulation::of(&tree.ctx_arc, &tree.initial_postsolve),
                tree.root_reduced_costs,
                tree.entry_reduced_costs,
            ),
            root_postsolve: Some(tree.initial_postsolve),
            proved_infeasible: proved_infeasible_during_search,
            stop_reason: stop_reason_opt,
            root_dual_bound: tree.initial_root_dual,
            candidate_ray,
            #[cfg(not(feature = "vipr"))]
            is_vipr,
            table_retention: env.table_retention,
            cancel,
        },
        tree.coord,
        global_clock,
        global_metrics,
        (heur_scheduler, heur_delta),
        #[cfg(feature = "vipr")]
        vipr_recorder.as_mut(),
        observer,
    )?;

    Ok(ControlledSliceResult {
        result,
        resumable: None,
    })
}

pub(crate) fn merge_into_metrics(dst: &mut metrics::Metrics, src: &metrics::Metrics) {
    let delta = metrics::MetricsDelta {
        phase_sub_ticks: *src.all_phase_sub_ticks(),
        heur_lp_sub_ticks: src.heur_lp_sub_ticks(),
        node_lp_sub_ticks: src.node_lp_sub_ticks(),
        nodes_processed: src.nodes_processed(),
        lp_solves: src.lp_solves(),
        simplex_pivots: src.simplex_pivots(),
        cuts_applied: src.cuts_applied(),
        clauses_learned: src.clauses_learned(),
        tightenings: src.tightenings(),
        restarts: src.restarts(),
    };
    dst.merge_delta(&delta);
    dst.merge_lp_cost(src.lp_cost());
    dst.record_tree_progress(src.tree_progress());
}

fn maybe_polish_deferred_root_dual_bound(
    tree: &mut ResumableTreeState,
    mip_policy: &policy::MipPolicy,
    cancel: Option<&clock::CancelToken>,
    global_clock: &mut clock::GlobalClock,
    global_metrics: &mut metrics::Metrics,
) {
    if matches!(mip_policy.cert.mode, policy::CertifiedMode::Vipr) {
        return;
    }
    let Some(inc_obj) = tree
        .coord
        .incumbent
        .as_ref()
        .map(|inc| inc.point.objective.clone())
    else {
        return;
    };
    let should_run = tree.coord.best_dual_bound.as_ref().is_some_and(|db| {
        tree.initial_root_dual.as_ref() == Some(db)
            && eval::should_polish_dual_bound(mip_policy.cert.mode, Some(&inc_obj), Some(db))
    });
    if !should_run {
        return;
    }
    let Some(rem) = search::remaining_work_sub_ticks(mip_policy, global_clock)
        .map_or(Some(u64::MAX / 2), |r| (r > 0).then_some(r))
    else {
        return;
    };
    let Some(rp) = tree.deferred_root_polish.take() else {
        return;
    };

    let cancel_atomic = cancel.map(clock::CancelToken::as_atomic);
    let mut main_clk =
        clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
    let mut frame = main_clk.push_stop_frame_sub_ticks(rem);

    let mut lp = session::LpSession::from_lowered(rp.lowered, mip_policy.lp_bridge);
    if lp
        .activate_objective(tree.ctx_arc.objective.active_slot)
        .is_ok()
    {
        for &(col, side, val) in &rp.deltas {
            let _ = lp.tighten_column(col, side, val);
        }
        if !rp.cuts.is_empty() {
            let batch_rows: Vec<(&[(problem::column::Id, i64)], domain::Range)> = rp
                .cuts
                .iter()
                .map(|(_, c)| (c.terms(), domain::Range::AtMost(c.upper())))
                .collect();
            if let Ok(appended) = lp.append_global_integer_rows(&batch_rows) {
                for (maybe_id, (sref, _)) in appended.into_iter().zip(rp.cuts.iter()) {
                    if let Some(row_id) = maybe_id {
                        lp.set_dynamic_cut_ref(row_id, sref.row_ref);
                    }
                }
            }
        }
        let _ = lp.load_basis_or_adapt(&rp.basis);
        let req = session::LpRequest::from_policy(&mip_policy.lp_bridge)
            .with_capture_primal(policy::Switch::Off);
        if let Ok(session::LpOutcome::Optimal { safe_bound, .. }) =
            lp.solve(req, cancel_atomic, frame.clock_mut())
        {
            let mut root_lb = safe_bound
                .map(|sb| tree.ctx_arc.objective.bound_from_safe(sb.value()))
                .max(tree.coord.best_dual_bound.clone());
            let pol = eval::polish_optimal_dual_bound(
                &mut lp,
                eval::DualPolishRequest {
                    ctx: &tree.ctx_arc,
                    certified: mip_policy.cert.mode,
                    incumbent: Some(&inc_obj),
                    raw_lp_bound: None,
                    current_lb: root_lb.as_ref(),
                    cancel: cancel_atomic,
                },
                frame.clock_mut(),
            );
            pol.apply_monotone(&mut root_lb);
            if let Some(next_lb) = root_lb
                && tree
                    .coord
                    .best_dual_bound
                    .as_ref()
                    .is_none_or(|old| next_lb > *old)
            {
                tree.coord.best_dual_bound = Some(next_lb);
            }
        }
    }
    let _ = frame.finish();
    let delta = main_clk.take_delta();
    let spent = delta.sub_ticks();
    if spent > 0 {
        let mut metrics_delta = metrics::MetricsDelta::new();
        metrics_delta.add_phase_sub_ticks(metrics::Phase::RootLp, spent);
        metrics_delta.node_lp_sub_ticks = spent;
        global_metrics.merge_delta(&metrics_delta);
        global_clock.merge_deltas([delta]);
    }
}

fn retain_tables(retention: restart::TableRetention, ctx: &state::LevelContext) -> bool {
    match retention {
        restart::TableRetention::PreserveWorkingSpace => true,
        restart::TableRetention::OnlyWhenIdentity => ctx.problems.postsolve.is_identity(),
    }
}

fn root_init_policy(mip_policy: &policy::MipPolicy) -> policy::MipPolicy {
    let mut p = *mip_policy;
    p.search.par_root.enabled = policy::Switch::Off;
    p.cuts.enabled = policy::Switch::Off;
    p.heur.submip.enabled = policy::Switch::Off;
    p.search.epoch.polish_mode = policy::PolishMode::Off;
    p.heur.dive_and_pump.feasibility_pump_enabled = policy::Switch::Off;
    p.search.epoch.restarts_max = policy::BoundCount::const_new(0);
    let stage_cap = policy::DetBudget::from_ticks(1);
    p.search.budgets.root_stage_cap =
        Some(p.search.budgets.root_stage_cap.map_or(stage_cap, |cur| {
            if cur.sub_ticks() < stage_cap.sub_ticks() {
                cur
            } else {
                stage_cap
            }
        }));

    p
}

struct RootStopPayload<'a> {
    active_level: problem::objective::LevelId,
    reason: clock::StopReason,
    best_dual_bound: Option<number::Rational>,
    final_inc: Option<search::IncumbentRecord>,
    infeasible_or_unbounded_ray: Option<proof::Ray>,
    root_reduced_costs: Option<reduced_costs::SafeReducedCostTable>,
    initial_postsolve: Arc<postsolve::Postsolve>,
    table_retention: restart::TableRetention,
    carried_pseudocost_table: Option<Arc<branch::PseudocostTable>>,
    carried_orig_fixings: Vec<reduced_costs::GlobalFixing>,
    resumable: Option<ResumableBlockState>,
    is_vipr: bool,
    #[cfg(feature = "vipr")]
    prob: &'a problem::Problem,
    #[cfg(feature = "vipr")]
    mip_policy: &'a policy::MipPolicy,
    #[cfg(feature = "vipr")]
    vipr_recorder: Option<&'a mut cert::ViprRecorder>,
    #[cfg(not(feature = "vipr"))]
    _marker: std::marker::PhantomData<&'a ()>,
}

struct RootStopAccounting {
    global_metrics: metrics::Metrics,
    heur_delta: heur::scheduler::SchedulerDelta,
    global_clock: clock::GlobalClock,
}

fn finalize_root_stop_result(
    mut payload: RootStopPayload<'_>,
    ctx_arc: Arc<state::LevelContext>,
    clone_state: holds::LexWorkingClone,
    fixings_table: &reduced_costs::GlobalFixingTable,
    accounting: RootStopAccounting,
) -> Result<ControlledSliceResult, search::SearchError> {
    let root_lazy_frac = ctx_arc
        .problems
        .original_problem
        .families()
        .iter()
        .any(|f| f.capabilities() == space::lazy::Capabilities::Fractional);
    let gap_closed = !root_lazy_frac
        && match (&payload.best_dual_bound, &payload.final_inc) {
            (Some(lb), Some(inc)) => *lb >= inc.point.objective,
            _ => false,
        };
    let status = if gap_closed {
        search::SolveStatus::Optimal
    } else if payload.final_inc.is_none() && payload.infeasible_or_unbounded_ray.is_some() {
        search::SolveStatus::InfeasibleOrUnbounded
    } else {
        commit::strict_anytime_stop_status(payload.final_inc.as_ref(), payload.reason)
    };
    let opt_w = if gap_closed && let Some(ref inc) = payload.final_inc {
        commit::build_opt_witness(
            &ctx_arc.problems.original_problem,
            inc,
            payload.active_level,
        )
    } else {
        None
    };
    let inc_obj = payload
        .final_inc
        .as_ref()
        .map(|i| i.point.objective.clone());
    let final_dual = if gap_closed {
        inc_obj.clone().or(payload.best_dual_bound)
    } else {
        payload.best_dual_bound
    };
    #[cfg(feature = "vipr")]
    let (vipr_proof, vipr_status) = if gap_closed {
        match payload.vipr_recorder {
            Some(rec) => restart::emit_root_vipr_claim(
                rec,
                payload.prob,
                payload.active_level,
                payload.mip_policy,
                payload.final_inc.as_ref(),
            )?,
            None => (None, cert::ViprStatus::NotRequested),
        }
    } else {
        (
            None,
            if payload.is_vipr {
                cert::ViprStatus::NotProven
            } else {
                cert::ViprStatus::NotRequested
            },
        )
    };
    #[cfg(not(feature = "vipr"))]
    let vipr_status = if payload.is_vipr {
        cert::ViprStatus::NotProven
    } else {
        cert::ViprStatus::NotRequested
    };
    let keep_reduced = retain_tables(payload.table_retention, &ctx_arc);
    let surviving = select_surviving_tables(
        keep_reduced,
        clone_state,
        fixings_table,
        payload.active_level,
    );
    let cached_reduced = Some(CachedReducedState {
        ctx: ctx_arc,
        pseudocost_table: keep_reduced
            .then_some(payload.carried_pseudocost_table)
            .flatten(),
        orig_fixings: if keep_reduced {
            payload.carried_orig_fixings
        } else {
            Vec::new()
        },
    });

    let resumable = payload.resumable.take();

    Ok(ControlledSliceResult {
        result: SingleLevelResult {
            outcome: search::LevelOutcome {
                level: payload.active_level,
                status,
                best_dual_bound: final_dual,
                best_incumbent: inc_obj,
                hold_state: search::HoldState::None,
                nodes_explored: accounting.global_metrics.nodes_processed().max(1),
                work_spent_sub_ticks: accounting.global_clock.level_sub_ticks(),
                incumbent_trail: search::IncumbentTrail::default(),
            },
            incumbent: payload.final_inc,
            ray: payload.infeasible_or_unbounded_ray,
            optimality: opt_w,
            final_basis: surviving.final_basis,
            surviving_cuts: surviving.surviving_cuts,
            surviving_clauses: surviving.surviving_clauses,
            surviving_fixings: surviving.surviving_fixings,
            surviving_pseudocosts: surviving.surviving_pseudocosts,
            heur_delta: accounting.heur_delta,
            metrics: accounting.global_metrics,
            cumulative_sub_ticks: accounting.global_clock.cumulative_sub_ticks(),
            cumulative_stats: accounting.global_clock.cumulative_stats(),
            vipr_status,
            #[cfg(feature = "vipr")]
            vipr_proof,
            root_postsolve: gap_closed.then_some(payload.initial_postsolve),
            root_reduced_costs: if gap_closed {
                payload.root_reduced_costs
            } else {
                None
            },
            cached_reduced,
        },
        resumable,
    })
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

fn emit_static_lex_cuts_into_coord(
    coord: &mut commit::CoordinatorState,
    ctx: &state::LevelContext,
    mip_policy: &policy::MipPolicy,
    clk: &mut clock::DetClock,
) {
    if mip_policy.cert.mode == policy::CertifiedMode::Vipr || mip_policy.symmetry.enabled.is_off() {
        return;
    }
    let Some(sym) = ctx.symmetry.as_deref() else {
        return;
    };
    let pairs = sym.static_lex_pairs();
    if pairs.is_empty() {
        return;
    }

    let proof = cut::CutProof::combined(
        ctx.objective.base_validity,
        cut::CombinedProof::new(Vec::new(), Vec::new(), 1, cut::RoundMode::Exact),
    );
    let mut inserted_cuts = 0_u64;
    {
        let pool_mut = Arc::make_mut(&mut coord.cut_pool);
        for pair in pairs {
            if let Some(c) = cut::Cut::new(
                cut::SeparatorSlot::Implied,
                vec![(pair.follower, 1), (pair.leader, -1)],
                0,
                proof.clone(),
            ) && let Some(stamped) = pool_mut.insert(c)
            {
                let already_sticky = pool_mut
                    .entry(stamped.row_ref)
                    .is_some_and(|entry| entry.sticky);
                pool_mut.mark_active(stamped.row_ref);
                pool_mut.mark_sticky(stamped.row_ref);
                if !already_sticky {
                    inserted_cuts = inserted_cuts.saturating_add(1);
                }
            }
        }
    }
    if inserted_cuts > 0 {
        clk.record(clock::CounterFamily::Cut, inserted_cuts);
        coord.pool_rev = coord.pool_rev.saturating_add(1);
        coord.pool_last_writer = None;
    }

    if mip_policy.kernel.conflict_clauses.is_on() {
        let clauses_mut = Arc::make_mut(&mut coord.conflict_store);
        let mut inserted_clauses = false;
        for pair in pairs {
            let lits = [
                trail::Literal::upper(pair.follower, 0),
                trail::Literal::lower(pair.leader, 1),
            ];
            if clauses_mut
                .insert_with_lbd(
                    &lits,
                    ctx.objective.base_validity,
                    1,
                    ctx.objective.active_level,
                    None,
                    clk,
                )
                .is_some()
            {
                inserted_clauses = true;
            }
        }
        if inserted_clauses {
            coord.clauses_rev = coord.clauses_rev.saturating_add(1);
            coord.clauses_last_writer = None;
        }
    }
}

pub(crate) fn run_bounded_symmetry(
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

pub(crate) fn is_column_identity(ps: &postsolve::Postsolve) -> bool {
    if ps.is_identity() {
        return true;
    }
    let (Some(orig_w), Some(red_w), Some(fates)) =
        (ps.original_width(), ps.reduced_width(), ps.column_fates())
    else {
        return false;
    };
    if orig_w != red_w {
        return false;
    }
    fates
        .iter()
        .enumerate()
        .all(|(idx, fate)| matches!(fate, postsolve::Fate::Kept(red) if red.slot() == idx))
}

pub(crate) fn remap_pending_pseudocosts(
    pending: pseudocost::PendingPseudocostUpdates,
    mut remap: impl FnMut(problem::column::Id) -> Option<problem::column::Id>,
) -> Option<pseudocost::PendingPseudocostUpdates> {
    let observations = pending
        .observations
        .into_iter()
        .filter_map(|mut obs| {
            obs.col = remap(obs.col)?;
            Some(obs)
        })
        .collect::<Vec<_>>();
    let conflict_bumps = pending
        .conflict_bumps
        .into_iter()
        .filter_map(|(col, v)| Some((remap(col)?, v)))
        .collect::<Vec<_>>();
    let inference_bumps = pending
        .inference_bumps
        .into_iter()
        .filter_map(|(col, v)| Some((remap(col)?, v)))
        .collect::<Vec<_>>();

    if observations.is_empty()
        && conflict_bumps.is_empty()
        && inference_bumps.is_empty()
        && pending.sb_rounds.is_empty()
        && pending.cooldown_steps == 0
    {
        return None;
    }

    Some(pseudocost::PendingPseudocostUpdates {
        observations,
        conflict_bumps,
        inference_bumps,
        sb_rounds: pending.sb_rounds,
        cooldown_steps: pending.cooldown_steps,
    })
}

fn map_pseudocosts_to_reduced(
    pending: pseudocost::PendingPseudocostUpdates,
    ps: &postsolve::Postsolve,
) -> Option<pseudocost::PendingPseudocostUpdates> {
    if ps.is_identity() {
        return Some(pending);
    }
    let fates = ps.column_fates()?;
    remap_pending_pseudocosts(pending, |orig_col| {
        let &postsolve::Fate::Kept(red_col) = fates.get(orig_col.slot())? else {
            return None;
        };
        (ps.unmerged_original_column(red_col) == Some(orig_col)).then_some(red_col)
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::{clock, domain, exec, problem, space};
    use milp_exact::number;

    use crate::{branch, heur, policy};

    #[test]
    fn entry_reduced_costs_outlive_every_root_restart_across_ladder() {
        for restarts in [1_u32, 2, 3] {
            // Tables are tagged by the generation that priced them; generation 0 is the entry.
            let mut current = Some(0_u32);
            let mut entry = None;
            let mut formulation = super::Formulation::Entry;
            for generation in 1..=restarts {
                entry = super::handoff_reduced_costs(formulation, current.take(), entry.take());
                current = Some(generation);
                formulation = super::Formulation::Restarted;
            }
            assert_eq!(
                super::handoff_reduced_costs(formulation, current, entry),
                Some(0)
            );
        }
        assert_eq!(
            super::handoff_reduced_costs(super::Formulation::Entry, Some(0_u32), None),
            Some(0)
        );
    }

    #[test]
    fn deferred_root_polish_lifts_near_integer_bound_once_incumbent_enters_window() {
        let mut mb = problem::builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let z = mb.add_continuous(0, 10).unwrap();
        mb.add_linear_domain(
            vec![(x0, 1), (z, 1)],
            domain::Range::AtLeast(1),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            problem::objective::Sense::Minimize,
            vec![(x0, 1), (z, 1)],
            0_i64,
            problem::objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let bundle = branch::state::ProblemBundle::unreduced(Arc::clone(&prob)).unwrap();
        let ctx_arc = Arc::new(branch::state::LevelContext::new(bundle, 0, None));
        let lowered =
            Arc::new(super::direct::lower_kernel_model(&ctx_arc.problems.kernel_model).unwrap());
        let mip_policy = policy::MipPolicy::default();

        let mut root_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
        let mut lp =
            super::session::LpSession::from_lowered(Arc::clone(&lowered), mip_policy.lp_bridge);
        lp.activate_objective(0).unwrap();
        let outcome = lp
            .solve(
                super::session::LpRequest::from_policy(&mip_policy.lp_bridge),
                None,
                &mut root_clk,
            )
            .unwrap();
        assert!(matches!(outcome, super::session::LpOutcome::Optimal { .. }));
        let basis = lp.capture_basis(super::basis::CaptureWeights::Include);

        // Simulate a near-integer root LP dual bound (`1 - 1e-9`) initially paired with a weak
        // incumbent (`10`), so polish is deferred until incumbent enters the `<= 1e-7` window.
        let unpolished = number::Rational::new(999_999_999_i128, 1_000_000_000_i128).unwrap();
        let coord = super::commit::CoordinatorState::new(super::commit::CoordinatorInit {
            mip_policy,
            frontier: branch::store::FrontierQueue::new(mip_policy.branch.node_selection),
            cut_pool: super::pool::CutPool::with_capacity(64),
            fixings: branch::reduced_costs::GlobalFixingTable::default(),
            incumbent: None,
            incumbent_kernel_pool: Vec::new(),
            best_dual_bound: Some(unpolished.clone()),
            held_limits: Vec::new(),
            root_primals: None,
        });
        let exec_cfg = exec::Execution::Inline;
        let barrier_runner = super::barrier::BarrierRunner::new_with_lowered(
            exec_cfg,
            exec::SolveId::new(1),
            &ctx_arc,
            Arc::clone(&lowered),
            Some(&basis),
            &mip_policy,
            0,
        )
        .unwrap();
        let mut tree = super::ResumableTreeState {
            ctx_arc: Arc::clone(&ctx_arc),
            coord,
            barrier_runner,
            steering: branch::pseudocost::SteeringTable::new(),
            root_basis: Some(basis.clone()),
            deferred_root_polish: Some(super::DeferredRootPolish {
                lowered: Arc::clone(&lowered),
                basis,
                deltas: Vec::new(),
                cuts: Vec::new(),
            }),
            initial_postsolve: Arc::clone(&ctx_arc.problems.postsolve),
            root_reduced_costs: None,
            entry_reduced_costs: None,
            restarts_done: 0,
            initial_root_dual: Some(unpolished.clone()),
            symmetry_first_branch_done: false,
            symmetry_lex_cuts: super::StaticLexEmission::Pending,
            symmetry_next_periodic_nodes: 0,
            restart_monitor: super::restart::RestartMonitor::new(0, Some(&unpolished), None),
            prior_metrics: super::metrics::Metrics::new(),
            prior_heur: super::heur::scheduler::HeurScheduler::default(),
            root_sub_mip_sub_ticks: 0,
            pending_root: None,
            #[cfg(feature = "vipr")]
            vipr_recorder: None,
        };
        let mut gclk = clock::GlobalClock::new(mip_policy.execution.family_weights());
        let mut gmetrics = super::metrics::Metrics::new();

        let make_inc = |obj_val: i128| {
            let obj = number::Rational::from(obj_val);
            super::search::IncumbentRecord::new(
                heur::PrimalCandidate {
                    values: vec![
                        number::Rational::from(1_i128),
                        obj.clone() - number::Rational::from(1_i128),
                    ],
                    objective: obj.clone(),
                    source: heur::CandidateSource::Rounding,
                    rule: None,
                },
                1,
                100,
                vec![obj],
                space::lazy::Source::Node,
                super::search::Discovery::new(
                    heur::ExecutionStage::Tree,
                    super::metrics::Phase::NodeLp,
                    100,
                ),
            )
        };

        tree.coord.incumbent = Some(make_inc(10));
        super::maybe_polish_deferred_root_dual_bound(
            &mut tree,
            &mip_policy,
            None,
            &mut gclk,
            &mut gmetrics,
        );
        assert!(tree.deferred_root_polish.is_some());
        assert_eq!(tree.coord.best_dual_bound, Some(unpolished));

        tree.coord.incumbent = Some(make_inc(1));
        super::maybe_polish_deferred_root_dual_bound(
            &mut tree,
            &mip_policy,
            None,
            &mut gclk,
            &mut gmetrics,
        );
        assert!(tree.deferred_root_polish.is_none());
        assert_eq!(
            tree.coord.best_dual_bound,
            Some(number::Rational::from(1_i128))
        );
    }
}
