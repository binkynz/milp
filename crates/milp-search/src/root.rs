//! Node 0 orchestration: BeforeLpGate, Root LP/ParRoot, RootCuts, RootHeuristics, and BranchHandoff.

use std::sync::Arc;

use milp_core::{clock, exec, proof, space};
use milp_cuts::pool;
use milp_exact::number;
use milp_heur::{scheduler, verify as heur_verify};
use milp_model::kernel::metrics;
use milp_model::lp_bridge::session;
use milp_model::policy;

use crate as search;
use crate::branch::{reduced_costs, state, store, trail};

mod budgets;
pub(crate) mod heur_init;
mod heur_pass;
mod parallel;
pub(crate) mod schedule;
mod stage_before_lp;
mod stage_cuts;
mod stage_handoff;
mod stage_heuristics;
mod stage_heuristics_par;
mod stage_par_root;
#[cfg(test)]
mod tests;
pub(crate) mod types;

pub(super) struct RootStageCtx<'a> {
    pub(super) ctx: &'a Arc<state::LevelContext>,
    pub(super) mip_policy: &'a policy::MipPolicy,
    pub(super) execution: &'a exec::Execution,
    pub(super) exact_held: &'a [number::Rational],
    pub(super) held_levels: proof::HeldLevels<'a>,
    pub(super) cancel: Option<&'a clock::CancelToken>,
    pub(super) has_frac_lazy: bool,
    pub(super) root_stage_cap_sub: Option<u64>,
    pub(super) prior_root_lp_sub_ticks: u64,
    pub(super) schedule: types::RootStageSchedule,
}

pub(super) struct RootStageMut<'a> {
    pub(super) cut_pool: &'a mut pool::CutPool,
    pub(super) fixings: &'a mut reduced_costs::GlobalFixingTable,
    pub(super) global_clock: &'a mut clock::GlobalClock,
    pub(super) global_metrics: &'a mut metrics::Metrics,
    pub(super) heur_scheduler: &'a mut scheduler::HeurScheduler,
    pub(super) heur_delta: &'a mut scheduler::SchedulerDelta,
    pub(super) observer: &'a mut dyn search::SearchObserver,
    pub(super) main_clk: &'a mut clock::DetClock,
    pub(super) best_incumbent: &'a mut Option<search::IncumbentRecord>,
    pub(super) verified_incumbents: &'a mut Vec<search::IncumbentRecord>,
    pub(super) resumed_completion: &'a mut heur_verify::CompletionAccount,
    pub(super) candidate_ray: &'a mut Option<proof::Ray>,
}

/// Suspended Node 0 state returned on [`RootStageOutcome::Stopped`] for cross-slice resume.
pub(crate) struct SuspendedRootStage {
    pub(crate) point: types::RootResumePoint,
    pub(crate) incumbent: Option<search::IncumbentRecord>,
    /// Completion account of the root heuristics, with any parked attempt.
    pub(crate) completion: heur_verify::CompletionAccount,
    pub(crate) candidate_ray: Option<proof::Ray>,
}

/// Frontier handoff payload returned inside [`RootStageOutcome::ReadyForTree`].
pub(crate) struct RootReadyState {
    pub(crate) model: types::RootModelState,
    pub(crate) frontier: store::FrontierQueue,
    pub(crate) bounds: types::RootPrimalDual,
    pub(crate) handoff: types::RootTreeHandoff,
    /// Completion account the tree heuristics of worker 0 adopt.
    pub(crate) completion: heur_verify::CompletionAccount,
}

/// Outcome produced after completing Node 0 before entering the epoch tree search loop.
pub(crate) enum RootStageOutcome {
    /// Optimal solution proven right at Node 0 (including integer + lazy callbacks).
    Optimal {
        incumbent: search::IncumbentRecord,
        dual_bound: number::Rational,
        root_reduced_costs: Option<reduced_costs::SafeReducedCostTable>,
    },
    /// Root relaxation or cuts proved exact infeasibility.
    Infeasible,
    /// Root relaxation proved unboundedness with verified ray and optional base incumbent.
    Unbounded {
        ray: Option<proof::Ray>,
        incumbent: Option<search::IncumbentRecord>,
    },
    /// Solver hit work/cancel budget cleanly during Node 0.
    Stopped {
        reason: clock::StopReason,
        best_dual_bound: Option<number::Rational>,
        incumbent: Option<search::IncumbentRecord>,
        root_reduced_costs: Option<reduced_costs::SafeReducedCostTable>,
        suspended: Option<Box<SuspendedRootStage>>,
        candidate_ray: Option<proof::Ray>,
    },
    /// Node 0 finished and prepared initial frontier node(s) cleanly for EpochTreeSearch.
    ReadyForTree(Box<RootReadyState>),
}

/// Controls whether Stage 3 (`RootCuts`) executes immediately or checkpoints for the next slice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum RootCutSchedule {
    /// Run Stage 3 cutting planes during this [`run_root_stage`] call.
    #[default]
    RunInStage3,
    /// Run Stage 3 cutting planes while persisting LP and controller state if stopped mid-loop.
    RunInStage3Resumable,
    /// Checkpoint at [`types::RootResumePoint::RootCuts`] after Stage 2 when caller cuts are enabled.
    DeferToNextSlice,
}

/// Bundled immutable arguments invoking [`run_root_stage`].
pub(crate) struct RootStageRequest<'a> {
    pub(crate) ctx: &'a Arc<state::LevelContext>,
    pub(crate) mip_policy: &'a policy::MipPolicy,
    pub(crate) execution: &'a exec::Execution,
    pub(crate) carried_incumbent: Option<search::IncumbentRecord>,
    pub(crate) exact_held: &'a [number::Rational],
    pub(crate) held_levels: proof::HeldLevels<'a>,
    pub(crate) cancel: Option<&'a clock::CancelToken>,
    pub(crate) state: types::RootStageResume<'a>,
    pub(crate) schedule: types::RootStageSchedule,
}

/// Mutable search targets updated during [`run_root_stage`].
pub(crate) struct RootStageTargets<'a> {
    pub(crate) cut_pool: &'a mut pool::CutPool,
    pub(crate) fixings: &'a mut reduced_costs::GlobalFixingTable,
    pub(crate) global_clock: &'a mut clock::GlobalClock,
    pub(crate) global_metrics: &'a mut metrics::Metrics,
    pub(crate) heur_scheduler: &'a mut scheduler::HeurScheduler,
    pub(crate) heur_delta: &'a mut scheduler::SchedulerDelta,
    pub(crate) observer: &'a mut dyn search::SearchObserver,
}

/// Executes the full Node 0 sequence, always preserving carried incumbents
/// across root-to-branch transitions regardless of gap width.
pub(crate) fn run_root_stage(
    req_in: RootStageRequest<'_>,
    targets: RootStageTargets<'_>,
) -> Result<RootStageOutcome, search::SearchError> {
    let ctx = req_in.ctx;
    let mip_policy = req_in.mip_policy;
    let warm_basis = req_in.state.warm_basis;

    let mut best_incumbent = req_in.carried_incumbent;
    let mut resumed_completion = heur_verify::CompletionAccount::default();
    let mut candidate_ray: Option<proof::Ray> = None;
    let mut resume_point = req_in.state.resume.map(|r| {
        best_incumbent =
            budgets::merge_best_incumbent_for_ctx(ctx, best_incumbent.take(), r.incumbent);
        resumed_completion = r.completion;
        candidate_ray = r.candidate_ray;
        r.point
    });
    let mut verified_incumbents: Vec<search::IncumbentRecord> = Vec::new();
    if let Some(ref inc) = best_incumbent {
        budgets::record_verified_incumbent(&mut verified_incumbents, inc.clone());
    }
    let prior_root_lp_sub_ticks = req_in.state.prior_root_lp_sub_ticks;
    targets
        .global_metrics
        .merge_lp_cost(req_in.state.prior_lp_cost);

    if let clock::CheckOutcome::Stop(reason) =
        search::check_budget(mip_policy, targets.global_clock, req_in.cancel)
    {
        let resumed_lb = resume_point.as_ref().and_then(budgets::resume_point_lb);
        let suspended = resume_point.map(|point| {
            Box::new(SuspendedRootStage {
                point,
                incumbent: best_incumbent.clone(),
                completion: std::mem::take(&mut resumed_completion),
                candidate_ray: candidate_ray.clone(),
            })
        });
        return Ok(RootStageOutcome::Stopped {
            reason,
            best_dual_bound: resumed_lb,
            incumbent: best_incumbent,
            root_reduced_costs: None,
            suspended,
            candidate_ray,
        });
    }

    let root_stage_cap_sub = budgets::effective_root_stage_cap_sub(mip_policy);
    let mut main_clk =
        clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
    let has_frac_lazy = ctx
        .problems
        .original_problem
        .families()
        .iter()
        .any(|f| f.capabilities() == space::lazy::Capabilities::Fractional);

    let rctx = RootStageCtx {
        ctx,
        mip_policy,
        execution: req_in.execution,
        exact_held: req_in.exact_held,
        held_levels: req_in.held_levels,
        cancel: req_in.cancel,
        has_frac_lazy,
        root_stage_cap_sub,
        prior_root_lp_sub_ticks,
        schedule: req_in.schedule,
    };
    let mut rmut = RootStageMut {
        cut_pool: targets.cut_pool,
        fixings: targets.fixings,
        global_clock: targets.global_clock,
        global_metrics: targets.global_metrics,
        heur_scheduler: targets.heur_scheduler,
        heur_delta: targets.heur_delta,
        observer: targets.observer,
        main_clk: &mut main_clk,
        best_incumbent: &mut best_incumbent,
        verified_incumbents: &mut verified_incumbents,
        resumed_completion: &mut resumed_completion,
        candidate_ray: &mut candidate_ray,
    };

    let stage4_entry = match resume_point.take() {
        Some(types::RootResumePoint::Stage4 {
            before_lp_fixings,
            lowered,
            final_root_node,
            final_primals,
            root_basis,
            root_lb,
            root_rc_raw,
            zero_root_flags,
            root_heur_spent,
            stage4_completed_mask,
            stage_used,
            stage4_comp_used,
            parallel_pass_done,
            primary_lp,
        }) => {
            let suite_driver = heur_init::init_root_heur_suite(
                ctx,
                mip_policy,
                rmut.heur_scheduler,
                heur_init::RootHeurSeed {
                    lowered: &lowered,
                    root_basis: root_basis.as_ref(),
                    root_point: final_primals.clone(),
                    best_incumbent: rmut.best_incumbent.as_ref(),
                    root_prop: None,
                },
            );
            let warm_heur_basis = root_basis.clone();
            stage_cuts::Stage4Entry {
                before_lp_fixings,
                lowered,
                final_root_node: *final_root_node,
                final_primals,
                root_basis,
                root_lb,
                root_rc_raw,
                zero_root_flags,
                suite_driver,
                warm_heur_basis,
                primary_lp_opt: primary_lp,
                resume: stage_cuts::Stage4ResumeState {
                    root_heur_spent,
                    completed_mask: stage4_completed_mask,
                    stage_used,
                    comp_used: stage4_comp_used,
                    parallel_done: parallel_pass_done,
                },
            }
        }
        other_resume => {
            let mut node_allocator = store::NodeAllocator::new(0, 1);
            let (stage3_entry, resumed_into_cuts, resumed_cut_state) = match other_resume {
                Some(types::RootResumePoint::RootCuts {
                    before_lp_fixings,
                    lowered,
                    lp_primals,
                    steering_primals,
                    root_basis,
                    root_lb,
                    root_rc_raw,
                    root_heur_spent,
                    cut_session,
                }) => {
                    let km = &ctx.problems.kernel_model;
                    let (primary_lp, root_trail, resumed_cut_state) = match cut_session {
                        Some(sess) => (sess.primary_lp, sess.root_trail, sess.cut_loop_state),
                        None => {
                            let mut t = trail::BranchTrail::from_model(km);
                            if !budgets::apply_before_lp_fixings_to_trail(
                                &mut t,
                                &before_lp_fixings,
                            )? {
                                return Ok(RootStageOutcome::Infeasible);
                            }
                            let mut lp = session::LpSession::from_lowered(
                                Arc::clone(&lowered),
                                mip_policy.lp_bridge,
                            );
                            if ctx.objective.active_slot > 0 {
                                lp.activate_objective(ctx.objective.active_slot)?;
                            }
                            if let Some(ref bas) = root_basis {
                                let _ = crate::load_basis_or_cold(&mut lp, bas)?;
                            } else if let Some(bas) = warm_basis {
                                let _ = crate::load_basis_or_cold(&mut lp, bas)?;
                            }
                            (Box::new(lp), t, None)
                        }
                    };
                    let root_node = match resumed_cut_state.as_ref() {
                        Some(st) => st.root_node.clone(),
                        None => {
                            let root_node_id = space::node::NodeId::new(0, 0);
                            let mut rn = store::StoredNode::root(root_node_id, 0);
                            rn.bound.lower = root_lb.clone();
                            rn.payload.basis = root_basis.clone();
                            rn
                        }
                    };
                    let suite_driver = heur_init::init_root_heur_suite(
                        ctx,
                        mip_policy,
                        rmut.heur_scheduler,
                        heur_init::RootHeurSeed {
                            lowered: &lowered,
                            root_basis: root_basis.as_ref(),
                            root_point: lp_primals.clone().or_else(|| steering_primals.clone()),
                            best_incumbent: rmut.best_incumbent.as_ref(),
                            root_prop: None,
                        },
                    );
                    (
                        stage_par_root::Stage3Entry {
                            before_lp_fixings,
                            lowered,
                            primary_lp,
                            root_trail,
                            lp_primals,
                            steering_primals,
                            root_basis,
                            root_lb,
                            root_rc_raw,
                            root_node,
                            suite_driver,
                            root_heur_spent,
                        },
                        true,
                        resumed_cut_state,
                    )
                }
                par_or_fresh => {
                    let par_entry = match par_or_fresh {
                        Some(types::RootResumePoint::ParRoot {
                            before_lp_fixings,
                            lowered,
                            root_basis,
                            root_lb,
                            root_heur_spent,
                            deferred_walk,
                        }) => stage_par_root::ParRootEntry {
                            before_lp_fixings,
                            resumed_lowered: lowered,
                            resumed_basis: root_basis,
                            resumed_lb: root_lb,
                            warm_basis,
                            pre_lp_seed: None,
                            root_prop: None,
                            root_heur_spent,
                            deferred_walk,
                        },
                        _ => match stage_before_lp::run_stage_before_lp(&rctx, &mut rmut)? {
                            stage_before_lp::BeforeLpStageOutcome::Continue(blp) => {
                                stage_par_root::ParRootEntry {
                                    before_lp_fixings: blp.before_lp_fixings,
                                    resumed_lowered: None,
                                    resumed_basis: None,
                                    resumed_lb: None,
                                    warm_basis,
                                    pre_lp_seed: blp.pre_lp_seed,
                                    root_prop: blp.root_prop,
                                    root_heur_spent: blp.root_heur_spent,
                                    deferred_walk: blp.deferred_walk,
                                }
                            }
                            stage_before_lp::BeforeLpStageOutcome::EarlyReturn(out) => {
                                return Ok(*out);
                            }
                        },
                    };
                    match stage_par_root::run_stage_par_root(
                        &rctx,
                        &mut rmut,
                        par_entry,
                        &mut node_allocator,
                    )? {
                        stage_par_root::ParRootStageOutcome::ContinueToCuts(entry) => {
                            (*entry, false, None)
                        }
                        stage_par_root::ParRootStageOutcome::EarlyReturn(out) => return Ok(*out),
                    }
                }
            };

            match stage_cuts::run_stage_cuts(
                &rctx,
                &mut rmut,
                stage3_entry,
                resumed_into_cuts,
                resumed_cut_state,
                &mut node_allocator,
            )? {
                stage_cuts::CutsStageOutcome::ContinueToHeuristics(entry) => *entry,
                stage_cuts::CutsStageOutcome::EarlyReturn(out) => return Ok(*out),
            }
        }
    };

    let handoff_entry =
        match stage_heuristics::run_stage_heuristics(&rctx, &mut rmut, stage4_entry)? {
            stage_heuristics::HeuristicsStageOutcome::ContinueToHandoff(entry) => *entry,
            stage_heuristics::HeuristicsStageOutcome::EarlyReturn(out) => return Ok(*out),
        };

    stage_handoff::run_stage_handoff(&rctx, &mut rmut, handoff_entry)
}
