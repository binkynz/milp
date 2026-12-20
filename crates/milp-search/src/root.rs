//! Node 0 orchestration: BeforeLpGate, Root LP/ParRoot, RootCuts, RootHeuristics, and BranchHandoff.

use std::collections::BTreeMap;
use std::sync::Arc;

use milp_core::{clock, domain, exec, problem, proof, space};
use milp_cuts::pool;
use milp_exact::number;
use milp_heur::{self as heur, scheduler, verify as heur_verify};
use milp_model::kernel::{lp_cost, metrics};
use milp_model::lp_bridge::{basis, direct, session, verify};
use milp_model::policy;

use crate::branch::{eval, reduced_costs, state, store, trail};
use crate::{self as search, before_lp, commit, epoch, node_tasks, par_root, root_cuts};

mod heur_init;
use self::heur_init::init_root_heur_suite;
mod budgets;
mod heur_pass;
mod parallel;
mod schedule;
#[cfg(test)]
mod tests;

use budgets::*;
use heur_pass::*;
use parallel::*;
pub(crate) use schedule::lp_role_setup_sub_ticks;
use schedule::*;

/// Persistent LP session, trail, and cut-loop state across `RootCuts` quantum slices.
pub(crate) struct ResumableRootCutSession {
    pub(crate) primary_lp: session::LpSession,
    pub(crate) root_trail: trail::BranchTrail,
    pub(crate) cut_loop_state: Option<Box<root_cuts::ResumableRootCutLoopState>>,
}

/// Sub-stage checkpoint captured when [`run_root_stage`] stops mid-Node 0.
pub(crate) enum RootResumePoint {
    /// Stopped after `BeforeLpGate` (or during `ParRoot`): skip `BeforeLpGate` and
    /// warm-start `ParRoot` from saved `lowered`, `root_basis`, and `root_lb`.
    ParRoot {
        before_lp_fixings: Vec<(problem::column::Id, bool, i64)>,
        lowered: Option<Arc<direct::LoweredModel>>,
        root_basis: Option<basis::BasisState>,
        root_lb: Option<number::Rational>,
        root_heur_spent: u64,
    },
    /// Stopped during `RootCuts`: skip `BeforeLpGate`, `ParRoot`, and pre-cut check;
    /// warm-start `RootCuts` from saved LP and cut-loop controller state.
    RootCuts {
        before_lp_fixings: Vec<(problem::column::Id, bool, i64)>,
        lowered: Arc<direct::LoweredModel>,
        lp_primals: Option<Vec<f64>>,
        steering_primals: Option<Vec<f64>>,
        root_basis: Option<basis::BasisState>,
        root_lb: Option<number::Rational>,
        root_rc_raw: Option<verify::RawReducedCostBundle>,
        root_heur_spent: u64,
        cut_session: Option<Box<ResumableRootCutSession>>,
    },
    /// `RootCuts` completed; stopped entering or mid-way through Stage 4 heuristics.
    Stage4 {
        before_lp_fixings: Vec<(problem::column::Id, bool, i64)>,
        lowered: Arc<direct::LoweredModel>,
        final_root_node: Box<store::StoredNode>,
        final_primals: Option<Vec<f64>>,
        root_basis: Option<basis::BasisState>,
        root_lb: Option<number::Rational>,
        root_rc_raw: Option<verify::RawReducedCostBundle>,
        zero_root_flags: bool,
        root_heur_spent: u64,
        stage4_completed_mask: u8,
        stage_used: u64,
        stage4_comp_used: u64,
        parallel_pass_done: bool,
        /// Root LP the stage-4 heuristics complete skeletons on.
        primary_lp: Option<Box<session::LpSession>>,
    },
}

/// Suspended Node 0 state returned on [`RootStageOutcome::Stopped`] for cross-slice resume.
pub(crate) struct SuspendedRootStage {
    pub(crate) point: RootResumePoint,
    pub(crate) incumbent: Option<search::IncumbentRecord>,
    /// Completion account of the root heuristics, with any parked attempt.
    pub(crate) completion: heur_verify::CompletionAccount,
    pub(crate) candidate_ray: Option<proof::Ray>,
}

/// Frontier handoff payload returned inside [`RootStageOutcome::ReadyForTree`].
pub(crate) struct RootReadyState {
    pub(crate) lowered: Arc<direct::LoweredModel>,
    pub(crate) frontier: store::FrontierQueue,
    pub(crate) root_basis: Option<basis::BasisState>,
    pub(crate) root_primals: Option<Vec<f64>>,
    pub(crate) best_dual_bound: Option<number::Rational>,
    pub(crate) incumbent: Option<search::IncumbentRecord>,
    pub(crate) verified_incumbents: Vec<search::IncumbentRecord>,
    pub(crate) root_reduced_costs: Option<reduced_costs::SafeReducedCostTable>,
    pub(crate) zero_root_flags: bool,
    pub(crate) root_deltas: Vec<(problem::column::Id, domain::Side, i64)>,
    pub(crate) root_cuts: Vec<(pool::StampedRowRef, milp_model::kernel::cut::Cut)>,
    pub(crate) initial_worker0_lp: Option<(Box<session::LpSession>, Vec<pool::WorkerCutRecord>)>,
    /// Completion account the tree heuristics of worker 0 adopt.
    pub(crate) completion: heur_verify::CompletionAccount,
    pub(crate) candidate_ray: Option<proof::Ray>,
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
    /// Checkpoint at [`RootResumePoint::RootCuts`] after Stage 2 when caller cuts are enabled.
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
    pub(crate) warm_basis: Option<&'a basis::BasisState>,
    pub(crate) cancel: Option<&'a clock::CancelToken>,
    pub(crate) resume: Option<Box<SuspendedRootStage>>,
    pub(crate) prior_root_lp_sub_ticks: u64,
    /// Cold root LP cost measured by earlier slices and epochs.
    pub(crate) prior_lp_cost: lp_cost::LpCostRecord,
    pub(crate) cut_schedule: RootCutSchedule,
    /// Outer cap of the pre-LP gate: the caller's root stage cap, which a root-init slice's
    /// stage-4 sentinel cap must not replace, since a resumed slice never re-enters the gate.
    pub(crate) pre_lp_cap: Option<policy::DetBudget>,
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
    let execution = req_in.execution;
    let warm_basis = req_in.warm_basis;
    let cancel = req_in.cancel;
    let cut_pool = targets.cut_pool;
    let fixings = targets.fixings;
    let global_clock = targets.global_clock;
    let global_metrics = targets.global_metrics;
    let heur_scheduler = targets.heur_scheduler;
    let heur_delta = targets.heur_delta;
    let observer = targets.observer;

    let mut best_incumbent = req_in.carried_incumbent;
    let mut resumed_completion = heur_verify::CompletionAccount::default();
    let mut candidate_ray: Option<proof::Ray> = None;
    let mut resume_point = req_in.resume.map(|r| {
        best_incumbent = merge_best_incumbent_for_ctx(ctx, best_incumbent.take(), r.incumbent);
        resumed_completion = r.completion;
        candidate_ray = r.candidate_ray;
        r.point
    });
    let mut verified_incumbents: Vec<search::IncumbentRecord> = Vec::new();
    if let Some(ref inc) = best_incumbent {
        record_verified_incumbent(&mut verified_incumbents, inc.clone());
    }
    let prior_root_lp_sub_ticks = req_in.prior_root_lp_sub_ticks;
    global_metrics.merge_lp_cost(req_in.prior_lp_cost);
    let prob = &ctx.problems.problem;
    let orig_prob = &ctx.problems.original_problem;
    let km = &ctx.problems.kernel_model;
    let st = &ctx.problems.structure;
    let active_level = ctx.objective.active_level;

    if let clock::CheckOutcome::Stop(reason) =
        search::check_budget(mip_policy, global_clock, cancel)
    {
        let resumed_lb = resume_point.as_ref().and_then(resume_point_lb);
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

    let root_stage_cap_sub = effective_root_stage_cap_sub(mip_policy);
    let mut main_clk =
        clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
    let has_frac_lazy = orig_prob
        .families()
        .iter()
        .any(|f| f.capabilities() == space::lazy::Capabilities::Fractional);

    let (
        before_lp_fixings,
        lowered,
        mut final_root_node,
        final_primals,
        root_basis,
        root_lb,
        root_rc_raw,
        zero_root_flags,
        root_heur_spent,
        mut suite_driver,
        warm_heur_basis,
        mut primary_lp_opt,
        resume_completed_mask,
        resume_stage_used,
        resume_comp_used,
        resume_parallel_done,
    ) = match resume_point.take() {
        Some(RootResumePoint::Stage4 {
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
            let sd = init_root_heur_suite(
                ctx,
                mip_policy,
                heur_scheduler,
                &lowered,
                root_basis.as_ref(),
                final_primals.clone(),
                best_incumbent.as_ref(),
            );
            let warm_b = root_basis.clone();
            (
                before_lp_fixings,
                lowered,
                *final_root_node,
                final_primals,
                root_basis,
                root_lb,
                root_rc_raw,
                zero_root_flags,
                root_heur_spent,
                sd,
                warm_b,
                primary_lp,
                stage4_completed_mask,
                stage_used,
                stage4_comp_used,
                parallel_pass_done,
            )
        }
        other_resume => {
            let mut root_heur_spent = 0_u64;
            let mut node_allocator = store::NodeAllocator::new(0, 1);

            let (
                before_lp_fixings,
                lowered,
                mut primary_lp,
                mut root_trail,
                lp_primals,
                steering_primals,
                mut root_basis,
                mut root_lb,
                mut root_rc_raw,
                root_node,
                mut suite_driver,
                resumed_into_cuts,
                resumed_cut_state,
            ) = match other_resume {
                Some(RootResumePoint::RootCuts {
                    before_lp_fixings,
                    lowered,
                    lp_primals,
                    steering_primals,
                    root_basis,
                    root_lb,
                    root_rc_raw,
                    root_heur_spent: prior_heur_spent,
                    cut_session,
                }) => {
                    root_heur_spent = prior_heur_spent;
                    let (primary_lp, root_trail, resumed_cut_state) = match cut_session {
                        Some(sess) => (sess.primary_lp, sess.root_trail, sess.cut_loop_state),
                        None => {
                            let mut t =
                                trail::BranchTrail::from_model(km, ctx.objective.base_validity);
                            apply_before_lp_fixings_to_trail(&mut t, &before_lp_fixings);
                            let mut lp = session::LpSession::from_lowered(
                                Arc::clone(&lowered),
                                mip_policy.lp_bridge,
                            );
                            if ctx.objective.active_slot > 0 {
                                lp.activate_objective(ctx.objective.active_slot)?;
                            }
                            if let Some(ref bas) = root_basis {
                                let _ = lp.load_basis_or_adapt(bas);
                            } else if let Some(bas) = warm_basis {
                                let _ = lp.load_basis_or_adapt(bas);
                            }
                            (lp, t, None)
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

                    let sd = init_root_heur_suite(
                        ctx,
                        mip_policy,
                        heur_scheduler,
                        &lowered,
                        root_basis.as_ref(),
                        lp_primals.clone().or_else(|| steering_primals.clone()),
                        best_incumbent.as_ref(),
                    );

                    (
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
                        sd,
                        true,
                        resumed_cut_state,
                    )
                }
                par_or_fresh => {
                    let (
                        before_lp_fixings,
                        resumed_lowered,
                        resumed_basis,
                        resumed_lb,
                        prior_heur,
                        pre_lp_seed,
                    ) = match par_or_fresh {
                        Some(RootResumePoint::ParRoot {
                            before_lp_fixings,
                            lowered,
                            root_basis,
                            root_lb,
                            root_heur_spent: prior_heur,
                        }) => (
                            before_lp_fixings,
                            lowered,
                            root_basis,
                            root_lb,
                            prior_heur,
                            None,
                        ),
                        _ => {
                            let mut blf: Vec<(problem::column::Id, bool, i64)> = Vec::new();
                            let mut blf_heur_spent = 0_u64;
                            let mut blf_seed: Option<Vec<i64>> = None;
                            // Stage 1: BeforeLpGate (implied-fixing propagation + staged
                            // no-incumbent primal pipeline, skipped when an incumbent exists).
                            let gate_decision = before_lp::BeforeLpGate::decide(
                                &mip_policy.search.before_lp_gate,
                                &mip_policy.heur,
                                km,
                                best_incumbent.is_some(),
                                usize::from(execution.workers().get()),
                            );
                            if !matches!(gate_decision, before_lp::GateDecision::Skip) {
                                observer.on_event(&search::SearchEvent::StageEntered {
                                    stage: search::DriverStage::BeforeLpGate,
                                    level: active_level,
                                });
                                let gate_out = before_lp::BeforeLpGate::execute(
                                    before_lp::BeforeLpExecRequest {
                                        ctx,
                                        mip_policy,
                                        execution,
                                        decision: gate_decision,
                                        exact_held: req_in.exact_held,
                                        outer_cap_sub_ticks: req_in
                                            .pre_lp_cap
                                            .map(|cap| cap.sub_ticks().max(1)),
                                        cancel,
                                    },
                                    global_clock,
                                )?;
                                blf_heur_spent = blf_heur_spent
                                    .saturating_add(delta_root_heur_spent(&gate_out.delta));
                                global_metrics.merge_delta(&gate_out.delta);
                                heur_scheduler.merge_delta(&gate_out.heur_delta);
                                heur_delta.merge(&gate_out.heur_delta);
                                blf = gate_out.implied_fixings;
                                blf_seed = gate_out.pre_lp_seed;
                                if gate_out.proved_infeasible {
                                    return Ok(RootStageOutcome::Infeasible);
                                }
                                if let Some(inc) = gate_out.best_candidate
                                    && matches!(
                                        search::check_budget(mip_policy, global_clock, cancel),
                                        clock::CheckOutcome::Continue
                                    )
                                {
                                    record_verified_incumbent(
                                        &mut verified_incumbents,
                                        inc.clone(),
                                    );
                                    if is_better_incumbent(ctx, &inc, best_incumbent.as_ref()) {
                                        observer.on_event(
                                            &search::SearchEvent::IncumbentAccepted {
                                                level: active_level,
                                                objective: inc.point.objective.clone(),
                                                source: inc.point.source,
                                                cumulative_sub_ticks: global_clock
                                                    .cumulative_sub_ticks(),
                                            },
                                        );
                                        search::adopt_incumbent(&mut best_incumbent, inc);
                                    }
                                }
                            }

                            if let clock::CheckOutcome::Stop(reason) =
                                search::check_budget(mip_policy, global_clock, cancel)
                            {
                                let suspended = Some(Box::new(SuspendedRootStage {
                                    point: RootResumePoint::ParRoot {
                                        before_lp_fixings: blf,
                                        lowered: None,
                                        root_basis: None,
                                        root_lb: None,
                                        root_heur_spent: blf_heur_spent,
                                    },
                                    incumbent: best_incumbent.clone(),
                                    completion: std::mem::take(&mut resumed_completion),
                                    candidate_ray: candidate_ray.clone(),
                                }));
                                return Ok(RootStageOutcome::Stopped {
                                    reason,
                                    best_dual_bound: None,
                                    incumbent: best_incumbent,
                                    root_reduced_costs: None,
                                    suspended,
                                    candidate_ray,
                                });
                            }
                            (blf, None, None, None, blf_heur_spent, blf_seed)
                        }
                    };
                    root_heur_spent = root_heur_spent.saturating_add(prior_heur);

                    // Stage 2: Build Root LP session + run ParRoot portfolio.
                    observer.on_event(&search::SearchEvent::StageEntered {
                        stage: search::DriverStage::ParRoot,
                        level: active_level,
                    });
                    let mut root_delta = metrics::MetricsDelta::new();
                    let mut root_trail =
                        trail::BranchTrail::from_model(km, ctx.objective.base_validity);
                    apply_before_lp_fixings_to_trail(&mut root_trail, &before_lp_fixings);

                    let lowered = match resumed_lowered {
                        Some(low) => low,
                        None => Arc::new(direct::lower_kernel_model(km)?),
                    };
                    let mut primary_lp = session::LpSession::from_lowered(
                        Arc::clone(&lowered),
                        mip_policy.lp_bridge,
                    );
                    if ctx.objective.active_slot > 0 {
                        primary_lp.activate_objective(ctx.objective.active_slot)?;
                    }
                    if let Some(ref bas) = resumed_basis {
                        let _ = primary_lp.load_basis_or_adapt(bas);
                    } else if let Some(bas) = warm_basis {
                        let _ = primary_lp.load_basis_or_adapt(bas);
                    }

                    let par_out = par_root::run_par_root_with_pre_lp_seed(
                        par_root::ParRootRequest {
                            ctx,
                            mip_policy,
                            execution,
                            carried_incumbent: best_incumbent.clone(),
                            exact_held: req_in.exact_held,
                            held_levels: req_in.held_levels,
                            cancel,
                        },
                        par_root::ParRootTargets {
                            primary_lp: &mut primary_lp,
                            cut_pool,
                            fixings,
                            global_clock,
                            det_clock: &mut main_clk,
                            delta: &mut root_delta,
                            heur_scheduler,
                            heur_delta,
                            observer: &mut *observer,
                        },
                        pre_lp_seed.as_deref(),
                    )?;

                    let clk_delta = main_clk.take_delta();
                    global_clock.merge_deltas([clk_delta]);
                    root_heur_spent =
                        root_heur_spent.saturating_add(delta_root_heur_spent(&root_delta));
                    global_metrics.merge_delta(&root_delta);

                    let (lp_primals, steering_primals, root_basis, mut root_lb, root_rc_raw) =
                        match par_out {
                            par_root::ParRootOutcome::Infeasible => {
                                return Ok(RootStageOutcome::Infeasible);
                            }
                            par_root::ParRootOutcome::Unbounded {
                                ray,
                                incumbent,
                                continuation,
                            } => {
                                if let Some(ref inc) = incumbent {
                                    record_verified_incumbent(
                                        &mut verified_incumbents,
                                        inc.clone(),
                                    );
                                }
                                best_incumbent =
                                    merge_best_incumbent_for_ctx(ctx, best_incumbent, incumbent);
                                if ray.is_some() {
                                    candidate_ray = ray;
                                } else if continuation.candidate_ray.is_some() {
                                    candidate_ray = continuation.candidate_ray;
                                }
                                if let Some(ref inc) = best_incumbent
                                    && let Some(ref cand_ray) = candidate_ray
                                    && let Some(orig_ray) = try_certify_unbounded_at_incumbent(
                                        ctx,
                                        active_level,
                                        Some(cand_ray),
                                        inc,
                                        req_in.held_levels,
                                        (mip_policy, cancel),
                                        (&mut main_clk, global_clock),
                                    )
                                {
                                    return Ok(RootStageOutcome::Unbounded {
                                        ray: Some(orig_ray),
                                        incumbent: Some(inc.clone()),
                                    });
                                }
                                let merged_lb =
                                    merge_best_bound(resumed_lb, continuation.safe_bound);
                                (
                                    continuation.primals,
                                    continuation.steering_primals,
                                    continuation.basis,
                                    merged_lb,
                                    continuation.reduced_costs,
                                )
                            }
                            par_root::ParRootOutcome::Stopped {
                                reason,
                                best_dual_bound,
                                incumbent,
                                candidate_ray: par_ray,
                            } => {
                                if par_ray.is_some() {
                                    candidate_ray = par_ray;
                                }
                                let merged_inc =
                                    merge_best_incumbent_for_ctx(ctx, best_incumbent, incumbent);
                                let merged_lb = merge_best_bound(resumed_lb, best_dual_bound);
                                if !matches!(
                                    reason,
                                    clock::StopReason::WorkLimit | clock::StopReason::Cancelled
                                ) && matches!(
                                    search::check_budget(mip_policy, global_clock, cancel),
                                    clock::CheckOutcome::Continue
                                ) {
                                    search::report_dual_bound(
                                        observer,
                                        active_level,
                                        merged_lb.as_ref(),
                                        merged_inc.as_ref().map(|i| &i.point.objective),
                                        global_clock.cumulative_sub_ticks(),
                                    );
                                }
                                let partial_basis =
                                    primary_lp.capture_basis(basis::CaptureWeights::from(
                                        mip_policy.search.lex_hold.carry_warm_basis,
                                    ));
                                let suspended = Some(Box::new(SuspendedRootStage {
                                    point: RootResumePoint::ParRoot {
                                        before_lp_fixings,
                                        lowered: Some(lowered),
                                        root_basis: Some(partial_basis),
                                        root_lb: merged_lb.clone(),
                                        root_heur_spent,
                                    },
                                    incumbent: merged_inc.clone(),
                                    completion: std::mem::take(&mut resumed_completion),
                                    candidate_ray: candidate_ray.clone(),
                                }));
                                return Ok(RootStageOutcome::Stopped {
                                    reason,
                                    best_dual_bound: merged_lb,
                                    incumbent: merged_inc,
                                    root_reduced_costs: None,
                                    suspended,
                                    candidate_ray,
                                });
                            }
                            par_root::ParRootOutcome::ContinueToCuts(cont) => {
                                if cont.candidate_ray.is_some() {
                                    candidate_ray = cont.candidate_ray;
                                }
                                if let Some(ref inc) = cont.incumbent {
                                    record_verified_incumbent(
                                        &mut verified_incumbents,
                                        inc.clone(),
                                    );
                                }
                                best_incumbent = merge_best_incumbent_for_ctx(
                                    ctx,
                                    best_incumbent,
                                    cont.incumbent,
                                );
                                if let Some(ref inc) = best_incumbent
                                    && let Some(ref ray) = candidate_ray
                                    && let Some(orig_ray) = try_certify_unbounded_at_incumbent(
                                        ctx,
                                        active_level,
                                        Some(ray),
                                        inc,
                                        req_in.held_levels,
                                        (mip_policy, cancel),
                                        (&mut main_clk, global_clock),
                                    )
                                {
                                    return Ok(RootStageOutcome::Unbounded {
                                        ray: Some(orig_ray),
                                        incumbent: Some(inc.clone()),
                                    });
                                }
                                let merged_lb = merge_best_bound(resumed_lb, cont.safe_bound);
                                (
                                    cont.primals,
                                    cont.steering_primals,
                                    cont.basis,
                                    merged_lb,
                                    cont.reduced_costs,
                                )
                            }
                        };

                    // This slice's root solve; a cheaper warm re-solve never lowers a carried
                    // cold measurement, while fast sifted cold roots preserve an un-starved anchor.
                    let measured_root_lp = global_metrics.phase_sub_ticks(metrics::Phase::RootLp);
                    let anchor_root_lp = primary_lp.last_solve_anchor_sub_ticks(measured_root_lp);
                    global_metrics.merge_lp_cost(lp_cost::LpCostRecord::measured_anchored(
                        measured_root_lp,
                        anchor_root_lp,
                        km.total_nnz(),
                    ));
                    let empty_f64: BTreeMap<problem::column::Id, f64> = BTreeMap::new();
                    let empty_u64: BTreeMap<problem::column::Id, u64> = BTreeMap::new();
                    let cancel_atomic = cancel.map(clock::CancelToken::as_atomic);
                    let mut polish_delta = metrics::MetricsDelta::new();
                    root_cuts::polish_root_lp_dual_bound(
                        ctx,
                        mip_policy,
                        &mut primary_lp,
                        best_incumbent.as_ref().map(|i| &i.point.objective),
                        &mut root_lb,
                        (&mut main_clk, global_clock, &mut polish_delta),
                        cancel_atomic,
                    );
                    global_metrics.merge_delta(&polish_delta);
                    if matches!(
                        search::check_budget(mip_policy, global_clock, cancel),
                        clock::CheckOutcome::Continue
                    ) {
                        search::report_dual_bound(
                            observer,
                            active_level,
                            root_lb.as_ref(),
                            best_incumbent.as_ref().map(|i| &i.point.objective),
                            global_clock.cumulative_sub_ticks(),
                        );
                    }

                    let root_node_id = space::node::NodeId::new(0, 0);
                    let mut root_node = store::StoredNode::root(root_node_id, 0);
                    root_node.bound.lower = root_lb.clone();
                    root_node.payload.basis = root_basis.clone();

                    if let Some(ref prims) = lp_primals {
                        let fracs = eval::collect_fractional_candidates(
                            prob,
                            &root_trail,
                            prims,
                            &empty_f64,
                            &empty_u64,
                        );
                        if fracs.is_empty() {
                            let own_lower_proven = if root_lb.is_some() {
                                eval::LeafClosureProof::Proven
                            } else {
                                eval::LeafClosureProof::Unproved
                            };
                            let int_req = eval::IntegralNodeRequest {
                                ctx,
                                node: &root_node,
                                lp_policy: mip_policy.lp_bridge,
                                incumbent_bound: best_incumbent
                                    .as_ref()
                                    .map(|i| &i.point.objective),
                                incumbent_rank: None,
                                held_limits: req_in.exact_held,
                                node_lower: root_lb.as_ref(),
                                own_lower_proven,
                                objective_approx: 0.0,
                                cancel: cancel_atomic,
                            };
                            let eval_rem =
                                search::remaining_work_sub_ticks(mip_policy, global_clock);
                            let eval_disp = if eval_rem == Some(0) {
                                None
                            } else {
                                Some(search::with_optional_stop_frame(
                                    &mut main_clk,
                                    eval_rem,
                                    |active_clk| {
                                        eval::evaluate_integral_node(
                                            int_req,
                                            prims,
                                            &root_trail,
                                            &mut primary_lp,
                                            Some(cut_pool),
                                            &mut node_allocator,
                                            active_clk,
                                        )
                                    },
                                )?)
                            };
                            if let Some(eval::IntegralNodeDisposition::Accepted {
                                incumbent,
                                closure_proof,
                                ..
                            }) = eval_disp
                            {
                                let d = main_clk.take_delta();
                                global_clock.merge_deltas([d]);
                                if matches!(
                                    search::check_budget(mip_policy, global_clock, cancel),
                                    clock::CheckOutcome::Continue
                                ) && let Some(inc) = node_tasks::incumbent_from_eval_candidate(
                                    ctx,
                                    &incumbent.candidate,
                                    heur::CandidateSource::Rounding,
                                    None,
                                    0,
                                    global_clock.level_sub_ticks(),
                                    search::Discovery::new(
                                        heur::ExecutionStage::Root,
                                        metrics::Phase::RootLp,
                                        global_clock.cumulative_sub_ticks(),
                                    ),
                                ) {
                                    let obj_rat = inc.point.objective.clone();
                                    record_verified_incumbent(
                                        &mut verified_incumbents,
                                        inc.clone(),
                                    );
                                    if is_better_incumbent(ctx, &inc, best_incumbent.as_ref()) {
                                        observer.on_event(
                                            &search::SearchEvent::IncumbentAccepted {
                                                level: active_level,
                                                objective: obj_rat,
                                                source: inc.point.source,
                                                cumulative_sub_ticks: global_clock
                                                    .cumulative_sub_ticks(),
                                            },
                                        );
                                        search::adopt_incumbent(&mut best_incumbent, inc);
                                    }
                                    if let Some(ref inc_fin) = best_incumbent
                                        && let Some(ref ray) = candidate_ray
                                        && let Some(orig_ray) = try_certify_unbounded_at_incumbent(
                                            ctx,
                                            active_level,
                                            Some(ray),
                                            inc_fin,
                                            req_in.held_levels,
                                            (mip_policy, cancel),
                                            (&mut main_clk, global_clock),
                                        )
                                    {
                                        return Ok(RootStageOutcome::Unbounded {
                                            ray: Some(orig_ray),
                                            incumbent: Some(inc_fin.clone()),
                                        });
                                    }
                                    let mut polish_delta2 = metrics::MetricsDelta::new();
                                    root_cuts::polish_root_lp_dual_bound(
                                        ctx,
                                        mip_policy,
                                        &mut primary_lp,
                                        best_incumbent.as_ref().map(|i| &i.point.objective),
                                        &mut root_lb,
                                        (&mut main_clk, global_clock, &mut polish_delta2),
                                        cancel_atomic,
                                    );
                                    global_metrics.merge_delta(&polish_delta2);
                                    if closure_proof == eval::LeafClosureProof::Proven
                                        && root_lb.is_none()
                                        && !has_frac_lazy
                                        && let Some(ref inc_fin) = best_incumbent
                                    {
                                        root_lb = Some(inc_fin.point.objective.clone());
                                    }
                                    root_node.bound.lower = root_lb.clone();
                                    if let Some(ref inc_fin) = best_incumbent
                                        && root_lb
                                            .as_ref()
                                            .is_some_and(|lb| *lb >= inc_fin.point.objective)
                                    {
                                        return Ok(RootStageOutcome::Optimal {
                                            dual_bound: inc_fin.point.objective.clone(),
                                            incumbent: inc_fin.clone(),
                                            root_reduced_costs: build_safe_reduced_cost_table(
                                                ctx,
                                                root_rc_raw.as_ref(),
                                                fixings,
                                                &before_lp_fixings,
                                            ),
                                        });
                                    }
                                }
                            }
                        }
                    }

                    if req_in.cut_schedule != RootCutSchedule::DeferToNextSlice
                        && !has_frac_lazy
                        && let (Some(lb), Some(inc)) = (&root_lb, &best_incumbent)
                        && *lb >= inc.point.objective
                    {
                        return Ok(RootStageOutcome::Optimal {
                            dual_bound: inc.point.objective.clone(),
                            incumbent: inc.clone(),
                            root_reduced_costs: build_safe_reduced_cost_table(
                                ctx,
                                root_rc_raw.as_ref(),
                                fixings,
                                &before_lp_fixings,
                            ),
                        });
                    }

                    let mut suite_driver = init_root_heur_suite(
                        ctx,
                        mip_policy,
                        heur_scheduler,
                        &lowered,
                        root_basis.as_ref(),
                        lp_primals.clone().or_else(|| steering_primals.clone()),
                        best_incumbent.as_ref(),
                    );
                    suite_driver.set_pre_lp_seed(pre_lp_seed);

                    // Fast LP-guided pre-cut check so tight-budget solves get an initial incumbent before
                    // root cut loops consume the budget.
                    if mip_policy.heur.enabled.is_on()
                        && best_incumbent.is_none()
                        && let Some(prims) = lp_primals.as_deref().or(steering_primals.as_deref())
                        && !matches!(
                            search::check_budget(mip_policy, global_clock, cancel),
                            clock::CheckOutcome::Stop(_)
                        )
                    {
                        let pre_cut_cap = pre_cut_heur_cap_sub(
                            km,
                            mip_policy.execution.family_weights(),
                            root_stage_cap_sub,
                        );
                        let fast_rules: &[heur::RuleFamily] = &[heur::RuleFamily::Rounding];
                        // One measured completion attempt for rounded skeletons, bounded by the
                        // LP-bridge completion ceiling so giant root LPs never burn an entire budget
                        // on one pre-cut completion (independent of `heur.submip`).
                        let pre_cut_comp_cap = if root_stage_cap_sub.is_none() {
                            suite_driver
                                .completion_attempt_cap_sub(km, global_metrics)
                                .min(root_completion_cap_sub(&mip_policy.lp_bridge))
                        } else {
                            0
                        };
                        let relaxed_pre = space::Relaxed::new(prims.to_vec());
                        let pre_regime = root_heur_regime(
                            root_lb.as_ref(),
                            best_incumbent.as_ref(),
                            global_metrics,
                            heur_scheduler,
                        );
                        let (_, spent) = run_root_heur_pass(
                            &RootHeurPassContext {
                                ctx,
                                mip_policy,
                                km,
                                st,
                                relaxation: Some(&relaxed_pre),
                                exact_held: req_in.exact_held,
                                search_regime: pre_regime,
                                pass_cap: pre_cut_cap,
                                completion_headroom_cap: pre_cut_comp_cap,
                                selected_rules: fast_rules,
                                cancel,
                            },
                            RootIncumbentTargets {
                                suite: &mut suite_driver,
                                heur_scheduler,
                                heur_delta,
                                best: &mut best_incumbent,
                                verified: &mut verified_incumbents,
                                observer: &mut *observer,
                            },
                            Some(&mut primary_lp),
                            (global_clock, global_metrics, &mut main_clk),
                        )?;
                        root_heur_spent = root_heur_spent.saturating_add(spent);
                        if let Some(ref inc) = best_incumbent
                            && let Some(ref ray) = candidate_ray
                            && let Some(orig_ray) = try_certify_unbounded_at_incumbent(
                                ctx,
                                active_level,
                                Some(ray),
                                inc,
                                req_in.held_levels,
                                (mip_policy, cancel),
                                (&mut main_clk, global_clock),
                            )
                        {
                            return Ok(RootStageOutcome::Unbounded {
                                ray: Some(orig_ray),
                                incumbent: Some(inc.clone()),
                            });
                        }
                        if let (Some(lb), Some(inc)) = (&root_lb, &best_incumbent)
                            && *lb >= inc.point.objective
                            && !has_frac_lazy
                        {
                            return Ok(RootStageOutcome::Optimal {
                                dual_bound: inc.point.objective.clone(),
                                incumbent: inc.clone(),
                                root_reduced_costs: build_safe_reduced_cost_table(
                                    ctx,
                                    root_rc_raw.as_ref(),
                                    fixings,
                                    &before_lp_fixings,
                                ),
                            });
                        }
                    }

                    if req_in.cut_schedule == RootCutSchedule::DeferToNextSlice {
                        let rc_table = build_safe_reduced_cost_table(
                            ctx,
                            root_rc_raw.as_ref(),
                            fixings,
                            &before_lp_fixings,
                        );
                        let suspended = Some(Box::new(SuspendedRootStage {
                            point: RootResumePoint::RootCuts {
                                before_lp_fixings,
                                lowered,
                                lp_primals,
                                steering_primals,
                                root_basis,
                                root_lb: root_lb.clone(),
                                root_rc_raw,
                                root_heur_spent,
                                cut_session: Some(Box::new(ResumableRootCutSession {
                                    primary_lp,
                                    root_trail,
                                    cut_loop_state: None,
                                })),
                            },
                            incumbent: best_incumbent.clone(),
                            completion: suite_driver.take_completion_account(),
                            candidate_ray: candidate_ray.clone(),
                        }));
                        return Ok(RootStageOutcome::Stopped {
                            reason: clock::StopReason::WorkLimit,
                            best_dual_bound: root_lb,
                            incumbent: best_incumbent,
                            root_reduced_costs: rc_table,
                            suspended,
                            candidate_ray,
                        });
                    }

                    (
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
                        false,
                        None,
                    )
                }
            };

            let warm_heur_basis = root_basis.clone();
            // Stage 3: Coordinated Root Cutting Planes.
            let mut cut_delta = metrics::MetricsDelta::new();
            let initial_cut_primals = if primary_lp.tableau(prob).is_some() {
                lp_primals.clone()
            } else {
                None
            };
            let use_resumable_cuts =
                resumed_into_cuts || req_in.cut_schedule == RootCutSchedule::RunInStage3Resumable;
            let epoch_root_lp = prior_root_lp_sub_ticks
                .saturating_add(global_metrics.phase_sub_ticks(metrics::Phase::RootLp));
            let total_root_lp_sub_ticks = global_metrics
                .lp_cost()
                .effective_resolve_sub_ticks(km.total_nnz())
                .map_or(epoch_root_lp, |eff| eff.max(epoch_root_lp));
            let cuts_out = root_cuts::run_root_cut_loop(
                root_cuts::RootCutLoopRequest {
                    ctx,
                    mip_policy,
                    initial_node: root_node,
                    initial_primals: initial_cut_primals,
                    initial_incumbent: best_incumbent.as_ref(),
                    exact_held: req_in.exact_held,
                    root_lp_sub_ticks: total_root_lp_sub_ticks,
                    resumable: use_resumable_cuts,
                    resume_state: resumed_cut_state,
                    ablation: heur_scheduler.ablation_overrides(),
                    cancel,
                },
                root_cuts::RootCutLoopTargets {
                    lp: &mut primary_lp,
                    root_trail: &mut root_trail,
                    cut_pool,
                    fixings,
                    global_clock,
                    det_clock: &mut main_clk,
                    delta: &mut cut_delta,
                    node_allocator: &mut node_allocator,
                    observer: &mut *observer,
                },
            )?;
            let post_cut_clk = main_clk.take_delta();
            global_clock.merge_deltas([post_cut_clk]);
            global_metrics.merge_delta(&cut_delta);

            let (final_root_node, final_primals, zero_root_flags) = match cuts_out {
                root_cuts::RootCutLoopOutcome::Infeasible => {
                    return Ok(RootStageOutcome::Infeasible);
                }
                root_cuts::RootCutLoopOutcome::Optimal {
                    incumbent,
                    dual_bound,
                    reduced_costs,
                } => {
                    if let Some(rc_box) = reduced_costs {
                        root_rc_raw = Some(*rc_box);
                    }
                    let incumbent = incumbent.succeeding(best_incumbent.as_ref());
                    observer.on_event(&search::SearchEvent::IncumbentAccepted {
                        level: active_level,
                        objective: incumbent.point.objective.clone(),
                        source: incumbent.point.source,
                        cumulative_sub_ticks: global_clock.cumulative_sub_ticks(),
                    });
                    return Ok(RootStageOutcome::Optimal {
                        incumbent,
                        dual_bound,
                        root_reduced_costs: build_safe_reduced_cost_table(
                            ctx,
                            root_rc_raw.as_ref(),
                            fixings,
                            &before_lp_fixings,
                        ),
                    });
                }
                root_cuts::RootCutLoopOutcome::Stopped {
                    reason,
                    best_dual_bound,
                    state: mut cut_state,
                } => {
                    let merged_lb = merge_best_bound(root_lb, best_dual_bound);
                    if let Some(ref mut st) = cut_state {
                        st.root_node.bound.lower = merged_lb.clone();
                    }
                    let cut_basis = primary_lp.capture_basis(basis::CaptureWeights::from(
                        mip_policy.search.lex_hold.carry_warm_basis,
                    ));
                    let updated_primals = primary_lp
                        .primal_iterate()
                        .or_else(|| cut_state.as_ref().and_then(|st| st.last_primals.clone()))
                        .or(lp_primals);
                    if let Some(rc) = primary_lp.take_reduced_costs() {
                        root_rc_raw = Some(rc);
                    } else if let Some(rc) = cut_state
                        .as_ref()
                        .and_then(|st| st.best_reduced_costs.clone())
                    {
                        root_rc_raw = Some(rc);
                    }
                    let rc_table = build_safe_reduced_cost_table(
                        ctx,
                        root_rc_raw.as_ref(),
                        fixings,
                        &before_lp_fixings,
                    );
                    let suspended = Some(Box::new(SuspendedRootStage {
                        point: RootResumePoint::RootCuts {
                            before_lp_fixings,
                            lowered,
                            lp_primals: updated_primals,
                            steering_primals,
                            root_basis: Some(cut_basis),
                            root_lb: merged_lb.clone(),
                            root_rc_raw,
                            root_heur_spent,
                            cut_session: Some(Box::new(ResumableRootCutSession {
                                primary_lp,
                                root_trail,
                                cut_loop_state: cut_state,
                            })),
                        },
                        incumbent: best_incumbent.clone(),
                        completion: suite_driver.take_completion_account(),
                        candidate_ray: candidate_ray.clone(),
                    }));
                    return Ok(RootStageOutcome::Stopped {
                        reason,
                        best_dual_bound: merged_lb,
                        incumbent: best_incumbent,
                        root_reduced_costs: rc_table,
                        suspended,
                        candidate_ray,
                    });
                }
                root_cuts::RootCutLoopOutcome::ReadyForBranch(branch_ready) => {
                    if let Some(inc) = branch_ready.discovered_incumbent {
                        record_verified_incumbent(&mut verified_incumbents, inc.clone());
                        if is_better_incumbent(ctx, &inc, best_incumbent.as_ref()) {
                            observer.on_event(&search::SearchEvent::IncumbentAccepted {
                                level: active_level,
                                objective: inc.point.objective.clone(),
                                source: inc.point.source,
                                cumulative_sub_ticks: global_clock.cumulative_sub_ticks(),
                            });
                            search::adopt_incumbent(&mut best_incumbent, inc);
                        }
                        if let Some(ref inc_fin) = best_incumbent
                            && let Some(ref ray) = candidate_ray
                            && let Some(orig_ray) = try_certify_unbounded_at_incumbent(
                                ctx,
                                active_level,
                                Some(ray),
                                inc_fin,
                                req_in.held_levels,
                                (mip_policy, cancel),
                                (&mut main_clk, global_clock),
                            )
                        {
                            return Ok(RootStageOutcome::Unbounded {
                                ray: Some(orig_ray),
                                incumbent: Some(inc_fin.clone()),
                            });
                        }
                    }
                    if branch_ready.reduced_costs.is_some() {
                        root_rc_raw = branch_ready.reduced_costs;
                    }
                    let zero_flags = branch_ready.zero_root_flags_on_branch_entry;
                    if branch_ready.cuts_applied > 0 {
                        let cut_metric = metrics::MetricsDelta {
                            cuts_applied: branch_ready.cuts_applied as u64,
                            ..metrics::MetricsDelta::new()
                        };
                        global_metrics.merge_delta(&cut_metric);
                    }
                    if let Some(ref b) = branch_ready.root_node.bound.lower
                        && root_lb.as_ref().is_none_or(|old| *b > *old)
                    {
                        root_lb = Some(b.clone());
                    }
                    if branch_ready.basis.is_some() {
                        root_basis = branch_ready.basis;
                    }
                    let mut final_node = branch_ready.root_node;
                    let mut polish_delta3 = metrics::MetricsDelta::new();
                    root_cuts::polish_root_lp_dual_bound(
                        ctx,
                        mip_policy,
                        &mut primary_lp,
                        best_incumbent.as_ref().map(|i| &i.point.objective),
                        &mut root_lb,
                        (&mut main_clk, global_clock, &mut polish_delta3),
                        cancel.map(clock::CancelToken::as_atomic),
                    );
                    global_metrics.merge_delta(&polish_delta3);
                    if matches!(
                        search::check_budget(mip_policy, global_clock, cancel),
                        clock::CheckOutcome::Continue
                    ) {
                        search::report_dual_bound(
                            observer,
                            active_level,
                            root_lb.as_ref(),
                            best_incumbent.as_ref().map(|i| &i.point.objective),
                            global_clock.cumulative_sub_ticks(),
                        );
                    }
                    if let Some(ref b) = root_lb
                        && final_node.bound.lower.as_ref().is_none_or(|old| b > old)
                    {
                        final_node.bound.lower = Some(b.clone());
                    }
                    (
                        final_node,
                        branch_ready.primals.or(lp_primals).or(steering_primals),
                        zero_flags,
                    )
                }
            };

            (
                before_lp_fixings,
                lowered,
                final_root_node,
                final_primals,
                root_basis,
                root_lb,
                root_rc_raw,
                zero_root_flags,
                root_heur_spent,
                suite_driver,
                warm_heur_basis,
                Some(Box::new(primary_lp)),
                0_u8,
                0_u64,
                0_u64,
                false,
            )
        }
    };

    suite_driver.adopt_completion_account(std::mem::take(&mut resumed_completion));
    suite_driver.scheduler = heur_scheduler.clone();
    let relaxed_opt = final_primals
        .as_ref()
        .map(|prims| space::Relaxed::new(prims.clone()));
    let has_lp = relaxed_opt.is_some();
    let is_minimal_root_init =
        root_stage_cap_sub.is_some_and(|cap| cap <= policy::DetBudget::from_ticks(1).sub_ticks());
    let remaining_root_cap = root_stage_cap_sub.map(|cap| cap.saturating_sub(root_heur_spent));

    // Stage 4: Work-anchored Root Primal Heuristic Suite tiered by optimality gap.
    // Always allow Pass 0 when gap > 0 (even below 1%), reserving the < 1% skip for pass_id > 0.
    let has_positive_gap = match (&root_lb, &best_incumbent) {
        (Some(lb), Some(inc)) => *lb < inc.point.objective,
        _ => true,
    };
    let mut stage4_stop: Option<(clock::StopReason, u8, u64, u64, bool)> = None;
    if mip_policy.heur.enabled.is_on()
        && !(is_minimal_root_init && has_lp && best_incumbent.is_some())
        && has_positive_gap
        && remaining_root_cap != Some(0)
    {
        if let clock::CheckOutcome::Stop(reason) =
            search::check_budget(mip_policy, global_clock, cancel)
        {
            stage4_stop = Some((
                reason,
                resume_completed_mask,
                resume_stage_used,
                resume_comp_used,
                resume_parallel_done,
            ));
        }
        if stage4_stop.is_none() {
            suite_driver.set_warm_basis(warm_heur_basis.clone().or_else(|| root_basis.clone()));
            suite_driver.set_root_row_duals(
                primary_lp_opt
                    .as_deref_mut()
                    .and_then(|lp| lp.row_duals(prob)),
            );
            suite_driver.set_dual_bound(
                root_lb
                    .as_ref()
                    .map(number::Rational::to_f64_lossy)
                    .filter(|v| v.is_finite()),
            );
            if let Some(ref inc) = best_incumbent
                && let Some(crushed) = super::commit::crush_incumbent_for_pool(ctx, inc)
            {
                suite_driver.pool.insert(km, crushed);
            }

            let root_lp_ref = root_lp_reference_sub(global_metrics, km, prior_root_lp_sub_ticks);
            let pass0_rules = stage4_pass0_rules(IncumbentPresence::of(best_incumbent.as_ref()));
            let mut run_stage4_pass = |pass_cap_raw: u64,
                                       comp_cap_for_pass: u64,
                                       selected_rules: &[heur::RuleFamily],
                                       targets: RootIncumbentTargets<'_>,
                                       (global_clk, global_mets, local_clk): (
                &mut clock::GlobalClock,
                &mut metrics::Metrics,
                &mut clock::DetClock,
            )|
             -> Result<(bool, u64), search::SearchError> {
                let cap = remaining_root_cap
                    .map_or(pass_cap_raw, |c| pass_cap_raw.min(c.max(1)))
                    .max(1);
                let search_regime = root_heur_regime(
                    root_lb.as_ref(),
                    targets.best.as_ref(),
                    global_mets,
                    targets.heur_scheduler,
                );
                run_root_heur_pass(
                    &RootHeurPassContext {
                        ctx,
                        mip_policy,
                        km,
                        st,
                        relaxation: relaxed_opt.as_ref(),
                        exact_held: req_in.exact_held,
                        search_regime,
                        pass_cap: cap,
                        completion_headroom_cap: if remaining_root_cap.is_none() {
                            comp_cap_for_pass
                        } else {
                            0
                        },
                        selected_rules,
                        cancel,
                    },
                    targets,
                    primary_lp_opt.as_deref_mut(),
                    (global_clk, global_mets, local_clk),
                )
            };

            let lns_cap = mip_policy.heur.submip.submip_work_cap.sub_ticks();
            let lp_comp_cap = root_completion_cap_sub(&mip_policy.lp_bridge);
            // Pass-0 search shares are bounded by priced sweeps: rounding sweeps once per
            // polarity mode, each constructive rule once, and one sweep call is the least useful
            // share. Completion work comes from the phase pool instead.
            let weights = mip_policy.execution.family_weights();
            let rounding_price = rounding_price_sub(km, weights);
            let sweep_call = epoch::TreeRuleCosts::for_model(km, weights).sweep_call_sub_ticks(1);
            let constructive_price = sweep_call.saturating_mul(
                u64::try_from(pass0_rules.len().saturating_sub(1)).unwrap_or(u64::MAX),
            );
            let mut completed_mask = resume_completed_mask;
            let mut stage_used = resume_stage_used;
            let mut stage4_comp_used = resume_comp_used;
            let mut parallel_pass_done = resume_parallel_done;

            // Smooth continuous gap-and-ROI-scaled Stage 4 role schedule: the constructive group
            // runs first; without an incumbent, fast primal finders (Jump, DiveFractional, Pump)
            // precede RENS, and with one, RINS/Proximity run early. Every role is sized from the
            // same phase anchor whether it runs here or on a concurrent worker.
            let num_workers = usize::from(execution.workers().get()).max(1);
            let role_policy = &mip_policy.search.root_roles;
            let lp_role_setup_sub =
                lp_role_setup_sub_ticks(&mip_policy.execution.family_weights(), km);
            let stage4_roles = stage4_role_order(IncumbentPresence::of(best_incumbent.as_ref()));

            for role in stage4_roles {
                let pass_kind = role.kind;
                if (completed_mask & pass_kind.mask_bit()) != 0 {
                    continue;
                }
                if let clock::CheckOutcome::Stop(reason) =
                    search::check_budget(mip_policy, global_clock, cancel)
                {
                    stage4_stop = Some((
                        reason,
                        completed_mask,
                        stage_used,
                        stage4_comp_used,
                        parallel_pass_done,
                    ));
                    break;
                }
                if let (Some(lb), Some(inc)) = (&root_lb, &best_incumbent)
                    && *lb >= inc.point.objective
                    && !has_frac_lazy
                {
                    return Ok(RootStageOutcome::Optimal {
                        dual_bound: inc.point.objective.clone(),
                        incumbent: inc.clone(),
                        root_reduced_costs: build_safe_reduced_cost_table(
                            ctx,
                            root_rc_raw.as_ref(),
                            fixings,
                            &before_lp_fixings,
                        ),
                    });
                }
                if role.needs_lp && !has_lp {
                    completed_mask |= pass_kind.mask_bit();
                    continue;
                }
                let rel_gap = rel_gap_ratio(root_lb.as_ref(), best_incumbent.as_ref());
                if pass_kind != Stage4PassKind::Constructive && rel_gap.is_some_and(|g| g <= 0.0) {
                    break;
                }
                let gap_scale = smooth_gap_scale_from_ratio(rel_gap);
                let budgets = compute_stage4_budgets(root_lp_ref, remaining_root_cap);
                suite_driver.set_lp_cost_hint_sub_ticks(budgets.w_ref);
                // Same reference the suite prices its per-rule grants from.
                let lns_prior = scheduler::LnsCostPrior::for_model(
                    &mip_policy.execution.family_weights(),
                    km,
                    global_metrics
                        .phase_sub_ticks(metrics::Phase::RootLp)
                        .max(budgets.w_ref),
                );
                let phase_cap = effective_stage4_phase_cap(
                    &budgets,
                    gap_scale,
                    best_incumbent.is_some(),
                    root_heur_spent,
                    remaining_root_cap,
                );
                // Completion work shares half of the phase, bounded by `lp_comp_cap` so giant root
                // LPs cannot let completion LP solves starve tree search or node-1 dual bounds.
                let max_stage4_comp = stage4_completion_cap_sub(phase_cap, lp_comp_cap);
                let pass_comp_cap = max_stage4_comp.saturating_sub(stage4_comp_used);

                if pass_kind == Stage4PassKind::Constructive {
                    let pass0_min = sweep_call;
                    let eff_pass0_min = remaining_root_cap.map_or(pass0_min, |c| pass0_min.min(c));
                    let rem_phase0 = phase_cap.max(eff_pass0_min).saturating_sub(stage_used);
                    if rem_phase0 == 0 {
                        completed_mask |= pass_kind.mask_bit();
                        continue;
                    }
                    let pass0_share = stage4_role_share(Stage4ShareInput {
                        roles: role_policy,
                        kind: pass_kind,
                        incumbent: IncumbentPresence::of(best_incumbent.as_ref()),
                        phase_cap,
                        w_ref: budgets.w_ref,
                        lns_cap,
                        setup_sub: lp_role_setup_sub,
                    })
                    .max(eff_pass0_min)
                    .min(rem_phase0)
                    .max(1);
                    if has_lp {
                        let (rounding_slice, constructive_slice) = pass0_rules.split_at(1);
                        let rounding_share = rounding_price.min(pass0_share).max(1);
                        let (_, r_spent) = run_stage4_pass(
                            rounding_share,
                            pass_comp_cap,
                            rounding_slice,
                            RootIncumbentTargets {
                                suite: &mut suite_driver,
                                heur_scheduler,
                                heur_delta,
                                best: &mut best_incumbent,
                                verified: &mut verified_incumbents,
                                observer: &mut *observer,
                            },
                            (global_clock, global_metrics, &mut main_clk),
                        )?;
                        let r_comp = r_spent.saturating_sub(rounding_share);
                        stage_used = stage_used.saturating_add(r_spent);
                        stage4_comp_used = stage4_comp_used.saturating_add(r_comp);
                        if let Some(ref inc) = best_incumbent
                            && let Some(ref ray) = candidate_ray
                            && let Some(orig_ray) = try_certify_unbounded_at_incumbent(
                                ctx,
                                active_level,
                                Some(ray),
                                inc,
                                req_in.held_levels,
                                (mip_policy, cancel),
                                (&mut main_clk, global_clock),
                            )
                        {
                            return Ok(RootStageOutcome::Unbounded {
                                ray: Some(orig_ray),
                                incumbent: Some(inc.clone()),
                            });
                        }
                        if let (Some(lb), Some(inc)) = (&root_lb, &best_incumbent)
                            && *lb >= inc.point.objective
                            && !has_frac_lazy
                        {
                            return Ok(RootStageOutcome::Optimal {
                                dual_bound: inc.point.objective.clone(),
                                incumbent: inc.clone(),
                                root_reduced_costs: build_safe_reduced_cost_table(
                                    ctx,
                                    root_rc_raw.as_ref(),
                                    fixings,
                                    &before_lp_fixings,
                                ),
                            });
                        }
                        if let Some(ref inc) = best_incumbent
                            && let Some(ref ray) = candidate_ray
                            && let Some(orig_ray) = try_certify_unbounded_at_incumbent(
                                ctx,
                                active_level,
                                Some(ray),
                                inc,
                                req_in.held_levels,
                                (mip_policy, cancel),
                                (&mut main_clk, global_clock),
                            )
                        {
                            return Ok(RootStageOutcome::Unbounded {
                                ray: Some(orig_ray),
                                incumbent: Some(inc.clone()),
                            });
                        }
                        if let (Some(lb), Some(inc)) = (&root_lb, &best_incumbent)
                            && *lb >= inc.point.objective
                        {
                            break;
                        }
                        if let clock::CheckOutcome::Stop(reason) =
                            search::check_budget(mip_policy, global_clock, cancel)
                        {
                            completed_mask |= pass_kind.mask_bit();
                            stage4_stop = Some((
                                reason,
                                completed_mask,
                                stage_used,
                                stage4_comp_used,
                                parallel_pass_done,
                            ));
                            break;
                        }
                        let rem_constructive = pass0_share
                            .saturating_sub(r_spent.min(rounding_share))
                            .min(constructive_price)
                            .min(phase_cap.max(eff_pass0_min).saturating_sub(stage_used));
                        if rem_constructive > 0 && !constructive_slice.is_empty() {
                            let rem_comp_after_r = pass_comp_cap
                                .saturating_sub(r_comp)
                                .min(max_stage4_comp.saturating_sub(stage4_comp_used));
                            let (_, c_spent) = run_stage4_pass(
                                rem_constructive,
                                rem_comp_after_r,
                                constructive_slice,
                                RootIncumbentTargets {
                                    suite: &mut suite_driver,
                                    heur_scheduler,
                                    heur_delta,
                                    best: &mut best_incumbent,
                                    verified: &mut verified_incumbents,
                                    observer: &mut *observer,
                                },
                                (global_clock, global_metrics, &mut main_clk),
                            )?;
                            let c_comp = c_spent.saturating_sub(rem_constructive);
                            stage_used = stage_used.saturating_add(c_spent);
                            stage4_comp_used = stage4_comp_used.saturating_add(c_comp);
                        }
                    } else {
                        let p0_cap = pass0_share.min(constructive_price).max(1);
                        let (_, c_spent) = run_stage4_pass(
                            p0_cap,
                            pass_comp_cap,
                            pass0_rules.get(1..).unwrap_or(&[]),
                            RootIncumbentTargets {
                                suite: &mut suite_driver,
                                heur_scheduler,
                                heur_delta,
                                best: &mut best_incumbent,
                                verified: &mut verified_incumbents,
                                observer: &mut *observer,
                            },
                            (global_clock, global_metrics, &mut main_clk),
                        )?;
                        let p0_comp = c_spent.saturating_sub(p0_cap);
                        stage_used = stage_used.saturating_add(c_spent);
                        stage4_comp_used = stage4_comp_used.saturating_add(p0_comp);
                    }
                    completed_mask |= pass_kind.mask_bit();
                    if let clock::CheckOutcome::Stop(reason) =
                        search::check_budget(mip_policy, global_clock, cancel)
                    {
                        stage4_stop = Some((
                            reason,
                            completed_mask,
                            stage_used,
                            stage4_comp_used,
                            parallel_pass_done,
                        ));
                        break;
                    }
                    if num_workers > 1 && !is_minimal_root_init && has_lp && !parallel_pass_done {
                        let post_p0_gap = rel_gap_ratio(root_lb.as_ref(), best_incumbent.as_ref());
                        let closed_after_p0 = matches!(
                            (&root_lb, &best_incumbent),
                            (Some(lb), Some(inc)) if *lb >= inc.point.objective
                        );
                        let post_p0_scale = smooth_gap_scale_from_ratio(post_p0_gap);
                        let post_p0_budgets =
                            compute_stage4_budgets(root_lp_ref, remaining_root_cap);
                        let post_p0_phase_cap = effective_stage4_phase_cap(
                            &post_p0_budgets,
                            post_p0_scale,
                            best_incumbent.is_some(),
                            root_heur_spent,
                            remaining_root_cap,
                        );
                        let rem_after_p0 = post_p0_phase_cap.saturating_sub(stage_used);
                        if closed_after_p0 || rem_after_p0 == 0 {
                            break;
                        }

                        // Dispatch the independent roles concurrently, each with exactly the share
                        // it would receive on the main thread; the remaining roles continue below.
                        let lns_need = stage4_role_rules(
                            Stage4PassKind::LnsRens,
                            IncumbentPresence::of(best_incumbent.as_ref()),
                            suite_driver.pool.entries().len(),
                            &mip_policy.heur.submip,
                        )
                        .map_or(0, |rules| {
                            lns_useful_need_sub_ticks(
                                heur_scheduler,
                                lns_prior,
                                rules,
                                &mip_policy.heur.submip,
                            )
                        });
                        if should_dispatch_parallel_stage4(
                            best_incumbent.is_some(),
                            rem_after_p0,
                            lns_need,
                        ) {
                            for vi in &verified_incumbents {
                                if let Some(crushed) =
                                    super::commit::crush_incumbent_for_pool(ctx, vi)
                                {
                                    suite_driver.pool.insert(km, crushed);
                                }
                            }
                            let roles = stage4_concurrent_roles(Stage4ConcurrentRoleInput {
                                order: &stage4_roles,
                                roles: role_policy,
                                incumbent: IncumbentPresence::of(best_incumbent.as_ref()),
                                completed_mask,
                                lns_cap,
                                pool_len: suite_driver.pool.entries().len(),
                                phase_cap: post_p0_phase_cap,
                                rem_phase: rem_after_p0,
                                w_ref: post_p0_budgets.w_ref,
                                lns_cost: LnsRoleCost {
                                    sched: heur_scheduler,
                                    prior: lns_prior,
                                    submip: &mip_policy.heur.submip,
                                },
                                setup_sub: lp_role_setup_sub,
                            });
                            let pool_snapshot: Vec<heur::PrimalCandidate> = suite_driver
                                .pool
                                .entries()
                                .iter()
                                .map(|e| e.candidate.clone())
                                .collect();
                            let warm_b = warm_heur_basis.clone().or_else(|| root_basis.clone());
                            let best_inc_snap = best_incumbent.clone();
                            let post_p0_max_comp =
                                stage4_completion_cap_sub(post_p0_phase_cap, lp_comp_cap);
                            let rem_stage4_comp = post_p0_max_comp.saturating_sub(stage4_comp_used);
                            let par_spend = run_parallel_stage4_workers(
                                Stage4ParallelContext {
                                    ctx,
                                    mip_policy,
                                    execution,
                                    lowered: &lowered,
                                    warm_basis: warm_b.as_ref(),
                                    final_primals: final_primals.as_ref(),
                                    exact_held: req_in.exact_held,
                                    root_lb: root_lb.as_ref(),
                                    best_incumbent: best_inc_snap.as_ref(),
                                    pool_entries: &pool_snapshot,
                                    roles: &roles,
                                    w_ref: post_p0_budgets.w_ref,
                                    rem_stage4_comp,
                                    remaining_root_cap,
                                    cancel,
                                },
                                RootIncumbentTargets {
                                    suite: &mut suite_driver,
                                    heur_scheduler,
                                    heur_delta,
                                    best: &mut best_incumbent,
                                    verified: &mut verified_incumbents,
                                    observer: &mut *observer,
                                },
                                (global_clock, global_metrics),
                            )?;
                            stage_used = stage_used.saturating_add(par_spend.total_spent_sub_ticks);
                            stage4_comp_used =
                                stage4_comp_used.saturating_add(par_spend.comp_spent_sub_ticks);
                            let stop_reason =
                                match search::check_budget(mip_policy, global_clock, cancel) {
                                    clock::CheckOutcome::Stop(reason) => Some(reason),
                                    clock::CheckOutcome::Continue if par_spend.hit_global_stop => {
                                        Some(clock::StopReason::WorkLimit)
                                    }
                                    clock::CheckOutcome::Continue | _ => None,
                                };
                            if !par_spend.hit_global_stop
                                && !matches!(stop_reason, Some(clock::StopReason::Cancelled))
                                && par_spend.ran_roles
                            {
                                for role in &roles {
                                    completed_mask |= role.kind.mask_bit();
                                }
                                parallel_pass_done = true;
                            }
                            if let Some(reason) = stop_reason {
                                stage4_stop = Some((
                                    reason,
                                    completed_mask,
                                    stage_used,
                                    stage4_comp_used,
                                    parallel_pass_done,
                                ));
                                break;
                            }
                            if let Some(ref inc) = best_incumbent
                                && let Some(ref ray) = candidate_ray
                                && let Some(orig_ray) = try_certify_unbounded_at_incumbent(
                                    ctx,
                                    active_level,
                                    Some(ray),
                                    inc,
                                    req_in.held_levels,
                                    (mip_policy, cancel),
                                    (&mut main_clk, global_clock),
                                )
                            {
                                return Ok(RootStageOutcome::Unbounded {
                                    ray: Some(orig_ray),
                                    incumbent: Some(inc.clone()),
                                });
                            }
                            if let (Some(lb), Some(inc)) = (&root_lb, &best_incumbent)
                                && *lb >= inc.point.objective
                                && !has_frac_lazy
                            {
                                return Ok(RootStageOutcome::Optimal {
                                    dual_bound: inc.point.objective.clone(),
                                    incumbent: inc.clone(),
                                    root_reduced_costs: build_safe_reduced_cost_table(
                                        ctx,
                                        root_rc_raw.as_ref(),
                                        fixings,
                                        &before_lp_fixings,
                                    ),
                                });
                            }
                        }
                    }
                    continue;
                }

                let rem_phase = phase_cap.saturating_sub(stage_used);
                if rem_phase == 0 {
                    break;
                }

                let incumbent_now = IncumbentPresence::of(best_incumbent.as_ref());
                let Some(rules) = stage4_role_rules(
                    pass_kind,
                    incumbent_now,
                    suite_driver.pool.entries().len(),
                    &mip_policy.heur.submip,
                ) else {
                    completed_mask |= pass_kind.mask_bit();
                    continue;
                };
                let raw_share = stage4_role_share(Stage4ShareInput {
                    roles: role_policy,
                    kind: pass_kind,
                    incumbent: incumbent_now,
                    phase_cap,
                    w_ref: budgets.w_ref,
                    lns_cap,
                    setup_sub: lp_role_setup_sub,
                })
                .min(rem_phase);
                // A sub-MIP role gets at least one useful call of its cheapest rule, or is skipped.
                let raw_share = if pass_kind.is_lns() {
                    let need = lns_useful_need_sub_ticks(
                        heur_scheduler,
                        lns_prior,
                        rules,
                        &mip_policy.heur.submip,
                    );
                    if need > rem_phase {
                        completed_mask |= pass_kind.mask_bit();
                        continue;
                    }
                    raw_share.max(need)
                } else {
                    raw_share
                };
                if raw_share == 0 {
                    completed_mask |= pass_kind.mask_bit();
                    continue;
                }
                let (_, spent) = run_stage4_pass(
                    raw_share,
                    pass_comp_cap,
                    rules,
                    RootIncumbentTargets {
                        suite: &mut suite_driver,
                        heur_scheduler,
                        heur_delta,
                        best: &mut best_incumbent,
                        verified: &mut verified_incumbents,
                        observer: &mut *observer,
                    },
                    (global_clock, global_metrics, &mut main_clk),
                )?;
                let pass_comp = spent.saturating_sub(raw_share);
                stage_used = stage_used.saturating_add(spent);
                stage4_comp_used = stage4_comp_used.saturating_add(pass_comp);
                if spent > 0 {
                    completed_mask |= pass_kind.mask_bit();
                }
                if let clock::CheckOutcome::Stop(reason) =
                    search::check_budget(mip_policy, global_clock, cancel)
                {
                    stage4_stop = Some((
                        reason,
                        completed_mask,
                        stage_used,
                        stage4_comp_used,
                        parallel_pass_done,
                    ));
                    break;
                }
            }
        }
    }
    if let Some((reason, stage4_completed_mask, stage_used, stage4_comp_used, parallel_pass_done)) =
        stage4_stop
    {
        let rc_table =
            build_safe_reduced_cost_table(ctx, root_rc_raw.as_ref(), fixings, &before_lp_fixings);
        let suspended = Some(Box::new(SuspendedRootStage {
            point: RootResumePoint::Stage4 {
                before_lp_fixings,
                lowered,
                final_root_node: Box::new(final_root_node),
                final_primals,
                root_basis,
                root_lb: root_lb.clone(),
                root_rc_raw,
                zero_root_flags,
                root_heur_spent,
                stage4_completed_mask,
                stage_used,
                stage4_comp_used,
                parallel_pass_done,
                primary_lp: primary_lp_opt,
            },
            incumbent: best_incumbent.clone(),
            completion: suite_driver.take_completion_account(),
            candidate_ray: candidate_ray.clone(),
        }));
        return Ok(RootStageOutcome::Stopped {
            reason,
            best_dual_bound: root_lb,
            incumbent: best_incumbent,
            root_reduced_costs: rc_table,
            suspended,
            candidate_ray,
        });
    }

    if let Some(ref inc) = best_incumbent
        && let Some(ref ray) = candidate_ray
        && let Some(orig_ray) = try_certify_unbounded_at_incumbent(
            ctx,
            active_level,
            Some(ray),
            inc,
            req_in.held_levels,
            (mip_policy, cancel),
            (&mut main_clk, global_clock),
        )
    {
        return Ok(RootStageOutcome::Unbounded {
            ray: Some(orig_ray),
            incumbent: Some(inc.clone()),
        });
    }

    // Check root gap closure after root heuristics without clearing wide-gap carried incumbents.
    if let (Some(lb), Some(inc)) = (&root_lb, &best_incumbent)
        && *lb >= inc.point.objective
        && !has_frac_lazy
    {
        return Ok(RootStageOutcome::Optimal {
            dual_bound: inc.point.objective.clone(),
            incumbent: inc.clone(),
            root_reduced_costs: build_safe_reduced_cost_table(
                ctx,
                root_rc_raw.as_ref(),
                fixings,
                &before_lp_fixings,
            ),
        });
    }

    let safe_rc_table =
        build_safe_reduced_cost_table(ctx, root_rc_raw.as_ref(), fixings, &before_lp_fixings);

    final_root_node.bound.lower = root_lb.clone();
    final_root_node.payload.basis = root_basis.clone();
    for &(column, is_lower, value) in &before_lp_fixings {
        let side = if is_lower {
            domain::Side::Lower
        } else {
            domain::Side::Upper
        };
        final_root_node
            .payload
            .deltas
            .push(trail::PendingBoundDelta::new(
                column,
                side,
                value,
                trail::BoxOrigin::Exact,
            ));
    }
    let root_deltas: Vec<(problem::column::Id, domain::Side, i64)> = final_root_node
        .payload
        .deltas
        .iter()
        .map(|d| (d.column, d.side, d.value))
        .collect();
    if cut_pool.is_empty() && !before_lp_fixings.is_empty() {
        let promoted: Vec<reduced_costs::GlobalFixing> = before_lp_fixings
            .into_iter()
            .map(|(column, is_lower, value)| {
                let side = if is_lower {
                    domain::Side::Lower
                } else {
                    domain::Side::Upper
                };
                reduced_costs::GlobalFixing::new(column, side, value, ctx.objective.base_validity)
            })
            .collect();
        let _ = fixings.merge_fixings(&promoted);
    }

    let mut frontier = store::FrontierQueue::new(mip_policy.branch.node_selection);
    frontier.set_incumbent_present(if best_incumbent.is_some() {
        policy::Switch::On
    } else {
        policy::Switch::Off
    });
    frontier.push(final_root_node);

    let initial_worker0_lp = primary_lp_opt.map(|lp| {
        let worker_cuts: Vec<pool::WorkerCutRecord> = lp
            .active_dynamic_cut_refs()
            .into_iter()
            .flatten()
            .filter_map(|rref| {
                cut_pool.entry(rref).map(|entry| {
                    pool::WorkerCutRecord::active(pool::StampedRowRef::new(
                        entry.row_ref(),
                        entry.generation(),
                    ))
                })
            })
            .collect();
        (lp, worker_cuts)
    });

    let root_cuts: Vec<(pool::StampedRowRef, milp_model::kernel::cut::Cut)> = initial_worker0_lp
        .as_ref()
        .map(|(_, recs)| {
            recs.iter()
                .filter(|r| !r.deactivated)
                .filter_map(|r| {
                    cut_pool
                        .entry(r.stamped.row_ref)
                        .filter(|e| {
                            e.generation() == r.stamped.generation
                                && e.cut().validity().region() == space::validity::Region::Global
                        })
                        .map(|e| (r.stamped, e.cut().clone()))
                })
                .collect()
        })
        .unwrap_or_default();

    Ok(RootStageOutcome::ReadyForTree(Box::new(RootReadyState {
        lowered,
        frontier,
        root_basis,
        root_primals: final_primals,
        best_dual_bound: root_lb,
        incumbent: best_incumbent,
        verified_incumbents,
        root_reduced_costs: safe_rc_table,
        zero_root_flags,
        root_deltas,
        root_cuts,
        initial_worker0_lp,
        completion: suite_driver.take_completion_account(),
        candidate_ray,
    })))
}

struct Stage4ParallelContext<'a> {
    ctx: &'a Arc<state::LevelContext>,
    mip_policy: &'a policy::MipPolicy,
    execution: &'a exec::Execution,
    lowered: &'a Arc<direct::LoweredModel>,
    warm_basis: Option<&'a basis::BasisState>,
    final_primals: Option<&'a Vec<f64>>,
    exact_held: &'a [number::Rational],
    root_lb: Option<&'a number::Rational>,
    best_incumbent: Option<&'a search::IncumbentRecord>,
    pool_entries: &'a [heur::PrimalCandidate],
    roles: &'a [Stage4WorkerRole],
    w_ref: u64,
    rem_stage4_comp: u64,
    remaining_root_cap: Option<u64>,
    cancel: Option<&'a clock::CancelToken>,
}
