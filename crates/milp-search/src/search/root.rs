//! Node 0 orchestration: BeforeLpGate, Root LP/ParRoot, RootCuts, RootHeuristics, and BranchHandoff.

use std::collections::BTreeMap;
use std::sync::Arc;

use milp_core::{clock, domain, exec, problem, proof, space};
use milp_cuts::cuts::pool;
use milp_exact::number;
use milp_heur::heur::{self, dive, scheduler, suite, verify as heur_verify};
use milp_model::kernel::{dive::DiveArm, lp_cost, metrics, propagation, regime};
use milp_model::lp_bridge::{basis, direct, session, verify};
use milp_model::policy;

use crate::branch::{eval, reduced_costs, state, store, trail};
use crate::search::{self, before_lp, commit, epoch, node_tasks, par_root, pure_lp, root_cuts};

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
            let mut sd = suite::HeurSuite::new_boxed(mip_policy.heur, mip_policy.lp_bridge);
            sd.set_shared_model(Some(Arc::clone(&ctx.problems.kernel_model)));
            sd.set_lowered_model(Some(Arc::clone(&lowered)));
            let warm_b = root_basis.clone();
            sd.set_warm_basis(warm_b.clone());
            sd.set_root_point(final_primals.clone());
            if let Some(ref inc) = best_incumbent
                && let Some(crushed) = super::commit::crush_incumbent_for_pool(ctx, inc)
            {
                sd.pool.insert(km, crushed);
            }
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

                    let mut sd = suite::HeurSuite::new_boxed(mip_policy.heur, mip_policy.lp_bridge);
                    sd.set_shared_model(Some(Arc::clone(&ctx.problems.kernel_model)));
                    sd.set_lowered_model(Some(Arc::clone(&lowered)));
                    sd.set_warm_basis(root_basis.clone());
                    sd.set_root_point(lp_primals.clone().or_else(|| steering_primals.clone()));
                    if let Some(ref inc) = best_incumbent
                        && let Some(crushed) = super::commit::crush_incumbent_for_pool(ctx, inc)
                    {
                        sd.pool.insert(km, crushed);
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

                    let mut suite_driver =
                        suite::HeurSuite::new_boxed(mip_policy.heur, mip_policy.lp_bridge);
                    suite_driver.set_shared_model(Some(Arc::clone(&ctx.problems.kernel_model)));
                    suite_driver.set_lowered_model(Some(Arc::clone(&lowered)));
                    suite_driver.set_warm_basis(root_basis.clone());
                    suite_driver.set_pre_lp_seed(pre_lp_seed);
                    suite_driver
                        .set_root_point(lp_primals.clone().or_else(|| steering_primals.clone()));
                    if let Some(ref inc) = best_incumbent
                        && let Some(crushed) = super::commit::crush_incumbent_for_pool(ctx, inc)
                    {
                        suite_driver.pool.insert(km, crushed);
                    }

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
                        entry.row_ref,
                        entry.generation,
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
                            e.generation == r.stamped.generation
                                && e.cut.validity().region() == space::validity::Region::Global
                        })
                        .map(|e| (r.stamped, e.cut.clone()))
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

fn try_certify_unbounded_at_incumbent(
    ctx: &state::LevelContext,
    active_level: problem::objective::LevelId,
    ray: Option<&proof::Ray>,
    incumbent: &search::IncumbentRecord,
    held_levels: proof::HeldLevels<'_>,
    opts: (&policy::MipPolicy, Option<&clock::CancelToken>),
    clocks: (&mut clock::DetClock, &mut clock::GlobalClock),
) -> Option<proof::Ray> {
    let (main_clk, global_clock) = clocks;
    let rem = search::remaining_work_sub_ticks(opts.0, global_clock);
    if rem == Some(0) {
        return None;
    }
    let res = search::with_optional_stop_frame(main_clk, rem, |active_clk| {
        pure_lp::original_ray_at_with_held_levels(
            ray.cloned(),
            &ctx.problems.original_problem,
            active_level,
            held_levels,
            Some(incumbent.point.values.as_slice()),
            opts,
            active_clk,
        )
        .ok()
    });
    let d = main_clk.take_delta();
    if d.sub_ticks() > 0 {
        global_clock.merge_deltas([d]);
    }
    res
}

fn build_safe_reduced_cost_table(
    ctx: &state::LevelContext,
    raw: Option<&verify::RawReducedCostBundle>,
    fixings: &reduced_costs::GlobalFixingTable,
    before_lp_fixings: &[(problem::column::Id, bool, i64)],
) -> Option<reduced_costs::SafeReducedCostTable> {
    let bundle = raw?;
    let mut existing = fixings.active_slice(ctx.objective.active_level, None);
    for &(column, is_lower, value) in before_lp_fixings {
        let side = if is_lower {
            domain::Side::Lower
        } else {
            domain::Side::Upper
        };
        existing.push(reduced_costs::GlobalFixing::new(
            column,
            side,
            value,
            ctx.objective.base_validity,
        ));
    }

    reduced_costs::SafeReducedCostTable::from_root_outcome(
        ctx.objective.active_level,
        ctx.objective.base_validity,
        ctx.objective.offset,
        &ctx.problems.problem,
        bundle,
        &existing,
    )
}

/// Incumbent state a root heuristic pass adopts into and announces accepted incumbents through.
struct RootIncumbentTargets<'a> {
    suite: &'a mut suite::HeurSuite,
    heur_scheduler: &'a mut scheduler::HeurScheduler,
    heur_delta: &'a mut scheduler::SchedulerDelta,
    best: &'a mut Option<search::IncumbentRecord>,
    verified: &'a mut Vec<search::IncumbentRecord>,
    observer: &'a mut dyn search::SearchObserver,
}

struct RootHeurPassContext<'a> {
    ctx: &'a Arc<state::LevelContext>,
    mip_policy: &'a policy::MipPolicy,
    km: &'a milp_model::kernel::model::Model,
    st: &'a milp_model::kernel::structure::Structure,
    relaxation: Option<&'a space::Relaxed>,
    exact_held: &'a [number::Rational],
    search_regime: regime::SearchRegime,
    pass_cap: u64,
    completion_headroom_cap: u64,
    selected_rules: &'a [heur::RuleFamily],
    cancel: Option<&'a clock::CancelToken>,
}

fn run_root_heur_pass(
    pass: &RootHeurPassContext<'_>,
    targets: RootIncumbentTargets<'_>,
    live_lp: Option<&mut session::LpSession>,
    accounting: (
        &mut clock::GlobalClock,
        &mut metrics::Metrics,
        &mut clock::DetClock,
    ),
) -> Result<(bool, u64), search::SearchError> {
    let RootIncumbentTargets {
        suite: suite_driver,
        heur_scheduler,
        heur_delta,
        best: best_incumbent,
        verified: verified_pool,
        observer,
    } = targets;
    let (global_clock, global_metrics, main_clk) = accounting;
    if matches!(
        search::check_budget(pass.mip_policy, global_clock, pass.cancel),
        clock::CheckOutcome::Stop(_)
    ) {
        return Ok((false, 0));
    }
    // Completions draw on the caller's pool remainder; the suite meters each attempt's grant.
    let comp_headroom = if heur::verify::has_continuous_columns(pass.km) {
        pass.completion_headroom_cap
    } else {
        0
    };
    let unclipped_frame_cap = pass.pass_cap.saturating_add(comp_headroom);
    // The remaining global work only stops the pass (a stop frame); it never sizes the pass
    // budget that the rules plan against.
    let global_rem = search::remaining_work_sub_ticks(pass.mip_policy, global_clock);
    if global_rem == Some(0) {
        return Ok((false, 0));
    }
    let t_h = main_clk.spent_sub_ticks();
    let mut h_frame = main_clk.push_bounded_frame_sub_ticks(unclipped_frame_cap.max(1), global_rem);
    let req = suite::SuiteStageRequest {
        stage: heur::ExecutionStage::Root,
        model: pass.km,
        active_slot: pass.ctx.objective.active_slot,
        relaxation: pass.relaxation,
        structure: Some(pass.st),
        regime: pass.search_regime,
        metrics: global_metrics,
        stage_budget_sub_ticks: Some(pass.pass_cap),
        cancel: pass.cancel,
        selected_rules: Some(pass.selected_rules),
        sub_presolver: Some(&crate::search::sub_presolve::PresolveAdapter),
    };
    let cands = suite_driver.run_rules_with_live_lp(
        req,
        dive::DiveHints::default(),
        None,
        live_lp,
        h_frame.clock_mut(),
    )?;
    let _ = h_frame.finish();
    let stage_delta = suite_driver.take_last_delta();
    heur_scheduler.merge_delta(&stage_delta);
    heur_delta.merge(&stage_delta);
    let spent_h = main_clk.spent_sub_ticks().saturating_sub(t_h);
    let sw = suite_driver.last_stage_work();
    let sub_mip_ticks = sw.sub_mip_sub_ticks.min(spent_h);
    let root_heur_ticks = spent_h.saturating_sub(sub_mip_ticks);
    global_metrics.record_phase(metrics::Phase::RootHeuristics, root_heur_ticks);
    if sub_mip_ticks > 0 {
        global_metrics.record_phase(metrics::Phase::SubMip, sub_mip_ticks);
    }
    if sw.heur_lp_sub_ticks > 0 {
        global_metrics.record_heur_lp(sw.heur_lp_sub_ticks);
    }
    let h_clk = main_clk.take_delta();
    global_clock.merge_deltas([h_clk]);

    let mut improved = false;
    for cand in cands {
        let cand_rem = search::remaining_work_sub_ticks(pass.mip_policy, global_clock);
        if cand_rem == Some(0) || clock::CancelToken::any_cancelled(pass.cancel) {
            break;
        }
        let evaluated = search::with_optional_stop_frame(main_clk, cand_rem, |active_clk| {
            node_tasks::incumbent_from_heur_candidate(
                node_tasks::HeurEvalInput {
                    ctx: pass.ctx,
                    mip_policy: pass.mip_policy,
                    incumbent_bound: best_incumbent.as_ref().map(|b| &b.point.objective),
                    held_limits: pass.exact_held,
                    found_at_node: 0,
                    found_work_sub_ticks: global_clock.level_sub_ticks(),
                    discovery: search::Discovery::new(
                        heur::ExecutionStage::Root,
                        metrics::Phase::RootHeuristics,
                        global_clock.cumulative_sub_ticks(),
                    ),
                    cancel: pass.cancel,
                },
                cand,
                active_clk,
            )
        });
        let eval_clk = main_clk.take_delta();
        if eval_clk.sub_ticks() > 0 {
            global_metrics.record_phase(metrics::Phase::RootHeuristics, eval_clk.sub_ticks());
            global_clock.merge_deltas([eval_clk]);
        }
        let eval_budget_ok = matches!(
            search::check_budget(pass.mip_policy, global_clock, pass.cancel),
            clock::CheckOutcome::Continue
        );
        if let Some(rec) = evaluated
            && eval_budget_ok
        {
            record_verified_incumbent(verified_pool, rec.clone());
            if let Some(crushed) = super::commit::crush_incumbent_for_pool(pass.ctx, &rec) {
                suite_driver.pool.insert(pass.km, crushed);
            }
            if is_better_incumbent(pass.ctx, &rec, best_incumbent.as_ref()) {
                improved = true;
                commit::announce_incumbent(
                    observer,
                    pass.ctx.objective.active_level,
                    &rec,
                    global_clock.cumulative_sub_ticks(),
                );
                search::adopt_incumbent(best_incumbent, rec);
            }
        }
        if !eval_budget_ok {
            break;
        }
    }

    let total_spent = main_clk.spent_sub_ticks().saturating_sub(t_h);

    Ok((improved, total_spent))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage4PassKind {
    Constructive,
    Jump,
    LnsRens,
    DiveFractional,
    Pump,
    DiveSecondary,
    CrossoverDins,
}

impl Stage4PassKind {
    const fn mask_bit(self) -> u8 {
        match self {
            Self::Constructive => 1 << 0,
            Self::Jump => 1 << 1,
            Self::LnsRens => 1 << 2,
            Self::DiveFractional => 1 << 3,
            Self::Pump => 1 << 4,
            Self::DiveSecondary => 1 << 5,
            Self::CrossoverDins => 1 << 6,
        }
    }

    /// Roles that only read the post-constructive snapshot and may run on concurrent workers;
    /// the remaining roles depend on incumbents found earlier in the schedule.
    const fn runs_concurrently(self) -> bool {
        matches!(
            self,
            Self::Jump | Self::DiveFractional | Self::Pump | Self::LnsRens
        )
    }

    const fn is_lns(self) -> bool {
        matches!(self, Self::LnsRens | Self::CrossoverDins)
    }

    const fn uses_completion_headroom(self) -> bool {
        !self.is_lns() && !matches!(self, Self::Pump)
    }
}

/// Whether a primal incumbent is known, selecting the rule set of each root role.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IncumbentPresence {
    Absent,
    Present,
}

impl IncumbentPresence {
    const fn of<T>(incumbent: Option<&T>) -> Self {
        match incumbent {
            Some(_) => Self::Present,
            None => Self::Absent,
        }
    }

    const fn is_present(self) -> bool {
        matches!(self, Self::Present)
    }
}

/// One stage-4 role in schedule order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Stage4Role {
    kind: Stage4PassKind,
    needs_lp: bool,
}

/// Canonical stage-4 role order for the incumbent state at stage entry.
const fn stage4_role_order(incumbent: IncumbentPresence) -> [Stage4Role; 7] {
    const fn role(kind: Stage4PassKind, needs_lp: bool) -> Stage4Role {
        Stage4Role { kind, needs_lp }
    }
    match incumbent {
        IncumbentPresence::Absent => [
            role(Stage4PassKind::Constructive, false),
            role(Stage4PassKind::DiveFractional, true),
            role(Stage4PassKind::Pump, true),
            role(Stage4PassKind::LnsRens, true),
            role(Stage4PassKind::Jump, false),
            role(Stage4PassKind::DiveSecondary, true),
            role(Stage4PassKind::CrossoverDins, true),
        ],
        IncumbentPresence::Present => [
            role(Stage4PassKind::Constructive, false),
            role(Stage4PassKind::LnsRens, true),
            role(Stage4PassKind::Jump, false),
            role(Stage4PassKind::DiveFractional, true),
            role(Stage4PassKind::Pump, true),
            role(Stage4PassKind::DiveSecondary, true),
            role(Stage4PassKind::CrossoverDins, true),
        ],
    }
}

#[derive(Clone, Copy)]
struct Stage4ShareInput<'a> {
    roles: &'a policy::RootRolePolicy,
    kind: Stage4PassKind,
    incumbent: IncumbentPresence,
    phase_cap: u64,
    w_ref: u64,
    lns_cap: u64,
    /// Priced `O(nnz)` setup (propagator and trail build) an LP-guided role pays before its
    /// first step; see [`lp_role_setup_sub_ticks`].
    setup_sub: u64,
}

/// Sub-ticks of the fixed setup an LP-guided root role (a dive or the feasibility pump) pays
/// before its first LP step: the root propagator build
/// ([`propagation::Propagation::setup_ops_for`]) and the trail build
/// ([`heur::verify::trail_setup_ops`]), priced as Scan work.
///
/// The role weights and caps of [`policy::RootRolePolicy`] size the search itself (LP steps,
/// rounding, propagation along the dive); the setup is a model-size overhead paid once per call
/// regardless of the share. Adding it on top keeps the search allowance of these roles the same
/// on every model instead of letting a large model's setup consume a fixed share.
pub(crate) fn lp_role_setup_sub_ticks(
    weights: &clock::FamilyWeights,
    km: &milp_model::kernel::model::Model,
) -> u64 {
    weights.charge_for(
        clock::CounterFamily::Scan,
        propagation::Propagation::setup_ops_for(km)
            .saturating_add(heur::verify::trail_setup_ops(km, None)),
    )
}

/// Share of the phase anchor granted to one role, identical on the main thread and on
/// concurrent workers (never divided by the worker count).
fn stage4_role_share(input: Stage4ShareInput<'_>) -> u64 {
    let has_incumbent = input.incumbent.is_present();
    let weighted = |weight: policy::PerMille| {
        input
            .phase_cap
            .saturating_mul(u64::from(weight.get()))
            .checked_div(1_000)
            .unwrap_or(0)
    };
    let roles = input.roles;
    match input.kind {
        Stage4PassKind::Constructive => roles
            .constructive
            .share_sub_ticks(input.phase_cap, has_incumbent),
        Stage4PassKind::Jump => roles.jump.share_sub_ticks(input.phase_cap, has_incumbent),
        Stage4PassKind::DiveFractional => roles
            .dive_fractional
            .share_sub_ticks(input.phase_cap, has_incumbent)
            .saturating_add(input.setup_sub),
        Stage4PassKind::Pump => roles
            .pump
            .share_sub_ticks(input.phase_cap, has_incumbent)
            .saturating_add(input.setup_sub),
        Stage4PassKind::DiveSecondary => roles
            .dive_secondary
            .share_sub_ticks(input.phase_cap, has_incumbent)
            .saturating_add(input.setup_sub),
        Stage4PassKind::LnsRens => {
            let base = weighted(roles.lns_weight_per_mille);
            if has_incumbent {
                base.min(stage4_rens_cap(input.phase_cap, input.w_ref, false))
            } else {
                base.saturating_mul(2)
                    .min(stage4_rens_cap(input.phase_cap, input.w_ref, true))
            }
        }
        Stage4PassKind::CrossoverDins => {
            weighted(roles.crossover_weight_per_mille).min(input.lns_cap.saturating_mul(2))
        }
    }
}

const JUMP_RULES: &[heur::RuleFamily] = &[heur::RuleFamily::FeasibilityJump];
const CUTOFF_JUMP_RULES: &[heur::RuleFamily] = &[heur::RuleFamily::CutoffJump];
const PUMP_RULES: &[heur::RuleFamily] = &[heur::RuleFamily::FeasibilityPump];
const DIVE_FRACTIONAL_RULES: &[heur::RuleFamily] = &[
    heur::RuleFamily::Shift,
    heur::RuleFamily::Dive(DiveArm::Fractional),
];
const DIVE_LINESEARCH_RULES: &[heur::RuleFamily] = &[heur::RuleFamily::Dive(DiveArm::Linesearch)];
const DIVE_COEFFICIENT_RULES: &[heur::RuleFamily] = &[heur::RuleFamily::Dive(DiveArm::Coefficient)];
const RENS_RULES: &[heur::RuleFamily] = &[heur::RuleFamily::Rens];
const RENS_RINS_PROXIMITY_RULES: &[heur::RuleFamily] = &[
    heur::RuleFamily::Rens,
    heur::RuleFamily::Rins,
    heur::RuleFamily::Proximity,
];
const CROSSOVER_DINS_RULES: &[heur::RuleFamily] =
    &[heur::RuleFamily::Crossover, heur::RuleFamily::Dins];
const DINS_RULES: &[heur::RuleFamily] = &[heur::RuleFamily::Dins];

/// Rule set of a non-constructive role for the current incumbent state; `None` when the role
/// has nothing to run (crossover/DINS without pooled solutions, or LNS when sub-MIPs are disabled
/// or capped at zero).
fn stage4_role_rules(
    kind: Stage4PassKind,
    incumbent: IncumbentPresence,
    pool_len: usize,
    submip: &policy::SubMipPolicy,
) -> Option<&'static [heur::RuleFamily]> {
    if kind.is_lns() && (submip.enabled.is_off() || submip.submip_work_cap.sub_ticks() == 0) {
        return None;
    }
    let has_incumbent = incumbent.is_present();
    match kind {
        Stage4PassKind::Jump => Some(if has_incumbent {
            CUTOFF_JUMP_RULES
        } else {
            JUMP_RULES
        }),
        Stage4PassKind::LnsRens => Some(if has_incumbent {
            RENS_RINS_PROXIMITY_RULES
        } else {
            RENS_RULES
        }),
        Stage4PassKind::DiveFractional => Some(DIVE_FRACTIONAL_RULES),
        Stage4PassKind::Pump => Some(PUMP_RULES),
        Stage4PassKind::DiveSecondary => Some(if has_incumbent {
            DIVE_LINESEARCH_RULES
        } else {
            DIVE_COEFFICIENT_RULES
        }),
        Stage4PassKind::Constructive | Stage4PassKind::CrossoverDins => {
            if pool_len >= 2 {
                Some(CROSSOVER_DINS_RULES)
            } else if pool_len == 1 {
                Some(DINS_RULES)
            } else {
                None
            }
        }
    }
}

/// One concurrently dispatched role with its rule set and share.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Stage4WorkerRole {
    kind: Stage4PassKind,
    rules: &'static [heur::RuleFamily],
    budget_sub_ticks: u64,
}

struct Stage4ConcurrentRoleInput<'a> {
    order: &'a [Stage4Role],
    roles: &'a policy::RootRolePolicy,
    incumbent: IncumbentPresence,
    completed_mask: u8,
    lns_cap: u64,
    pool_len: usize,
    phase_cap: u64,
    rem_phase: u64,
    w_ref: u64,
    lns_cost: LnsRoleCost<'a>,
    setup_sub: u64,
}

/// Root suite scheduler and prior that price one useful sub-MIP call per LNS rule.
#[derive(Clone, Copy)]
struct LnsRoleCost<'a> {
    sched: &'a scheduler::HeurScheduler,
    prior: scheduler::LnsCostPrior,
    submip: &'a policy::SubMipPolicy,
}

/// Cheapest useful sub-MIP call among the LNS rules of `rules` (capped at `submip_work_cap`);
/// `0` when none is a sub-MIP or when sub-MIPs are disabled / zero-capped.
fn lns_useful_need_sub_ticks(
    sched: &scheduler::HeurScheduler,
    prior: scheduler::LnsCostPrior,
    rules: &[heur::RuleFamily],
    submip: &policy::SubMipPolicy,
) -> u64 {
    if submip.enabled.is_off() || submip.submip_work_cap.sub_ticks() == 0 {
        return 0;
    }
    rules
        .iter()
        .filter(|r| r.lns_class() == heur::LnsClass::Lns)
        .map(|&r| scheduler::capped_lns_useful(sched.lns_useful_cost_sub_ticks(r, prior), submip))
        .min()
        .unwrap_or(0)
}

/// Concurrent roles still pending, in schedule order, each with the share it would receive
/// on the main thread.
fn stage4_concurrent_roles(input: Stage4ConcurrentRoleInput<'_>) -> Vec<Stage4WorkerRole> {
    // Shares are drawn from the remaining phase budget in schedule order, exactly as the
    // sequential loop would if every earlier role spent its full share, so the batch as a
    // whole never exceeds the remaining phase budget.
    let mut rem_phase = input.rem_phase;
    let mut out = Vec::new();
    for role in input.order {
        if !role.kind.runs_concurrently() || (input.completed_mask & role.kind.mask_bit()) != 0 {
            continue;
        }
        let Some(rules) = stage4_role_rules(
            role.kind,
            input.incumbent,
            input.pool_len,
            input.lns_cost.submip,
        ) else {
            continue;
        };
        let budget_sub_ticks = stage4_role_share(Stage4ShareInput {
            roles: input.roles,
            kind: role.kind,
            incumbent: input.incumbent,
            phase_cap: input.phase_cap,
            w_ref: input.w_ref,
            lns_cap: input.lns_cap,
            setup_sub: input.setup_sub,
        })
        .min(rem_phase);
        let budget_sub_ticks = if role.kind.is_lns() {
            let need = lns_useful_need_sub_ticks(
                input.lns_cost.sched,
                input.lns_cost.prior,
                rules,
                input.lns_cost.submip,
            );
            if need > rem_phase {
                continue;
            }
            budget_sub_ticks.max(need)
        } else {
            budget_sub_ticks
        };
        if budget_sub_ticks > 0 {
            rem_phase = rem_phase.saturating_sub(budget_sub_ticks);
            out.push(Stage4WorkerRole {
                kind: role.kind,
                rules,
                budget_sub_ticks,
            });
        }
    }

    out
}

/// Role indices (into the dispatched role list) executed by `worker`, round-robin.
fn stage4_worker_role_indices(
    worker: clock::WorkerId,
    num_workers: usize,
    role_count: usize,
) -> impl Iterator<Item = usize> {
    (worker.index()..role_count).step_by(num_workers.max(1))
}

fn stage4_rens_cap(phase_cap: u64, w_ref: u64, no_incumbent: bool) -> u64 {
    if no_incumbent {
        (phase_cap / 2).max(1)
    } else {
        (w_ref / 4).max(1)
    }
}

/// Pass-0 constructive rules chosen by incumbent state: while no incumbent is known the
/// fix-and-propagate, implication-graph, and rapid constructive rules keep running after the
/// root LP. `Rounding` leads and runs only when an LP point exists.
const fn stage4_pass0_rules(incumbent: IncumbentPresence) -> &'static [heur::RuleFamily] {
    const WITHOUT_INCUMBENT: &[heur::RuleFamily] = &[
        heur::RuleFamily::Rounding,
        heur::RuleFamily::LockFixing,
        heur::RuleFamily::DepGraph,
        heur::RuleFamily::RapidClique,
        heur::RuleFamily::SetCover,
    ];
    const WITH_INCUMBENT: &[heur::RuleFamily] =
        &[heur::RuleFamily::Rounding, heur::RuleFamily::SetCover];

    match incumbent {
        IncumbentPresence::Absent => WITHOUT_INCUMBENT,
        IncumbentPresence::Present => WITH_INCUMBENT,
    }
}

fn rel_gap_ratio(
    lb: Option<&number::Rational>,
    inc: Option<&search::IncumbentRecord>,
) -> Option<f64> {
    let inc_rec = inc?;
    let lb_val = lb?;
    let ub_f = inc_rec.point.objective.to_f64_lossy();
    let lb_f = lb_val.to_f64_lossy();
    if !ub_f.is_finite() || !lb_f.is_finite() {
        return None;
    }
    let scale = ub_f.abs().max(lb_f.abs()).max(1.0);

    Some((ub_f - lb_f) / scale)
}

fn root_heur_regime(
    lb: Option<&number::Rational>,
    inc: Option<&search::IncumbentRecord>,
    m: &metrics::Metrics,
    sched: &scheduler::HeurScheduler,
) -> regime::SearchRegime {
    regime::SearchRegime::from_bounds_and_metrics(
        inc.map(|r| &r.point.objective),
        inc.map(|r| r.found_work_sub_ticks),
        lb,
        m,
        sched.global_consecutive_misses(),
        regime::RegimeConfig::default(),
    )
}

fn smooth_gap_scale_from_ratio(rel_gap: Option<f64>) -> f64 {
    match rel_gap {
        None => 1.0,
        Some(g) => {
            if g <= 0.01 {
                (g.max(0.0) / 0.05).clamp(0.0, 0.20)
            } else {
                let clamped = g.clamp(0.01, 0.25);
                0.20 + 0.80 * ((clamped - 0.01) / 0.24)
            }
        }
    }
}

#[cfg(test)]
fn smooth_gap_scale(lb: Option<&number::Rational>, inc: Option<&search::IncumbentRecord>) -> f64 {
    smooth_gap_scale_from_ratio(rel_gap_ratio(lb, inc))
}

fn effective_root_stage_cap_sub(mip_policy: &policy::MipPolicy) -> Option<u64> {
    mip_policy
        .search
        .budgets
        .root_stage_cap
        .map(|cap| cap.sub_ticks().max(1))
}

/// Measured root LP work on this model: this epoch's root LP solves (cold plus cut-loop
/// re-solves), never below one cold root solve, which a restart or resume does not repeat.
fn root_lp_reference_sub(
    metrics: &metrics::Metrics,
    km: &milp_model::kernel::model::Model,
    prior_root_lp_sub: u64,
) -> u64 {
    let epoch_root_lp =
        prior_root_lp_sub.saturating_add(metrics.phase_sub_ticks(metrics::Phase::RootLp));

    metrics
        .lp_cost()
        .effective_resolve_sub_ticks(km.total_nnz())
        .map_or(epoch_root_lp, |cold| cold.max(epoch_root_lp))
}

/// Search share of one rounding call: its setup plus a propagation sweep per polarity mode.
fn rounding_price_sub(km: &milp_model::kernel::model::Model, weights: clock::FamilyWeights) -> u64 {
    epoch::TreeRuleCosts::for_model(km, weights)
        .sweep_call_sub_ticks(u64::try_from(heur::rounding::ROUNDING_MODES).unwrap_or(u64::MAX))
}

/// Pre-cut rounding share: one priced rounding call; its completion is granted separately.
fn pre_cut_heur_cap_sub(
    km: &milp_model::kernel::model::Model,
    weights: clock::FamilyWeights,
    root_stage_cap_sub: Option<u64>,
) -> u64 {
    let price = rounding_price_sub(km, weights);

    root_stage_cap_sub
        .map_or(price, |cap| price.min(cap))
        .max(1)
}

struct Stage4Budgets {
    base_phase_cap: u64,
    min_stage_floor: u64,
    w_ref: u64,
}

/// Stage-4 anchors from the measured root LP work `w_ref`: four root LPs of primal work, and
/// a half root LP floor. Only the root stage cap bounds them.
fn compute_stage4_budgets(root_lp_sub: u64, remaining_root_cap: Option<u64>) -> Stage4Budgets {
    let bound = |v: u64| remaining_root_cap.map_or(v, |cap| v.min(cap));
    let w_ref = bound(root_lp_sub).max(1);

    Stage4Budgets {
        base_phase_cap: bound(w_ref.saturating_mul(4)),
        min_stage_floor: w_ref / 2,
        w_ref,
    }
}

/// Computes the effective Stage-4 root-heuristic phase cap.
///
/// While an incumbent exists, prior pre-LP heuristic spend counts against the scaled 4-LP ceiling
/// so already-incumbent models avoid redundant root work. While no incumbent is known, pre-LP
/// spend is not subtracted so compact pre-LP passes cannot zero out Stage-4 on models with small
/// root LPs, subject only to the remaining root-stage cap.
fn effective_stage4_phase_cap(
    budgets: &Stage4Budgets,
    gap_scale: f64,
    has_incumbent: bool,
    root_heur_spent: u64,
    remaining_root_cap: Option<u64>,
) -> u64 {
    let scaled_min_floor =
        ((budgets.min_stage_floor as f64) * (gap_scale / 0.20).min(1.0)).round() as u64;
    let raw_phase_cap =
        (((budgets.base_phase_cap as f64) * gap_scale).round() as u64).max(scaled_min_floor);
    let unclipped_phase_cap = if has_incumbent {
        raw_phase_cap.saturating_sub(root_heur_spent)
    } else {
        raw_phase_cap.saturating_sub(root_heur_spent / 2)
    };
    remaining_root_cap.map_or(unclipped_phase_cap, |cap| unclipped_phase_cap.min(cap))
}

/// Root skeleton-completion headroom ceiling derived from [`policy::LpBridgePolicy`]
/// (independent of `heur.submip` so disabling sub-MIPs never disables LP completions).
const fn root_completion_cap_sub(lp_bridge: &policy::LpBridgePolicy) -> u64 {
    let half = lp_bridge.node_work_cap.sub_ticks() / 2;
    if half == 0 { 1 } else { half }
}

/// Stage-4 completion headroom cap: half the phase budget, capped at the LP-bridge completion ceiling.
const fn stage4_completion_cap_sub(phase_cap: u64, lp_comp_cap: u64) -> u64 {
    let half = phase_cap / 2;
    if half < lp_comp_cap {
        half
    } else {
        lp_comp_cap
    }
}

/// Per-role completion headroom for concurrent Stage-4 roles, split evenly across completion-using
/// roles so the parallel batch cannot exceed `rem_stage4_comp` regardless of worker count.
fn parallel_stage4_per_role_comp(
    roles: &[Stage4WorkerRole],
    sibling_cap: u64,
    rem_stage4_comp: u64,
    has_continuous: bool,
    unbounded_root: bool,
) -> u64 {
    if !unbounded_root || !has_continuous {
        return 0;
    }
    let comp_roles = roles
        .iter()
        .filter(|r| r.kind.uses_completion_headroom())
        .count();
    let Ok(comp_roles_u64) = u64::try_from(comp_roles) else {
        return 0;
    };
    if comp_roles_u64 == 0 {
        return 0;
    }
    sibling_cap.min(rem_stage4_comp / comp_roles_u64)
}

fn apply_before_lp_fixings_to_trail(
    root_trail: &mut trail::BranchTrail,
    before_lp_fixings: &[(problem::column::Id, bool, i64)],
) {
    for &(column, is_lower, value) in before_lp_fixings {
        let side = if is_lower {
            domain::Side::Lower
        } else {
            domain::Side::Upper
        };
        let _ = root_trail
            .kernel_mut()
            .push_decision(milp_model::kernel::trail::Literal {
                column,
                side,
                value,
            });
    }
}

fn resume_point_lb(point: &RootResumePoint) -> Option<number::Rational> {
    match point {
        RootResumePoint::ParRoot { root_lb, .. }
        | RootResumePoint::RootCuts { root_lb, .. }
        | RootResumePoint::Stage4 { root_lb, .. } => root_lb.clone(),
    }
}

fn merge_best_bound(
    a: Option<number::Rational>,
    b: Option<number::Rational>,
) -> Option<number::Rational> {
    match (a, b) {
        (None, None) => None,
        (Some(x), None) | (None, Some(x)) => Some(x),
        (Some(x), Some(y)) => Some(if y > x { y } else { x }),
    }
}

fn merge_best_incumbent_for_ctx(
    ctx: &state::LevelContext,
    a: Option<search::IncumbentRecord>,
    b: Option<search::IncumbentRecord>,
) -> Option<search::IncumbentRecord> {
    match (a, b) {
        (None, None) => None,
        (Some(x), None) | (None, Some(x)) => Some(x),
        (Some(x), Some(y)) => {
            if is_better_incumbent(ctx, &y, Some(&x)) {
                Some(y.succeeding(Some(&x)))
            } else {
                Some(x.succeeding(Some(&y)))
            }
        }
    }
}

fn is_better_incumbent(
    ctx: &state::LevelContext,
    cand: &search::IncumbentRecord,
    current: Option<&search::IncumbentRecord>,
) -> bool {
    current.is_none_or(|old| {
        cand.point.objective < old.point.objective
            || (ctx.objective.position == problem::objective::Position::Earlier
                && cand.point.objective == old.point.objective
                && cand.rank_objectives < old.rank_objectives)
    })
}

/// With an incumbent the concurrent batch dispatches only when the phase still affords one
/// useful call of the LNS role.
fn should_dispatch_parallel_stage4(
    has_incumbent: bool,
    rem_after_p0: u64,
    lns_need_sub: u64,
) -> bool {
    !has_incumbent || rem_after_p0 >= lns_need_sub
}

fn record_verified_incumbent(
    pool: &mut Vec<search::IncumbentRecord>,
    inc: search::IncumbentRecord,
) {
    let _ = commit::push_distinct_incumbent_entry(
        pool,
        inc,
        |existing, item| existing.point.values == item.point.values,
        |a, b| a.point.objective.cmp(&b.point.objective),
    );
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

struct Stage4WorkerOutput {
    worker: clock::WorkerId,
    candidates: Vec<search::IncumbentRecord>,
    heur_delta: scheduler::SchedulerDelta,
    total_spent_sub_ticks: u64,
    comp_spent_sub_ticks: u64,
    root_heur_sub_ticks: u64,
    sub_mip_sub_ticks: u64,
    heur_lp_sub_ticks: u64,
    clock_delta: clock::ClockDelta,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Stage4ParallelSpend {
    total_spent_sub_ticks: u64,
    comp_spent_sub_ticks: u64,
    hit_global_stop: bool,
    ran_roles: bool,
}

fn run_parallel_stage4_workers(
    par: Stage4ParallelContext<'_>,
    targets: RootIncumbentTargets<'_>,
    (global_clock, global_metrics): (&mut clock::GlobalClock, &mut metrics::Metrics),
) -> Result<Stage4ParallelSpend, search::SearchError> {
    let RootIncumbentTargets {
        suite: suite_driver,
        heur_scheduler,
        heur_delta,
        best: best_incumbent,
        verified: verified_pool,
        observer,
    } = targets;
    let num_workers = usize::from(par.execution.workers().get()).max(1);
    if par.roles.is_empty() || clock::CancelToken::any_cancelled(par.cancel) {
        return Ok(Stage4ParallelSpend::default());
    }
    let global_rem = search::remaining_work_sub_ticks(par.mip_policy, global_clock);
    if global_rem == Some(0) {
        return Ok(Stage4ParallelSpend::default());
    }

    let has_continuous = heur::verify::has_continuous_columns(&par.ctx.problems.kernel_model);
    let sibling_cap = if par.remaining_root_cap.is_none() && has_continuous {
        milp_heur::heur::adapter::sibling_completion_cap_for_policy(
            &par.ctx.problems.kernel_model,
            global_metrics,
            &par.mip_policy.lp_bridge,
            Some(par.w_ref),
        )
    } else {
        0
    };
    let comp_headroom = parallel_stage4_per_role_comp(
        par.roles,
        sibling_cap,
        par.rem_stage4_comp,
        has_continuous,
        par.remaining_root_cap.is_none(),
    );

    let ctx_arc = Arc::clone(par.ctx);
    let lowered_arc = Arc::clone(par.lowered);
    let warm_basis = par.warm_basis.cloned();
    let final_primals = par.final_primals.cloned();
    let exact_held: Arc<[number::Rational]> = Arc::from(par.exact_held);
    let inc_bound = par.best_incumbent.map(|i| i.point.objective.clone());
    let root_lb = par.root_lb.cloned();
    let pool_entries: Arc<[heur::PrimalCandidate]> = Arc::from(par.pool_entries);
    let mip_policy = *par.mip_policy;
    let metrics_snap = global_metrics.clone();
    let cancel_owned = par.cancel.cloned();
    let search_regime = root_heur_regime(
        par.root_lb,
        par.best_incumbent,
        global_metrics,
        heur_scheduler,
    );
    let base_scheduler = heur_scheduler.clone();
    let roles: Arc<[Stage4WorkerRole]> = Arc::from(par.roles);
    let workers = num_workers.min(roles.len()).max(1);
    let worker_stop = global_rem.map(|rem| {
        rem.div_ceil(u64::try_from(workers.max(1)).unwrap_or(1))
            .max(1)
    });
    let w_ref = par.w_ref;
    let no_root_stage_cap = par.remaining_root_cap.is_none();
    let found_work_sub_ticks = global_clock.level_sub_ticks();
    let discovery = search::Discovery::new(
        heur::ExecutionStage::Root,
        metrics::Phase::RootHeuristics,
        global_clock.cumulative_sub_ticks(),
    );

    let raw_res = par.execution.execute_epoch(
        exec::SolveId::new(1),
        par.cancel,
        move |wid| -> Result<Stage4WorkerOutput, search::SearchError> {
            let mut clk = clock::DetClock::new(wid, mip_policy.execution.family_weights());
            let mut worker_suite =
                suite::HeurSuite::new_boxed(mip_policy.heur, mip_policy.lp_bridge);
            worker_suite.scheduler = base_scheduler.clone();
            worker_suite.set_shared_model(Some(Arc::clone(&ctx_arc.problems.kernel_model)));
            worker_suite.set_lowered_model(Some(Arc::clone(&lowered_arc)));
            worker_suite.set_warm_basis(warm_basis.clone());
            worker_suite.set_root_point(final_primals.clone());
            worker_suite.set_lp_cost_hint_sub_ticks(w_ref);
            worker_suite.set_dual_bound(
                root_lb
                    .as_ref()
                    .map(number::Rational::to_f64_lossy)
                    .filter(|v| v.is_finite()),
            );
            for cand in pool_entries.iter() {
                worker_suite
                    .pool
                    .insert(&ctx_arc.problems.kernel_model, cand.clone());
            }
            let relaxed = final_primals
                .as_ref()
                .map(|prims| space::Relaxed::new(prims.clone()));

            let mut cands = Vec::new();
            let mut worker_delta = scheduler::SchedulerDelta::new();
            let mut spent = 0_u64;
            let mut comp_spent_sub_ticks = 0_u64;
            let mut sub_mip_sub_ticks = 0_u64;
            let mut heur_lp_sub_ticks = 0_u64;
            for role_idx in stage4_worker_role_indices(wid, workers, roles.len()) {
                let Some(role) = roles.get(role_idx).copied() else {
                    continue;
                };
                let search_budget = role.budget_sub_ticks.max(1);
                let worker_comp = if no_root_stage_cap && role.kind.uses_completion_headroom() {
                    comp_headroom
                } else {
                    0
                };
                let unclipped_frame_cap = search_budget.saturating_add(worker_comp);
                // Per-worker stop frame derived from remaining global work, never a role budget.
                let stop_cap = worker_stop.map(|ws| ws.saturating_sub(spent));
                if unclipped_frame_cap == 0
                    || stop_cap == Some(0)
                    || clock::CancelToken::any_cancelled(cancel_owned.as_ref())
                {
                    break;
                }
                let t0 = clk.spent_sub_ticks();
                let mut frame = clk.push_bounded_frame_sub_ticks(unclipped_frame_cap, stop_cap);
                let req = suite::SuiteStageRequest {
                    stage: heur::ExecutionStage::Root,
                    model: &ctx_arc.problems.kernel_model,
                    active_slot: ctx_arc.objective.active_slot,
                    relaxation: relaxed.as_ref(),
                    structure: Some(&ctx_arc.problems.structure),
                    regime: search_regime,
                    metrics: &metrics_snap,
                    stage_budget_sub_ticks: Some(search_budget),
                    cancel: cancel_owned.as_ref(),
                    selected_rules: Some(role.rules),
                    sub_presolver: Some(&crate::search::sub_presolve::PresolveAdapter),
                };
                cands.extend(worker_suite.run_stage(req, frame.clock_mut())?);
                let _ = frame.finish();
                worker_delta.merge(&worker_suite.take_last_delta());
                let role_spent = clk.spent_sub_ticks().saturating_sub(t0);
                let sw = worker_suite.last_stage_work();
                spent = spent.saturating_add(role_spent);
                comp_spent_sub_ticks =
                    comp_spent_sub_ticks.saturating_add(role_spent.saturating_sub(search_budget));
                sub_mip_sub_ticks =
                    sub_mip_sub_ticks.saturating_add(sw.sub_mip_sub_ticks.min(role_spent));
                heur_lp_sub_ticks = heur_lp_sub_ticks.saturating_add(sw.heur_lp_sub_ticks);
            }
            let root_heur_sub_ticks = spent.saturating_sub(sub_mip_sub_ticks);

            let verify_t0 = clk.spent_sub_ticks();
            let mut verified = Vec::new();
            let mut local_bound = inc_bound.clone();
            for cand in cands {
                let verify_stop = worker_stop.map(|ws| ws.saturating_sub(clk.spent_sub_ticks()));
                if verify_stop == Some(0)
                    || clock::CancelToken::any_cancelled(cancel_owned.as_ref())
                {
                    break;
                }
                let evaluated =
                    search::with_optional_stop_frame(&mut clk, verify_stop, |active_clk| {
                        node_tasks::incumbent_from_heur_candidate(
                            node_tasks::HeurEvalInput {
                                ctx: &ctx_arc,
                                mip_policy: &mip_policy,
                                incumbent_bound: local_bound.as_ref(),
                                held_limits: &exact_held,
                                found_at_node: 0,
                                found_work_sub_ticks,
                                discovery,
                                cancel: cancel_owned.as_ref(),
                            },
                            cand,
                            active_clk,
                        )
                    });
                if let Some(rec) = evaluated {
                    if local_bound
                        .as_ref()
                        .is_none_or(|b| rec.point.objective < *b)
                    {
                        local_bound = Some(rec.point.objective.clone());
                    }
                    verified.push(rec);
                }
            }
            let verify_spent = clk.spent_sub_ticks().saturating_sub(verify_t0);
            let total_spent_sub_ticks = spent.saturating_add(verify_spent);
            let root_heur_sub_ticks = root_heur_sub_ticks.saturating_add(verify_spent);

            Ok(Stage4WorkerOutput {
                worker: wid,
                candidates: verified,
                heur_delta: worker_delta,
                total_spent_sub_ticks,
                comp_spent_sub_ticks,
                root_heur_sub_ticks,
                sub_mip_sub_ticks,
                heur_lp_sub_ticks,
                clock_delta: clk.take_delta(),
            })
        },
    );

    let mut sorted = match raw_res {
        Ok(list) => list.into_iter().collect::<Result<Vec<_>, _>>()?,
        Err(exec::ExecError::Cancelled { .. }) => Vec::new(),
        Err(source) => return Err(search::SearchError::Exec { source }),
    };
    sorted.sort_by_key(|w| w.worker);

    let hit_global_stop =
        worker_stop.is_some_and(|ws| sorted.iter().any(|w| w.clock_delta.sub_ticks() >= ws));
    let clk_deltas: Vec<clock::ClockDelta> = sorted.iter().map(|w| w.clock_delta).collect();
    global_clock.merge_deltas(clk_deltas);
    let batch_end_sub_ticks = global_clock.cumulative_sub_ticks();
    let batch_ok = !hit_global_stop
        && matches!(
            search::check_budget(par.mip_policy, global_clock, par.cancel),
            clock::CheckOutcome::Continue
        );

    let mut par_spend = Stage4ParallelSpend {
        total_spent_sub_ticks: 0,
        comp_spent_sub_ticks: 0,
        hit_global_stop,
        ran_roles: true,
    };
    for w in sorted {
        par_spend.total_spent_sub_ticks = par_spend
            .total_spent_sub_ticks
            .saturating_add(w.total_spent_sub_ticks);
        par_spend.comp_spent_sub_ticks = par_spend
            .comp_spent_sub_ticks
            .saturating_add(w.comp_spent_sub_ticks);
        global_metrics.record_phase(metrics::Phase::RootHeuristics, w.root_heur_sub_ticks);
        if w.sub_mip_sub_ticks > 0 {
            global_metrics.record_phase(metrics::Phase::SubMip, w.sub_mip_sub_ticks);
        }
        if w.heur_lp_sub_ticks > 0 {
            global_metrics.record_heur_lp(w.heur_lp_sub_ticks);
        }
        heur_scheduler.merge_delta(&w.heur_delta);
        heur_delta.merge(&w.heur_delta);
        if batch_ok {
            for rec in w.candidates {
                record_verified_incumbent(verified_pool, rec.clone());
                if let Some(crushed) = super::commit::crush_incumbent_for_pool(par.ctx, &rec) {
                    suite_driver
                        .pool
                        .insert(&par.ctx.problems.kernel_model, crushed);
                }
                if is_better_incumbent(par.ctx, &rec, best_incumbent.as_ref()) {
                    commit::announce_incumbent(
                        observer,
                        par.ctx.objective.active_level,
                        &rec,
                        batch_end_sub_ticks,
                    );
                    search::adopt_incumbent(best_incumbent, rec);
                }
            }
        }
    }
    suite_driver.scheduler = heur_scheduler.clone();

    Ok(par_spend)
}

fn delta_root_heur_spent(delta: &metrics::MetricsDelta) -> u64 {
    let heur = delta
        .phase_sub_ticks
        .get(metrics::Phase::RootHeuristics.index())
        .copied()
        .unwrap_or(0);
    let submip = delta
        .phase_sub_ticks
        .get(metrics::Phase::SubMip.index())
        .copied()
        .unwrap_or(0);

    heur.saturating_add(submip)
}

#[cfg(test)]
mod tests {
    use milp_core::problem::{builder, objective};
    use milp_core::{clock, domain, exec};
    use milp_exact::number;
    use milp_heur::heur;
    use milp_model::kernel::{lp_cost, metrics};
    use milp_model::policy;

    use crate::search;
    use crate::search::epoch;

    struct NoopObserver;

    impl search::SearchObserver for NoopObserver {
        fn on_event(&mut self, _event: &search::SearchEvent) {}
    }

    fn dummy_incumbent(obj: i64, n_cols: usize) -> search::IncumbentRecord {
        let rat = number::Rational::from(obj);
        search::IncumbentRecord::for_test(
            heur::PrimalCandidate {
                values: vec![number::Rational::zero(); n_cols],
                objective: rat.clone(),
                source: heur::CandidateSource::Rounding,
                rule: None,
            },
            vec![rat],
        )
    }

    #[test]
    fn root_stage_cap_bounds_pre_cut_and_stage4_floors_continuously() {
        let one_tick = policy::DetBudget::from_ticks(1).sub_ticks();
        let four_ticks = policy::DetBudget::from_ticks(4).sub_ticks();
        let high_lp = clock::DetClock::work_units_to_sub_ticks(512_000);
        let weights = clock::FamilyWeights::default();

        for cap in [one_tick / 2, one_tick, four_ticks] {
            for n in [16_usize, 512, 16_384] {
                let km = chain_model(n);
                let pre_cap = super::pre_cut_heur_cap_sub(&km, weights, Some(cap));
                assert!(
                    pre_cap <= cap.max(1),
                    "pre-cut {pre_cap} > cap {cap} at n={n}"
                );
            }
            let budgets = super::compute_stage4_budgets(high_lp, Some(cap));
            assert!(budgets.base_phase_cap <= cap);
            assert!(budgets.min_stage_floor <= cap);
            assert!(budgets.w_ref <= cap);
        }
    }

    #[test]
    fn smooth_gap_scale_tapers_continuously_below_one_percent() {
        let lb = number::Rational::from(1_000_i64);
        let gaps_and_expected = [
            (1_000_i64, 0.0_f64),
            (1_002_i64, (2.0 / 1_002.0) / 0.05),
            (1_005_i64, (5.0 / 1_005.0) / 0.05),
            (1_010_i64, (10.0 / 1_010.0) / 0.05),
            (1_050_i64, 0.20 + 0.80 * (((50.0 / 1_050.0) - 0.01) / 0.24)),
            (1_250_i64, 0.20 + 0.80 * (((250.0 / 1_250.0) - 0.01) / 0.24)),
            (1_400_i64, 1.0),
            (1_500_i64, 1.0),
        ];

        let mut prev = -1.0_f64;
        for (ub, expected) in gaps_and_expected {
            let inc = dummy_incumbent(ub, 1);
            let scale = super::smooth_gap_scale(Some(&lb), Some(&inc));
            assert!(
                (scale - expected).abs() < 1e-6,
                "ub={ub}: expected scale {expected}, got {scale}"
            );
            assert!(scale >= prev, "scale must be non-decreasing");
            prev = scale;
        }
    }

    #[test]
    fn minimal_root_init_skips_heavy_stage4_and_small_gap_tapers_stage4() {
        let mut mb = builder::Builder::new();
        let tag = milp_core::problem::constraint::Tag::new(0);
        let mut vars = Vec::with_capacity(6);
        for _ in 0..6 {
            vars.push(mb.add_binary().unwrap());
        }
        for i in 0..6 {
            let u = vars.get(i).copied().unwrap();
            let v = vars.get((i + 1) % 6).copied().unwrap();
            mb.add_linear_domain(
                vec![(u, 1), (v, 1)],
                domain::Range::AtLeast(1),
                milp_core::problem::constraint::Origin::Model(tag),
            )
            .unwrap();
        }
        let terms: Vec<_> = vars.iter().map(|&v| (v, 100)).collect();
        mb.add_level(
            objective::Sense::Minimize,
            terms,
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();

        let mut init_policy = policy::MipPolicy::default();
        init_policy.cuts.enabled = policy::Switch::Off;
        init_policy.search.par_root.enabled = policy::Switch::Off;
        init_policy.search.budgets.root_stage_cap = Some(policy::DetBudget::from_ticks(1));

        let mut obs = NoopObserver;
        let out = super::super::levels::solve_all_levels(
            &prob,
            &init_policy,
            &exec::Execution::Inline,
            &[],
            None,
            &mut obs,
        )
        .expect("solve succeeds");
        assert_eq!(out.status, search::SolveStatus::Optimal);
        let root_heur_sub = out
            .metrics
            .phase_sub_ticks(milp_model::kernel::metrics::Phase::RootHeuristics);
        let sub_mip_sub = out
            .metrics
            .phase_sub_ticks(milp_model::kernel::metrics::Phase::SubMip);
        assert_eq!(sub_mip_sub, 0, "minimal root_init must not launch sub-MIPs");
        assert!(
            root_heur_sub <= policy::DetBudget::from_ticks(2).sub_ticks(),
            "root_heur_sub {root_heur_sub} exceeded bounded root_init cap"
        );
    }

    /// The stage-4 anchors track the measured root LP linearly from tiny to huge, with no
    /// plateau: rungs straddle 2^31 sub-ticks, where a hidden ceiling would show.
    #[test]
    fn compute_stage4_budgets_track_the_root_lp_without_floor_or_ceiling() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let ladder = [
            wu(1_000),
            wu(64_000),
            wu(2_000_000),
            (1_u64 << 31) - 1,
            1_u64 << 31,
            (1_u64 << 31) + 1,
            wu(8_900_000),
            wu(64_000_000),
        ];
        let mut prev: Option<(u64, super::Stage4Budgets)> = None;
        for root_lp in ladder {
            let b = super::compute_stage4_budgets(root_lp, None);
            assert_eq!(b.w_ref, root_lp);
            assert_eq!(b.base_phase_cap, root_lp.saturating_mul(4));
            assert_eq!(b.min_stage_floor, root_lp / 2);
            if let Some((prev_lp, prev_b)) = prev {
                assert!(
                    b.base_phase_cap > prev_b.base_phase_cap,
                    "plateau at {root_lp}"
                );
                // Continuous: the anchor grows no faster than its input.
                assert!(
                    u128::from(b.base_phase_cap) * u128::from(prev_lp)
                        <= u128::from(prev_b.base_phase_cap) * u128::from(root_lp)
                );
            }
            prev = Some((root_lp, b));
        }
    }

    #[test]
    fn effective_stage4_phase_cap_accounts_for_half_prior_heur_without_incumbent() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        for lp in [wu(64_000), wu(2_000_000), wu(8_000_000)] {
            let budgets = super::compute_stage4_budgets(lp, None);
            let prior = wu(4_700_000);
            let absent = super::effective_stage4_phase_cap(&budgets, 1.0, false, prior, None);
            assert_eq!(absent, budgets.base_phase_cap.saturating_sub(prior / 2));
            let present = super::effective_stage4_phase_cap(&budgets, 1.0, true, prior, None);
            assert_eq!(present, budgets.base_phase_cap.saturating_sub(prior));
            let clipped =
                super::effective_stage4_phase_cap(&budgets, 1.0, false, prior, Some(wu(500_000)));
            assert_eq!(clipped, wu(500_000).min(absent));
        }
    }

    /// The stage-4 reference is the larger of this epoch's root LP work and the carried cold
    /// root solve, rescaled by the nonzero ratio when the model changed.
    #[test]
    fn root_lp_reference_keeps_the_carried_cold_solve_across_restarts() {
        let km = chain_model(64);
        let nnz = km.total_nnz();
        let mut m = metrics::Metrics::new();
        let cold = 9_000_000_000_u64;
        m.record_phase(metrics::Phase::RootLp, 500_000_000);
        assert_eq!(super::root_lp_reference_sub(&m, &km, 0), 500_000_000);
        m.merge_lp_cost(lp_cost::LpCostRecord::measured_anchored(cold, cold, nnz));
        assert_eq!(super::root_lp_reference_sub(&m, &km, 0), cold);
        assert_eq!(
            super::root_lp_reference_sub(&m, &km, cold),
            cold.saturating_add(500_000_000)
        );
        let mut halved = metrics::Metrics::new();
        halved.merge_lp_cost(lp_cost::LpCostRecord::measured_anchored(
            cold,
            cold,
            nnz.saturating_mul(2),
        ));
        assert_eq!(super::root_lp_reference_sub(&halved, &km, 0), cold / 2);
    }

    /// Pass-0 rounding is priced as setup plus one sweep per polarity mode on the model: it
    /// grows with the model across a ladder, never faster than the model.
    #[test]
    fn rounding_price_scales_with_model_size_without_plateau() {
        let weights = clock::FamilyWeights::default();
        let mut prev: Option<(usize, u64)> = None;
        for n in [20_usize, 2_500, 25_000, 250_000] {
            let km = chain_model(n);
            let price = super::rounding_price_sub(&km, weights);
            let costs = epoch::TreeRuleCosts::for_model(&km, weights);
            assert_eq!(price, costs.sweep_call_sub_ticks(3), "n={n}");
            assert_eq!(super::pre_cut_heur_cap_sub(&km, weights, None), price);
            if let Some((prev_n, prev_price)) = prev {
                assert!(price > prev_price, "plateau at n={n}");
                assert!(
                    u128::from(price) * u128::try_from(prev_n).unwrap()
                        <= u128::from(prev_price) * u128::try_from(n).unwrap() * 2
                );
            }
            prev = Some((n, price));
        }
    }

    #[test]
    fn resumable_root_cuts_persist_lp_session_and_controller_without_re_solve_on_resume() {
        let mut mb = builder::Builder::new();
        let tag = milp_core::problem::constraint::Tag::new(0);
        let vars: Vec<_> = (0..5).map(|_| mb.add_binary().unwrap()).collect();
        for i in 0..5 {
            let u = vars.get(i).copied().unwrap();
            let v = vars.get((i + 1) % 5).copied().unwrap();
            mb.add_linear_domain(
                vec![(u, 1), (v, 1)],
                domain::Range::AtLeast(1),
                milp_core::problem::constraint::Origin::Model(tag),
            )
            .unwrap();
        }
        mb.add_level(
            objective::Sense::Minimize,
            vars.iter().map(|&v| (v, 1_i64)),
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = std::sync::Arc::new(mb.build().unwrap());
        let bundle =
            crate::branch::state::ProblemBundle::unreduced(std::sync::Arc::clone(&prob)).unwrap();
        let ctx = std::sync::Arc::new(crate::branch::state::LevelContext::new(bundle, 0, None));
        let mut mip_policy = policy::MipPolicy::default();
        mip_policy.search.par_root.enabled = policy::Switch::Off;
        let execution = exec::Execution::Inline;

        // Slice 1: RootInit defers to RootCuts while persisting solved LpSession.
        let mut cut_pool = milp_cuts::cuts::pool::CutPool::with_capacity(64);
        let mut fixings = crate::branch::reduced_costs::GlobalFixingTable::new();
        let mut global_clock = clock::GlobalClock::new(mip_policy.execution.family_weights());
        let mut global_metrics = milp_model::kernel::metrics::Metrics::new();
        let mut heur_scheduler = heur::scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
        let mut heur_delta = heur::scheduler::SchedulerDelta::new();
        let mut obs = NoopObserver;

        let out1 = super::run_root_stage(
            super::RootStageRequest {
                ctx: &ctx,
                mip_policy: &mip_policy,
                execution: &execution,
                carried_incumbent: None,
                exact_held: &[],
                held_levels: milp_core::proof::HeldLevels::AllEarlier,
                warm_basis: None,
                cancel: None,
                resume: None,
                prior_root_lp_sub_ticks: 0,
                prior_lp_cost: milp_model::kernel::lp_cost::LpCostRecord::default(),
                cut_schedule: super::RootCutSchedule::DeferToNextSlice,
                pre_lp_cap: mip_policy.search.budgets.root_stage_cap,
            },
            super::RootStageTargets {
                cut_pool: &mut cut_pool,
                fixings: &mut fixings,
                global_clock: &mut global_clock,
                global_metrics: &mut global_metrics,
                heur_scheduler: &mut heur_scheduler,
                heur_delta: &mut heur_delta,
                observer: &mut obs,
            },
        )
        .expect("RootInit ok");
        let root_lp_after_init =
            global_metrics.phase_sub_ticks(milp_model::kernel::metrics::Phase::RootLp);
        assert!(root_lp_after_init > 0);
        let super::RootStageOutcome::Stopped {
            suspended: Some(susp1),
            ..
        } = out1
        else {
            panic!("expected Stopped with SuspendedRootStage after DeferToNextSlice");
        };
        assert!(matches!(
            susp1.point,
            super::RootResumePoint::RootCuts {
                cut_session: Some(ref sess),
                ..
            } if sess.cut_loop_state.is_none()
        ));

        // Slice 2: tight work_limit stops right inside RootCuts and persists CutLoopController.
        let mut tight_pol = mip_policy;
        tight_pol.execution.work_limit = Some(policy::DetBudget::from_sub_ticks(
            global_clock.cumulative_sub_ticks().saturating_add(1),
        ));
        let out2 = super::run_root_stage(
            super::RootStageRequest {
                ctx: &ctx,
                mip_policy: &tight_pol,
                execution: &execution,
                carried_incumbent: None,
                exact_held: &[],
                held_levels: milp_core::proof::HeldLevels::AllEarlier,
                warm_basis: None,
                cancel: None,
                resume: Some(susp1),
                prior_root_lp_sub_ticks: root_lp_after_init,
                prior_lp_cost: milp_model::kernel::lp_cost::LpCostRecord::default(),
                cut_schedule: super::RootCutSchedule::RunInStage3Resumable,
                pre_lp_cap: tight_pol.search.budgets.root_stage_cap,
            },
            super::RootStageTargets {
                cut_pool: &mut cut_pool,
                fixings: &mut fixings,
                global_clock: &mut global_clock,
                global_metrics: &mut global_metrics,
                heur_scheduler: &mut heur_scheduler,
                heur_delta: &mut heur_delta,
                observer: &mut obs,
            },
        )
        .expect("Resumed tight RootCuts ok");
        let root_lp_after_tight =
            global_metrics.phase_sub_ticks(milp_model::kernel::metrics::Phase::RootLp);
        assert_eq!(
            root_lp_after_tight, root_lp_after_init,
            "resuming RootCuts with persisted LpSession must not re-solve initial RootLp"
        );
        let super::RootStageOutcome::Stopped {
            suspended: Some(susp2),
            ..
        } = out2
        else {
            panic!("expected Stopped mid-RootCuts under tight work_limit");
        };
        assert!(matches!(
            susp2.point,
            super::RootResumePoint::RootCuts {
                cut_session: Some(ref sess),
                ..
            } if sess.cut_loop_state.is_some()
        ));

        // Slice 3: unlimited resume completes RootCuts and closes 5-cycle at Node 0.
        let out3 = super::run_root_stage(
            super::RootStageRequest {
                ctx: &ctx,
                mip_policy: &mip_policy,
                execution: &execution,
                carried_incumbent: None,
                exact_held: &[],
                held_levels: milp_core::proof::HeldLevels::AllEarlier,
                warm_basis: None,
                cancel: None,
                resume: Some(susp2),
                prior_root_lp_sub_ticks: root_lp_after_tight,
                prior_lp_cost: milp_model::kernel::lp_cost::LpCostRecord::default(),
                cut_schedule: super::RootCutSchedule::RunInStage3Resumable,
                pre_lp_cap: mip_policy.search.budgets.root_stage_cap,
            },
            super::RootStageTargets {
                cut_pool: &mut cut_pool,
                fixings: &mut fixings,
                global_clock: &mut global_clock,
                global_metrics: &mut global_metrics,
                heur_scheduler: &mut heur_scheduler,
                heur_delta: &mut heur_delta,
                observer: &mut obs,
            },
        )
        .expect("Resumed completion ok");
        assert!(matches!(out3, super::RootStageOutcome::Optimal { .. }));
    }

    #[test]
    fn stage4_pass0_runs_when_positive_gap_is_below_one_percent() {
        let mut mb = builder::Builder::new();
        let tag = milp_core::problem::constraint::Tag::new(0);
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        for &(u, v) in &[(x0, x1), (x1, x2), (x2, x0)] {
            mb.add_linear_domain(
                vec![(u, 1), (v, 1)],
                domain::Range::AtLeast(1),
                milp_core::problem::constraint::Origin::Model(tag),
            )
            .unwrap();
        }
        // Fractional LP relaxation is 100_000 + 301.5; warm start (0, 1, 1) gives 100_403 (< 0.11% gap),
        // while integer optimum (1, 1, 0) gives 100_401. Pass 0 must still run below 1% gap.
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 200), (x1, 201), (x2, 202)],
            100_000_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();

        let mut mip_policy = policy::MipPolicy::default();
        mip_policy.cuts.enabled = policy::Switch::Off;
        mip_policy.search.par_root.enabled = policy::Switch::Off;
        let warm = vec![vec![
            number::Rational::from(0_i64),
            number::Rational::from(1_i64),
            number::Rational::from(1_i64),
        ]];
        let mut obs = NoopObserver;
        let out = super::super::levels::solve_all_levels(
            &prob,
            &mip_policy,
            &exec::Execution::Inline,
            &warm,
            None,
            &mut obs,
        )
        .expect("solve succeeds");
        assert_eq!(out.status, search::SolveStatus::Optimal);
        let inc = out.incumbent.expect("optimal incumbent");
        assert_eq!(
            inc.rank_objectives.first().cloned(),
            Some(number::Rational::from(100_401_i64))
        );
    }

    #[test]
    fn stage4_pass0_groups_rounding_and_constructive_rules_first() {
        assert_eq!(
            super::stage4_pass0_rules(super::IncumbentPresence::Present),
            &[heur::RuleFamily::Rounding, heur::RuleFamily::SetCover,]
        );
        // The LP-guided shift runs in the fractional dive role, ahead of the dive.
        assert_eq!(
            super::DIVE_FRACTIONAL_RULES.first(),
            Some(&heur::RuleFamily::Shift)
        );
        // Without an incumbent, fix-and-propagate, implication-graph, and rapid constructive
        // rules keep running after the root LP.
        let without = super::stage4_pass0_rules(super::IncumbentPresence::Absent);
        assert_eq!(without.first(), Some(&heur::RuleFamily::Rounding));
        for rule in [
            heur::RuleFamily::LockFixing,
            heur::RuleFamily::DepGraph,
            heur::RuleFamily::RapidClique,
        ] {
            assert!(
                without.contains(&rule),
                "{rule:?} must run without an incumbent"
            );
        }
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let w_ref = wu(1_048_576);
        let phase_cap = wu(10_000_000);
        assert_eq!(super::stage4_rens_cap(phase_cap, w_ref, false), w_ref / 4);
        // Without an incumbent RENS takes half the phase, however large.
        for phase in [wu(2_000_000), phase_cap, wu(64_000_000)] {
            assert_eq!(super::stage4_rens_cap(phase, w_ref, true), phase / 2);
        }
    }

    fn chain_model(n: usize) -> milp_model::kernel::model::Model {
        let mut b = builder::Builder::new();
        let cols: Vec<_> = (0..n).filter_map(|_| b.add_binary().ok()).collect();
        for pair in cols.windows(2) {
            if let [x, y] = pair {
                let _ = b.add_linear(
                    [(*x, 1_i64), (*y, 1_i64)],
                    milp_core::problem::scalar::LinearRange::le(1_i64),
                    milp_core::problem::constraint::Origin::Model(
                        milp_core::problem::constraint::Tag::new(0),
                    ),
                );
            }
        }
        let terms: Vec<_> = cols.iter().map(|c| (*c, -1_i64)).collect();
        let _ = b.add_level(
            objective::Sense::Minimize,
            terms,
            0_i64,
            objective::HoldRule::Exact,
        );
        let prob = b.build().expect("problem");
        milp_model::kernel::model::Model::from_problem(&prob).expect("model")
    }

    /// Root sub-MIP admission follows the priced useful-call cost with no fixed floor: across
    /// root-LP, model-size, incumbent and rule-count (K = 1, 2, 3) ladders, an LNS role is admitted
    /// exactly when the phase left at its turn affords its cheapest rule's useful call, its grant
    /// covers that call, admissions never shrink as the root LP grows, and the batch fits the phase.
    #[test]
    fn root_lns_admission_is_priced_and_continuous_across_ladders() {
        let weights = clock::FamilyWeights::default();
        let roles = policy::RootRolePolicy::default();
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let sched = heur::scheduler::HeurScheduler::default();
        let mut prev_setup = 0_u64;
        for n in [16_usize, 256, 4_096] {
            let km = chain_model(n);
            let setup = milp_heur::heur::scheduler::LnsCostPrior::for_model(&weights, &km, 0)
                .setup_sub_ticks;
            assert!(
                setup > prev_setup,
                "setup grows with the model ({n} columns)"
            );
            prev_setup = setup;
            for (incumbent, k) in [
                (super::IncumbentPresence::Absent, 1),
                (super::IncumbentPresence::Present, 3),
            ] {
                let order = super::stage4_role_order(incumbent);
                let mut prev_admitted = 0_usize;
                for w in [
                    2_048_u64,
                    8_192,
                    32_768,
                    65_536,
                    131_072,
                    262_144,
                    1 << 20,
                    1 << 22,
                ] {
                    let w_ref = wu(w);
                    let phase_cap = w_ref.saturating_mul(4);
                    let prior =
                        milp_heur::heur::scheduler::LnsCostPrior::for_model(&weights, &km, w_ref);
                    let batch = super::stage4_concurrent_roles(super::Stage4ConcurrentRoleInput {
                        order: &order,
                        roles: &roles,
                        incumbent,
                        completed_mask: super::Stage4PassKind::Constructive.mask_bit(),
                        lns_cap: policy::SubMipPolicy::default().submip_work_cap.sub_ticks(),
                        pool_len: 2,
                        phase_cap,
                        rem_phase: phase_cap,
                        w_ref,
                        lns_cost: super::LnsRoleCost {
                            sched: &sched,
                            prior,
                            submip: &policy::SubMipPolicy::default(),
                        },
                        setup_sub: 0,
                    });
                    let total: u64 = batch.iter().map(|r| r.budget_sub_ticks).sum();
                    assert!(total <= phase_cap);
                    let mut rem = phase_cap;
                    let mut admitted = 0_usize;
                    let submip_default = policy::SubMipPolicy::default();
                    for role in order.iter().filter(|r| r.kind.runs_concurrently()) {
                        let Some(rules) =
                            super::stage4_role_rules(role.kind, incumbent, 2, &submip_default)
                        else {
                            continue;
                        };
                        let got = batch.iter().find(|b| b.kind == role.kind);
                        if role.kind.is_lns() {
                            if role.kind == super::Stage4PassKind::LnsRens {
                                assert_eq!(rules.len(), k);
                            }
                            let need = super::lns_useful_need_sub_ticks(
                                &sched,
                                prior,
                                rules,
                                &submip_default,
                            );
                            assert_eq!(got.is_some(), need <= rem, "n={n} w={w} K={k}");
                            if let Some(g) = got {
                                assert!(g.budget_sub_ticks >= need);
                                admitted += 1;
                            }
                        }
                        rem = rem.saturating_sub(got.map_or(0, |g| g.budget_sub_ticks));
                    }
                    assert!(admitted >= prev_admitted, "n={n} w={w} K={k}");
                    prev_admitted = admitted;
                }
                assert_eq!(prev_admitted, 1, "the largest root LP admits the LNS role");
            }
        }
    }

    #[test]
    fn root_lns_need_is_capped_at_submip_work_cap_across_large_root_lp_ladder() {
        let weights = clock::FamilyWeights::default();
        let roles = policy::RootRolePolicy::default();
        let submip = policy::SubMipPolicy::default();
        let cap = submip.submip_work_cap.sub_ticks();
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let sched = heur::scheduler::HeurScheduler::default();

        for n in [16_usize, 256, 4_096] {
            let km = chain_model(n);
            for &root_lp_wu in &[500_000_u64, 1_500_000, 4_000_000, 12_000_000] {
                let w_ref = wu(root_lp_wu);
                let prior = heur::scheduler::LnsCostPrior::for_model(&weights, &km, w_ref);
                for (incumbent, k) in [
                    (super::IncumbentPresence::Absent, 1_usize),
                    (super::IncumbentPresence::Present, 3_usize),
                ] {
                    let order = super::stage4_role_order(incumbent);
                    let rules = super::stage4_role_rules(
                        super::Stage4PassKind::LnsRens,
                        incumbent,
                        2,
                        &submip,
                    )
                    .expect("LnsRens rules");
                    assert_eq!(rules.len(), k);
                    let need = super::lns_useful_need_sub_ticks(&sched, prior, rules, &submip);
                    assert!(
                        need <= cap,
                        "uncapped need leaked above submip_work_cap on n={n} root_lp={root_lp_wu}"
                    );
                    if root_lp_wu >= 1_500_000 {
                        assert_eq!(need, cap);
                        if let Some(cd_rules) = super::stage4_role_rules(
                            super::Stage4PassKind::CrossoverDins,
                            incumbent,
                            2,
                            &submip,
                        ) {
                            assert_eq!(cd_rules.len(), 2);
                            assert_eq!(
                                super::lns_useful_need_sub_ticks(&sched, prior, cd_rules, &submip),
                                cap
                            );
                        }
                        assert!(super::should_dispatch_parallel_stage4(
                            incumbent.is_present(),
                            wu(3_000_000),
                            need,
                        ));
                        let too_tight_rem = cap.saturating_sub(1);
                        let masked_for_lns = super::Stage4PassKind::Constructive.mask_bit()
                            | super::Stage4PassKind::Jump.mask_bit()
                            | super::Stage4PassKind::DiveFractional.mask_bit()
                            | super::Stage4PassKind::Pump.mask_bit()
                            | super::Stage4PassKind::DiveSecondary.mask_bit();
                        let rejected_batch =
                            super::stage4_concurrent_roles(super::Stage4ConcurrentRoleInput {
                                order: &order,
                                roles: &roles,
                                incumbent,
                                completed_mask: masked_for_lns,
                                lns_cap: cap,
                                pool_len: 2,
                                phase_cap: w_ref.saturating_mul(4),
                                rem_phase: too_tight_rem,
                                w_ref,
                                lns_cost: super::LnsRoleCost {
                                    sched: &sched,
                                    prior,
                                    submip: &submip,
                                },
                                setup_sub: 0,
                            });
                        assert!(
                            !rejected_batch
                                .iter()
                                .any(|r| r.kind == super::Stage4PassKind::LnsRens)
                        );
                        let admitted_rem = wu(3_000_000);
                        let batch =
                            super::stage4_concurrent_roles(super::Stage4ConcurrentRoleInput {
                                order: &order,
                                roles: &roles,
                                incumbent,
                                completed_mask: masked_for_lns,
                                lns_cap: cap,
                                pool_len: 2,
                                phase_cap: w_ref.saturating_mul(4),
                                rem_phase: admitted_rem,
                                w_ref,
                                lns_cost: super::LnsRoleCost {
                                    sched: &sched,
                                    prior,
                                    submip: &submip,
                                },
                                setup_sub: 0,
                            });
                        let lns_role = batch
                            .iter()
                            .find(|r| r.kind == super::Stage4PassKind::LnsRens)
                            .expect("capped need fits 3M WU phase budget");
                        assert!(lns_role.budget_sub_ticks >= need);
                        assert!(lns_role.budget_sub_ticks <= admitted_rem);
                    }
                }
            }
        }

        // Measured ExpiredBeforeRoot sample (2 * cap) also caps at submip_work_cap, while
        // submip.enabled == Off / submip_work_cap == 0 suppresses LNS roles cleanly without
        // blocking other Stage-4 roles or parallel dispatch.
        let km = chain_model(256);
        let prior = heur::scheduler::LnsCostPrior::for_model(&weights, &km, wu(4_000_000));
        let mut sched_exp = heur::scheduler::HeurScheduler::default();
        sched_exp.record_submip_reach(
            heur::RuleFamily::Rens,
            cap,
            heur::submip::SubMipReach::ExpiredBeforeRoot,
        );
        let rules = [heur::RuleFamily::Rens];
        assert_eq!(
            super::lns_useful_need_sub_ticks(&sched_exp, prior, &rules, &submip),
            cap
        );

        let mut disabled_submip = policy::SubMipPolicy::default();
        disabled_submip.enabled = policy::Switch::Off;
        disabled_submip.submip_work_cap = policy::DetBudget::ZERO;
        assert!(
            super::stage4_role_rules(
                super::Stage4PassKind::LnsRens,
                super::IncumbentPresence::Present,
                2,
                &disabled_submip,
            )
            .is_none()
        );
        assert_eq!(
            super::lns_useful_need_sub_ticks(&sched_exp, prior, &rules, &disabled_submip),
            0
        );
        assert!(super::should_dispatch_parallel_stage4(true, wu(100_000), 0));
        let order_present = super::stage4_role_order(super::IncumbentPresence::Present);
        let batch_disabled = super::stage4_concurrent_roles(super::Stage4ConcurrentRoleInput {
            order: &order_present,
            roles: &roles,
            incumbent: super::IncumbentPresence::Present,
            completed_mask: super::Stage4PassKind::Constructive.mask_bit(),
            lns_cap: 0,
            pool_len: 2,
            phase_cap: wu(16_000_000),
            rem_phase: wu(16_000_000),
            w_ref: wu(4_000_000),
            lns_cost: super::LnsRoleCost {
                sched: &sched_exp,
                prior,
                submip: &disabled_submip,
            },
            setup_sub: 0,
        });
        assert!(!batch_disabled.iter().any(|r| r.kind.is_lns()));
        assert!(batch_disabled.iter().any(|r| !r.kind.is_lns()));
    }

    /// The LP-guided roles (dives and pump) receive the priced model setup on top of their
    /// policy share and every other role is unchanged; the setup grows with model size across
    /// a ladder, so large models keep the same search allowance after paying their setup.
    #[test]
    fn lp_role_setup_is_added_only_to_lp_guided_roles_and_scales_with_model() {
        let weights = clock::FamilyWeights::default();
        let roles = policy::RootRolePolicy::default();
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let mut prev_setup = 0_u64;
        for n in [16_usize, 256, 4_096] {
            let km = chain_model(n);
            let setup = super::lp_role_setup_sub_ticks(&weights, &km);
            assert!(
                setup > prev_setup,
                "setup must grow with the model ({n} columns)"
            );
            prev_setup = setup;
            for incumbent in [
                super::IncumbentPresence::Absent,
                super::IncumbentPresence::Present,
            ] {
                for kind in [
                    super::Stage4PassKind::Constructive,
                    super::Stage4PassKind::Jump,
                    super::Stage4PassKind::LnsRens,
                    super::Stage4PassKind::DiveFractional,
                    super::Stage4PassKind::Pump,
                    super::Stage4PassKind::DiveSecondary,
                    super::Stage4PassKind::CrossoverDins,
                ] {
                    let share = |setup_sub| {
                        super::stage4_role_share(super::Stage4ShareInput {
                            roles: &roles,
                            kind,
                            incumbent,
                            phase_cap: wu(1_048_576),
                            w_ref: wu(262_144),
                            lns_cap: policy::SubMipPolicy::default().submip_work_cap.sub_ticks(),
                            setup_sub,
                        })
                    };
                    let lp_guided = matches!(
                        kind,
                        super::Stage4PassKind::DiveFractional
                            | super::Stage4PassKind::Pump
                            | super::Stage4PassKind::DiveSecondary
                    );
                    let added = share(setup).saturating_sub(share(0));
                    assert_eq!(added, if lp_guided { setup } else { 0 }, "{kind:?}");
                }
            }
        }
    }

    fn concurrent_roles(
        incumbent: super::IncumbentPresence,
        phase_cap: u64,
        w_ref: u64,
    ) -> Vec<super::Stage4WorkerRole> {
        let roles = policy::RootRolePolicy::default();
        let order = super::stage4_role_order(incumbent);
        super::stage4_concurrent_roles(super::Stage4ConcurrentRoleInput {
            order: &order,
            roles: &roles,
            incumbent,
            completed_mask: super::Stage4PassKind::Constructive.mask_bit(),
            lns_cap: policy::SubMipPolicy::default().submip_work_cap.sub_ticks(),
            pool_len: 1,
            phase_cap,
            rem_phase: phase_cap,
            w_ref,
            lns_cost: super::LnsRoleCost {
                sched: &heur::scheduler::HeurScheduler::default(),
                prior: ZERO_LNS_PRIOR,
                submip: &policy::SubMipPolicy::default(),
            },
            setup_sub: 0,
        })
    }

    const ZERO_LNS_PRIOR: milp_heur::heur::scheduler::LnsCostPrior =
        milp_heur::heur::scheduler::LnsCostPrior {
            setup_sub_ticks: 0,
            lp_sub_ticks: 0,
            dive_sub_ticks: 0,
        };

    #[test]
    fn stage4_role_shares_are_independent_of_worker_count_and_cover_every_role_once() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let roles_policy = policy::RootRolePolicy::default();
        for incumbent in [
            super::IncumbentPresence::Absent,
            super::IncumbentPresence::Present,
        ] {
            let mut prev_total = 0_u64;
            for phase_cap in [wu(65_536), wu(500_000), wu(2_097_152), wu(12_000_000)] {
                let w_ref = phase_cap / 4;
                let roles = concurrent_roles(incumbent, phase_cap, w_ref);
                assert!(!roles.is_empty());
                let total: u64 = roles.iter().map(|r| r.budget_sub_ticks).sum();
                assert!(
                    total <= phase_cap,
                    "role shares {total} exceed anchor {phase_cap}"
                );
                assert!(total >= prev_total, "role shares must grow with the anchor");
                prev_total = total;
                for role in &roles {
                    assert!(role.kind.runs_concurrently());
                    let sequential = super::stage4_role_share(super::Stage4ShareInput {
                        roles: &roles_policy,
                        kind: role.kind,
                        incumbent,
                        phase_cap,
                        w_ref,
                        lns_cap: policy::SubMipPolicy::default().submip_work_cap.sub_ticks(),
                        setup_sub: 0,
                    });
                    assert_eq!(
                        role.budget_sub_ticks,
                        sequential.min(phase_cap),
                        "a concurrent role must get its main-thread share"
                    );
                }
                for num_workers in [1_usize, 2, 3, 4, 8] {
                    let mut seen = vec![0_u32; roles.len()];
                    for w in 0..num_workers {
                        let wid = clock::WorkerId::new(u16::try_from(w).unwrap_or(0));
                        for idx in super::stage4_worker_role_indices(
                            wid,
                            num_workers.min(roles.len()),
                            roles.len(),
                        ) {
                            if let Some(slot) = seen.get_mut(idx) {
                                *slot += 1;
                            }
                        }
                    }
                    assert!(
                        seen.iter().all(|&c| c == 1),
                        "every role must run exactly once with {num_workers} workers"
                    );
                }
            }
            // Sequential-only roles remain for the main thread after the concurrent batch.
            assert!(
                super::stage4_role_order(incumbent)
                    .iter()
                    .any(|r| !r.kind.runs_concurrently()
                        && r.kind != super::Stage4PassKind::Constructive)
            );
        }

        let absent = concurrent_roles(
            super::IncumbentPresence::Absent,
            wu(8_388_608),
            wu(2_097_152),
        );
        let kinds: Vec<_> = absent.iter().map(|r| r.kind).collect();
        assert_eq!(
            kinds,
            [
                super::Stage4PassKind::DiveFractional,
                super::Stage4PassKind::Pump,
                super::Stage4PassKind::LnsRens,
                super::Stage4PassKind::Jump,
            ]
        );
        assert_eq!(
            absent.last().map(|r| r.rules),
            Some(&[heur::RuleFamily::FeasibilityJump][..])
        );
        let present = concurrent_roles(
            super::IncumbentPresence::Present,
            wu(8_388_608),
            wu(2_097_152),
        );
        assert_eq!(
            present.first().map(|r| r.kind),
            Some(super::Stage4PassKind::LnsRens)
        );
        assert!(present.iter().any(|r| r.rules == super::CUTOFF_JUMP_RULES));
    }

    #[test]
    fn stage4_concurrent_batch_never_exceeds_the_remaining_phase_budget() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let roles = policy::RootRolePolicy::default();
        for incumbent in [
            super::IncumbentPresence::Absent,
            super::IncumbentPresence::Present,
        ] {
            let order = super::stage4_role_order(incumbent);
            let phase_cap = wu(8_388_608);
            let full: u64 = concurrent_roles(incumbent, phase_cap, wu(2_097_152))
                .iter()
                .map(|r| r.budget_sub_ticks)
                .sum();
            // Ladder of remaining budgets from ample down to tighter than one role's share.
            for rem_phase in [full, full / 2, full / 4, full / 16] {
                let batch = super::stage4_concurrent_roles(super::Stage4ConcurrentRoleInput {
                    order: &order,
                    roles: &roles,
                    incumbent,
                    completed_mask: super::Stage4PassKind::Constructive.mask_bit(),
                    lns_cap: policy::SubMipPolicy::default().submip_work_cap.sub_ticks(),
                    pool_len: 1,
                    phase_cap,
                    rem_phase,
                    w_ref: wu(2_097_152),
                    lns_cost: super::LnsRoleCost {
                        sched: &heur::scheduler::HeurScheduler::default(),
                        prior: ZERO_LNS_PRIOR,
                        submip: &policy::SubMipPolicy::default(),
                    },
                    setup_sub: 0,
                });
                assert!(!batch.is_empty());
                let total: u64 = batch.iter().map(|r| r.budget_sub_ticks).sum();
                assert!(
                    total <= rem_phase,
                    "batch {total} exceeds remaining phase {rem_phase} ({incumbent:?})"
                );
            }
        }
    }

    #[test]
    fn root_role_policy_shares_respect_weights_and_incumbent_caps() {
        let roles = policy::RootRolePolicy::default();
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let small = wu(100_000);
        assert_eq!(
            roles.jump.share_sub_ticks(small, false),
            small * u64::from(roles.jump.weight_per_mille.get()) / 1_000
        );
        let huge = wu(1_000_000_000);
        assert_eq!(
            roles.pump.share_sub_ticks(huge, false),
            roles.pump.cap_without_incumbent.sub_ticks()
        );
        assert_eq!(
            roles.pump.share_sub_ticks(huge, true),
            roles.pump.cap_with_incumbent.sub_ticks()
        );
        assert!(
            roles.pump.cap_with_incumbent.sub_ticks()
                < roles.pump.cap_without_incumbent.sub_ticks()
        );

        let lp_comp_cap = super::root_completion_cap_sub(&policy::LpBridgePolicy::default());
        let mut prev_comp = 0_u64;
        for phase_ticks in [0_u64, 512, 2_048, 8_192, 65_536] {
            let comp = super::stage4_completion_cap_sub(
                policy::DetBudget::from_ticks(phase_ticks).sub_ticks(),
                lp_comp_cap,
            );
            assert!(comp >= prev_comp);
            assert!(comp <= lp_comp_cap);
            prev_comp = comp;
        }

        // Disabling `heur.submip` with `submip_work_cap == 0` must not collapse LP completion
        // headroom (governed by `lp_bridge`, not `submip`).
        let mut mip_no_submip = policy::MipPolicy::default();
        mip_no_submip.heur.submip.enabled = policy::Switch::Off;
        mip_no_submip.heur.submip.submip_work_cap = policy::DetBudget::ZERO;
        assert_eq!(mip_no_submip.validate(), Ok(()));
        assert_eq!(
            super::root_completion_cap_sub(&mip_no_submip.lp_bridge),
            lp_comp_cap
        );
        assert!(lp_comp_cap > 0);

        // Concurrent Stage-4 per-role completion headroom never exceeds `rem_stage4_comp` in
        // aggregate across completion-eligible roles and drops to 0 when `rem_stage4_comp == 0`.
        let phase_cap = wu(8_388_608);
        let concurrent =
            concurrent_roles(super::IncumbentPresence::Present, phase_cap, wu(2_097_152));
        let comp_eligible = u64::try_from(
            concurrent
                .iter()
                .filter(|r| r.kind.uses_completion_headroom())
                .count(),
        )
        .unwrap_or(0);
        assert!(comp_eligible > 0);
        let sibling_cap = policy::LpBridgePolicy::default().node_work_cap.sub_ticks();
        for rem_comp in [0_u64, lp_comp_cap / 4, lp_comp_cap] {
            let per_role = super::parallel_stage4_per_role_comp(
                &concurrent,
                sibling_cap,
                rem_comp,
                true,
                true,
            );
            assert!(per_role.saturating_mul(comp_eligible) <= rem_comp);
        }
        assert_eq!(
            super::parallel_stage4_per_role_comp(&concurrent, sibling_cap, 0, true, true),
            0
        );
    }

    #[test]
    fn stage4_suspends_resumably_on_work_limit_under_resumable_schedule() {
        let mut mb = builder::Builder::new();
        let tag = milp_core::problem::constraint::Tag::new(0);
        let vars: Vec<_> = (0..6).map(|_| mb.add_binary().unwrap()).collect();
        for i in 0..6 {
            let u = vars.get(i).copied().unwrap();
            let v = vars.get((i + 1) % 6).copied().unwrap();
            mb.add_linear_domain(
                vec![(u, 1), (v, 1)],
                domain::Range::AtLeast(1),
                milp_core::problem::constraint::Origin::Model(tag),
            )
            .unwrap();
        }
        mb.add_level(
            objective::Sense::Minimize,
            vars.iter().map(|&v| (v, 1_i64)),
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = std::sync::Arc::new(mb.build().unwrap());
        let bundle =
            crate::branch::state::ProblemBundle::unreduced(std::sync::Arc::clone(&prob)).unwrap();
        let ctx = std::sync::Arc::new(crate::branch::state::LevelContext::new(bundle, 0, None));
        let mut mip_policy = policy::MipPolicy::default();
        mip_policy.cuts.enabled = policy::Switch::Off;
        mip_policy.search.par_root.enabled = policy::Switch::Off;
        mip_policy.search.before_lp_gate.enabled = policy::Switch::Off;

        let mut cut_pool = milp_cuts::cuts::pool::CutPool::with_capacity(16);
        let mut fixings = crate::branch::reduced_costs::GlobalFixingTable::new();
        let mut global_clock = clock::GlobalClock::new(mip_policy.execution.family_weights());
        let mut global_metrics = milp_model::kernel::metrics::Metrics::new();
        let mut heur_scheduler = heur::scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
        let mut heur_delta = heur::scheduler::SchedulerDelta::new();
        let mut obs = NoopObserver;

        // First slice completes RootLp and hits WorkLimit inside Stage 4.
        let mut tight_pol = mip_policy;
        tight_pol.execution.work_limit = Some(policy::DetBudget::from_sub_ticks(1));
        let lowered = std::sync::Arc::new(
            milp_model::lp_bridge::direct::lower_kernel_model(&ctx.problems.kernel_model).unwrap(),
        );
        let root_node =
            crate::branch::store::StoredNode::root(milp_core::space::node::NodeId::new(0, 0), 0);
        let susp_in = Box::new(super::SuspendedRootStage {
            point: super::RootResumePoint::Stage4 {
                before_lp_fixings: Vec::new(),
                lowered,
                final_root_node: Box::new(root_node),
                final_primals: Some(vec![0.5; 6]),
                root_basis: None,
                root_lb: Some(number::Rational::from(3_i64)),
                root_rc_raw: None,
                zero_root_flags: false,
                root_heur_spent: 0,
                stage4_completed_mask: 0,
                stage_used: 0,
                stage4_comp_used: 0,
                parallel_pass_done: false,
                primary_lp: None,
            },
            incumbent: None,
            completion: milp_heur::heur::verify::CompletionAccount::default(),
            candidate_ray: None,
        });
        let out = super::run_root_stage(
            super::RootStageRequest {
                ctx: &ctx,
                mip_policy: &tight_pol,
                execution: &exec::Execution::Inline,
                carried_incumbent: None,
                exact_held: &[],
                held_levels: milp_core::proof::HeldLevels::AllEarlier,
                warm_basis: None,
                cancel: None,
                resume: Some(susp_in),
                prior_root_lp_sub_ticks: 0,
                prior_lp_cost: milp_model::kernel::lp_cost::LpCostRecord::default(),
                cut_schedule: super::RootCutSchedule::RunInStage3Resumable,
                pre_lp_cap: tight_pol.search.budgets.root_stage_cap,
            },
            super::RootStageTargets {
                cut_pool: &mut cut_pool,
                fixings: &mut fixings,
                global_clock: &mut global_clock,
                global_metrics: &mut global_metrics,
                heur_scheduler: &mut heur_scheduler,
                heur_delta: &mut heur_delta,
                observer: &mut obs,
            },
        )
        .expect("Stage 4 tight stop ok");
        assert!(matches!(
            out,
            super::RootStageOutcome::Stopped {
                suspended: Some(ref susp),
                ..
            } if matches!(susp.point, super::RootResumePoint::Stage4 { .. })
        ));
    }

    #[test]
    fn stage4_dispatches_identically_under_single_and_double_work_budget() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let min_lns = wu(32_768);
        assert!(super::should_dispatch_parallel_stage4(
            false,
            wu(1_000),
            min_lns
        ));
        assert!(!super::should_dispatch_parallel_stage4(
            true,
            wu(1_000),
            min_lns
        ));
        assert!(super::should_dispatch_parallel_stage4(
            true, min_lns, min_lns
        ));

        // 5-cycle binary problem: LP relaxation lower bound is 5/2 while integer optimum is 3,
        // ensuring Pass 0 never closes the gap before Stage 4 parallel worker dispatch.
        let mut mb = builder::Builder::new();
        let tag = milp_core::problem::constraint::Tag::new(0);
        let vars: Vec<_> = (0..5).map(|_| mb.add_binary().unwrap()).collect();
        for i in 0..5 {
            let u = vars.get(i).copied().unwrap();
            let v = vars.get((i + 1) % 5).copied().unwrap();
            mb.add_linear_domain(
                vec![(u, 1), (v, 1)],
                domain::Range::AtLeast(1),
                milp_core::problem::constraint::Origin::Model(tag),
            )
            .unwrap();
        }
        mb.add_level(
            objective::Sense::Minimize,
            vars.iter().map(|&v| (v, 1_i64)),
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = std::sync::Arc::new(mb.build().unwrap());
        let bundle =
            crate::branch::state::ProblemBundle::unreduced(std::sync::Arc::clone(&prob)).unwrap();
        let ctx = std::sync::Arc::new(crate::branch::state::LevelContext::new(bundle, 0, None));
        let lowered = std::sync::Arc::new(
            milp_model::lp_bridge::direct::lower_kernel_model(&ctx.problems.kernel_model).unwrap(),
        );
        let wcount = exec::WorkerCount::new(2).expect("2 workers");
        let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(wcount)).expect("pool");
        let execution = exec::Execution::Pool {
            pool,
            workers: wcount,
        };

        let run_with_limit = |limit_sub: u64| {
            let mut mip_policy = policy::MipPolicy::default();
            mip_policy.cuts.enabled = policy::Switch::Off;
            mip_policy.search.par_root.enabled = policy::Switch::Off;
            mip_policy.search.before_lp_gate.enabled = policy::Switch::Off;
            mip_policy.execution.work_limit = Some(policy::DetBudget::from_sub_ticks(limit_sub));

            let mut cut_pool = milp_cuts::cuts::pool::CutPool::with_capacity(16);
            let mut fixings = crate::branch::reduced_costs::GlobalFixingTable::new();
            let mut global_clock = clock::GlobalClock::new(mip_policy.execution.family_weights());
            let mut global_metrics = milp_model::kernel::metrics::Metrics::new();
            let mut heur_scheduler =
                heur::scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
            let mut heur_delta = heur::scheduler::SchedulerDelta::new();
            let mut obs = NoopObserver;

            let root_node = crate::branch::store::StoredNode::root(
                milp_core::space::node::NodeId::new(0, 0),
                0,
            );
            let susp_in = Box::new(super::SuspendedRootStage {
                point: super::RootResumePoint::Stage4 {
                    before_lp_fixings: Vec::new(),
                    lowered: std::sync::Arc::clone(&lowered),
                    final_root_node: Box::new(root_node),
                    final_primals: Some(vec![0.5; 5]),
                    root_basis: None,
                    root_lb: Some(number::Rational::new(5, 2).expect("rat")),
                    root_rc_raw: None,
                    zero_root_flags: false,
                    root_heur_spent: 0,
                    stage4_completed_mask: 0,
                    stage_used: 0,
                    stage4_comp_used: 0,
                    parallel_pass_done: false,
                    primary_lp: None,
                },
                incumbent: None,
                completion: milp_heur::heur::verify::CompletionAccount::default(),
                candidate_ray: None,
            });
            let outcome = super::run_root_stage(
                super::RootStageRequest {
                    ctx: &ctx,
                    mip_policy: &mip_policy,
                    execution: &execution,
                    carried_incumbent: None,
                    exact_held: &[],
                    held_levels: milp_core::proof::HeldLevels::AllEarlier,
                    warm_basis: None,
                    cancel: None,
                    resume: Some(susp_in),
                    prior_root_lp_sub_ticks: wu(50_000),
                    prior_lp_cost: milp_model::kernel::lp_cost::LpCostRecord::default(),
                    cut_schedule: super::RootCutSchedule::RunInStage3Resumable,
                    pre_lp_cap: mip_policy.search.budgets.root_stage_cap,
                },
                super::RootStageTargets {
                    cut_pool: &mut cut_pool,
                    fixings: &mut fixings,
                    global_clock: &mut global_clock,
                    global_metrics: &mut global_metrics,
                    heur_scheduler: &mut heur_scheduler,
                    heur_delta: &mut heur_delta,
                    observer: &mut obs,
                },
            )
            .expect("Stage 4 dispatch run ok");

            (
                outcome,
                global_clock.cumulative_sub_ticks(),
                global_metrics.phase_sub_ticks(milp_model::kernel::metrics::Phase::RootHeuristics),
                heur_scheduler,
            )
        };

        // L = 40,960 WU vs 2L = 81,920 WU must dispatch identically before L.
        let budget_l = wu(40_960);
        let (out_l, work_l, heur_l, sched_l) = run_with_limit(budget_l);
        let (out_2l, work_2l, heur_2l, sched_2l) = run_with_limit(budget_l.saturating_mul(2));

        assert!(
            matches!(out_l, super::RootStageOutcome::ReadyForTree(_)),
            "expected ReadyForTree under L before exhaustion"
        );
        assert!(
            matches!(out_2l, super::RootStageOutcome::ReadyForTree(_)),
            "expected ReadyForTree under 2L"
        );
        assert_eq!(work_l, work_2l);
        assert_eq!(heur_l, heur_2l);
        assert_eq!(sched_l, sched_2l);
    }

    #[test]
    fn parallel_stage4_four_workers_respect_per_worker_stop_frames_without_overrun() {
        let mut mb = builder::Builder::new();
        let origin = milp_core::problem::constraint::Origin::Model(
            milp_core::problem::constraint::Tag::new(0),
        );
        let vars: Vec<_> = (0..160).map(|_| mb.add_binary().expect("bin")).collect();
        for g in 0..20_usize {
            let terms: Vec<_> = (0..8)
                .filter_map(|j| vars.get(g * 8 + j).copied().map(|v| (v, 1_i64)))
                .collect();
            mb.add_linear_domain(terms, domain::Range::Equal(1), origin)
                .expect("assign");
        }
        mb.add_level(
            objective::Sense::Minimize,
            vars.iter()
                .enumerate()
                .map(|(i, &v)| (v, i64::try_from(1 + (i % 7)).unwrap_or(1))),
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = std::sync::Arc::new(mb.build().expect("prob"));
        let bundle = crate::branch::state::ProblemBundle::unreduced(std::sync::Arc::clone(&prob))
            .expect("b");
        let ctx = std::sync::Arc::new(crate::branch::state::LevelContext::new(bundle, 0, None));
        let lowered = std::sync::Arc::new(
            milp_model::lp_bridge::direct::lower_kernel_model(&ctx.problems.kernel_model)
                .expect("low"),
        );
        let wcount = exec::WorkerCount::new(4).expect("4 workers");
        let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(wcount)).expect("pool");
        let execution = exec::Execution::Pool {
            pool,
            workers: wcount,
        };

        let wu = clock::DetClock::work_units_to_sub_ticks;
        let run_case = |limit_wu: u64| {
            let mut mip_policy = policy::MipPolicy::default();
            mip_policy.cuts.enabled = policy::Switch::Off;
            mip_policy.search.par_root.enabled = policy::Switch::Off;
            mip_policy.search.before_lp_gate.enabled = policy::Switch::Off;
            mip_policy.execution.workers = policy::WorkerCount::const_clamped(4);
            mip_policy.execution.work_limit = Some(policy::DetBudget::from_sub_ticks(wu(limit_wu)));

            let mut cut_pool = milp_cuts::cuts::pool::CutPool::with_capacity(16);
            let mut fixings = crate::branch::reduced_costs::GlobalFixingTable::new();
            let mut global_clock = clock::GlobalClock::new(mip_policy.execution.family_weights());
            let mut global_metrics = milp_model::kernel::metrics::Metrics::new();
            let mut heur_scheduler =
                heur::scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
            let mut heur_delta = heur::scheduler::SchedulerDelta::new();

            #[derive(Default)]
            struct IncLog(Vec<(number::Rational, u64)>);
            impl search::SearchObserver for IncLog {
                fn on_event(&mut self, ev: &search::SearchEvent) {
                    if let search::SearchEvent::IncumbentAccepted {
                        objective,
                        cumulative_sub_ticks,
                        ..
                    } = ev
                    {
                        self.0.push((objective.clone(), *cumulative_sub_ticks));
                    }
                }
            }
            let mut obs = IncLog::default();
            let root_node = crate::branch::store::StoredNode::root(
                milp_core::space::node::NodeId::new(0, 0),
                0,
            );
            let susp_in = Box::new(super::SuspendedRootStage {
                point: super::RootResumePoint::Stage4 {
                    before_lp_fixings: Vec::new(),
                    lowered: std::sync::Arc::clone(&lowered),
                    final_root_node: Box::new(root_node),
                    final_primals: Some(vec![0.125; 160]),
                    root_basis: None,
                    root_lb: Some(number::Rational::new(20, 1).expect("rat")),
                    root_rc_raw: None,
                    zero_root_flags: false,
                    root_heur_spent: 0,
                    stage4_completed_mask: 0,
                    stage_used: 0,
                    stage4_comp_used: 0,
                    parallel_pass_done: false,
                    primary_lp: None,
                },
                incumbent: None,
                completion: milp_heur::heur::verify::CompletionAccount::default(),
                candidate_ray: None,
            });
            let out = super::run_root_stage(
                super::RootStageRequest {
                    ctx: &ctx,
                    mip_policy: &mip_policy,
                    execution: &execution,
                    carried_incumbent: None,
                    exact_held: &[],
                    held_levels: milp_core::proof::HeldLevels::AllEarlier,
                    warm_basis: None,
                    cancel: None,
                    resume: Some(susp_in),
                    prior_root_lp_sub_ticks: wu(40_000),
                    prior_lp_cost: milp_model::kernel::lp_cost::LpCostRecord::default(),
                    cut_schedule: super::RootCutSchedule::RunInStage3Resumable,
                    pre_lp_cap: mip_policy.search.budgets.root_stage_cap,
                },
                super::RootStageTargets {
                    cut_pool: &mut cut_pool,
                    fixings: &mut fixings,
                    global_clock: &mut global_clock,
                    global_metrics: &mut global_metrics,
                    heur_scheduler: &mut heur_scheduler,
                    heur_delta: &mut heur_delta,
                    observer: &mut obs,
                },
            )
            .expect("stage4 run");
            (out, global_clock.cumulative_sub_ticks(), obs.0)
        };

        let limit_l = 4_096_u64;
        let (out_l, spent_l, inc_l) = run_case(limit_l);
        let (_out_2l, _spent_2l, inc_2l) = run_case(limit_l * 2);

        match out_l {
            super::RootStageOutcome::Stopped {
                reason: clock::StopReason::WorkLimit,
                incumbent,
                suspended: Some(susp),
                ..
            } => {
                assert_eq!(
                    inc_l.last().map(|(obj, _)| obj),
                    incumbent.as_ref().map(|i| &i.point.objective),
                    "adopted Stage 4 incumbent must match the last IncumbentAccepted event"
                );
                if spent_l < wu(limit_l) {
                    let expected_mask = super::Stage4PassKind::Constructive.mask_bit();
                    assert!(
                        matches!(
                            susp.point,
                            super::RootResumePoint::Stage4 {
                                stage4_completed_mask,
                                parallel_pass_done: false,
                                ..
                            } if stage4_completed_mask == expected_mask
                        ),
                        "resumable Stage 4 stopped via worker_stop must preserve only completed Pass 0 and keep parallel roles incomplete"
                    );
                }
            }
            _ => {
                panic!("tight limit in 4-worker Stage 4 must stop with WorkLimit")
            }
        }
        let max_allowed = wu(limit_l).saturating_add(wu(4_096));
        assert!(
            spent_l <= max_allowed,
            "4-worker Stage 4 overran budget: spent {spent_l} > {max_allowed}"
        );
        assert!(
            inc_2l.starts_with(&inc_l),
            "Stage 4 L incumbent timestamps must be an exact prefix of 2*L"
        );
    }
}
