//! Node 0 orchestration: BeforeLpGate, Root LP/ParRoot, RootCuts, RootHeuristics, and BranchHandoff.

use std::collections::BTreeMap;
use std::sync::Arc;

use milp_core::{clock, domain, exec, problem, proof, space};
use milp_exact::number;

use crate::branch::{eval, reduced_costs, state, store, trail};
use crate::cuts::pool;
use crate::heur::{self, dive, suite};
use crate::kernel::metrics;
use crate::lp_bridge::{basis, direct, session, verify};
use crate::policy;
use crate::search;
use crate::search::{before_lp, commit, epoch, node_tasks, par_root, root_cuts};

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
        should_restart_root: bool,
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
        should_restart_root: bool,
        zero_root_flags: bool,
        root_heur_spent: u64,
        stage4_completed_mask: u8,
        stage_used: u64,
        stage4_comp_used: u64,
        parallel_pass_done: bool,
    },
}

/// Suspended Node 0 state returned on [`RootStageOutcome::Stopped`] for cross-slice resume.
pub(crate) struct SuspendedRootStage {
    pub(crate) point: RootResumePoint,
    pub(crate) incumbent: Option<search::IncumbentRecord>,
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
    pub(crate) should_restart_root: bool,
    pub(crate) zero_root_flags: bool,
    pub(crate) initial_worker0_lp: Option<(Box<session::LpSession>, Vec<pool::WorkerCutRecord>)>,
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
    /// Root relaxation proved unboundedness.
    Unbounded { ray: Option<proof::Ray> },
    /// Solver hit work/cancel budget cleanly during Node 0.
    Stopped {
        reason: clock::StopReason,
        best_dual_bound: Option<number::Rational>,
        incumbent: Option<search::IncumbentRecord>,
        root_reduced_costs: Option<reduced_costs::SafeReducedCostTable>,
        suspended: Option<Box<SuspendedRootStage>>,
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
    pub(crate) warm_basis: Option<&'a basis::BasisState>,
    pub(crate) is_restart: bool,
    pub(crate) cancel: Option<&'a clock::CancelToken>,
    pub(crate) resume: Option<Box<SuspendedRootStage>>,
    pub(crate) prior_root_lp_sub_ticks: u64,
    pub(crate) cut_schedule: RootCutSchedule,
}

/// Mutable search targets updated during [`run_root_stage`].
pub(crate) struct RootStageTargets<'a> {
    pub(crate) cut_pool: &'a mut pool::CutPool,
    pub(crate) fixings: &'a mut reduced_costs::GlobalFixingTable,
    pub(crate) global_clock: &'a mut clock::GlobalClock,
    pub(crate) global_metrics: &'a mut metrics::Metrics,
    pub(crate) heur_ledger: &'a mut heur::HeuristicLedger,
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
    let is_restart = req_in.is_restart;
    let cancel = req_in.cancel;
    let cut_pool = targets.cut_pool;
    let fixings = targets.fixings;
    let global_clock = targets.global_clock;
    let global_metrics = targets.global_metrics;
    let heur_ledger = targets.heur_ledger;
    let observer = targets.observer;

    let mut best_incumbent = req_in.carried_incumbent;
    let mut resume_point = req_in.resume.map(|r| {
        best_incumbent = merge_best_incumbent_for_ctx(ctx, best_incumbent.take(), r.incumbent);
        r.point
    });
    let mut verified_incumbents: Vec<search::IncumbentRecord> = Vec::new();
    if let Some(ref inc) = best_incumbent {
        record_verified_incumbent(&mut verified_incumbents, inc.clone());
    }
    let prior_root_lp_sub_ticks = req_in.prior_root_lp_sub_ticks;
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
            })
        });
        return Ok(RootStageOutcome::Stopped {
            reason,
            best_dual_bound: resumed_lb,
            incumbent: best_incumbent,
            root_reduced_costs: None,
            suspended,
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
        should_restart_root,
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
            should_restart_root,
            zero_root_flags,
            root_heur_spent,
            stage4_completed_mask,
            stage_used,
            stage4_comp_used,
            parallel_pass_done,
        }) => {
            let mut sd = suite::HeurSuite::new(mip_policy.heur, mip_policy.lp_bridge);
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
                should_restart_root,
                zero_root_flags,
                root_heur_spent,
                sd,
                warm_b,
                None,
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
                should_restart_root,
                root_node,
                suite_driver,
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
                    should_restart_root,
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

                    let mut sd = suite::HeurSuite::new(mip_policy.heur, mip_policy.lp_bridge);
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
                        should_restart_root,
                        root_node,
                        sd,
                        true,
                        resumed_cut_state,
                    )
                }
                par_or_fresh => {
                    let (before_lp_fixings, resumed_lowered, resumed_basis, resumed_lb, prior_heur) =
                        match par_or_fresh {
                            Some(RootResumePoint::ParRoot {
                                before_lp_fixings,
                                lowered,
                                root_basis,
                                root_lb,
                                root_heur_spent: prior_heur,
                            }) => (before_lp_fixings, lowered, root_basis, root_lb, prior_heur),
                            _ => {
                                let remaining_cap =
                                    search::remaining_work_sub_ticks(mip_policy, global_clock);
                                let mut blf: Vec<(problem::column::Id, bool, i64)> = Vec::new();
                                let mut blf_heur_spent = 0_u64;
                                // Stage 1: BeforeLpGate (fast propagation + bounded ring race, skipped when incumbent carried).
                                let gate_decision = before_lp::BeforeLpGate::decide(
                                    &mip_policy.search.before_lp_gate,
                                    km,
                                    best_incumbent.is_some(),
                                    execution.workers().get() as usize,
                                    remaining_cap,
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
                                            cancel,
                                        },
                                        global_clock,
                                    )?;
                                    blf_heur_spent = blf_heur_spent
                                        .saturating_add(delta_root_heur_spent(&gate_out.delta));
                                    global_metrics.merge_delta(&gate_out.delta);
                                    heur_ledger.merge_barrier_delta(&gate_out.suite_ledger);
                                    blf = gate_out.implied_fixings;
                                    if gate_out.proved_infeasible {
                                        return Ok(RootStageOutcome::Infeasible);
                                    }
                                    if let Some(inc) = gate_out.best_candidate {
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
                                                },
                                            );
                                            best_incumbent = Some(inc);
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
                                    }));
                                    return Ok(RootStageOutcome::Stopped {
                                        reason,
                                        best_dual_bound: None,
                                        incumbent: best_incumbent,
                                        root_reduced_costs: None,
                                        suspended,
                                    });
                                }
                                (blf, None, None, None, blf_heur_spent)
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

                    let par_out = par_root::run_par_root(
                        par_root::ParRootRequest {
                            ctx,
                            mip_policy,
                            execution,
                            carried_incumbent: best_incumbent.clone(),
                            exact_held: req_in.exact_held,
                            cancel,
                        },
                        par_root::ParRootTargets {
                            primary_lp: &mut primary_lp,
                            cut_pool,
                            fixings,
                            global_clock,
                            det_clock: &mut main_clk,
                            delta: &mut root_delta,
                            ledger: heur_ledger,
                        },
                    )?;

                    let clk_delta = main_clk.take_delta();
                    global_clock.merge_deltas([clk_delta]);
                    root_heur_spent =
                        root_heur_spent.saturating_add(delta_root_heur_spent(&root_delta));
                    global_metrics.merge_delta(&root_delta);

                    let (
                        lp_primals,
                        steering_primals,
                        root_basis,
                        mut root_lb,
                        root_rc_raw,
                        should_restart_root,
                    ) = match par_out {
                        par_root::ParRootOutcome::Infeasible => {
                            return Ok(RootStageOutcome::Infeasible);
                        }
                        par_root::ParRootOutcome::Unbounded { ray } => {
                            return Ok(RootStageOutcome::Unbounded { ray });
                        }
                        par_root::ParRootOutcome::Stopped {
                            reason,
                            best_dual_bound,
                            incumbent,
                        } => {
                            let merged_inc =
                                merge_best_incumbent_for_ctx(ctx, best_incumbent, incumbent);
                            let merged_lb = merge_best_bound(resumed_lb, best_dual_bound);
                            let partial_basis = primary_lp
                                .capture_basis(mip_policy.search.lex_hold.carry_warm_basis);
                            let suspended = Some(Box::new(SuspendedRootStage {
                                point: RootResumePoint::ParRoot {
                                    before_lp_fixings,
                                    lowered: Some(lowered),
                                    root_basis: Some(partial_basis),
                                    root_lb: merged_lb.clone(),
                                    root_heur_spent,
                                },
                                incumbent: merged_inc.clone(),
                            }));
                            return Ok(RootStageOutcome::Stopped {
                                reason,
                                best_dual_bound: merged_lb,
                                incumbent: merged_inc,
                                root_reduced_costs: None,
                                suspended,
                            });
                        }
                        par_root::ParRootOutcome::ContinueToCuts(cont) => {
                            if let Some(ref inc) = cont.incumbent {
                                record_verified_incumbent(&mut verified_incumbents, inc.clone());
                            }
                            best_incumbent =
                                merge_best_incumbent_for_ctx(ctx, best_incumbent, cont.incumbent);
                            let merged_lb = merge_best_bound(resumed_lb, cont.safe_bound);
                            (
                                cont.primals,
                                cont.steering_primals,
                                cont.basis,
                                merged_lb,
                                cont.reduced_costs,
                                cont.should_restart_root,
                            )
                        }
                    };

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
                                objective_approx: 0.0,
                                cancel: cancel_atomic,
                            };
                            if let eval::IntegralNodeDisposition::Accepted { incumbent, .. } =
                                eval::evaluate_integral_node(
                                    int_req,
                                    prims,
                                    &root_trail,
                                    &mut primary_lp,
                                    Some(cut_pool),
                                    &mut node_allocator,
                                    &mut main_clk,
                                )?
                            {
                                let d = main_clk.take_delta();
                                global_clock.merge_deltas([d]);
                                if let Some(inc) = node_tasks::incumbent_from_eval_candidate(
                                    ctx,
                                    &incumbent.candidate,
                                    heur::CandidateSource::Rounding,
                                    policy::HeuristicSlot::GLOBAL,
                                    0,
                                    global_clock.level_sub_ticks(),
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
                                            },
                                        );
                                        best_incumbent = Some(inc);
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

                    let mut suite_driver =
                        suite::HeurSuite::new(mip_policy.heur, mip_policy.lp_bridge);
                    suite_driver.set_shared_model(Some(Arc::clone(&ctx.problems.kernel_model)));
                    suite_driver.set_lowered_model(Some(Arc::clone(&lowered)));
                    suite_driver.set_warm_basis(root_basis.clone());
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
                        let root_lp_sub = prior_root_lp_sub_ticks
                            .saturating_add(global_metrics.phase_sub_ticks(metrics::Phase::RootLp));
                        let pre_cut_cap = pre_cut_heur_cap_sub(root_lp_sub, root_stage_cap_sub);
                        let fast_rules: &[heur::ledger::RuleFamily] =
                            &[heur::ledger::RuleFamily::Rounding];
                        let pre_cut_comp_cap = if root_stage_cap_sub.is_none() {
                            pre_cut_cap.min(clock::DetClock::work_units_to_sub_ticks(65_536))
                        } else {
                            0
                        };
                        let relaxed_pre = space::Relaxed::new(prims.to_vec());
                        let pre_gap = classify_heur_gap(
                            root_lb.as_ref(),
                            best_incumbent.as_ref(),
                            &mip_policy.heur.ledger,
                        );
                        let (_, spent) = run_root_heur_pass(
                            &RootHeurPassContext {
                                ctx,
                                mip_policy,
                                km,
                                st,
                                relaxation: Some(&relaxed_pre),
                                exact_held: req_in.exact_held,
                                gap: pre_gap,
                                pass_cap: pre_cut_cap,
                                completion_headroom_cap: pre_cut_comp_cap,
                                selected_rules: fast_rules,
                                cancel,
                            },
                            (
                                &mut suite_driver,
                                &mut best_incumbent,
                                &mut verified_incumbents,
                            ),
                            Some(&mut primary_lp),
                            (global_clock, global_metrics, &mut main_clk),
                        )?;
                        root_heur_spent = root_heur_spent.saturating_add(spent);
                        if let (Some(lb), Some(inc)) = (&root_lb, &best_incumbent)
                            && *lb >= inc.point.objective
                            && !has_frac_lazy
                        {
                            heur_ledger.merge_barrier_delta(&suite_driver.ledger);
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
                        heur_ledger.merge_barrier_delta(&suite_driver.ledger);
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
                                should_restart_root,
                                root_heur_spent,
                                cut_session: Some(Box::new(ResumableRootCutSession {
                                    primary_lp,
                                    root_trail,
                                    cut_loop_state: None,
                                })),
                            },
                            incumbent: best_incumbent.clone(),
                        }));
                        return Ok(RootStageOutcome::Stopped {
                            reason: clock::StopReason::WorkLimit,
                            best_dual_bound: root_lb,
                            incumbent: best_incumbent,
                            root_reduced_costs: rc_table,
                            suspended,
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
                        should_restart_root,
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
            let total_root_lp_sub_ticks = prior_root_lp_sub_ticks
                .saturating_add(global_metrics.phase_sub_ticks(metrics::Phase::RootLp));
            let cuts_out = root_cuts::run_root_cut_loop(
                root_cuts::RootCutLoopRequest {
                    ctx,
                    mip_policy,
                    initial_node: root_node,
                    initial_primals: initial_cut_primals,
                    initial_incumbent: best_incumbent.as_ref(),
                    exact_held: req_in.exact_held,
                    is_restart,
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
                    observer.on_event(&search::SearchEvent::IncumbentAccepted {
                        level: active_level,
                        objective: incumbent.point.objective.clone(),
                        source: incumbent.point.source,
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
                    let cut_basis =
                        primary_lp.capture_basis(mip_policy.search.lex_hold.carry_warm_basis);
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
                    heur_ledger.merge_barrier_delta(&suite_driver.ledger);
                    let suspended = Some(Box::new(SuspendedRootStage {
                        point: RootResumePoint::RootCuts {
                            before_lp_fixings,
                            lowered,
                            lp_primals: updated_primals,
                            steering_primals,
                            root_basis: Some(cut_basis),
                            root_lb: merged_lb.clone(),
                            root_rc_raw,
                            should_restart_root,
                            root_heur_spent,
                            cut_session: Some(Box::new(ResumableRootCutSession {
                                primary_lp,
                                root_trail,
                                cut_loop_state: cut_state,
                            })),
                        },
                        incumbent: best_incumbent.clone(),
                    }));
                    return Ok(RootStageOutcome::Stopped {
                        reason,
                        best_dual_bound: merged_lb,
                        incumbent: best_incumbent,
                        root_reduced_costs: rc_table,
                        suspended,
                    });
                }
                root_cuts::RootCutLoopOutcome::ReadyForBranch(branch_ready) => {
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
                should_restart_root,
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

            let root_lp_sub = prior_root_lp_sub_ticks
                .saturating_add(global_metrics.phase_sub_ticks(metrics::Phase::RootLp));
            let nnz_u64 = u64::try_from(km.total_nnz().max(1)).unwrap_or(u64::MAX);
            let min_lns_sub = epoch::min_tree_lns_budget_sub_ticks(&mip_policy.heur.submip);
            let pass0_rules = stage4_pass0_rules(has_lp);
            let jump_rule: &[heur::ledger::RuleFamily] =
                &[heur::ledger::RuleFamily::FeasibilityJump];
            let cutoff_jump_rule: &[heur::ledger::RuleFamily] =
                &[heur::ledger::RuleFamily::CutoffJump];
            let pump_rule: &[heur::ledger::RuleFamily] =
                &[heur::ledger::RuleFamily::FeasibilityPump];
            let dive_frac_rule: &[heur::ledger::RuleFamily] = &[heur::ledger::RuleFamily::Dive(
                heur::ledger::DiveArm::Fractional,
            )];
            let dive_line_rule: &[heur::ledger::RuleFamily] = &[heur::ledger::RuleFamily::Dive(
                heur::ledger::DiveArm::Linesearch,
            )];
            let dive_coeff_rule: &[heur::ledger::RuleFamily] = &[heur::ledger::RuleFamily::Dive(
                heur::ledger::DiveArm::Coefficient,
            )];
            let rens_rule: &[heur::ledger::RuleFamily] = &[heur::ledger::RuleFamily::Rens];
            let rens_rins_prox_rules: &[heur::ledger::RuleFamily] = &[
                heur::ledger::RuleFamily::Rens,
                heur::ledger::RuleFamily::Rins,
                heur::ledger::RuleFamily::Proximity,
            ];
            let rins_prox_rules: &[heur::ledger::RuleFamily] = &[
                heur::ledger::RuleFamily::Rins,
                heur::ledger::RuleFamily::Proximity,
            ];
            let crossover_dins_rules: &[heur::ledger::RuleFamily] = &[
                heur::ledger::RuleFamily::Crossover,
                heur::ledger::RuleFamily::Dins,
            ];
            let dins_rule: &[heur::ledger::RuleFamily] = &[heur::ledger::RuleFamily::Dins];

            let mut run_stage4_pass =
                |pass_cap_raw: u64,
                 comp_cap_for_pass: u64,
                 selected_rules: &[heur::ledger::RuleFamily],
                 suite_ref: &mut suite::HeurSuite,
                 best_inc_mut: &mut Option<search::IncumbentRecord>,
                 verified_pool: &mut Vec<search::IncumbentRecord>,
                 (global_clk, global_mets): (&mut clock::GlobalClock, &mut metrics::Metrics)|
                 -> Result<(bool, u64), search::SearchError> {
                    let cap = remaining_root_cap
                        .map_or(pass_cap_raw, |c| pass_cap_raw.min(c.max(1)))
                        .max(1);
                    let gap = classify_heur_gap(
                        root_lb.as_ref(),
                        best_inc_mut.as_ref(),
                        &mip_policy.heur.ledger,
                    );
                    run_root_heur_pass(
                        &RootHeurPassContext {
                            ctx,
                            mip_policy,
                            km,
                            st,
                            relaxation: relaxed_opt.as_ref(),
                            exact_held: req_in.exact_held,
                            gap,
                            pass_cap: cap,
                            completion_headroom_cap: if remaining_root_cap.is_none() {
                                comp_cap_for_pass
                            } else {
                                0
                            },
                            selected_rules,
                            cancel,
                        },
                        (suite_ref, best_inc_mut, verified_pool),
                        primary_lp_opt.as_deref_mut(),
                        (global_clk, global_mets, &mut main_clk),
                    )
                };

            let lns_cap = mip_policy.heur.submip.submip_work_cap.sub_ticks();
            let dive_frac_cap = clock::DetClock::work_units_to_sub_ticks(786_432);
            let pump_cap = if best_incumbent.is_none() {
                clock::DetClock::work_units_to_sub_ticks(2_097_152)
            } else {
                clock::DetClock::work_units_to_sub_ticks(524_288)
            };
            let jump_cap = if best_incumbent.is_none() {
                clock::DetClock::work_units_to_sub_ticks(1_048_576)
            } else {
                clock::DetClock::work_units_to_sub_ticks(524_288)
            };
            let dive_other_cap = clock::DetClock::work_units_to_sub_ticks(393_216);
            let constructive_cap = clock::DetClock::work_units_to_sub_ticks(262_144);
            let rounding_cap = clock::DetClock::work_units_to_sub_ticks(65_536);
            let mut completed_mask = resume_completed_mask;
            let mut stage_used = resume_stage_used;
            let mut stage4_comp_used = resume_comp_used;
            let mut parallel_pass_done = resume_parallel_done;

            // Smooth continuous gap-and-ROI-scaled Stage 4 pass schedule:
            // Constructive group [Rounding, Shift, SetCover] (or LP-free constructive set without LP)
            // first in Pass 0. When no incumbent is present, fast primal finders (Jump,
            // DiveFractional, Pump) run before expensive pre-incumbent RENS; once an incumbent is
            // available, RINS/Proximity run early, dynamically re-budgeted as the gap contracts.
            let num_workers = usize::from(execution.workers().get()).max(1);
            let stage4_passes = if best_incumbent.is_none() {
                [
                    (
                        Stage4PassKind::Constructive,
                        false,
                        12_u64,
                        rounding_cap.saturating_add(constructive_cap),
                    ),
                    (Stage4PassKind::Jump, false, 14_u64, jump_cap),
                    (Stage4PassKind::DiveFractional, true, 18_u64, dive_frac_cap),
                    (Stage4PassKind::Pump, true, 18_u64, pump_cap),
                    (Stage4PassKind::LnsRens, true, 12_u64, lns_cap),
                    (Stage4PassKind::DiveSecondary, true, 6_u64, dive_other_cap),
                    (
                        Stage4PassKind::CrossoverDins,
                        true,
                        5_u64,
                        lns_cap.saturating_mul(2),
                    ),
                ]
            } else {
                [
                    (
                        Stage4PassKind::Constructive,
                        false,
                        12_u64,
                        rounding_cap.saturating_add(constructive_cap),
                    ),
                    (Stage4PassKind::LnsRens, true, 12_u64, lns_cap),
                    (Stage4PassKind::Jump, false, 14_u64, jump_cap),
                    (Stage4PassKind::DiveFractional, true, 18_u64, dive_frac_cap),
                    (Stage4PassKind::Pump, true, 18_u64, pump_cap),
                    (Stage4PassKind::DiveSecondary, true, 6_u64, dive_other_cap),
                    (
                        Stage4PassKind::CrossoverDins,
                        true,
                        5_u64,
                        lns_cap.saturating_mul(2),
                    ),
                ]
            };

            for (pass_kind, needs_lp, weight_pct, max_cap) in stage4_passes {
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
                    heur_ledger.merge_barrier_delta(&suite_driver.ledger);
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
                if needs_lp && !has_lp {
                    completed_mask |= pass_kind.mask_bit();
                    continue;
                }
                let rel_gap = rel_gap_ratio(root_lb.as_ref(), best_incumbent.as_ref());
                if pass_kind != Stage4PassKind::Constructive && rel_gap.is_some_and(|g| g <= 0.0) {
                    break;
                }
                let gap_scale = smooth_gap_scale_from_ratio(rel_gap);
                let budgets = compute_stage4_budgets(
                    root_lp_sub,
                    km.total_nnz(),
                    remaining_root_cap,
                    rel_gap,
                );
                suite_driver.set_lp_cost_hint_sub_ticks(budgets.w_ref);
                let scaled_min_floor =
                    ((budgets.min_stage_floor as f64) * (gap_scale / 0.20).min(1.0)).round() as u64;
                let raw_phase_cap = (((budgets.base_phase_cap as f64) * gap_scale).round() as u64)
                    .max(scaled_min_floor);
                let unclipped_phase_cap = raw_phase_cap.saturating_sub(root_heur_spent);
                let phase_cap =
                    remaining_root_cap.map_or(unclipped_phase_cap, |c| unclipped_phase_cap.min(c));
                let comp_ceil = clock::DetClock::work_units_to_sub_ticks(2_097_152);
                let max_stage4_comp = (phase_cap / 2).min(comp_ceil);
                let comp_floor =
                    clock::DetClock::work_units_to_sub_ticks(65_536).min(max_stage4_comp);
                let per_pass_comp_cap = budgets
                    .w_ref
                    .saturating_mul(4)
                    .clamp(comp_floor, comp_ceil)
                    .min(max_stage4_comp)
                    .max(1);
                let pass_comp_cap = max_stage4_comp
                    .saturating_sub(stage4_comp_used)
                    .min(per_pass_comp_cap);

                if pass_kind == Stage4PassKind::Constructive {
                    let pass0_min = clock::DetClock::work_units_to_sub_ticks(
                        nnz_u64.saturating_mul(8).clamp(512, 16_384),
                    );
                    let eff_pass0_min = remaining_root_cap.map_or(pass0_min, |c| pass0_min.min(c));
                    let rem_phase0 = phase_cap.max(eff_pass0_min).saturating_sub(stage_used);
                    if rem_phase0 == 0 {
                        completed_mask |= pass_kind.mask_bit();
                        continue;
                    }
                    let pass0_share = (phase_cap.saturating_mul(weight_pct) / 100)
                        .max(eff_pass0_min)
                        .min(max_cap)
                        .min(rem_phase0)
                        .max(1);
                    if has_lp {
                        let (rounding_slice, constructive_slice) = pass0_rules.split_at(1);
                        let rounding_floor = clock::DetClock::work_units_to_sub_ticks(
                            nnz_u64.saturating_mul(4).clamp(256, 8_192),
                        );
                        let eff_rounding_floor =
                            remaining_root_cap.map_or(rounding_floor, |c| rounding_floor.min(c));
                        let rounding_share = (pass0_share / 2)
                            .max(eff_rounding_floor)
                            .min(rounding_cap)
                            .min(rem_phase0)
                            .max(1);
                        let (_, r_spent) = run_stage4_pass(
                            rounding_share,
                            pass_comp_cap,
                            rounding_slice,
                            &mut suite_driver,
                            &mut best_incumbent,
                            &mut verified_incumbents,
                            (global_clock, global_metrics),
                        )?;
                        let r_comp = r_spent.saturating_sub(rounding_share);
                        stage_used = stage_used.saturating_add(r_spent.saturating_sub(r_comp));
                        stage4_comp_used = stage4_comp_used.saturating_add(r_comp);
                        if let (Some(lb), Some(inc)) = (&root_lb, &best_incumbent)
                            && *lb >= inc.point.objective
                            && !has_frac_lazy
                        {
                            heur_ledger.merge_barrier_delta(&suite_driver.ledger);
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
                            .min(constructive_cap)
                            .min(phase_cap.max(eff_pass0_min).saturating_sub(stage_used));
                        if rem_constructive > 0 && !constructive_slice.is_empty() {
                            let rem_comp_after_r = pass_comp_cap
                                .saturating_sub(r_comp)
                                .min(max_stage4_comp.saturating_sub(stage4_comp_used));
                            let (_, c_spent) = run_stage4_pass(
                                rem_constructive,
                                rem_comp_after_r,
                                constructive_slice,
                                &mut suite_driver,
                                &mut best_incumbent,
                                &mut verified_incumbents,
                                (global_clock, global_metrics),
                            )?;
                            let c_comp = c_spent.saturating_sub(rem_constructive);
                            stage_used = stage_used.saturating_add(c_spent.saturating_sub(c_comp));
                            stage4_comp_used = stage4_comp_used.saturating_add(c_comp);
                        }
                    } else {
                        let p0_cap = pass0_share.min(constructive_cap).max(1);
                        let (_, c_spent) = run_stage4_pass(
                            p0_cap,
                            pass_comp_cap,
                            pass0_rules,
                            &mut suite_driver,
                            &mut best_incumbent,
                            &mut verified_incumbents,
                            (global_clock, global_metrics),
                        )?;
                        let p0_comp = c_spent.saturating_sub(p0_cap);
                        stage_used = stage_used.saturating_add(c_spent.saturating_sub(p0_comp));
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
                        let post_p0_budgets = compute_stage4_budgets(
                            root_lp_sub,
                            km.total_nnz(),
                            remaining_root_cap,
                            post_p0_gap,
                        );
                        let post_p0_floor = ((post_p0_budgets.min_stage_floor as f64)
                            * (post_p0_scale / 0.20).min(1.0))
                        .round() as u64;
                        let post_p0_raw_cap = (((post_p0_budgets.base_phase_cap as f64)
                            * post_p0_scale)
                            .round() as u64)
                            .max(post_p0_floor)
                            .saturating_sub(root_heur_spent);
                        let post_p0_phase_cap =
                            remaining_root_cap.map_or(post_p0_raw_cap, |c| post_p0_raw_cap.min(c));
                        let rem_after_p0 = post_p0_phase_cap.saturating_sub(stage_used);
                        if closed_after_p0 || rem_after_p0 == 0 {
                            break;
                        }

                        // Dispatch parallel Stage 4 purely from deterministic work spent and stage
                        // caps; active DetClock frames stop workers when global budget hits zero.
                        if should_dispatch_parallel_stage4(
                            best_incumbent.is_some(),
                            rem_after_p0,
                            min_lns_sub,
                        ) {
                            for vi in &verified_incumbents {
                                if let Some(crushed) =
                                    super::commit::crush_incumbent_for_pool(ctx, vi)
                                {
                                    suite_driver.pool.insert(km, crushed);
                                }
                            }
                            let had_inc_before_p0 = best_incumbent.is_some();
                            let pool_snapshot: Vec<heur::PrimalCandidate> = suite_driver
                                .pool
                                .entries()
                                .iter()
                                .map(|e| e.candidate.clone())
                                .collect();
                            let warm_b = warm_heur_basis.clone().or_else(|| root_basis.clone());
                            let best_inc_snap = best_incumbent.clone();
                            let spent_p0 = run_parallel_stage4_workers(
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
                                    pass: Stage4ParallelPass::Primary,
                                    phase_cap: rem_after_p0,
                                    w_ref: post_p0_budgets.w_ref,
                                    remaining_root_cap,
                                    cancel,
                                },
                                (
                                    &mut suite_driver,
                                    &mut best_incumbent,
                                    &mut verified_incumbents,
                                ),
                                (global_clock, global_metrics, heur_ledger),
                            )?;
                            stage_used = stage_used.saturating_add(spent_p0);
                            parallel_pass_done = true;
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
                                heur_ledger.merge_barrier_delta(&suite_driver.ledger);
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

                            let closed_after_p1 = matches!(
                                (&root_lb, &best_incumbent),
                                (Some(lb), Some(inc)) if *lb >= inc.point.objective
                            );
                            let rem_after_p1 = post_p0_phase_cap.saturating_sub(stage_used);
                            if !closed_after_p1 && !had_inc_before_p0 && rem_after_p1 >= min_lns_sub
                            {
                                let followup_cap =
                                    rem_after_p1.min(post_p0_budgets.w_ref.saturating_mul(4));
                                let pool_snapshot2: Vec<heur::PrimalCandidate> = suite_driver
                                    .pool
                                    .entries()
                                    .iter()
                                    .map(|e| e.candidate.clone())
                                    .collect();
                                let best_inc_snap2 = best_incumbent.clone();
                                let spent_p1 = run_parallel_stage4_workers(
                                    Stage4ParallelContext {
                                        ctx,
                                        mip_policy,
                                        execution,
                                        lowered: &lowered,
                                        warm_basis: warm_b.as_ref(),
                                        final_primals: final_primals.as_ref(),
                                        exact_held: req_in.exact_held,
                                        root_lb: root_lb.as_ref(),
                                        best_incumbent: best_inc_snap2.as_ref(),
                                        pool_entries: &pool_snapshot2,
                                        pass: Stage4ParallelPass::Followup,
                                        phase_cap: followup_cap,
                                        w_ref: post_p0_budgets.w_ref,
                                        remaining_root_cap,
                                        cancel,
                                    },
                                    (
                                        &mut suite_driver,
                                        &mut best_incumbent,
                                        &mut verified_incumbents,
                                    ),
                                    (global_clock, global_metrics, heur_ledger),
                                )?;
                                stage_used = stage_used.saturating_add(spent_p1);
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
                            break;
                        }
                    }
                    continue;
                }

                let rem_phase = phase_cap.saturating_sub(stage_used);
                if rem_phase == 0 {
                    break;
                }

                let is_lns_pass = matches!(
                    pass_kind,
                    Stage4PassKind::LnsRens | Stage4PassKind::CrossoverDins
                );
                let selected_rules: Option<&[heur::ledger::RuleFamily]> = match pass_kind {
                    Stage4PassKind::Jump => Some(if best_incumbent.is_none() {
                        jump_rule
                    } else {
                        cutoff_jump_rule
                    }),
                    Stage4PassKind::LnsRens => Some(if best_incumbent.is_none() {
                        rens_rule
                    } else if gap_scale >= 0.5 {
                        rens_rins_prox_rules
                    } else {
                        rins_prox_rules
                    }),
                    Stage4PassKind::DiveFractional => Some(dive_frac_rule),
                    Stage4PassKind::Pump => Some(pump_rule),
                    Stage4PassKind::DiveSecondary => Some(if best_incumbent.is_none() {
                        dive_coeff_rule
                    } else {
                        dive_line_rule
                    }),
                    Stage4PassKind::Constructive | Stage4PassKind::CrossoverDins => {
                        if suite_driver.pool.entries().len() >= 2 {
                            Some(crossover_dins_rules)
                        } else if suite_driver.pool.best().is_some() {
                            Some(dins_rule)
                        } else {
                            None
                        }
                    }
                };
                let Some(rules) = selected_rules else {
                    completed_mask |= pass_kind.mask_bit();
                    continue;
                };
                let no_inc_rens = pass_kind == Stage4PassKind::LnsRens && best_incumbent.is_none();
                let raw_share = if no_inc_rens {
                    stage4_rens_cap(phase_cap, budgets.w_ref, true).min(rem_phase)
                } else {
                    let eff_max_cap = if best_incumbent.is_some()
                        && matches!(pass_kind, Stage4PassKind::Pump | Stage4PassKind::Jump)
                    {
                        clock::DetClock::work_units_to_sub_ticks(524_288)
                    } else if pass_kind == Stage4PassKind::LnsRens {
                        stage4_rens_cap(phase_cap, budgets.w_ref, false)
                    } else {
                        max_cap
                    };
                    (phase_cap.saturating_mul(weight_pct) / 100)
                        .min(eff_max_cap)
                        .min(rem_phase)
                };
                if is_lns_pass && raw_share < min_lns_sub {
                    completed_mask |= pass_kind.mask_bit();
                    continue;
                }
                if raw_share == 0 {
                    completed_mask |= pass_kind.mask_bit();
                    continue;
                }
                let (_, spent) = run_stage4_pass(
                    raw_share,
                    pass_comp_cap,
                    rules,
                    &mut suite_driver,
                    &mut best_incumbent,
                    &mut verified_incumbents,
                    (global_clock, global_metrics),
                )?;
                let pass_comp = spent.saturating_sub(raw_share);
                stage_used = stage_used.saturating_add(spent.saturating_sub(pass_comp));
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
        heur_ledger.merge_barrier_delta(&suite_driver.ledger);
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
                should_restart_root,
                zero_root_flags,
                root_heur_spent,
                stage4_completed_mask,
                stage_used,
                stage4_comp_used,
                parallel_pass_done,
            },
            incumbent: best_incumbent.clone(),
        }));
        return Ok(RootStageOutcome::Stopped {
            reason,
            best_dual_bound: root_lb,
            incumbent: best_incumbent,
            root_reduced_costs: rc_table,
            suspended,
        });
    }
    heur_ledger.merge_barrier_delta(&suite_driver.ledger);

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

    Ok(RootStageOutcome::ReadyForTree(Box::new(RootReadyState {
        lowered,
        frontier,
        root_basis,
        root_primals: final_primals,
        best_dual_bound: root_lb,
        incumbent: best_incumbent,
        verified_incumbents,
        root_reduced_costs: safe_rc_table,
        should_restart_root: should_restart_root && cut_pool.is_empty(),
        zero_root_flags,
        initial_worker0_lp,
    })))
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

struct RootHeurPassContext<'a> {
    ctx: &'a Arc<state::LevelContext>,
    mip_policy: &'a policy::MipPolicy,
    km: &'a crate::kernel::model::Model,
    st: &'a crate::kernel::structure::Structure,
    relaxation: Option<&'a space::Relaxed>,
    exact_held: &'a [number::Rational],
    gap: heur::GapStatus,
    pass_cap: u64,
    completion_headroom_cap: u64,
    selected_rules: &'a [heur::ledger::RuleFamily],
    cancel: Option<&'a clock::CancelToken>,
}

fn run_root_heur_pass(
    pass: &RootHeurPassContext<'_>,
    targets: (
        &mut suite::HeurSuite,
        &mut Option<search::IncumbentRecord>,
        &mut Vec<search::IncumbentRecord>,
    ),
    live_lp: Option<&mut session::LpSession>,
    accounting: (
        &mut clock::GlobalClock,
        &mut metrics::Metrics,
        &mut clock::DetClock,
    ),
) -> Result<(bool, u64), search::SearchError> {
    let (suite_driver, best_incumbent, verified_pool) = targets;
    let (global_clock, global_metrics, main_clk) = accounting;
    if matches!(
        search::check_budget(pass.mip_policy, global_clock, pass.cancel),
        clock::CheckOutcome::Stop(_)
    ) {
        return Ok((false, 0));
    }
    let comp_headroom =
        if pass.completion_headroom_cap > 0 && heur::verify::has_continuous_columns(pass.km) {
            suite::sibling_completion_cap_sub(
                pass.km,
                heur::ExecutionStage::Root,
                global_metrics,
                &pass.mip_policy.lp_bridge,
            )
            .min(pass.completion_headroom_cap)
        } else {
            0
        };
    let unclipped_frame_cap = pass.pass_cap.saturating_add(comp_headroom);
    let Some(frame_cap) = search::remaining_work_sub_ticks(pass.mip_policy, global_clock)
        .map_or(Some(unclipped_frame_cap), |rem| {
            (rem > 0).then(|| unclipped_frame_cap.min(rem))
        })
    else {
        return Ok((false, 0));
    };
    let t_h = main_clk.spent_sub_ticks();
    let mut h_frame = main_clk.push_frame_sub_ticks(frame_cap.max(1));
    let req = suite::SuiteStageRequest {
        stage: heur::ExecutionStage::Root,
        model: pass.km,
        active_slot: pass.ctx.objective.active_slot,
        relaxation: pass.relaxation,
        structure: Some(pass.st),
        gap: pass.gap,
        dual_stagnated: heur::DualStagnationState::Nominal,
        tree_nodes_explored: 0,
        metrics: global_metrics,
        stage_budget_sub_ticks: Some(pass.pass_cap),
        cancel: pass.cancel,
        selected_rules: Some(pass.selected_rules),
    };
    let cands = suite_driver.run_rules_with_live_lp(
        req,
        dive::DiveHints::default(),
        None,
        live_lp,
        h_frame.clock_mut(),
    )?;
    let _ = h_frame.finish();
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
        if let Some(rec) = node_tasks::incumbent_from_heur_candidate(
            node_tasks::HeurEvalInput {
                ctx: pass.ctx,
                mip_policy: pass.mip_policy,
                incumbent_bound: best_incumbent.as_ref().map(|b| &b.point.objective),
                held_limits: pass.exact_held,
                found_at_node: 0,
                found_work_sub_ticks: global_clock.level_sub_ticks(),
                cancel: pass.cancel,
            },
            cand,
            main_clk,
        ) {
            let eval_clk = main_clk.take_delta();
            global_clock.merge_deltas([eval_clk]);
            record_verified_incumbent(verified_pool, rec.clone());
            if let Some(crushed) = super::commit::crush_incumbent_for_pool(pass.ctx, &rec) {
                suite_driver.pool.insert(pass.km, crushed);
            }
            if is_better_incumbent(pass.ctx, &rec, best_incumbent.as_ref()) {
                improved = true;
                *best_incumbent = Some(rec);
            }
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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage4ParallelPass {
    Primary,
    Followup,
}

fn stage4_rens_cap(phase_cap: u64, w_ref: u64, no_incumbent: bool) -> u64 {
    if no_incumbent {
        (phase_cap / 2)
            .min(clock::DetClock::work_units_to_sub_ticks(4_194_304))
            .max(1)
    } else {
        (w_ref / 4).max(1)
    }
}

fn stage4_pass0_rules(has_lp: bool) -> &'static [heur::ledger::RuleFamily] {
    const WITH_LP: &[heur::ledger::RuleFamily] = &[
        heur::ledger::RuleFamily::Rounding,
        heur::ledger::RuleFamily::Shift,
        heur::ledger::RuleFamily::SetCover,
    ];
    const WITHOUT_LP: &[heur::ledger::RuleFamily] = &[
        heur::ledger::RuleFamily::LockFixing,
        heur::ledger::RuleFamily::DepGraph,
        heur::ledger::RuleFamily::RapidClique,
        heur::ledger::RuleFamily::Shift,
        heur::ledger::RuleFamily::SetCover,
    ];

    if has_lp { WITH_LP } else { WITHOUT_LP }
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

fn classify_heur_gap(
    lb: Option<&number::Rational>,
    inc: Option<&search::IncumbentRecord>,
    ledger_policy: &policy::LedgerPolicy,
) -> heur::GapStatus {
    node_tasks::classify_real_gap_status(
        inc.map(|i| &i.point.objective),
        lb.map(number::Rational::to_f64_lossy)
            .filter(|v| v.is_finite()),
        ledger_policy,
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

fn pre_cut_heur_cap_sub(root_lp_sub: u64, root_stage_cap_sub: Option<u64>) -> u64 {
    let floor = clock::DetClock::work_units_to_sub_ticks(4_096);
    let ceil = clock::DetClock::work_units_to_sub_ticks(16_384);
    let eff_floor = root_stage_cap_sub.map_or(floor, |cap| floor.min(cap));
    let eff_ceil = root_stage_cap_sub.map_or(ceil, |cap| ceil.min(cap));

    (root_lp_sub / 8).clamp(eff_floor, eff_ceil).max(1)
}

struct Stage4Budgets {
    base_phase_cap: u64,
    min_stage_floor: u64,
    w_ref: u64,
}

fn compute_stage4_budgets(
    root_lp_sub: u64,
    total_nnz: usize,
    remaining_root_cap: Option<u64>,
    rel_gap: Option<f64>,
) -> Stage4Budgets {
    let gap_scale = smooth_gap_scale_from_ratio(rel_gap);
    let nnz_u64 = u64::try_from(total_nnz.max(1)).unwrap_or(u64::MAX);
    let w_ref_floor = clock::DetClock::work_units_to_sub_ticks(8_192);
    let w_ref_ceil_wu = 1_048_576_u64.saturating_add((1_048_576.0 * gap_scale).round() as u64);
    let w_ref_ceil = clock::DetClock::work_units_to_sub_ticks(w_ref_ceil_wu);
    let eff_w_ref_floor = remaining_root_cap.map_or(w_ref_floor, |cap| w_ref_floor.min(cap));
    let eff_w_ref_ceil = remaining_root_cap.map_or(w_ref_ceil, |cap| w_ref_ceil.min(cap));
    let w_ref = root_lp_sub
        .max(clock::DetClock::work_units_to_sub_ticks(
            nnz_u64.saturating_mul(8),
        ))
        .clamp(eff_w_ref_floor, eff_w_ref_ceil);

    let base_floor = clock::DetClock::work_units_to_sub_ticks(16_384);
    let base_ceil_wu = 3_145_728_u64.saturating_add((5_242_880.0 * gap_scale).round() as u64);
    let base_ceil = clock::DetClock::work_units_to_sub_ticks(base_ceil_wu);
    let eff_base_floor = remaining_root_cap.map_or(base_floor, |cap| base_floor.min(cap));
    let eff_base_ceil = remaining_root_cap.map_or(base_ceil, |cap| base_ceil.min(cap));
    let base_phase_cap = w_ref.saturating_mul(4).clamp(eff_base_floor, eff_base_ceil);

    let raw_min_floor = (w_ref / 2).clamp(
        clock::DetClock::work_units_to_sub_ticks(4_096),
        clock::DetClock::work_units_to_sub_ticks(16_384),
    );
    let min_stage_floor = remaining_root_cap.map_or(raw_min_floor, |cap| raw_min_floor.min(cap));

    Stage4Budgets {
        base_phase_cap,
        min_stage_floor,
        w_ref,
    }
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
            .push_decision(crate::kernel::trail::Literal {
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
                Some(y)
            } else {
                Some(x)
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

fn should_dispatch_parallel_stage4(
    has_incumbent: bool,
    rem_after_p0: u64,
    min_lns_sub: u64,
) -> bool {
    !has_incumbent || rem_after_p0 >= min_lns_sub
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
    pass: Stage4ParallelPass,
    phase_cap: u64,
    w_ref: u64,
    remaining_root_cap: Option<u64>,
    cancel: Option<&'a clock::CancelToken>,
}

struct Stage4WorkerOutput {
    worker: clock::WorkerId,
    candidates: Vec<search::IncumbentRecord>,
    ledger: heur::HeuristicLedger,
    search_spent_sub_ticks: u64,
    root_heur_sub_ticks: u64,
    sub_mip_sub_ticks: u64,
    heur_lp_sub_ticks: u64,
    clock_delta: clock::ClockDelta,
}

#[derive(Clone, Copy)]
struct Stage4WorkerSpecInput {
    wid: clock::WorkerId,
    num_workers: usize,
    has_incumbent: bool,
    gap_status: heur::GapStatus,
    pool_len: usize,
    pass: Stage4ParallelPass,
    phase_cap: u64,
    w_ref: u64,
}

fn stage4_worker_spec(spec: Stage4WorkerSpecInput) -> (&'static [heur::ledger::RuleFamily], u64) {
    let wid = spec.wid;
    let num_workers = spec.num_workers.max(1);
    let has_incumbent = spec.has_incumbent;
    let gap_status = spec.gap_status;
    let pool_len = spec.pool_len;
    let phase_cap = spec.phase_cap;
    let w_ref = spec.w_ref;

    const DIVE_FRAC_ONLY: &[heur::ledger::RuleFamily] = &[heur::ledger::RuleFamily::Dive(
        heur::ledger::DiveArm::Fractional,
    )];
    const DIVE_GUIDED_ONLY: &[heur::ledger::RuleFamily] = &[heur::ledger::RuleFamily::Dive(
        heur::ledger::DiveArm::Guided,
    )];
    const DIVE_LINE_ONLY: &[heur::ledger::RuleFamily] = &[heur::ledger::RuleFamily::Dive(
        heur::ledger::DiveArm::Linesearch,
    )];
    const DIVE_COEFF_ONLY: &[heur::ledger::RuleFamily] = &[heur::ledger::RuleFamily::Dive(
        heur::ledger::DiveArm::Coefficient,
    )];
    const DIVE_VECLEN_ONLY: &[heur::ledger::RuleFamily] = &[heur::ledger::RuleFamily::Dive(
        heur::ledger::DiveArm::VectorLength,
    )];
    const DIVE_CONFLICT_ONLY: &[heur::ledger::RuleFamily] = &[heur::ledger::RuleFamily::Dive(
        heur::ledger::DiveArm::Conflict,
    )];
    const JUMP_ONLY: &[heur::ledger::RuleFamily] = &[heur::ledger::RuleFamily::FeasibilityJump];
    const CUTOFF_JUMP_ONLY: &[heur::ledger::RuleFamily] = &[heur::ledger::RuleFamily::CutoffJump];
    const PUMP_ONLY: &[heur::ledger::RuleFamily] = &[heur::ledger::RuleFamily::FeasibilityPump];
    const RENS_ONLY: &[heur::ledger::RuleFamily] = &[heur::ledger::RuleFamily::Rens];
    const RINS_ONLY: &[heur::ledger::RuleFamily] = &[heur::ledger::RuleFamily::Rins];
    const RINS_PROX: &[heur::ledger::RuleFamily] = &[
        heur::ledger::RuleFamily::Rins,
        heur::ledger::RuleFamily::Proximity,
    ];
    const CROSS_DINS: &[heur::ledger::RuleFamily] = &[
        heur::ledger::RuleFamily::Crossover,
        heur::ledger::RuleFamily::Dins,
    ];
    const LOCAL_DINS: &[heur::ledger::RuleFamily] = &[
        heur::ledger::RuleFamily::LocalBranching,
        heur::ledger::RuleFamily::Dins,
    ];
    const TWO_W_NO_INC_W1: &[heur::ledger::RuleFamily] = &[
        heur::ledger::RuleFamily::FeasibilityJump,
        heur::ledger::RuleFamily::FeasibilityPump,
    ];
    const TWO_W_INC_W1: &[heur::ledger::RuleFamily] = &[
        heur::ledger::RuleFamily::CutoffJump,
        heur::ledger::RuleFamily::Dive(heur::ledger::DiveArm::Linesearch),
    ];

    let per_worker_cap = (phase_cap / u64::try_from(num_workers).unwrap_or(1)).max(1);
    let dive_frac_cap = clock::DetClock::work_units_to_sub_ticks(786_432);
    let dive_other_cap = clock::DetClock::work_units_to_sub_ticks(393_216);
    let jump_cap_no_inc = clock::DetClock::work_units_to_sub_ticks(1_048_576);
    let jump_cap_inc = clock::DetClock::work_units_to_sub_ticks(524_288);
    let pump_cap_no_inc = clock::DetClock::work_units_to_sub_ticks(2_097_152);
    let pump_cap_inc = clock::DetClock::work_units_to_sub_ticks(524_288);
    let lns_cap = clock::DetClock::work_units_to_sub_ticks(1_048_576);

    let (rules, desired_budget) = match spec.pass {
        Stage4ParallelPass::Primary => {
            if num_workers == 2 {
                if wid.index() == 0 {
                    if !has_incumbent {
                        (DIVE_FRAC_ONLY, w_ref.min(dive_frac_cap))
                    } else {
                        (RINS_PROX, w_ref.min(lns_cap))
                    }
                } else if !has_incumbent {
                    (
                        TWO_W_NO_INC_W1,
                        w_ref.saturating_mul(2).min(pump_cap_no_inc),
                    )
                } else {
                    (TWO_W_INC_W1, w_ref.min(jump_cap_inc))
                }
            } else if num_workers == 3 {
                match wid.index() {
                    0 => {
                        if !has_incumbent || gap_status == heur::GapStatus::Wide {
                            (DIVE_FRAC_ONLY, w_ref.min(dive_frac_cap))
                        } else {
                            (RINS_PROX, w_ref.min(lns_cap))
                        }
                    }
                    1 => {
                        if !has_incumbent {
                            (JUMP_ONLY, w_ref.min(jump_cap_no_inc))
                        } else {
                            (CUTOFF_JUMP_ONLY, w_ref.min(jump_cap_inc))
                        }
                    }
                    _ => {
                        if !has_incumbent {
                            (PUMP_ONLY, w_ref.saturating_mul(2).min(pump_cap_no_inc))
                        } else if pool_len >= 2 {
                            (CROSS_DINS, w_ref.min(lns_cap))
                        } else {
                            (RENS_ONLY, w_ref.min(lns_cap))
                        }
                    }
                }
            } else {
                match wid.index() % 4 {
                    0 => {
                        if !has_incumbent || gap_status == heur::GapStatus::Wide {
                            (DIVE_FRAC_ONLY, w_ref.min(dive_frac_cap))
                        } else {
                            (RINS_ONLY, w_ref.min(lns_cap))
                        }
                    }
                    1 => {
                        if !has_incumbent {
                            (JUMP_ONLY, w_ref.min(jump_cap_no_inc))
                        } else {
                            (CUTOFF_JUMP_ONLY, w_ref.min(jump_cap_inc))
                        }
                    }
                    2 => {
                        if !has_incumbent {
                            (PUMP_ONLY, w_ref.saturating_mul(2).min(pump_cap_no_inc))
                        } else if gap_status == heur::GapStatus::Wide {
                            (PUMP_ONLY, w_ref.min(pump_cap_inc))
                        } else {
                            (DIVE_GUIDED_ONLY, w_ref.min(dive_other_cap))
                        }
                    }
                    _ => {
                        if !has_incumbent {
                            (RENS_ONLY, w_ref.min(lns_cap))
                        } else if pool_len >= 2 {
                            (CROSS_DINS, w_ref.min(lns_cap))
                        } else if gap_status == heur::GapStatus::Wide {
                            (RENS_ONLY, w_ref.min(lns_cap))
                        } else {
                            (RINS_PROX, w_ref.min(lns_cap))
                        }
                    }
                }
            }
        }
        Stage4ParallelPass::Followup => {
            if has_incumbent {
                if num_workers == 2 {
                    if wid.index() == 0 {
                        if pool_len >= 2 {
                            (CROSS_DINS, w_ref.min(lns_cap))
                        } else {
                            (RINS_PROX, w_ref.min(lns_cap))
                        }
                    } else {
                        (TWO_W_INC_W1, w_ref.min(jump_cap_inc))
                    }
                } else if num_workers == 3 {
                    match wid.index() {
                        0 => (RINS_PROX, w_ref.min(lns_cap)),
                        1 => (CUTOFF_JUMP_ONLY, w_ref.min(jump_cap_inc)),
                        _ => {
                            if pool_len >= 2 {
                                (CROSS_DINS, w_ref.min(lns_cap))
                            } else {
                                (LOCAL_DINS, w_ref.min(lns_cap))
                            }
                        }
                    }
                } else {
                    match wid.index() % 4 {
                        0 => (RINS_PROX, w_ref.min(lns_cap)),
                        1 => (CUTOFF_JUMP_ONLY, w_ref.min(jump_cap_inc)),
                        2 => (DIVE_LINE_ONLY, w_ref.min(dive_other_cap)),
                        _ => {
                            if pool_len >= 2 {
                                (CROSS_DINS, w_ref.min(lns_cap))
                            } else {
                                (LOCAL_DINS, w_ref.min(lns_cap))
                            }
                        }
                    }
                }
            } else {
                match wid.index() % 4 {
                    0 => (DIVE_COEFF_ONLY, w_ref.min(dive_other_cap)),
                    1 => (DIVE_LINE_ONLY, w_ref.min(dive_other_cap)),
                    2 => (DIVE_VECLEN_ONLY, w_ref.min(dive_other_cap)),
                    _ => (DIVE_CONFLICT_ONLY, w_ref.min(dive_other_cap)),
                }
            }
        }
    };

    (rules, desired_budget.max(1).min(per_worker_cap))
}

fn run_parallel_stage4_workers(
    par: Stage4ParallelContext<'_>,
    targets: (
        &mut suite::HeurSuite,
        &mut Option<search::IncumbentRecord>,
        &mut Vec<search::IncumbentRecord>,
    ),
    accounting: (
        &mut clock::GlobalClock,
        &mut metrics::Metrics,
        &mut heur::HeuristicLedger,
    ),
) -> Result<u64, search::SearchError> {
    let (suite_driver, best_incumbent, verified_pool) = targets;
    let (global_clock, global_metrics, heur_ledger) = accounting;
    let num_workers = usize::from(par.execution.workers().get()).max(1);
    if par.phase_cap == 0 || clock::CancelToken::any_cancelled(par.cancel) {
        return Ok(0);
    }
    let global_rem = search::remaining_work_sub_ticks(par.mip_policy, global_clock);
    if global_rem == Some(0) {
        return Ok(0);
    }

    let comp_headroom = if par.remaining_root_cap.is_none()
        && heur::verify::has_continuous_columns(&par.ctx.problems.kernel_model)
    {
        let comp_ceil = clock::DetClock::work_units_to_sub_ticks(2_097_152);
        let comp_floor = clock::DetClock::work_units_to_sub_ticks(65_536);
        let par_comp_cap = par.w_ref.saturating_mul(4).clamp(comp_floor, comp_ceil);
        suite::sibling_completion_cap_sub(
            &par.ctx.problems.kernel_model,
            heur::ExecutionStage::Root,
            global_metrics,
            &par.mip_policy.lp_bridge,
        )
        .min(par_comp_cap)
    } else {
        0
    };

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
    let has_incumbent = par.best_incumbent.is_some();
    let pool_len = par.pool_entries.len();
    let gap = classify_heur_gap(par.root_lb, par.best_incumbent, &par.mip_policy.heur.ledger);
    let par_pass = par.pass;
    let phase_cap = par.phase_cap;
    let w_ref = par.w_ref;
    let no_root_stage_cap = par.remaining_root_cap.is_none();
    let found_work_sub_ticks = global_clock.level_sub_ticks();

    let raw_res = par.execution.execute_epoch(
        exec::SolveId::new(1),
        par.cancel,
        move |wid| -> Result<Stage4WorkerOutput, search::SearchError> {
            let (rules, stage_budget) = stage4_worker_spec(Stage4WorkerSpecInput {
                wid,
                num_workers,
                has_incumbent,
                gap_status: gap,
                pool_len,
                pass: par_pass,
                phase_cap,
                w_ref,
            });
            let mut clk = clock::DetClock::new(wid, mip_policy.execution.family_weights());
            if stage_budget == 0 {
                return Ok(Stage4WorkerOutput {
                    worker: wid,
                    candidates: Vec::new(),
                    ledger: heur::HeuristicLedger::new(),
                    search_spent_sub_ticks: 0,
                    root_heur_sub_ticks: 0,
                    sub_mip_sub_ticks: 0,
                    heur_lp_sub_ticks: 0,
                    clock_delta: clk.take_delta(),
                });
            }
            let search_budget = stage_budget.max(1);
            let worker_comp = if no_root_stage_cap { comp_headroom } else { 0 };
            let unclipped_frame_cap = search_budget.saturating_add(worker_comp);
            let frame_cap = global_rem
                .map_or(unclipped_frame_cap, |rem| unclipped_frame_cap.min(rem))
                .max(1);

            let mut worker_suite = suite::HeurSuite::new(mip_policy.heur, mip_policy.lp_bridge);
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
            let t0 = clk.spent_sub_ticks();
            let mut frame = clk.push_frame_sub_ticks(frame_cap);
            let req = suite::SuiteStageRequest {
                stage: heur::ExecutionStage::Root,
                model: &ctx_arc.problems.kernel_model,
                active_slot: ctx_arc.objective.active_slot,
                relaxation: relaxed.as_ref(),
                structure: Some(&ctx_arc.problems.structure),
                gap,
                dual_stagnated: heur::DualStagnationState::Nominal,
                tree_nodes_explored: 0,
                metrics: &metrics_snap,
                stage_budget_sub_ticks: Some(search_budget),
                cancel: cancel_owned.as_ref(),
                selected_rules: Some(rules),
            };
            let cands = worker_suite.run_stage(req, frame.clock_mut())?;
            let _ = frame.finish();

            let spent = clk.spent_sub_ticks().saturating_sub(t0);
            let sw = worker_suite.last_stage_work();
            let sub_mip_sub_ticks = sw.sub_mip_sub_ticks.min(spent);
            let root_heur_sub_ticks = spent.saturating_sub(sub_mip_sub_ticks);
            let search_spent_sub_ticks = spent.min(search_budget);

            let mut verified = Vec::new();
            let mut local_bound = inc_bound.clone();
            for cand in cands {
                if let Some(rec) = node_tasks::incumbent_from_heur_candidate(
                    node_tasks::HeurEvalInput {
                        ctx: &ctx_arc,
                        mip_policy: &mip_policy,
                        incumbent_bound: local_bound.as_ref(),
                        held_limits: &exact_held,
                        found_at_node: 0,
                        found_work_sub_ticks,
                        cancel: cancel_owned.as_ref(),
                    },
                    cand,
                    &mut clk,
                ) {
                    if local_bound
                        .as_ref()
                        .is_none_or(|b| rec.point.objective < *b)
                    {
                        local_bound = Some(rec.point.objective.clone());
                    }
                    verified.push(rec);
                }
            }

            Ok(Stage4WorkerOutput {
                worker: wid,
                candidates: verified,
                ledger: worker_suite.ledger,
                search_spent_sub_ticks,
                root_heur_sub_ticks,
                sub_mip_sub_ticks,
                heur_lp_sub_ticks: sw.heur_lp_sub_ticks,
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

    let mut total_search_spent = 0_u64;
    let mut clk_deltas = Vec::with_capacity(sorted.len());
    for w in sorted {
        clk_deltas.push(w.clock_delta);
        total_search_spent = total_search_spent.saturating_add(w.search_spent_sub_ticks);
        global_metrics.record_phase(metrics::Phase::RootHeuristics, w.root_heur_sub_ticks);
        if w.sub_mip_sub_ticks > 0 {
            global_metrics.record_phase(metrics::Phase::SubMip, w.sub_mip_sub_ticks);
        }
        if w.heur_lp_sub_ticks > 0 {
            global_metrics.record_heur_lp(w.heur_lp_sub_ticks);
        }
        heur_ledger.merge_barrier_delta(&w.ledger);
        for rec in w.candidates {
            record_verified_incumbent(verified_pool, rec.clone());
            if let Some(crushed) = super::commit::crush_incumbent_for_pool(par.ctx, &rec) {
                suite_driver
                    .pool
                    .insert(&par.ctx.problems.kernel_model, crushed);
            }
            if is_better_incumbent(par.ctx, &rec, best_incumbent.as_ref()) {
                *best_incumbent = Some(rec);
            }
        }
    }
    global_clock.merge_deltas(clk_deltas);

    Ok(total_search_spent)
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

    use crate::{heur, policy, search};

    struct NoopObserver;

    impl search::SearchObserver for NoopObserver {
        fn on_event(&mut self, _event: &search::SearchEvent) {}
    }

    fn dummy_incumbent(obj: i64, n_cols: usize) -> search::IncumbentRecord {
        let rat = number::Rational::from(obj);
        search::IncumbentRecord {
            point: heur::PrimalCandidate {
                values: vec![number::Rational::zero(); n_cols],
                objective: rat.clone(),
                source: heur::CandidateSource::Rounding,
                slot: policy::HeuristicSlot::GLOBAL,
            },
            found_at_node: 0,
            found_work_sub_ticks: 0,
            rank_objectives: vec![rat],
        }
    }

    #[test]
    fn root_stage_cap_bounds_pre_cut_and_stage4_floors_continuously() {
        let one_tick = policy::DetBudget::from_ticks(1).sub_ticks();
        let four_ticks = policy::DetBudget::from_ticks(4).sub_ticks();
        let high_lp = clock::DetClock::work_units_to_sub_ticks(512_000);

        for cap in [one_tick / 2, one_tick, four_ticks] {
            let pre_cap = super::pre_cut_heur_cap_sub(high_lp, Some(cap));
            assert!(
                pre_cap <= cap.max(1),
                "pre_cut_cap {pre_cap} exceeded root_stage_cap {cap}"
            );

            for nnz in [16_usize, 512_usize, 16_384_usize] {
                let budgets = super::compute_stage4_budgets(high_lp, nnz, Some(cap), None);
                assert!(
                    budgets.base_phase_cap <= cap,
                    "base_phase_cap {} exceeded cap {cap} for nnz={nnz}",
                    budgets.base_phase_cap
                );
                assert!(
                    budgets.min_stage_floor <= cap,
                    "min_stage_floor {} exceeded cap {cap} for nnz={nnz}",
                    budgets.min_stage_floor
                );
            }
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
            .phase_sub_ticks(crate::kernel::metrics::Phase::RootHeuristics);
        let sub_mip_sub = out
            .metrics
            .phase_sub_ticks(crate::kernel::metrics::Phase::SubMip);
        assert_eq!(sub_mip_sub, 0, "minimal root_init must not launch sub-MIPs");
        assert!(
            root_heur_sub <= policy::DetBudget::from_ticks(2).sub_ticks(),
            "root_heur_sub {root_heur_sub} exceeded bounded root_init cap"
        );
    }

    #[test]
    fn compute_stage4_budgets_scales_smoothly_from_tiny_to_large_root_lp() {
        let wu = clock::DetClock::work_units_to_sub_ticks;

        let tiny = super::compute_stage4_budgets(wu(1_000), 40, None, Some(0.05));
        assert_eq!(
            tiny.base_phase_cap,
            wu(32_768),
            "tiny root LP should yield bounded Stage 4 base cap (got {})",
            tiny.base_phase_cap
        );
        assert_eq!(
            tiny.min_stage_floor,
            wu(4_096),
            "tiny root LP should keep non-starved Stage 4 floor (got {})",
            tiny.min_stage_floor
        );

        let large_nom = super::compute_stage4_budgets(wu(2_000_000), 50_000, None, Some(0.05));
        assert!(
            large_nom.base_phase_cap >= wu(3_145_728) && large_nom.base_phase_cap <= wu(8_388_608),
            "moderate gap large root LP should interpolate smoothly between 3.15M and 8.39M WU (got {})",
            large_nom.base_phase_cap
        );
        assert_eq!(large_nom.min_stage_floor, wu(16_384));

        // Verify zero discontinuity across historical 0.15 / 0.20 gap thresholds.
        let b_19 = super::compute_stage4_budgets(wu(3_000_000), 50_000, None, Some(0.19));
        let b_20 = super::compute_stage4_budgets(wu(3_000_000), 50_000, None, Some(0.20));
        let b_21 = super::compute_stage4_budgets(wu(3_000_000), 50_000, None, Some(0.21));
        assert!(b_19.base_phase_cap <= b_20.base_phase_cap);
        assert!(b_20.base_phase_cap <= b_21.base_phase_cap);

        let large_wide = super::compute_stage4_budgets(wu(3_000_000), 50_000, None, None);
        assert_eq!(
            large_wide.base_phase_cap,
            wu(8_388_608),
            "wide/no-incumbent large root LP should unlock 8_388_608 WU Stage 4 cap"
        );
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
        let mut cut_pool = crate::cuts::pool::CutPool::with_capacity(64);
        let mut fixings = crate::branch::reduced_costs::GlobalFixingTable::new();
        let mut global_clock = clock::GlobalClock::new(mip_policy.execution.family_weights());
        let mut global_metrics = crate::kernel::metrics::Metrics::new();
        let mut heur_ledger = heur::HeuristicLedger::new();
        let mut obs = NoopObserver;

        let out1 = super::run_root_stage(
            super::RootStageRequest {
                ctx: &ctx,
                mip_policy: &mip_policy,
                execution: &execution,
                carried_incumbent: None,
                exact_held: &[],
                warm_basis: None,
                is_restart: false,
                cancel: None,
                resume: None,
                prior_root_lp_sub_ticks: 0,
                cut_schedule: super::RootCutSchedule::DeferToNextSlice,
            },
            super::RootStageTargets {
                cut_pool: &mut cut_pool,
                fixings: &mut fixings,
                global_clock: &mut global_clock,
                global_metrics: &mut global_metrics,
                heur_ledger: &mut heur_ledger,
                observer: &mut obs,
            },
        )
        .expect("RootInit ok");
        let root_lp_after_init =
            global_metrics.phase_sub_ticks(crate::kernel::metrics::Phase::RootLp);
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
                warm_basis: None,
                is_restart: false,
                cancel: None,
                resume: Some(susp1),
                prior_root_lp_sub_ticks: root_lp_after_init,
                cut_schedule: super::RootCutSchedule::RunInStage3Resumable,
            },
            super::RootStageTargets {
                cut_pool: &mut cut_pool,
                fixings: &mut fixings,
                global_clock: &mut global_clock,
                global_metrics: &mut global_metrics,
                heur_ledger: &mut heur_ledger,
                observer: &mut obs,
            },
        )
        .expect("Resumed tight RootCuts ok");
        let root_lp_after_tight =
            global_metrics.phase_sub_ticks(crate::kernel::metrics::Phase::RootLp);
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
                warm_basis: None,
                is_restart: false,
                cancel: None,
                resume: Some(susp2),
                prior_root_lp_sub_ticks: root_lp_after_tight,
                cut_schedule: super::RootCutSchedule::RunInStage3Resumable,
            },
            super::RootStageTargets {
                cut_pool: &mut cut_pool,
                fixings: &mut fixings,
                global_clock: &mut global_clock,
                global_metrics: &mut global_metrics,
                heur_ledger: &mut heur_ledger,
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
            super::stage4_pass0_rules(true),
            &[
                heur::ledger::RuleFamily::Rounding,
                heur::ledger::RuleFamily::Shift,
                heur::ledger::RuleFamily::SetCover,
            ]
        );
        assert_eq!(
            super::stage4_pass0_rules(false),
            &[
                heur::ledger::RuleFamily::LockFixing,
                heur::ledger::RuleFamily::DepGraph,
                heur::ledger::RuleFamily::RapidClique,
                heur::ledger::RuleFamily::Shift,
                heur::ledger::RuleFamily::SetCover,
            ]
        );
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let w_ref = wu(1_048_576);
        let phase_cap = wu(10_000_000);
        assert_eq!(super::stage4_rens_cap(phase_cap, w_ref, false), w_ref / 4);
        assert_eq!(
            super::stage4_rens_cap(phase_cap, w_ref, true),
            wu(4_194_304)
        );
        assert_eq!(
            super::stage4_rens_cap(wu(2_000_000), w_ref, true),
            wu(1_000_000)
        );
    }

    #[test]
    fn stage4_worker_spec_sum_never_exceeds_phase_cap() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        for num_workers in [2_usize, 3, 4, 8] {
            for phase_cap in [wu(65_536), wu(500_000), wu(2_097_152), wu(12_000_000)] {
                for w_ref in [wu(32_768), wu(524_288), wu(2_097_152)] {
                    for pass in [
                        super::Stage4ParallelPass::Primary,
                        super::Stage4ParallelPass::Followup,
                    ] {
                        let mut sum = 0_u64;
                        for w in 0..num_workers {
                            let (rules, budget) =
                                super::stage4_worker_spec(super::Stage4WorkerSpecInput {
                                    wid: clock::WorkerId::new(u16::try_from(w).unwrap_or(0)),
                                    num_workers,
                                    has_incumbent: pass == super::Stage4ParallelPass::Followup,
                                    gap_status: heur::GapStatus::Nominal,
                                    pool_len: 2,
                                    pass,
                                    phase_cap,
                                    w_ref,
                                });
                            assert!(!rules.is_empty());
                            assert!(
                                budget
                                    <= (phase_cap / u64::try_from(num_workers).unwrap_or(1)).max(1)
                            );
                            sum = sum.saturating_add(budget);
                        }
                        assert!(
                            sum <= phase_cap,
                            "worker sum {sum} exceeded phase_cap {phase_cap} (w={num_workers}, w_ref={w_ref})"
                        );
                    }
                }
            }
        }

        // With 4 workers and no incumbent, Primary assigns single deep rules per worker.
        let expected_primary = [
            (
                0_u16,
                &[heur::ledger::RuleFamily::Dive(
                    heur::ledger::DiveArm::Fractional,
                )][..],
            ),
            (1_u16, &[heur::ledger::RuleFamily::FeasibilityJump][..]),
            (2_u16, &[heur::ledger::RuleFamily::FeasibilityPump][..]),
            (3_u16, &[heur::ledger::RuleFamily::Rens][..]),
        ];
        for (idx, exp_rules) in expected_primary {
            let (rules, budget) = super::stage4_worker_spec(super::Stage4WorkerSpecInput {
                wid: clock::WorkerId::new(idx),
                num_workers: 4,
                has_incumbent: false,
                gap_status: heur::GapStatus::NoIncumbent,
                pool_len: 0,
                pass: super::Stage4ParallelPass::Primary,
                phase_cap: wu(8_388_608),
                w_ref: wu(2_097_152),
            });
            assert_eq!(rules, exp_rules);
            assert!(budget >= wu(786_432));
        }

        // Followup swaps to RINS / CutoffJump / Linesearch / Crossover+DINS once pool populates.
        let (f0, _) = super::stage4_worker_spec(super::Stage4WorkerSpecInput {
            wid: clock::WorkerId::new(0),
            num_workers: 4,
            has_incumbent: true,
            gap_status: heur::GapStatus::Wide,
            pool_len: 2,
            pass: super::Stage4ParallelPass::Followup,
            phase_cap: wu(4_194_304),
            w_ref: wu(1_048_576),
        });
        let (f1, _) = super::stage4_worker_spec(super::Stage4WorkerSpecInput {
            wid: clock::WorkerId::new(1),
            num_workers: 4,
            has_incumbent: true,
            gap_status: heur::GapStatus::Wide,
            pool_len: 2,
            pass: super::Stage4ParallelPass::Followup,
            phase_cap: wu(4_194_304),
            w_ref: wu(1_048_576),
        });
        let (f3, _) = super::stage4_worker_spec(super::Stage4WorkerSpecInput {
            wid: clock::WorkerId::new(3),
            num_workers: 4,
            has_incumbent: true,
            gap_status: heur::GapStatus::Wide,
            pool_len: 2,
            pass: super::Stage4ParallelPass::Followup,
            phase_cap: wu(4_194_304),
            w_ref: wu(1_048_576),
        });
        assert_eq!(
            f0,
            &[
                heur::ledger::RuleFamily::Rins,
                heur::ledger::RuleFamily::Proximity
            ]
        );
        assert_eq!(f1, &[heur::ledger::RuleFamily::CutoffJump]);
        assert_eq!(
            f3,
            &[
                heur::ledger::RuleFamily::Crossover,
                heur::ledger::RuleFamily::Dins
            ]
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

        let mut cut_pool = crate::cuts::pool::CutPool::with_capacity(16);
        let mut fixings = crate::branch::reduced_costs::GlobalFixingTable::new();
        let mut global_clock = clock::GlobalClock::new(mip_policy.execution.family_weights());
        let mut global_metrics = crate::kernel::metrics::Metrics::new();
        let mut heur_ledger = heur::HeuristicLedger::new();
        let mut obs = NoopObserver;

        // First slice completes RootLp and hits WorkLimit inside Stage 4.
        let mut tight_pol = mip_policy;
        tight_pol.execution.work_limit = Some(policy::DetBudget::from_sub_ticks(1));
        let lowered = std::sync::Arc::new(
            crate::lp_bridge::direct::lower_kernel_model(&ctx.problems.kernel_model).unwrap(),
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
                should_restart_root: false,
                zero_root_flags: false,
                root_heur_spent: 0,
                stage4_completed_mask: 0,
                stage_used: 0,
                stage4_comp_used: 0,
                parallel_pass_done: false,
            },
            incumbent: None,
        });
        let out = super::run_root_stage(
            super::RootStageRequest {
                ctx: &ctx,
                mip_policy: &tight_pol,
                execution: &exec::Execution::Inline,
                carried_incumbent: None,
                exact_held: &[],
                warm_basis: None,
                is_restart: false,
                cancel: None,
                resume: Some(susp_in),
                prior_root_lp_sub_ticks: 0,
                cut_schedule: super::RootCutSchedule::RunInStage3Resumable,
            },
            super::RootStageTargets {
                cut_pool: &mut cut_pool,
                fixings: &mut fixings,
                global_clock: &mut global_clock,
                global_metrics: &mut global_metrics,
                heur_ledger: &mut heur_ledger,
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
        let min_lns =
            crate::heur::ledger::min_tree_lns_budget_sub_ticks(&policy::SubMipPolicy::default());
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
            crate::lp_bridge::direct::lower_kernel_model(&ctx.problems.kernel_model).unwrap(),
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

            let mut cut_pool = crate::cuts::pool::CutPool::with_capacity(16);
            let mut fixings = crate::branch::reduced_costs::GlobalFixingTable::new();
            let mut global_clock = clock::GlobalClock::new(mip_policy.execution.family_weights());
            let mut global_metrics = crate::kernel::metrics::Metrics::new();
            let mut heur_ledger = heur::HeuristicLedger::new();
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
                    should_restart_root: false,
                    zero_root_flags: false,
                    root_heur_spent: 0,
                    stage4_completed_mask: 0,
                    stage_used: 0,
                    stage4_comp_used: 0,
                    parallel_pass_done: false,
                },
                incumbent: None,
            });
            let outcome = super::run_root_stage(
                super::RootStageRequest {
                    ctx: &ctx,
                    mip_policy: &mip_policy,
                    execution: &execution,
                    carried_incumbent: None,
                    exact_held: &[],
                    warm_basis: None,
                    is_restart: false,
                    cancel: None,
                    resume: Some(susp_in),
                    prior_root_lp_sub_ticks: wu(50_000),
                    cut_schedule: super::RootCutSchedule::RunInStage3Resumable,
                },
                super::RootStageTargets {
                    cut_pool: &mut cut_pool,
                    fixings: &mut fixings,
                    global_clock: &mut global_clock,
                    global_metrics: &mut global_metrics,
                    heur_ledger: &mut heur_ledger,
                    observer: &mut obs,
                },
            )
            .expect("Stage 4 dispatch run ok");

            (
                outcome,
                global_clock.cumulative_sub_ticks(),
                global_metrics.phase_sub_ticks(crate::kernel::metrics::Phase::RootHeuristics),
                heur_ledger.global(),
            )
        };

        // L = 40,960 WU (< 2 * min_lns_sub) vs 2L = 81,920 WU must dispatch identically before L.
        let budget_l = wu(40_960);
        let (out_l, work_l, heur_l, ledger_l) = run_with_limit(budget_l);
        let (out_2l, work_2l, heur_2l, ledger_2l) = run_with_limit(budget_l.saturating_mul(2));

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
        assert_eq!(ledger_l, ledger_2l);
    }
}
