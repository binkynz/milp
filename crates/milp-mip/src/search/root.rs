//! Node 0 orchestration: BeforeLpGate, Root LP/ParRoot, RootCuts, RootHeuristics, and BranchHandoff.

use std::collections::BTreeMap;
use std::sync::Arc;

use milp_core::{clock, domain, exec, problem, proof, space};
use milp_exact::number;

use crate::branch::{eval, reduced_costs, state, store, trail};
use crate::cuts::pool;
use crate::heur::{self, suite};
use crate::kernel::metrics;
use crate::lp_bridge::{basis, direct, session, verify};
use crate::policy;
use crate::search;
use crate::search::{before_lp, node_tasks, par_root, root_cuts};

/// Sub-stage checkpoint captured when [`run_root_stage`] stops mid-Node 0.
pub(crate) enum RootResumePoint {
    /// Stopped after `BeforeLpGate` (or during `ParRoot`): skip `BeforeLpGate` and
    /// warm-start `ParRoot` from saved `lowered`, `root_basis`, and `root_lb`.
    ParRoot {
        before_lp_fixings: Vec<(problem::column::Id, bool, i64)>,
        lowered: Option<Arc<direct::LoweredModel>>,
        root_basis: Option<basis::BasisState>,
        root_lb: Option<number::Rational>,
    },
    /// Stopped during `RootCuts`: skip `BeforeLpGate`, `ParRoot`, and pre-cut check;
    /// warm-start `RootCuts` from saved LP state.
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
    },
    /// `RootCuts` completed; stopped entering Stage 4 heuristics.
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
    pub(crate) root_reduced_costs: Option<reduced_costs::SafeReducedCostTable>,
    pub(crate) should_restart_root: bool,
    pub(crate) zero_root_flags: bool,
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
    /// Checkpoint at [`RootResumePoint::RootCuts`] after Stage 2 when caller cuts are enabled.
    DeferToNextSlice,
}

/// Bundled immutable arguments invoking [`run_root_stage`].
pub(crate) struct RootStageRequest<'a> {
    pub(crate) ctx: &'a Arc<state::LevelContext>,
    pub(crate) mip_policy: &'a policy::MipPolicy,
    pub(crate) execution: &'a exec::Execution,
    pub(crate) carried_incumbent: Option<search::IncumbentRecord>,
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
        best_incumbent = merge_best_incumbent(best_incumbent.take(), r.incumbent);
        r.point
    });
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
        }) => {
            let mut sd = suite::HeurSuite::new(mip_policy.heur, mip_policy.lp_bridge);
            sd.set_lowered_model(Some(Arc::clone(&lowered)));
            let warm_b = root_basis.clone();
            sd.set_warm_basis(warm_b.clone());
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
                }) => {
                    root_heur_spent = prior_heur_spent;
                    let mut root_trail =
                        trail::BranchTrail::from_model(km, ctx.objective.base_validity);
                    apply_before_lp_fixings_to_trail(&mut root_trail, &before_lp_fixings);

                    let mut primary_lp = session::LpSession::from_lowered(
                        Arc::clone(&lowered),
                        mip_policy.lp_bridge,
                    );
                    if ctx.objective.active_slot > 0 {
                        primary_lp.activate_objective(ctx.objective.active_slot)?;
                    }
                    if let Some(ref bas) = root_basis {
                        let _ = primary_lp.load_basis_or_adapt(bas);
                    } else if let Some(bas) = warm_basis {
                        let _ = primary_lp.load_basis_or_adapt(bas);
                    }

                    let root_node_id = space::node::NodeId::new(0, 0);
                    let mut root_node = store::StoredNode::root(root_node_id, 0);
                    root_node.bound.lower = root_lb.clone();
                    root_node.payload.basis = root_basis.clone();

                    let mut sd = suite::HeurSuite::new(mip_policy.heur, mip_policy.lp_bridge);
                    sd.set_lowered_model(Some(Arc::clone(&lowered)));
                    sd.set_warm_basis(root_basis.clone());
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
                    )
                }
                par_or_fresh => {
                    let (before_lp_fixings, resumed_lowered, resumed_basis, resumed_lb) =
                        match par_or_fresh {
                            Some(RootResumePoint::ParRoot {
                                before_lp_fixings,
                                lowered,
                                root_basis,
                                root_lb,
                            }) => (before_lp_fixings, lowered, root_basis, root_lb),
                            _ => {
                                let remaining_cap =
                                    search::remaining_work_sub_ticks(mip_policy, global_clock);
                                let mut blf: Vec<(problem::column::Id, bool, i64)> = Vec::new();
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
                                            cancel,
                                        },
                                        global_clock,
                                    )?;
                                    global_metrics.merge_delta(&gate_out.delta);
                                    heur_ledger.merge_barrier_delta(&gate_out.suite_ledger);
                                    blf = gate_out.implied_fixings;
                                    if gate_out.proved_infeasible {
                                        return Ok(RootStageOutcome::Infeasible);
                                    }
                                    if let Some(inc) = gate_out.best_candidate {
                                        let replace = best_incumbent.as_ref().is_none_or(|old| {
                                            inc.point.objective < old.point.objective
                                        });
                                        if replace {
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
                                (blf, None, None, None)
                            }
                        };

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
                    global_metrics.merge_delta(&root_delta);

                    let (
                        lp_primals,
                        steering_primals,
                        root_basis,
                        root_lb,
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
                            let merged_inc = merge_best_incumbent(best_incumbent, incumbent);
                            let merged_lb = merge_best_bound(resumed_lb, best_dual_bound);
                            let partial_basis = primary_lp
                                .capture_basis(mip_policy.search.lex_hold.carry_warm_basis);
                            let suspended = Some(Box::new(SuspendedRootStage {
                                point: RootResumePoint::ParRoot {
                                    before_lp_fixings,
                                    lowered: Some(lowered),
                                    root_basis: Some(partial_basis),
                                    root_lb: merged_lb.clone(),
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
                            best_incumbent = merge_best_incumbent(best_incumbent, cont.incumbent);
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

                    let root_node_id = space::node::NodeId::new(0, 0);
                    let mut root_node = store::StoredNode::root(root_node_id, 0);
                    root_node.bound.lower = root_lb.clone();
                    root_node.payload.basis = root_basis.clone();

                    let empty_f64: BTreeMap<problem::column::Id, f64> = BTreeMap::new();
                    let empty_u64: BTreeMap<problem::column::Id, u64> = BTreeMap::new();
                    let cancel_atomic = cancel.map(clock::CancelToken::as_atomic);
                    let held_rats: Vec<number::Rational> = Vec::new();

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
                                held_limits: &held_rats,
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
                                    observer.on_event(&search::SearchEvent::IncumbentAccepted {
                                        level: active_level,
                                        objective: obj_rat,
                                        source: inc.point.source,
                                    });
                                    best_incumbent =
                                        merge_best_incumbent(best_incumbent, Some(inc));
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
                    // root cut loops consume the budget (also re-runs when a carried/pre-LP incumbent is weak).
                    if mip_policy.heur.enabled.is_on()
                        && (best_incumbent.is_none()
                            || is_wide_gap(root_lb.as_ref(), best_incumbent.as_ref()))
                        && let Some(prims) = lp_primals.as_deref().or(steering_primals.as_deref())
                        && !matches!(
                            search::check_budget(mip_policy, global_clock, cancel),
                            clock::CheckOutcome::Stop(_)
                        )
                    {
                        let root_lp_sub = prior_root_lp_sub_ticks
                            .saturating_add(global_metrics.phase_sub_ticks(metrics::Phase::RootLp));
                        let pre_cut_cap = pre_cut_heur_cap_sub(root_lp_sub, root_stage_cap_sub);
                        let fast_rules: &[heur::ledger::RuleFamily] = if best_incumbent.is_none() {
                            &[
                                heur::ledger::RuleFamily::Rounding,
                                heur::ledger::RuleFamily::LockFixing,
                                heur::ledger::RuleFamily::Shift,
                            ]
                        } else {
                            &[
                                heur::ledger::RuleFamily::Rounding,
                                heur::ledger::RuleFamily::Shift,
                            ]
                        };
                        let relaxed_pre = space::Relaxed::new(prims.to_vec());
                        let pre_gap = classify_heur_gap(root_lb.as_ref(), best_incumbent.as_ref());
                        let (_, spent) = run_root_heur_pass(
                            &RootHeurPassContext {
                                ctx,
                                mip_policy,
                                km,
                                st,
                                relaxation: Some(&relaxed_pre),
                                gap: pre_gap,
                                pass_cap: pre_cut_cap,
                                selected_rules: fast_rules,
                                cancel,
                            },
                            (
                                &mut suite_driver,
                                &mut best_incumbent,
                                &mut root_node.bound.lower,
                            ),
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
            let cuts_out = root_cuts::run_root_cut_loop(
                root_cuts::RootCutLoopRequest {
                    ctx,
                    mip_policy,
                    initial_node: root_node,
                    initial_primals: initial_cut_primals,
                    initial_incumbent: best_incumbent.as_ref(),
                    is_restart,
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
                } => {
                    let merged_lb = merge_best_bound(root_lb, best_dual_bound);
                    let cut_basis =
                        primary_lp.capture_basis(mip_policy.search.lex_hold.carry_warm_basis);
                    let updated_primals = primary_lp.primal_iterate().or(lp_primals);
                    if let Some(rc) = primary_lp.take_reduced_costs() {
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
                    (
                        branch_ready.root_node,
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
    // Skip heavy Stage 4 heuristic loops during minimal RootInit once an LP relaxation + cheap
    // rounding point exist, or when root_stage_cap has been exhausted.
    if mip_policy.heur.enabled.is_on()
        && !(is_minimal_root_init && has_lp && best_incumbent.is_some())
        && remaining_root_cap != Some(0)
    {
        if let clock::CheckOutcome::Stop(reason) =
            search::check_budget(mip_policy, global_clock, cancel)
        {
            heur_ledger.merge_barrier_delta(&suite_driver.ledger);
            let rc_table = build_safe_reduced_cost_table(
                ctx,
                root_rc_raw.as_ref(),
                fixings,
                &before_lp_fixings,
            );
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
        suite_driver.set_warm_basis(root_basis.clone().or(warm_heur_basis));
        if let Some(ref inc) = best_incumbent
            && let Some(crushed) = super::commit::crush_incumbent_for_pool(ctx, inc)
        {
            suite_driver.pool.insert(km, crushed);
        }

        let root_lp_sub = prior_root_lp_sub_ticks
            .saturating_add(global_metrics.phase_sub_ticks(metrics::Phase::RootLp));
        let budgets = compute_stage4_budgets(root_lp_sub, km.total_nnz(), remaining_root_cap);
        let fast_constructive_rules: &[heur::ledger::RuleFamily] = if has_lp {
            &[
                heur::ledger::RuleFamily::Rounding,
                heur::ledger::RuleFamily::LockFixing,
                heur::ledger::RuleFamily::Shift,
                heur::ledger::RuleFamily::SetCover,
            ]
        } else {
            &[
                heur::ledger::RuleFamily::LockFixing,
                heur::ledger::RuleFamily::Shift,
                heur::ledger::RuleFamily::SetCover,
            ]
        };
        let jump_rule: &[heur::ledger::RuleFamily] = &[heur::ledger::RuleFamily::FeasibilityJump];
        let cutoff_jump_rule: &[heur::ledger::RuleFamily] = &[heur::ledger::RuleFamily::CutoffJump];
        let pump_rule: &[heur::ledger::RuleFamily] = &[heur::ledger::RuleFamily::FeasibilityPump];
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
        let rins_rule: &[heur::ledger::RuleFamily] = &[heur::ledger::RuleFamily::Rins];
        let crossover_dins_rules: &[heur::ledger::RuleFamily] = &[
            heur::ledger::RuleFamily::Crossover,
            heur::ledger::RuleFamily::Dins,
        ];
        let dins_rule: &[heur::ledger::RuleFamily] = &[heur::ledger::RuleFamily::Dins];

        let mut run_stage4_pass = |pass_cap_raw: u64,
                                   selected_rules: &[heur::ledger::RuleFamily],
                                   suite_ref: &mut suite::HeurSuite,
                                   best_inc_mut: &mut Option<search::IncumbentRecord>|
         -> Result<(bool, u64), search::SearchError> {
            let cap = remaining_root_cap
                .map_or(pass_cap_raw, |c| pass_cap_raw.min(c.max(1)))
                .max(1);
            let gap = classify_heur_gap(root_lb.as_ref(), best_inc_mut.as_ref());
            run_root_heur_pass(
                &RootHeurPassContext {
                    ctx,
                    mip_policy,
                    km,
                    st,
                    relaxation: relaxed_opt.as_ref(),
                    gap,
                    pass_cap: cap,
                    selected_rules,
                    cancel,
                },
                (suite_ref, best_inc_mut, &root_lb),
                (global_clock, global_metrics, &mut main_clk),
            )
        };

        let lns_cap = mip_policy.heur.submip.submip_work_cap.sub_ticks();
        let one_m = clock::DetClock::work_units_to_sub_ticks(1_048_576);
        let mut stage_used = 0_u64;

        // Smooth continuous gap-scaled Stage 4 pass schedule (no discontinuous gap cliffs):
        // (pass_id, needs_lp, weight_pct, max_cap_opt)
        let stage4_passes: [(u8, bool, u64, u64); 7] = [
            (
                0,
                false,
                12,
                clock::DetClock::work_units_to_sub_ticks(262_144),
            ),
            (1, true, 26, lns_cap),
            (
                2,
                false,
                14,
                clock::DetClock::work_units_to_sub_ticks(524_288),
            ),
            (3, true, 14, one_m),
            (4, true, 14, one_m),
            (5, true, 10, one_m),
            (6, true, 10, lns_cap),
        ];

        for (pass_id, needs_lp, weight_pct, max_cap) in stage4_passes {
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
                continue;
            }
            let rel_gap = rel_gap_ratio(root_lb.as_ref(), best_incumbent.as_ref());
            if rel_gap.is_some_and(|g| g < 0.01) && pass_id > 0 {
                continue;
            }
            let gap_scale = smooth_gap_scale(root_lb.as_ref(), best_incumbent.as_ref());
            let scaled_min_floor =
                ((budgets.min_stage_floor as f64) * (gap_scale / 0.20).min(1.0)).round() as u64;
            let raw_phase_cap = (((budgets.base_phase_cap as f64) * gap_scale).round() as u64)
                .max(scaled_min_floor);
            let phase_cap = remaining_root_cap.map_or(raw_phase_cap, |c| raw_phase_cap.min(c));
            let rem_phase = phase_cap.saturating_sub(stage_used);
            if rem_phase == 0 {
                break;
            }

            let selected_rules: Option<&[heur::ledger::RuleFamily]> = match pass_id {
                0 => Some(fast_constructive_rules),
                1 => Some(if best_incumbent.is_some() {
                    rins_rule
                } else {
                    rens_rule
                }),
                2 => Some(if best_incumbent.is_some() {
                    cutoff_jump_rule
                } else {
                    jump_rule
                }),
                3 => Some(dive_frac_rule),
                4 => Some(pump_rule),
                5 => Some(if best_incumbent.is_some() {
                    dive_line_rule
                } else {
                    dive_coeff_rule
                }),
                _ => {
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
                continue;
            };
            let raw_share = (phase_cap.saturating_mul(weight_pct) / 100)
                .min(max_cap)
                .min(rem_phase)
                .max(1);
            let (_, spent) =
                run_stage4_pass(raw_share, rules, &mut suite_driver, &mut best_incumbent)?;
            stage_used = stage_used.saturating_add(spent);
        }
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

    Ok(RootStageOutcome::ReadyForTree(Box::new(RootReadyState {
        lowered,
        frontier,
        root_basis,
        root_primals: final_primals,
        best_dual_bound: root_lb,
        incumbent: best_incumbent,
        root_reduced_costs: safe_rc_table,
        should_restart_root: should_restart_root && cut_pool.is_empty(),
        zero_root_flags,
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
    gap: heur::GapStatus,
    pass_cap: u64,
    selected_rules: &'a [heur::ledger::RuleFamily],
    cancel: Option<&'a clock::CancelToken>,
}

fn run_root_heur_pass(
    pass: &RootHeurPassContext<'_>,
    targets: (
        &mut suite::HeurSuite,
        &mut Option<search::IncumbentRecord>,
        &Option<number::Rational>,
    ),
    accounting: (
        &mut clock::GlobalClock,
        &mut metrics::Metrics,
        &mut clock::DetClock,
    ),
) -> Result<(bool, u64), search::SearchError> {
    let (suite_driver, best_incumbent, _) = targets;
    let (global_clock, global_metrics, main_clk) = accounting;
    if matches!(
        search::check_budget(pass.mip_policy, global_clock, pass.cancel),
        clock::CheckOutcome::Stop(_)
    ) {
        return Ok((false, 0));
    }
    let Some(frame_cap) = search::remaining_work_sub_ticks(pass.mip_policy, global_clock)
        .map_or(Some(pass.pass_cap), |rem| {
            (rem > 0).then(|| pass.pass_cap.min(rem))
        })
    else {
        return Ok((false, 0));
    };
    let t_h = main_clk.spent_sub_ticks();
    let mut h_frame = main_clk.push_frame_sub_ticks(frame_cap.max(1));
    let req = suite::SuiteStageRequest {
        stage: heur::ExecutionStage::Root,
        model: pass.km,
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
    let cands = suite_driver.run_stage(req, h_frame.clock_mut())?;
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
                held_limits: &[],
                found_at_node: 0,
                found_work_sub_ticks: global_clock.level_sub_ticks(),
                cancel: pass.cancel,
            },
            cand,
            main_clk,
        ) {
            let eval_clk = main_clk.take_delta();
            global_clock.merge_deltas([eval_clk]);
            let better = best_incumbent
                .as_ref()
                .is_none_or(|old| rec.point.objective < old.point.objective);
            if better {
                improved = true;
                *best_incumbent = Some(rec);
            }
        }
    }

    let total_spent = main_clk.spent_sub_ticks().saturating_sub(t_h);

    Ok((improved, total_spent))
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
) -> heur::GapStatus {
    match inc {
        None => heur::GapStatus::NoIncumbent,
        Some(_) if !is_wide_gap(lb, inc) => heur::GapStatus::Nominal,
        Some(_) => heur::GapStatus::Wide,
    }
}

fn is_wide_gap(lb: Option<&number::Rational>, inc: Option<&search::IncumbentRecord>) -> bool {
    rel_gap_ratio(lb, inc).is_none_or(|g| g > 0.15)
}

fn smooth_gap_scale(lb: Option<&number::Rational>, inc: Option<&search::IncumbentRecord>) -> f64 {
    match rel_gap_ratio(lb, inc) {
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
}

fn compute_stage4_budgets(
    root_lp_sub: u64,
    total_nnz: usize,
    remaining_root_cap: Option<u64>,
) -> Stage4Budgets {
    let nnz_u64 = u64::try_from(total_nnz.max(1)).unwrap_or(u64::MAX);
    let w_ref_floor = clock::DetClock::work_units_to_sub_ticks(16_384);
    let w_ref_ceil = clock::DetClock::work_units_to_sub_ticks(2_097_152);
    let eff_w_ref_floor = remaining_root_cap.map_or(w_ref_floor, |cap| w_ref_floor.min(cap));
    let eff_w_ref_ceil = remaining_root_cap.map_or(w_ref_ceil, |cap| w_ref_ceil.min(cap));
    let w_ref = root_lp_sub
        .max(clock::DetClock::work_units_to_sub_ticks(
            nnz_u64.saturating_mul(8),
        ))
        .clamp(eff_w_ref_floor, eff_w_ref_ceil);

    let base_floor = clock::DetClock::work_units_to_sub_ticks(32_768);
    let base_ceil = clock::DetClock::work_units_to_sub_ticks(6_291_456);
    let eff_base_floor = remaining_root_cap.map_or(base_floor, |cap| base_floor.min(cap));
    let eff_base_ceil = remaining_root_cap.map_or(base_ceil, |cap| base_ceil.min(cap));
    let base_phase_cap = w_ref.saturating_mul(4).clamp(eff_base_floor, eff_base_ceil);

    let raw_min_floor = clock::DetClock::work_units_to_sub_ticks(16_384);
    let min_stage_floor = remaining_root_cap.map_or(raw_min_floor, |cap| raw_min_floor.min(cap));

    Stage4Budgets {
        base_phase_cap,
        min_stage_floor,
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

fn merge_best_incumbent(
    a: Option<search::IncumbentRecord>,
    b: Option<search::IncumbentRecord>,
) -> Option<search::IncumbentRecord> {
    match (a, b) {
        (None, None) => None,
        (Some(x), None) | (None, Some(x)) => Some(x),
        (Some(x), Some(y)) => {
            if y.point.objective < x.point.objective {
                Some(y)
            } else {
                Some(x)
            }
        }
    }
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
                let budgets = super::compute_stage4_budgets(high_lp, nnz, Some(cap));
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

    fn build_cond_card_cover_level0_problem(
        items: usize,
        groups: usize,
        k_cap: usize,
        perm_idx: u64,
    ) -> milp_core::problem::Problem {
        let mut rng = clock::DeterministicRng::new(
            0x636f_6e64_6361_7264_u64 ^ (items as u64),
            0,
            0,
            clock::WorkerId::MAIN,
        );
        let mut group_order: Vec<usize> = (0..groups).collect();
        for i in (1..group_order.len()).rev() {
            let j =
                usize::try_from(rng.next_bounded(u64::try_from(i + 1).unwrap_or(1))).unwrap_or(0);
            group_order.swap(i, j);
        }
        let mut planted_slot = vec![None; groups];
        for (slot, &g) in group_order.iter().take(k_cap).enumerate() {
            if let Some(dst) = planted_slot.get_mut(g) {
                *dst = Some(slot);
            }
        }

        let miss_lo = (items * 10 / 100).max(2);
        let miss_hi = (items * 15 / 100).max(miss_lo);
        let mut group_covers: Vec<Vec<usize>> = Vec::with_capacity(groups);
        for slot_opt in planted_slot {
            let span = miss_hi.saturating_sub(miss_lo).saturating_add(1);
            let miss_count = miss_lo
                + usize::try_from(rng.next_bounded(u64::try_from(span).unwrap_or(1))).unwrap_or(0);
            let mut missed = vec![false; items];
            let mut missed_cnt = 0_usize;
            let mut candidates: Vec<usize> = match slot_opt {
                Some(slot) => {
                    if k_cap == 3 {
                        for other_slot in 0..k_cap {
                            if other_slot != slot
                                && let Some(flag) = missed.get_mut(other_slot)
                                && !*flag
                            {
                                *flag = true;
                                missed_cnt = missed_cnt.saturating_add(1);
                            }
                        }
                    }
                    (0..items)
                        .filter(|&p| p % k_cap != slot && !missed.get(p).copied().unwrap_or(false))
                        .collect()
                }
                None => (0..items).collect(),
            };
            for i in (1..candidates.len()).rev() {
                let j = usize::try_from(rng.next_bounded(u64::try_from(i + 1).unwrap_or(1)))
                    .unwrap_or(0);
                candidates.swap(i, j);
            }
            for p in candidates {
                if missed_cnt >= miss_count {
                    break;
                }
                if let Some(flag) = missed.get_mut(p)
                    && !*flag
                {
                    *flag = true;
                    missed_cnt = missed_cnt.saturating_add(1);
                }
            }
            let covered: Vec<usize> = (0..items)
                .filter(|&p| !missed.get(p).copied().unwrap_or(false))
                .collect();
            group_covers.push(covered);
        }

        let mut x_specs = Vec::new();
        for (g, cov) in group_covers.iter().enumerate() {
            for &p in cov {
                x_specs.push((g, p));
            }
        }
        let n_base = groups + 4;
        let total = n_base + x_specs.len();
        let mut col_order: Vec<usize> = (0..total).collect();
        if perm_idx > 0 {
            let mut p_rng = clock::DeterministicRng::new(
                0x9e37_79b9_7f4a_7c15_u64.wrapping_mul(perm_idx) ^ (items as u64),
                0,
                0,
                clock::WorkerId::MAIN,
            );
            for i in (1..col_order.len()).rev() {
                let j = usize::try_from(p_rng.next_bounded(u64::try_from(i + 1).unwrap_or(1)))
                    .unwrap_or(0);
                col_order.swap(i, j);
            }
        }

        let mut mb = builder::Builder::new();
        let mut log_to_col = vec![milp_core::problem::column::Id::new(0); total];
        for &log_idx in &col_order {
            let cid = if log_idx == groups + 2 {
                mb.add_integer(0, i64::try_from(groups.saturating_sub(1)).unwrap_or(1))
                    .unwrap()
            } else if log_idx == groups + 3 {
                mb.add_integer(0, i64::try_from(items.saturating_mul(24)).unwrap_or(100))
                    .unwrap()
            } else {
                mb.add_binary().unwrap()
            };
            if let Some(slot) = log_to_col.get_mut(log_idx) {
                *slot = cid;
            }
        }

        let u_cols: Vec<_> = (0..groups)
            .filter_map(|g| log_to_col.get(g).copied())
            .collect();
        let v_col = log_to_col.get(groups).copied().unwrap();
        let v_off_col = log_to_col.get(groups + 1).copied().unwrap();
        let excess_col = log_to_col.get(groups + 2).copied().unwrap();
        let t_max_col = log_to_col.get(groups + 3).copied().unwrap();
        let tag = milp_core::problem::constraint::Tag::new(0);
        let origin = milp_core::problem::constraint::Origin::Model(tag);

        let mut rows: Vec<(Vec<(milp_core::problem::column::Id, i64)>, domain::Range)> = Vec::new();
        rows.push((vec![(v_col, 1), (v_off_col, 1)], domain::Range::Equal(1)));
        let mut excess_terms: Vec<_> = u_cols.iter().map(|&u| (u, 1)).collect();
        excess_terms.push((excess_col, -1));
        rows.push((excess_terms, domain::Range::AtMost(1)));
        rows.push((
            u_cols.iter().map(|&u| (u, 1)).collect(),
            domain::Range::AtMost(i64::try_from(k_cap).unwrap_or(2)),
        ));

        let mut item_rows: Vec<Vec<(milp_core::problem::column::Id, i64)>> =
            vec![Vec::new(); items];
        let mut epi_rows: Vec<Vec<(milp_core::problem::column::Id, i64)>> =
            vec![vec![(t_max_col, -1)]; groups];
        for (x_idx, &(g, p)) in x_specs.iter().enumerate() {
            let x_col = log_to_col.get(n_base + x_idx).copied().unwrap();
            let u_g = u_cols.get(g).copied().unwrap();
            rows.push((vec![(x_col, 1), (u_g, -1)], domain::Range::AtMost(0)));
            if let Some(ir) = item_rows.get_mut(p) {
                ir.push((x_col, 1));
            }
            if let Some(er) = epi_rows.get_mut(g) {
                let dur = i64::try_from(((g * 7 + p * 11) % 21) + 4).unwrap_or(5);
                er.push((x_col, dur));
            }
        }
        for er in epi_rows {
            rows.push((er, domain::Range::AtMost(0)));
        }
        for ir in item_rows {
            rows.push((ir, domain::Range::Equal(1)));
        }

        if perm_idx > 0 {
            let mut r_rng = clock::DeterministicRng::new(
                0x517c_c1b7_2722_0a95_u64.wrapping_mul(perm_idx) ^ (groups as u64),
                0,
                0,
                clock::WorkerId::MAIN,
            );
            for i in (1..rows.len()).rev() {
                let j = usize::try_from(r_rng.next_bounded(u64::try_from(i + 1).unwrap_or(1)))
                    .unwrap_or(0);
                rows.swap(i, j);
            }
        }

        for (terms, range) in rows {
            mb.add_linear_domain(terms, range, origin).unwrap();
        }
        mb.add_indicator(
            v_off_col,
            milp_core::problem::constraint::ActiveOn::One,
            milp_core::problem::constraint::IndicatorMode::If,
            vec![(excess_col, 1)],
            milp_core::problem::scalar::LinearRange::le(0),
            origin,
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(v_col, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        mb.build().unwrap()
    }

    #[test]
    fn before_lp_gate_finds_cond_card_cover_feasibility_across_permutations() {
        let mip_policy = policy::MipPolicy::default();
        for &(items, groups, k_cap) in &[(60_usize, 25_usize, 2_usize), (100, 30, 3)] {
            for perm_idx in [0_u64, 1, 2] {
                let prob = build_cond_card_cover_level0_problem(items, groups, k_cap, perm_idx);
                let mut pre_clk = clock::DetClock::new(
                    clock::WorkerId::MAIN,
                    mip_policy.execution.family_weights(),
                );
                let mut g_clk = clock::GlobalClock::new(mip_policy.execution.family_weights());
                let (pre_out, _) = crate::search::restart::run_bounded_presolve(
                    &prob,
                    mip_policy.presolve,
                    milp_core::space::Acceptance::Every,
                    &mip_policy,
                    (&mut g_clk, &mut pre_clk),
                    None,
                )
                .expect("presolve ok");
                let prob_arc = std::sync::Arc::new(prob);
                let ctx = match pre_out {
                    crate::presolve::record::Outcome::Reduced(red) => std::sync::Arc::new(
                        crate::search::restart::build_level_ctx(
                            std::sync::Arc::new(red.problem),
                            prob_arc,
                            red.postsolve,
                            red.structure,
                            0,
                        )
                        .expect("ctx"),
                    ),
                    crate::presolve::record::Outcome::Unchanged {
                        postsolve,
                        structure,
                        ..
                    } => std::sync::Arc::new(
                        crate::search::restart::build_level_ctx(
                            std::sync::Arc::clone(&prob_arc),
                            prob_arc,
                            *postsolve,
                            *structure,
                            0,
                        )
                        .expect("ctx"),
                    ),
                    other => panic!("unexpected presolve outcome: {other:?}"),
                };

                let gate_decision = super::before_lp::BeforeLpGate::decide(
                    &mip_policy.search.before_lp_gate,
                    &ctx.problems.kernel_model,
                    false,
                    1,
                    None,
                );
                let gate_out = super::before_lp::BeforeLpGate::execute(
                    super::before_lp::BeforeLpExecRequest {
                        ctx: &ctx,
                        mip_policy: &mip_policy,
                        execution: &exec::Execution::Inline,
                        decision: gate_decision,
                        cancel: None,
                    },
                    &mut g_clk,
                )
                .expect("gate ok");
                assert!(
                    gate_out.best_candidate.is_some(),
                    "BeforeLpGate (Inline) missed feasibility on ({items}x{groups}, K={k_cap}, perm={perm_idx})"
                );

                let pool_cfg =
                    exec::ThreadPoolConfig::new(exec::WorkerCount::new(4).expect("4 workers"));
                let pool = exec::ThreadPool::new(pool_cfg).expect("pool");
                let pool_exec = exec::Execution::Pool {
                    pool,
                    workers: exec::WorkerCount::new(4).expect("4 workers"),
                };
                let mut g_clk_pool = clock::GlobalClock::new(mip_policy.execution.family_weights());
                let gate_dec_pool = super::before_lp::BeforeLpGate::decide(
                    &mip_policy.search.before_lp_gate,
                    &ctx.problems.kernel_model,
                    false,
                    4,
                    None,
                );
                let gate_out_pool = super::before_lp::BeforeLpGate::execute(
                    super::before_lp::BeforeLpExecRequest {
                        ctx: &ctx,
                        mip_policy: &mip_policy,
                        execution: &pool_exec,
                        decision: gate_dec_pool,
                        cancel: None,
                    },
                    &mut g_clk_pool,
                )
                .expect("pool gate ok");
                assert!(
                    gate_out_pool.best_candidate.is_some(),
                    "BeforeLpGate (Pool 4w) missed feasibility on ({items}x{groups}, K={k_cap}, perm={perm_idx})"
                );
            }
        }
    }
}
