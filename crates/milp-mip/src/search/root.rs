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

/// Frontier handoff payload returned inside [`RootStageOutcome::ReadyForTree`].
pub(crate) struct RootReadyState {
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
    },
    /// Node 0 finished and prepared initial frontier node(s) cleanly for EpochTreeSearch.
    ReadyForTree(Box<RootReadyState>),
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
    let prob = &ctx.problems.problem;
    let orig_prob = &ctx.problems.original_problem;
    let km = &ctx.problems.kernel_model;
    let st = &ctx.problems.structure;
    let active_level = ctx.objective.active_level;

    if let clock::CheckOutcome::Stop(reason) =
        search::check_budget(mip_policy, global_clock, cancel)
    {
        return Ok(RootStageOutcome::Stopped {
            reason,
            best_dual_bound: None,
            incumbent: best_incumbent,
            root_reduced_costs: None,
        });
    }

    let remaining_cap = search::remaining_work_sub_ticks(mip_policy, global_clock);

    let mut before_lp_fixings: Vec<(problem::column::Id, bool, i64)> = Vec::new();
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
        before_lp_fixings = gate_out.implied_fixings;
        if gate_out.proved_infeasible {
            return Ok(RootStageOutcome::Infeasible);
        }
        if let Some(inc) = gate_out.best_candidate {
            let replace = best_incumbent
                .as_ref()
                .is_none_or(|old| inc.point.objective < old.point.objective);
            if replace {
                observer.on_event(&search::SearchEvent::IncumbentAccepted {
                    level: active_level,
                    objective: inc.point.objective.clone(),
                    source: inc.point.source,
                });
                best_incumbent = Some(inc);
            }
        }
    }

    if let clock::CheckOutcome::Stop(reason) =
        search::check_budget(mip_policy, global_clock, cancel)
    {
        return Ok(RootStageOutcome::Stopped {
            reason,
            best_dual_bound: None,
            incumbent: best_incumbent,
            root_reduced_costs: None,
        });
    }

    // Stage 2: Build Root LP session + run ParRoot portfolio.
    observer.on_event(&search::SearchEvent::StageEntered {
        stage: search::DriverStage::ParRoot,
        level: active_level,
    });
    let mut main_clk =
        clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
    let mut root_delta = metrics::MetricsDelta::new();
    let mut root_trail = trail::BranchTrail::from_model(km, ctx.objective.base_validity);
    for &(column, is_lower, value) in &before_lp_fixings {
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
    let mut node_allocator = store::NodeAllocator::new(0, 1);

    let lowered = direct::lower_kernel_model(km)?;
    let mut primary_lp = session::LpSession::from_lowered(Arc::new(lowered), mip_policy.lp_bridge);
    if ctx.objective.active_slot > 0 {
        primary_lp.activate_objective(ctx.objective.active_slot)?;
    }
    if let Some(bas) = warm_basis {
        let _ = primary_lp.load_basis(bas);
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
        mut root_basis,
        mut root_lb,
        mut root_rc_raw,
        should_restart_root,
    ) = match par_out {
        par_root::ParRootOutcome::Infeasible => return Ok(RootStageOutcome::Infeasible),
        par_root::ParRootOutcome::Unbounded { ray } => {
            return Ok(RootStageOutcome::Unbounded { ray });
        }
        par_root::ParRootOutcome::Stopped {
            reason,
            best_dual_bound,
            incumbent,
        } => {
            let merged_inc = merge_best_incumbent(best_incumbent, incumbent);
            return Ok(RootStageOutcome::Stopped {
                reason,
                best_dual_bound,
                incumbent: merged_inc,
                root_reduced_costs: None,
            });
        }
        par_root::ParRootOutcome::ContinueToCuts(cont) => {
            best_incumbent = merge_best_incumbent(best_incumbent, cont.incumbent);
            (
                cont.primals,
                cont.steering_primals,
                cont.basis,
                cont.safe_bound,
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
        let fracs =
            eval::collect_fractional_candidates(prob, &root_trail, prims, &empty_f64, &empty_u64);
        if fracs.is_empty() {
            let int_req = eval::IntegralNodeRequest {
                ctx,
                node: &root_node,
                lp_policy: mip_policy.lp_bridge,
                incumbent_bound: best_incumbent.as_ref().map(|i| &i.point.objective),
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
                    best_incumbent = merge_best_incumbent(best_incumbent, Some(inc));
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

    let warm_heur_basis = root_basis.clone();
    // Stage 3: Coordinated Root Cutting Planes.
    let mut cut_delta = metrics::MetricsDelta::new();
    let cuts_out = root_cuts::run_root_cut_loop(
        root_cuts::RootCutLoopRequest {
            ctx,
            mip_policy,
            initial_node: root_node,
            initial_primals: lp_primals.clone(),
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

    let (mut final_root_node, final_primals, zero_root_flags) = match cuts_out {
        root_cuts::RootCutLoopOutcome::Infeasible => return Ok(RootStageOutcome::Infeasible),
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
            return Ok(RootStageOutcome::Stopped {
                reason,
                best_dual_bound: best_dual_bound.or(root_lb),
                incumbent: best_incumbent,
                root_reduced_costs: build_safe_reduced_cost_table(
                    ctx,
                    root_rc_raw.as_ref(),
                    fixings,
                    &before_lp_fixings,
                ),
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

    let has_frac_lazy = orig_prob
        .families()
        .iter()
        .any(|f| f.capabilities() == space::lazy::Capabilities::Fractional);

    // Stage 4: Root Primal Heuristic Suite (focused deterministic passes avoiding 10-way starvation
    // while keeping tight work reserves and preserving wide-gap incumbents cleanly).
    if mip_policy.heur.enabled.is_on() {
        if let clock::CheckOutcome::Stop(reason) =
            search::check_budget(mip_policy, global_clock, cancel)
        {
            return Ok(RootStageOutcome::Stopped {
                reason,
                best_dual_bound: root_lb,
                incumbent: best_incumbent,
                root_reduced_costs: build_safe_reduced_cost_table(
                    ctx,
                    root_rc_raw.as_ref(),
                    fixings,
                    &before_lp_fixings,
                ),
            });
        }
        let mut suite_driver = suite::HeurSuite::new(mip_policy.heur, mip_policy.lp_bridge);
        suite_driver.set_warm_basis(warm_heur_basis);
        if let Some(ref inc) = best_incumbent
            && let Some(crushed) = super::commit::crush_incumbent_for_pool(ctx, inc)
        {
            suite_driver.pool.insert(km, crushed);
        }
        let relaxed_opt = final_primals
            .as_ref()
            .map(|prims| space::Relaxed::new(prims.clone()));
        let has_lp = relaxed_opt.is_some();
        let no_inc_rules: &[heur::ledger::RuleFamily] = if has_lp {
            &[
                heur::ledger::RuleFamily::Rounding,
                heur::ledger::RuleFamily::LockFixing,
                heur::ledger::RuleFamily::Shift,
                heur::ledger::RuleFamily::SetCover,
                heur::ledger::RuleFamily::Rens,
            ]
        } else {
            &[
                heur::ledger::RuleFamily::LockFixing,
                heur::ledger::RuleFamily::Shift,
                heur::ledger::RuleFamily::SetCover,
            ]
        };
        let inc_rules: &[heur::ledger::RuleFamily] = if has_lp {
            &[
                heur::ledger::RuleFamily::Rounding,
                heur::ledger::RuleFamily::Rins,
                heur::ledger::RuleFamily::Crossover,
                heur::ledger::RuleFamily::Rens,
                heur::ledger::RuleFamily::Shift,
                heur::ledger::RuleFamily::CutoffJump,
            ]
        } else {
            &[
                heur::ledger::RuleFamily::Shift,
                heur::ledger::RuleFamily::CutoffJump,
            ]
        };
        let jump_rule: &[heur::ledger::RuleFamily] = &[heur::ledger::RuleFamily::FeasibilityJump];
        let pump_rule: &[heur::ledger::RuleFamily] = &[heur::ledger::RuleFamily::FeasibilityPump];
        let dive_frac_rule: &[heur::ledger::RuleFamily] = &[heur::ledger::RuleFamily::Dive(
            heur::ledger::DiveArm::Fractional,
        )];
        let dive_rule: &[heur::ledger::RuleFamily] = &[heur::ledger::RuleFamily::Dive(
            heur::ledger::DiveArm::Linesearch,
        )];
        let dive_alt_rule: &[heur::ledger::RuleFamily] = &[heur::ledger::RuleFamily::Dive(
            heur::ledger::DiveArm::Coefficient,
        )];

        let rins_rule: &[heur::ledger::RuleFamily] = &[heur::ledger::RuleFamily::Rins];

        enum PassGate {
            Always,
            WideOrNoInc,
            OnlyNoInc,
            WideWithInc,
        }

        let initial_inc_obj = best_incumbent.as_ref().map(|i| i.point.objective.clone());
        let pass_plan: [(PassGate, bool, u64, &[heur::ledger::RuleFamily]); 7] = [
            (
                PassGate::Always,
                false,
                policy::DetBudget::from_ticks(if best_incumbent.is_none() { 256 } else { 160 })
                    .sub_ticks(),
                if best_incumbent.is_none() {
                    no_inc_rules
                } else {
                    inc_rules
                },
            ),
            (
                PassGate::WideWithInc,
                true,
                policy::DetBudget::from_ticks(96).sub_ticks(),
                rins_rule,
            ),
            (
                PassGate::OnlyNoInc,
                false,
                policy::DetBudget::from_ticks(384).sub_ticks(),
                jump_rule,
            ),
            (
                PassGate::Always,
                true,
                policy::DetBudget::from_ticks(if best_incumbent.is_none() { 256 } else { 96 })
                    .sub_ticks(),
                pump_rule,
            ),
            (
                PassGate::WideOrNoInc,
                true,
                policy::DetBudget::from_ticks(if best_incumbent.is_none() { 256 } else { 128 })
                    .sub_ticks(),
                dive_rule,
            ),
            (
                PassGate::OnlyNoInc,
                true,
                policy::DetBudget::from_ticks(256).sub_ticks(),
                dive_frac_rule,
            ),
            (
                PassGate::OnlyNoInc,
                true,
                policy::DetBudget::from_ticks(192).sub_ticks(),
                dive_alt_rule,
            ),
        ];

        let _ = &initial_inc_obj;
        for (pass_idx, (gate, needs_lp, base_default, selected_rules)) in
            pass_plan.into_iter().enumerate()
        {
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
            let wide_gap = is_wide_gap(root_lb.as_ref(), best_incumbent.as_ref());
            let gate_ok = match gate {
                PassGate::Always => true,
                PassGate::WideOrNoInc => wide_gap,
                PassGate::OnlyNoInc => best_incumbent.is_none(),
                PassGate::WideWithInc => {
                    pass_idx == 1
                        && wide_gap
                        && best_incumbent.as_ref().is_some_and(|inc| {
                            initial_inc_obj
                                .as_ref()
                                .is_none_or(|old| inc.point.objective < *old)
                        })
                }
            };
            if !gate_ok || (needs_lp && !has_lp) {
                continue;
            }
            if matches!(
                search::check_budget(mip_policy, global_clock, cancel),
                clock::CheckOutcome::Stop(_)
            ) {
                break;
            }
            let pass_stage_cap = mip_policy
                .search
                .budgets
                .root_stage_cap
                .map_or(base_default, policy::DetBudget::sub_ticks)
                .max(1);
            let rem_opt = search::remaining_work_sub_ticks(mip_policy, global_clock);
            if rem_opt == Some(0) {
                break;
            }
            let pass_cap = rem_opt.map_or(pass_stage_cap, |rem| pass_stage_cap.min(rem));
            let t_h = main_clk.spent_sub_ticks();
            let mut h_frame = main_clk.push_frame_sub_ticks(pass_cap);
            let gap = match &best_incumbent {
                Some(_) if !wide_gap => heur::GapStatus::Nominal,
                Some(_) => heur::GapStatus::Wide,
                None => heur::GapStatus::NoIncumbent,
            };
            let req = suite::SuiteStageRequest {
                stage: heur::ExecutionStage::Root,
                model: km,
                relaxation: relaxed_opt.as_ref(),
                structure: Some(st),
                gap,
                dual_stagnated: heur::DualStagnationState::Nominal,
                tree_nodes_explored: 0,
                metrics: global_metrics,
                stage_budget_sub_ticks: Some(pass_stage_cap),
                cancel,
                selected_rules: Some(selected_rules),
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

            for cand in cands {
                if let Some(rec) = node_tasks::incumbent_from_heur_candidate(
                    node_tasks::HeurEvalInput {
                        ctx,
                        mip_policy,
                        incumbent_bound: best_incumbent.as_ref().map(|b| &b.point.objective),
                        held_limits: &[],
                        found_at_node: 0,
                        found_work_sub_ticks: global_clock.level_sub_ticks(),
                        cancel,
                    },
                    cand,
                    &mut main_clk,
                ) {
                    let eval_clk = main_clk.take_delta();
                    global_clock.merge_deltas([eval_clk]);
                    let prev_best = best_incumbent.clone();
                    best_incumbent = merge_best_incumbent(prev_best, Some(rec));
                }
            }
        }
        heur_ledger.merge_barrier_delta(&suite_driver.ledger);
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

fn is_wide_gap(lb: Option<&number::Rational>, inc: Option<&search::IncumbentRecord>) -> bool {
    let Some(inc_rec) = inc else {
        return true;
    };
    let Some(lb_val) = lb else {
        return true;
    };
    let ub_f = inc_rec.point.objective.to_f64_lossy();
    let lb_f = lb_val.to_f64_lossy();
    if !ub_f.is_finite() || !lb_f.is_finite() {
        return true;
    }
    let scale = ub_f.abs().max(lb_f.abs()).max(1.0);

    (ub_f - lb_f) / scale > 0.15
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
