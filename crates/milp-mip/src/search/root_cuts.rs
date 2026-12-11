//! Coordinated Node 0 cutting-plane loop with regime-aware tail-off and safe deferred purge.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::{clock, problem, row_origin, space};
use milp_exact::number;

use crate::branch::{candidate_lazy, eval, reduced_costs, state, store, trail};
use crate::cuts::{gomory, pool, round, scheduler, separate, settings};
use crate::kernel::metrics;
use crate::lp_bridge::{basis, session, verify};
use crate::policy;
use crate::search;
use crate::search::node_tasks;

/// Bundled request parameters entering [`run_root_cut_loop`].
pub(crate) struct RootCutLoopRequest<'a> {
    pub(crate) ctx: &'a state::LevelContext,
    pub(crate) mip_policy: &'a policy::MipPolicy,
    pub(crate) initial_node: store::StoredNode,
    pub(crate) initial_primals: Option<Vec<f64>>,
    pub(crate) initial_incumbent: Option<&'a search::IncumbentRecord>,
    pub(crate) is_restart: bool,
    pub(crate) cancel: Option<&'a clock::CancelToken>,
}

/// Mutable targets updated during [`run_root_cut_loop`].
pub(crate) struct RootCutLoopTargets<'a> {
    pub(crate) lp: &'a mut session::LpSession,
    pub(crate) root_trail: &'a mut trail::BranchTrail,
    pub(crate) cut_pool: &'a mut pool::CutPool,
    pub(crate) fixings: &'a mut reduced_costs::GlobalFixingTable,
    pub(crate) global_clock: &'a mut clock::GlobalClock,
    pub(crate) det_clock: &'a mut clock::DetClock,
    pub(crate) delta: &'a mut metrics::MetricsDelta,
    pub(crate) node_allocator: &'a mut store::NodeAllocator,
}

/// Frontier handoff payload returned inside [`RootCutLoopOutcome::ReadyForBranch`].
pub(crate) struct BranchReadyState {
    pub(crate) root_node: store::StoredNode,
    pub(crate) primals: Option<Vec<f64>>,
    pub(crate) basis: Option<basis::BasisState>,
    pub(crate) reduced_costs: Option<verify::RawReducedCostBundle>,
    pub(crate) cuts_applied: usize,
    pub(crate) zero_root_flags_on_branch_entry: bool,
}

/// Status returned by [`run_root_cut_loop`] upon stopping or proving root closure.
pub(crate) enum RootCutLoopOutcome {
    /// Cut rounds finished and root relaxation remains fractional or unsettled for branching.
    ReadyForBranch(Box<BranchReadyState>),
    /// Root cuts + LP proved relaxation infeasibility.
    Infeasible,
    /// Root relaxation yielded a verified integral optimal solution with zero optimality gap.
    Optimal {
        incumbent: search::IncumbentRecord,
        dual_bound: number::Rational,
        reduced_costs: Option<Box<verify::RawReducedCostBundle>>,
    },
    /// Deterministic budget or external cancellation terminated root cutting cleanly.
    Stopped {
        reason: clock::StopReason,
        best_dual_bound: Option<number::Rational>,
    },
}

/// Executes coordinated root cutting-plane separation rounds using [`scheduler::CutLoopController`],
/// fractional lazy callbacks, reduced-cost fixing, and safe post-purge re-solving.
pub(crate) fn run_root_cut_loop(
    req_in: RootCutLoopRequest<'_>,
    targets: RootCutLoopTargets<'_>,
) -> Result<RootCutLoopOutcome, search::SearchError> {
    let ctx = req_in.ctx;
    let mip_policy = req_in.mip_policy;
    let mut initial_node = req_in.initial_node;
    let initial_incumbent = req_in.initial_incumbent;
    let is_restart = req_in.is_restart;
    let cancel = req_in.cancel;
    let lp = targets.lp;
    let root_trail = targets.root_trail;
    let cut_pool = targets.cut_pool;
    let fixings = targets.fixings;
    let global_clock = targets.global_clock;
    let det_clock = targets.det_clock;
    let delta = targets.delta;
    let node_allocator = targets.node_allocator;

    let prob = &ctx.problems.problem;
    let orig_prob = &ctx.problems.original_problem;
    let active_level = ctx.objective.active_level;

    if mip_policy.cuts.enabled.is_off()
        || mip_policy.cert.mode == policy::CertifiedMode::Vipr
        || mip_policy.cuts.root_rounds.get() == 0
        || mip_policy.search.cut_loop.adaptive_root_pass_base.get() == 0
    {
        return Ok(RootCutLoopOutcome::ReadyForBranch(Box::new(
            BranchReadyState {
                root_node: initial_node,
                primals: None,
                basis: Some(lp.capture_basis(mip_policy.search.lex_hold.carry_warm_basis)),
                reduced_costs: None,
                cuts_applied: 0,
                zero_root_flags_on_branch_entry: mip_policy
                    .search
                    .cut_loop
                    .zero_root_flags_on_branch_entry
                    .is_on(),
            },
        )));
    }

    let cut_settings = settings::CutSettings::from_policy(mip_policy.cuts);
    let max_rounds = compute_regime_round_cap(
        prob,
        &mip_policy.search.cut_loop,
        mip_policy.cuts.root_rounds.get(),
        is_restart,
    );
    let mut controller = scheduler::CutLoopController::new(
        mip_policy.cuts,
        scheduler::ContextMode::Root,
        prob.constraints().len(),
        prob.columns().len(),
        lp_sub_ticks_from_clock(det_clock).max(1),
        initial_node.bound.lower.clone(),
    )
    .with_max_rounds(max_rounds);
    let round_driver = round::CutRound::new(mip_policy.cuts);
    let mut applied_refs_total: usize = 0;
    let mut lazy_rounds_done: u32 = 0;
    let mut pending_deferred_purge = false;
    let mut last_primals: Option<Vec<f64>> = req_in.initial_primals;
    let mut best_reduced_costs: Option<verify::RawReducedCostBundle> = None;
    let mut applied_dyn_rows: BTreeMap<basis::DynamicRowId, row_origin::RowRef> = BTreeMap::new();
    let cancel_atomic = cancel.map(clock::CancelToken::as_atomic);
    let held_rats: Vec<number::Rational> = Vec::new();

    for round_idx in 0..max_rounds {
        if let clock::CheckOutcome::Stop(reason) =
            flush_clock_and_check(det_clock, global_clock, mip_policy, cancel)
        {
            return Ok(RootCutLoopOutcome::Stopped {
                reason,
                best_dual_bound: initial_node.bound.lower.clone(),
            });
        }
        let budget = controller.next_round_budget();
        if budget.cuts_remaining == 0 || budget.work_remaining == 0 {
            break;
        }

        // Honor deferred post-purge cleanup cleanly before applying the next pass when enabled.
        if mip_policy.search.cut_loop.defer_purge_to_next_round.is_on() && pending_deferred_purge {
            pending_deferred_purge = false;
            let _purged = cut_pool.age_and_purge(16, |_| true);
            match resolve_after_purge(
                ctx,
                mip_policy,
                lp,
                &mut initial_node,
                initial_incumbent,
                cancel_atomic,
                (det_clock, global_clock, delta, cancel),
            )? {
                PurgeResolveResult::StopOrClose(outcome) => return Ok(outcome),
                PurgeResolveResult::StopCutting => break,
                PurgeResolveResult::Resolved(maybe_p) => {
                    if maybe_p.is_some() {
                        last_primals = maybe_p;
                    }
                }
            }
        }

        // Ensure we have current LP primal iterate before separation, bounding the solve
        // strictly by the hard global remaining budget when set.
        if last_primals.is_none() {
            let t_init = det_clock.spent_sub_ticks();
            let rem_init =
                search::remaining_work_sub_ticks(mip_policy, global_clock).map(|r| r.max(1));
            let req = root_lp_request(mip_policy, prob.constraints().len(), rem_init);
            let out = lp.solve(req, cancel_atomic, det_clock)?;
            let lp_delta = det_clock.spent_sub_ticks().saturating_sub(t_init);
            delta.add_phase_sub_ticks(metrics::Phase::RootLp, lp_delta);
            delta.node_lp_sub_ticks = delta.node_lp_sub_ticks.saturating_add(lp_delta);
            let check = flush_clock_and_check(det_clock, global_clock, mip_policy, cancel);
            match out {
                session::LpOutcome::Infeasible { .. } => return Ok(RootCutLoopOutcome::Infeasible),
                session::LpOutcome::Cutoff { safe_bound } => {
                    if let Some(outcome) =
                        handle_cutoff_outcome(ctx, &mut initial_node, initial_incumbent, safe_bound)
                    {
                        return Ok(outcome);
                    }
                    break;
                }
                session::LpOutcome::Optimal {
                    safe_bound, primal, ..
                } => {
                    if let Some(sb) = safe_bound {
                        let lb = ctx.objective.bound_from_safe(sb.value());
                        if initial_node
                            .bound
                            .lower
                            .as_ref()
                            .is_none_or(|old| lb > *old)
                        {
                            initial_node.bound.lower = Some(lb);
                        }
                    }
                    if let Some(rc) = lp.take_reduced_costs() {
                        best_reduced_costs = Some(rc);
                    }
                    last_primals = Some(primal);
                    if let clock::CheckOutcome::Stop(reason) = check {
                        return Ok(RootCutLoopOutcome::Stopped {
                            reason,
                            best_dual_bound: initial_node.bound.lower.clone(),
                        });
                    }
                }
                session::LpOutcome::Unsolved { cause, bound } => {
                    if last_primals.is_none() {
                        last_primals = lp.primal_iterate();
                    }
                    if let Some(outcome) =
                        handle_unsolved_outcome(ctx, &mut initial_node, cause, bound, check)
                    {
                        return Ok(outcome);
                    }
                    break;
                }
            }
        }

        let Some(ref lp_primals) = last_primals else {
            break;
        };

        let t_cut = det_clock.spent_sub_ticks();
        let mut eff_settings = cut_settings;
        if cut_pool.len() >= mip_policy.search.cut_loop.oversize_pool_trigger.get() as usize {
            eff_settings.policy.min_ortho_per_mille =
                mip_policy.search.cut_loop.oversize_min_ortho_per_mille;
            let base_eff = eff_settings.structural.min_efficacy.approximate();
            let mult = f64::from(mip_policy.search.cut_loop.oversize_efficacy_mult.get()) / 1_000.0;
            let scaled_num = ((base_eff * mult.max(1.0)) * 1_000.0).round() as i128;
            if let Some(scaled) = problem::value::Value::ratio(scaled_num.max(1), 1_000) {
                eff_settings.structural.min_efficacy = scaled;
                eff_settings.knapsack.min_efficacy = scaled;
                eff_settings.mir.min_efficacy = scaled;
                eff_settings.gomory.min_efficacy = scaled;
            }
        }

        let col_sides = crate::cuts::exact::read_session_col_bound_sides(prob, lp);
        let row_sides = crate::cuts::exact::read_session_row_bound_sides(prob, lp);
        let model_ctx = separate::ModelContext::new(prob, &ctx.problems.structure);
        let relax_state = separate::RelaxationState::new(&col_sides, &row_sides, lp_primals);
        let scope = separate::SeparationScope::root(ctx.objective.base_validity, active_level);

        let active_entries: Vec<(basis::DynamicRowId, pool::PoolEntry)> = applied_dyn_rows
            .iter()
            .filter_map(|(&dyn_id, &rref)| cut_pool.entry(rref).cloned().map(|e| (dyn_id, e)))
            .collect();
        let active_snaps: Vec<separate::ActiveCutSnapshot<'_>> = active_entries
            .iter()
            .map(|(_, entry)| {
                separate::ActiveCutSnapshot::new(
                    entry.row_ref,
                    Some(&entry.cut),
                    Some(entry.cut.proof()),
                    entry.cut.validity(),
                )
            })
            .collect();
        let mapping_rows: Vec<(basis::DynamicRowId, separate::ActiveCutSnapshot<'_>)> =
            active_entries
                .iter()
                .map(|(dyn_id, entry)| {
                    (
                        *dyn_id,
                        separate::ActiveCutSnapshot::new(
                            entry.row_ref,
                            Some(&entry.cut),
                            Some(entry.cut.proof()),
                            entry.cut.validity(),
                        ),
                    )
                })
                .collect();
        let mapping = gomory::TableauRowMapping::new(mapping_rows);

        let cut_input =
            round::CutRoundInput::new(model_ctx, relax_state, scope, budget, eff_settings)
                .with_cancel(cancel);
        let round_out =
            if let Some(rem) = search::remaining_work_sub_ticks(mip_policy, global_clock) {
                if rem == 0 {
                    return Ok(RootCutLoopOutcome::Stopped {
                        reason: clock::StopReason::WorkLimit,
                        best_dual_bound: initial_node.bound.lower.clone(),
                    });
                }
                let mut rem_frame = det_clock.push_frame_sub_ticks(rem);
                let out = round_driver.run_with_controller(
                    cut_input,
                    &active_snaps,
                    Some(round::TableauInput {
                        session: lp,
                        mapping: &mapping,
                    }),
                    cut_pool,
                    &mut controller,
                    rem_frame.clock_mut(),
                );
                let _ = rem_frame.finish();
                out
            } else {
                round_driver.run_with_controller(
                    cut_input,
                    &active_snaps,
                    Some(round::TableauInput {
                        session: lp,
                        mapping: &mapping,
                    }),
                    cut_pool,
                    &mut controller,
                    det_clock,
                )
            };
        delta.record_phase_elapsed(metrics::Phase::RootCuts, t_cut, det_clock);
        if let clock::CheckOutcome::Stop(reason) =
            flush_clock_and_check(det_clock, global_clock, mip_policy, cancel)
        {
            return Ok(RootCutLoopOutcome::Stopped {
                reason,
                best_dual_bound: initial_node.bound.lower.clone(),
            });
        }

        let mut active_rrefs: BTreeSet<row_origin::RowRef> =
            applied_dyn_rows.values().copied().collect();
        for &rref in &active_rrefs {
            cut_pool.mark_active(rref);
        }

        let mut added_this_round = 0_usize;
        let mut nnz_this_round = 0_usize;
        for hit in &round_out.pool_hits {
            if !active_rrefs.contains(&hit.row_ref)
                && let Some(hit_cut) = cut_pool.entry(hit.row_ref).map(|e| e.cut.clone())
                && let Ok(row_id) = lp.append_integer_row(
                    hit_cut.terms(),
                    milp_core::domain::Range::AtMost(hit_cut.upper()),
                )
            {
                applied_dyn_rows.insert(row_id, hit.row_ref);
                active_rrefs.insert(hit.row_ref);
                cut_pool.mark_active(hit.row_ref);
                added_this_round = added_this_round.saturating_add(1);
                nnz_this_round = nnz_this_round.saturating_add(hit_cut.terms().len());
            }
        }
        for (idx, cut_obj) in round_out.accepted.iter().enumerate() {
            let pool_ref = round_out
                .pool_refs
                .get(idx)
                .map(|s| s.row_ref)
                .or_else(|| cut_pool.insert(cut_obj.clone()).map(|s| s.row_ref));
            if let Ok(row_id) = lp.append_integer_row(
                cut_obj.terms(),
                milp_core::domain::Range::AtMost(cut_obj.upper()),
            ) {
                if let Some(rref) = pool_ref {
                    applied_dyn_rows.insert(row_id, rref);
                    active_rrefs.insert(rref);
                    cut_pool.mark_active(rref);
                }
                added_this_round = added_this_round.saturating_add(1);
                nnz_this_round = nnz_this_round.saturating_add(cut_obj.terms().len());
            }
        }
        applied_refs_total = applied_refs_total.saturating_add(added_this_round);

        // Separate fractional lazy callbacks up to the configured root cap.
        let has_frac_lazy = orig_prob
            .families()
            .iter()
            .any(|f| f.capabilities() == space::lazy::Capabilities::Fractional);
        if has_frac_lazy
            && lazy_rounds_done < mip_policy.search.cut_loop.lazy_cut_root_rounds_cap.get()
        {
            lazy_rounds_done = lazy_rounds_done.saturating_add(1);
            let t_lazy = det_clock.spent_sub_ticks();
            if let Ok(relaxed_orig) = ctx
                .problems
                .postsolve
                .uncrush_relaxed(&space::Relaxed::new(lp_primals.clone()))
            {
                let lazy_sep = candidate_lazy::LazyEvaluator::separate_fractional(
                    orig_prob,
                    &relaxed_orig,
                    det_clock,
                );
                delta.record_phase_elapsed(metrics::Phase::RootCuts, t_lazy, det_clock);
                if !lazy_sep.rows.is_empty() {
                    match candidate_lazy::apply_lazy_rows_to_lp(
                        &lazy_sep.rows,
                        ctx,
                        cut_pool,
                        lp,
                        u64::from(round_idx),
                        det_clock,
                    )? {
                        candidate_lazy::LazyCutApplyOutcome::ProvedInfeasible => {
                            return Ok(RootCutLoopOutcome::Infeasible);
                        }
                        candidate_lazy::LazyCutApplyOutcome::Applied { applied_refs, .. } => {
                            let applied = applied_refs.len();
                            added_this_round = added_this_round.saturating_add(applied);
                            applied_refs_total = applied_refs_total.saturating_add(applied);
                        }
                    }
                }
            }
        }

        if mip_policy.cuts.root_fixing.is_on() && cut_pool.is_empty() {
            let promoted: Vec<reduced_costs::GlobalFixing> = root_trail
                .kernel()
                .entries()
                .iter()
                .filter_map(|e| {
                    prob.columns()
                        .get(e.column)
                        .filter(|c| c.integrality() == problem::column::Integrality::Integer)
                        .map(|_| {
                            reduced_costs::GlobalFixing::new(
                                e.column,
                                e.side,
                                e.applied,
                                ctx.objective.base_validity,
                            )
                        })
                })
                .collect();
            if !promoted.is_empty() {
                let _ = fixings.merge_fixings(&promoted);
            }
        }

        if added_this_round == 0 {
            let _ = controller.record_round(
                0,
                0,
                round_out.work_spent,
                initial_node.bound.lower.as_ref(),
                initial_incumbent.map(|i| &i.point.objective),
                clock::CancelToken::any_cancelled(cancel),
            );
            break;
        }

        // Re-solve root LP after separation; never silently discard LP state after cuts/purge!
        if let clock::CheckOutcome::Stop(reason) =
            flush_clock_and_check(det_clock, global_clock, mip_policy, cancel)
        {
            return Ok(RootCutLoopOutcome::Stopped {
                reason,
                best_dual_bound: initial_node.bound.lower.clone(),
            });
        }
        let t_lp = det_clock.spent_sub_ticks();
        let rem_reopt =
            search::remaining_work_sub_ticks(mip_policy, global_clock).map(|r| r.max(1));
        let lp_req = root_lp_request(mip_policy, prob.constraints().len(), rem_reopt);
        let lp_res = lp.solve(lp_req, cancel_atomic, det_clock)?;
        let lp_work = det_clock.spent_sub_ticks().saturating_sub(t_lp);
        delta.add_phase_sub_ticks(metrics::Phase::RootLp, lp_work);
        delta.node_lp_sub_ticks = delta.node_lp_sub_ticks.saturating_add(lp_work);
        let post_lp_check = flush_clock_and_check(det_clock, global_clock, mip_policy, cancel);

        match lp_res {
            session::LpOutcome::Infeasible { .. } => return Ok(RootCutLoopOutcome::Infeasible),
            session::LpOutcome::Cutoff { safe_bound } => {
                if let Some(outcome) =
                    handle_cutoff_outcome(ctx, &mut initial_node, initial_incumbent, safe_bound)
                {
                    return Ok(outcome);
                }
                break;
            }
            session::LpOutcome::Optimal {
                objective_approx,
                safe_bound,
                primal,
                ..
            } => {
                if let Some(sb) = safe_bound {
                    let exact_lb = ctx.objective.bound_from_safe(sb.value());
                    if initial_node
                        .bound
                        .lower
                        .as_ref()
                        .is_none_or(|old| exact_lb > *old)
                    {
                        initial_node.bound.lower = Some(exact_lb);
                    }
                    if let Some(rc) = lp.take_reduced_costs() {
                        best_reduced_costs = Some(rc);
                    }
                }
                last_primals = Some(primal.clone());

                let empty_f64: BTreeMap<problem::column::Id, f64> = BTreeMap::new();
                let empty_u64: BTreeMap<problem::column::Id, u64> = BTreeMap::new();
                let fracs = eval::collect_fractional_candidates(
                    prob, root_trail, &primal, &empty_f64, &empty_u64,
                );
                if fracs.is_empty() {
                    let int_req = eval::IntegralNodeRequest {
                        ctx,
                        node: &initial_node,
                        lp_policy: mip_policy.lp_bridge,
                        incumbent_bound: initial_incumbent.map(|i| &i.point.objective),
                        incumbent_rank: None,
                        held_limits: &held_rats,
                        node_lower: initial_node.bound.lower.as_ref(),
                        objective_approx,
                        cancel: cancel_atomic,
                    };
                    if let eval::IntegralNodeDisposition::Accepted { incumbent, .. } =
                        eval::evaluate_integral_node(
                            int_req,
                            &primal,
                            root_trail,
                            lp,
                            Some(cut_pool),
                            node_allocator,
                            det_clock,
                        )?
                        && let Some(inc) = node_tasks::incumbent_from_eval_candidate(
                            ctx,
                            &incumbent.candidate,
                            crate::heur::CandidateSource::Rounding,
                            policy::HeuristicSlot::GLOBAL,
                            0,
                            global_clock.level_sub_ticks(),
                        )
                    {
                        let obj_rat = inc.point.objective.clone();
                        return Ok(RootCutLoopOutcome::Optimal {
                            dual_bound: obj_rat,
                            incumbent: inc,
                            reduced_costs: best_reduced_costs.map(Box::new),
                        });
                    }
                }

                let decision = controller.record_round_with_roi_work(
                    added_this_round,
                    nnz_this_round,
                    (
                        round_out.work_spent,
                        round_out.work_spent.saturating_add(lp_work),
                    ),
                    initial_node.bound.lower.as_ref(),
                    initial_incumbent.map(|i| &i.point.objective),
                    clock::CancelToken::any_cancelled(cancel),
                );
                if matches!(decision, scheduler::CutLoopDecision::Stop(_)) {
                    if !mip_policy.search.cut_loop.defer_purge_to_next_round.is_on() {
                        let _purged = cut_pool.age_and_purge(16, |_| true);
                        match resolve_after_purge(
                            ctx,
                            mip_policy,
                            lp,
                            &mut initial_node,
                            initial_incumbent,
                            cancel_atomic,
                            (det_clock, global_clock, delta, cancel),
                        )? {
                            PurgeResolveResult::StopOrClose(outcome) => return Ok(outcome),
                            PurgeResolveResult::StopCutting | PurgeResolveResult::Resolved(_) => {}
                        }
                    }
                    break;
                }
            }
            session::LpOutcome::Unsolved { cause, bound } => {
                if let Some(outcome) =
                    handle_unsolved_outcome(ctx, &mut initial_node, cause, bound, post_lp_check)
                {
                    return Ok(outcome);
                }
                break;
            }
        }

        if mip_policy.search.cut_loop.defer_purge_to_next_round.is_on() {
            pending_deferred_purge = true;
        }
    }

    Ok(RootCutLoopOutcome::ReadyForBranch(Box::new(
        BranchReadyState {
            root_node: initial_node,
            primals: last_primals,
            basis: Some(lp.capture_basis(mip_policy.search.lex_hold.carry_warm_basis)),
            reduced_costs: best_reduced_costs,
            cuts_applied: applied_refs_total,
            zero_root_flags_on_branch_entry: mip_policy
                .search
                .cut_loop
                .zero_root_flags_on_branch_entry
                .is_on(),
        },
    )))
}

enum PurgeResolveResult {
    StopOrClose(RootCutLoopOutcome),
    StopCutting,
    Resolved(Option<Vec<f64>>),
}

pub(crate) fn root_lp_request(
    mip_policy: &policy::MipPolicy,
    min_rows: usize,
    remaining_sub_ticks: Option<u64>,
) -> session::LpRequest {
    let base = session::LpRequest::from_policy(&mip_policy.lp_bridge);
    let unlimited_cap = policy::DetBudget::from_sub_ticks(u64::MAX / 4).sub_ticks();
    let cap_ticks = mip_policy
        .search
        .budgets
        .root_stage_cap
        .map_or(unlimited_cap, |cap| {
            cap.sub_ticks().max(base.work.sub_ticks())
        });
    let final_sub = remaining_sub_ticks.map_or(cap_ticks, |rem| cap_ticks.min(rem));
    let row_pivots = u32::try_from(
        min_rows
            .saturating_mul(mip_policy.lp_bridge.pivot_factor.get() as usize)
            .saturating_add(mip_policy.lp_bridge.pivot_floor.get() as usize),
    )
    .unwrap_or(u32::MAX)
    .max(mip_policy.lp_bridge.max_node_pivots.get());

    session::LpRequest::from_policy(&policy::LpBridgePolicy {
        max_node_pivots: policy::PositiveCount::const_new(row_pivots),
        node_work_cap: policy::DetBudget::from_sub_ticks(final_sub.max(1)),
        ..mip_policy.lp_bridge
    })
    .with_reduced_costs(policy::Switch::On)
}

fn flush_clock_and_check(
    det_clock: &mut clock::DetClock,
    global_clock: &mut clock::GlobalClock,
    mip_policy: &policy::MipPolicy,
    cancel: Option<&clock::CancelToken>,
) -> clock::CheckOutcome {
    let clk_delta = det_clock.take_delta();
    if clk_delta.sub_ticks() > 0 {
        global_clock.merge_deltas([clk_delta]);
    }
    search::check_budget(mip_policy, global_clock, cancel)
}

fn handle_cutoff_outcome(
    ctx: &state::LevelContext,
    node: &mut store::StoredNode,
    initial_incumbent: Option<&search::IncumbentRecord>,
    safe_bound: milp_simplex::bound::Safe,
) -> Option<RootCutLoopOutcome> {
    let exact_lb = ctx.objective.bound_from_safe(safe_bound.value());
    if node.bound.lower.as_ref().is_none_or(|old| exact_lb > *old) {
        node.bound.lower = Some(exact_lb);
    }
    if let Some(inc) = initial_incumbent
        && node
            .bound
            .lower
            .as_ref()
            .is_some_and(|b| *b >= inc.point.objective)
    {
        return Some(RootCutLoopOutcome::Optimal {
            incumbent: inc.clone(),
            dual_bound: node
                .bound
                .lower
                .clone()
                .unwrap_or_else(|| inc.point.objective.clone()),
            reduced_costs: None,
        });
    }

    None
}

fn handle_unsolved_outcome(
    ctx: &state::LevelContext,
    node: &mut store::StoredNode,
    cause: milp_simplex::solve::Cause,
    bound: Option<milp_simplex::bound::Safe>,
    global_check: clock::CheckOutcome,
) -> Option<RootCutLoopOutcome> {
    if let Some(sb) = bound {
        let exact_lb = ctx.objective.bound_from_safe(sb.value());
        if node.bound.lower.as_ref().is_none_or(|old| exact_lb > *old) {
            node.bound.lower = Some(exact_lb);
        }
    }
    if cause == milp_simplex::solve::Cause::Cancelled {
        return Some(RootCutLoopOutcome::Stopped {
            reason: clock::StopReason::Cancelled,
            best_dual_bound: node.bound.lower.clone(),
        });
    }
    if let clock::CheckOutcome::Stop(reason) = global_check {
        return Some(RootCutLoopOutcome::Stopped {
            reason,
            best_dual_bound: node.bound.lower.clone(),
        });
    }

    None
}

/// Never drops an LP outcome after purging cuts (`resolve_after_purge`); preserves infeasibility,
/// improved safe dual bounds, and deterministic stops cleanly.
fn resolve_after_purge(
    ctx: &state::LevelContext,
    mip_policy: &policy::MipPolicy,
    lp: &mut session::LpSession,
    node: &mut store::StoredNode,
    initial_incumbent: Option<&search::IncumbentRecord>,
    cancel_atomic: Option<&std::sync::atomic::AtomicBool>,
    clock_ctx: (
        &mut clock::DetClock,
        &mut clock::GlobalClock,
        &mut metrics::MetricsDelta,
        Option<&clock::CancelToken>,
    ),
) -> Result<PurgeResolveResult, search::SearchError> {
    let (det_clock, global_clock, delta, cancel) = clock_ctx;
    if let clock::CheckOutcome::Stop(reason) =
        flush_clock_and_check(det_clock, global_clock, mip_policy, cancel)
    {
        return Ok(PurgeResolveResult::StopOrClose(
            RootCutLoopOutcome::Stopped {
                reason,
                best_dual_bound: node.bound.lower.clone(),
            },
        ));
    }
    let t_before = det_clock.spent_sub_ticks();
    let req = root_lp_request(
        mip_policy,
        ctx.problems.problem.constraints().len(),
        search::remaining_work_sub_ticks(mip_policy, global_clock),
    );
    let outcome = lp.solve(req, cancel_atomic, det_clock)?;
    let lp_delta = det_clock.spent_sub_ticks().saturating_sub(t_before);
    delta.add_phase_sub_ticks(metrics::Phase::RootLp, lp_delta);
    delta.node_lp_sub_ticks = delta.node_lp_sub_ticks.saturating_add(lp_delta);
    let check = flush_clock_and_check(det_clock, global_clock, mip_policy, cancel);

    match outcome {
        session::LpOutcome::Infeasible { .. } => Ok(PurgeResolveResult::StopOrClose(
            RootCutLoopOutcome::Infeasible,
        )),
        session::LpOutcome::Cutoff { safe_bound } => {
            if let Some(res) = handle_cutoff_outcome(ctx, node, initial_incumbent, safe_bound) {
                return Ok(PurgeResolveResult::StopOrClose(res));
            }
            Ok(PurgeResolveResult::StopCutting)
        }
        session::LpOutcome::Optimal {
            safe_bound, primal, ..
        } => {
            if let Some(sb) = safe_bound {
                let exact_lb = ctx.objective.bound_from_safe(sb.value());
                if node.bound.lower.as_ref().is_none_or(|old| exact_lb > *old) {
                    node.bound.lower = Some(exact_lb);
                }
            }
            Ok(PurgeResolveResult::Resolved(Some(primal)))
        }
        session::LpOutcome::Unsolved { cause, bound } => {
            if let Some(res) = handle_unsolved_outcome(ctx, node, cause, bound, check) {
                return Ok(PurgeResolveResult::StopOrClose(res));
            }
            Ok(PurgeResolveResult::StopCutting)
        }
    }
}

fn compute_regime_round_cap(
    problem: &problem::Problem,
    cut_loop: &policy::CutLoopPolicy,
    cuts_root_rounds: u32,
    is_restart: bool,
) -> u32 {
    if cuts_root_rounds == 0 {
        return 0;
    }
    let total_rows = problem.constraints().len().max(1);
    let eq_rows = problem
        .constraints()
        .iter()
        .filter_map(|(_, c)| c.as_linear())
        .filter(|lin| {
            let (lo, hi) = lin.bounds();
            lo.is_some() && lo == hi
        })
        .count();
    let eq_pm = u32::try_from(eq_rows.saturating_mul(1_000) / total_rows).unwrap_or(1_000);

    let total_cols = problem.columns().len().max(1);
    let int_cols = problem
        .columns()
        .iter()
        .filter(|(_, col)| col.integrality() == problem::column::Integrality::Integer)
        .count();
    let int_pm = u32::try_from(int_cols.saturating_mul(1_000) / total_cols).unwrap_or(1_000);

    let mut base = cut_loop.adaptive_root_pass_base.get();
    if eq_pm >= cut_loop.regime_eq_ratio_per_mille.get()
        || int_pm >= cut_loop.regime_int_ratio_per_mille.get()
    {
        base = base.saturating_mul(cut_loop.regime_nonfrac_mult.get().max(1));
    }
    let round_cap = if is_restart {
        let mult = cut_loop.adaptive_root_pass_restart_mult.get().max(1);
        base = base.saturating_mul(mult);
        cuts_root_rounds.saturating_mul(mult)
    } else {
        cuts_root_rounds
    };

    base.min(round_cap).max(1)
}

fn lp_sub_ticks_from_clock(det_clock: &clock::DetClock) -> u64 {
    let stats = det_clock.stats();
    let weights = det_clock.weights();
    let lp_sub = [
        clock::CounterFamily::Engine,
        clock::CounterFamily::Factorisation,
        clock::CounterFamily::Update,
        clock::CounterFamily::Correction384,
        clock::CounterFamily::CorrectionWide,
    ]
    .into_iter()
    .map(|fam| weights.charge_for(fam, stats.get(fam)))
    .fold(0_u64, u64::saturating_add);
    if lp_sub > 0 {
        lp_sub
    } else {
        det_clock.spent_sub_ticks()
    }
}
