//! Coordinated Node 0 cutting-plane loop with regime-aware tail-off and safe deferred purge.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::{clock, domain, problem, row_origin, space};
use milp_cuts::cuts::{gomory, pool, pool_select, round, scheduler, separate, settings};
use milp_exact::number;
use milp_model::kernel::{cut, metrics, trail as kernel_trail};
use milp_model::lp_bridge::{basis, session, verify};
use milp_model::policy;

use crate::branch::{candidate_lazy, eval, reduced_costs, state, store, trail};
use crate::search;
use crate::search::node_tasks;

const MAX_ROOT_LP_SEED_WU: u64 = 524_288;
const RESUME_ROOT_LP_FALLBACK_WU: u64 = 4_096;
const FRESH_ROOT_LP_FALLBACK_WU: u64 = 1_024;

/// Persistent Stage 3 cutting-plane loop state conserved across `TreeQuantum` slices.
pub(crate) struct ResumableRootCutLoopState {
    pub(crate) root_node: store::StoredNode,
    pub(crate) last_primals: Option<Vec<f64>>,
    pub(crate) controller: scheduler::CutLoopController,
    pub(crate) max_rounds: u32,
    pub(crate) rounds_done: u32,
    pub(crate) applied_refs_total: usize,
    pub(crate) lazy_rounds_done: u32,
    pub(crate) pending_deferred_purge: bool,
    pub(crate) pending_resync_after_compaction: bool,
    pub(crate) need_initial_lp_reseed: bool,
    pub(crate) best_reduced_costs: Option<verify::RawReducedCostBundle>,
    pub(crate) applied_dyn_rows: BTreeMap<basis::DynamicRowId, row_origin::RowRef>,
    pub(crate) applied_order: Vec<(usize, basis::DynamicRowId, row_origin::RowRef)>,
    pub(crate) slack_streaks: BTreeMap<row_origin::RowRef, u32>,
    pub(crate) pending_purge_lp_work: u64,
}

/// Bundled request parameters entering [`run_root_cut_loop`].
pub(crate) struct RootCutLoopRequest<'a> {
    pub(crate) ctx: &'a state::LevelContext,
    pub(crate) mip_policy: &'a policy::MipPolicy,
    pub(crate) initial_node: store::StoredNode,
    pub(crate) initial_primals: Option<Vec<f64>>,
    pub(crate) initial_incumbent: Option<&'a search::IncumbentRecord>,
    pub(crate) exact_held: &'a [number::Rational],
    pub(crate) root_lp_sub_ticks: u64,
    pub(crate) resumable: bool,
    pub(crate) resume_state: Option<Box<ResumableRootCutLoopState>>,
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
    /// Receives the root bound after every round.
    pub(crate) observer: &'a mut dyn search::SearchObserver,
}

/// Frontier handoff payload returned inside [`RootCutLoopOutcome::ReadyForBranch`].
pub(crate) struct BranchReadyState {
    pub(crate) root_node: store::StoredNode,
    pub(crate) primals: Option<Vec<f64>>,
    pub(crate) basis: Option<basis::BasisState>,
    pub(crate) reduced_costs: Option<verify::RawReducedCostBundle>,
    pub(crate) cuts_applied: usize,
    pub(crate) zero_root_flags_on_branch_entry: bool,
    pub(crate) discovered_incumbent: Option<search::IncumbentRecord>,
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
        state: Option<Box<ResumableRootCutLoopState>>,
    },
}

/// Executes coordinated root cutting-plane separation rounds using [`scheduler::CutLoopController`],
/// fractional lazy callbacks, reduced-cost fixing, and safe post-purge re-solving, optionally
/// persisting and resuming [`ResumableRootCutLoopState`] across quantum slices.
pub(crate) fn run_root_cut_loop(
    req_in: RootCutLoopRequest<'_>,
    targets: RootCutLoopTargets<'_>,
) -> Result<RootCutLoopOutcome, search::SearchError> {
    let ctx = req_in.ctx;
    let mip_policy = req_in.mip_policy;
    let initial_incumbent = req_in.initial_incumbent;
    let exact_held = req_in.exact_held;
    let resumable = req_in.resumable;
    let cancel = req_in.cancel;
    let lp = targets.lp;
    let root_trail = targets.root_trail;
    let cut_pool = targets.cut_pool;
    let fixings = targets.fixings;
    let global_clock = targets.global_clock;
    let det_clock = targets.det_clock;
    let delta = targets.delta;
    let node_allocator = targets.node_allocator;
    let observer = targets.observer;

    let prob = &ctx.problems.problem;
    let orig_prob = &ctx.problems.original_problem;
    let active_level = ctx.objective.active_level;

    if mip_policy.cuts.enabled.is_off()
        || mip_policy.cert.mode == policy::CertifiedMode::Vipr
        || mip_policy.cuts.root_rounds.get() == 0
        || mip_policy.search.cut_loop.adaptive_root_pass_base.get() == 0
    {
        let root_node = req_in
            .resume_state
            .map_or(req_in.initial_node, |st| st.root_node);
        return Ok(RootCutLoopOutcome::ReadyForBranch(Box::new(
            BranchReadyState {
                root_node,
                primals: None,
                basis: Some(lp.capture_basis(basis::CaptureWeights::from(
                    mip_policy.search.lex_hold.carry_warm_basis,
                ))),
                reduced_costs: None,
                cuts_applied: 0,
                zero_root_flags_on_branch_entry: mip_policy
                    .search
                    .cut_loop
                    .zero_root_flags_on_branch_entry
                    .is_on(),
                discovered_incumbent: None,
            },
        )));
    }

    let cut_settings = settings::CutSettings::from_policy(mip_policy.cuts);
    let initial_rows = prob.constraints().linear_count().max(1);
    let initial_nnz = ctx.problems.kernel_model.total_nnz().max(1);
    let max_lp_seed = clock::DetClock::work_units_to_sub_ticks(MAX_ROOT_LP_SEED_WU);
    let mut state = match req_in.resume_state {
        Some(existing) => existing,
        None => {
            let max_rounds = compute_regime_round_cap(
                prob,
                &mip_policy.search.cut_loop,
                mip_policy.cuts.root_rounds.get(),
            );
            let measured_lp = measured_root_lp_sub_ticks(req_in.root_lp_sub_ticks, det_clock);
            let mut need_initial_lp_reseed = false;
            let root_lp_seed = if measured_lp > 0 {
                measured_lp.min(max_lp_seed).max(1)
            } else if req_in.initial_primals.is_some() {
                clock::DetClock::work_units_to_sub_ticks(RESUME_ROOT_LP_FALLBACK_WU)
            } else {
                need_initial_lp_reseed = true;
                clock::DetClock::work_units_to_sub_ticks(FRESH_ROOT_LP_FALLBACK_WU)
            };
            let mut controller = scheduler::CutLoopController::new(
                mip_policy.cuts,
                scheduler::ContextMode::Root,
                initial_rows,
                prob.columns().len().max(1),
                root_lp_seed,
                req_in.initial_node.bound.lower.clone(),
            )
            .with_max_rounds(max_rounds);
            controller.anchor_total_work(measured_lp);

            Box::new(ResumableRootCutLoopState {
                root_node: req_in.initial_node,
                last_primals: req_in.initial_primals,
                controller,
                max_rounds,
                rounds_done: 0,
                applied_refs_total: 0,
                lazy_rounds_done: 0,
                pending_deferred_purge: false,
                pending_resync_after_compaction: false,
                need_initial_lp_reseed,
                best_reduced_costs: None,
                applied_dyn_rows: BTreeMap::new(),
                applied_order: Vec::new(),
                slack_streaks: BTreeMap::new(),
                pending_purge_lp_work: 0,
            })
        }
    };

    let round_driver = round::CutRound::new(mip_policy.cuts);
    let cancel_atomic = cancel.map(clock::CancelToken::as_atomic);
    let has_frac_lazy = orig_prob
        .families()
        .iter()
        .any(|f| f.capabilities() == space::lazy::Capabilities::Fractional);

    while state.rounds_done < state.max_rounds {
        let round_idx = state.rounds_done;
        let check = flush_clock_and_check(det_clock, global_clock, mip_policy, cancel);
        if let clock::CheckOutcome::Stop(reason) = check {
            let best_dual_bound = state.root_node.bound.lower.clone();
            return Ok(RootCutLoopOutcome::Stopped {
                reason,
                best_dual_bound,
                state: resumable.then_some(state),
            });
        }
        search::report_dual_bound(
            observer,
            active_level,
            state.root_node.bound.lower.as_ref(),
            initial_incumbent.map(|i| &i.point.objective),
            global_clock.cumulative_sub_ticks(),
        );
        let budget = state.controller.next_round_budget();
        if budget.cuts_remaining == 0 || budget.work_remaining == 0 {
            break;
        }

        // Honor deferred post-purge cleanup cleanly before applying the next pass when enabled.
        if mip_policy.search.cut_loop.defer_purge_to_next_round.is_on()
            && state.pending_deferred_purge
        {
            state.pending_deferred_purge = false;
            let (_, dyn_nnz_now, dyn_slots_now) = lp.dynamic_cut_footprint();
            if dyn_slots_now > 0 {
                det_clock.record(
                    clock::CounterFamily::Scan,
                    u64::try_from(dyn_slots_now).unwrap_or(u64::MAX),
                );
            }
            let soft_nnz_cap = pool_select::active_cut_nnz_soft_cap(initial_nnz);
            let lp_age_override = if dyn_nnz_now >= soft_nnz_cap {
                Some(1_u32)
            } else {
                None
            };
            let (deactivated_in_lp, compacted) = deactivate_stale_cuts_and_age_pool_with_age(
                mip_policy,
                lp,
                cut_pool,
                (
                    &mut state.applied_dyn_rows,
                    &mut state.applied_order,
                    &mut state.slack_streaks,
                ),
                lp_age_override,
                det_clock,
            )?;
            if compacted {
                reapply_trail_fixings_to_lp(prob, root_trail, lp);
                state.pending_resync_after_compaction = true;
            }
            if deactivated_in_lp > 0 {
                state.last_primals = None;
                match resolve_after_purge(
                    PurgeResolveEnv {
                        ctx,
                        mip_policy,
                        initial_incumbent,
                        has_frac_lazy,
                        cancel_atomic,
                    },
                    lp,
                    &mut state.root_node,
                    (det_clock, global_clock, delta, cancel),
                )? {
                    PurgeResolveResult::StopOrClose(RootCutLoopOutcome::Stopped {
                        reason,
                        best_dual_bound,
                        ..
                    }) => {
                        return Ok(RootCutLoopOutcome::Stopped {
                            reason,
                            best_dual_bound,
                            state: resumable.then_some(state),
                        });
                    }
                    PurgeResolveResult::StopOrClose(outcome) => return Ok(outcome),
                    PurgeResolveResult::StopCutting => break,
                    PurgeResolveResult::Resolved { primals, lp_work } => {
                        state.pending_purge_lp_work =
                            state.pending_purge_lp_work.saturating_add(lp_work);
                        if primals.is_some() {
                            state.last_primals = primals;
                        }
                    }
                }
                if state.pending_resync_after_compaction {
                    state.pending_resync_after_compaction = false;
                    resync_applied_order_after_compaction(
                        lp,
                        cut_pool,
                        &mut state.applied_dyn_rows,
                        &mut state.applied_order,
                        det_clock,
                    );
                }
            }
        }

        // Ensure we have current LP primal iterate before separation, bounding the solve
        // strictly by the hard global remaining budget when set.
        if state.last_primals.is_none() {
            let t_init = det_clock.spent_sub_ticks();
            let rem_init =
                search::remaining_work_sub_ticks(mip_policy, global_clock).map(|r| r.max(1));
            let req = root_lp_request(mip_policy, prob.constraints().len(), rem_init);
            let out = lp.solve(req, cancel_atomic, det_clock)?;
            delta.lp_solves = delta.lp_solves.saturating_add(1);
            delta.simplex_pivots = delta.simplex_pivots.saturating_add(lp.last_solve_pivots());
            let lp_delta = det_clock.spent_sub_ticks().saturating_sub(t_init);
            delta.add_phase_sub_ticks(metrics::Phase::RootLp, lp_delta);
            delta.node_lp_sub_ticks = delta.node_lp_sub_ticks.saturating_add(lp_delta);
            if state.need_initial_lp_reseed && lp_delta > 0 {
                let anchor_lp = lp.last_solve_anchor_sub_ticks(lp_delta);
                state
                    .controller
                    .seed_root_lp_work(anchor_lp.min(max_lp_seed).max(1));
                state.controller.anchor_total_work(anchor_lp);
                state.need_initial_lp_reseed = false;
            }
            let check = flush_clock_and_check(det_clock, global_clock, mip_policy, cancel);
            match out {
                session::LpOutcome::Infeasible { verified: true, .. } => {
                    return Ok(RootCutLoopOutcome::Infeasible);
                }
                session::LpOutcome::Infeasible {
                    verified: false, ..
                } => break,
                session::LpOutcome::Cutoff { safe_bound } => {
                    if let Some(outcome) = handle_cutoff_outcome(
                        ctx,
                        &mut state.root_node,
                        initial_incumbent,
                        has_frac_lazy,
                        safe_bound,
                    ) {
                        return Ok(outcome);
                    }
                    break;
                }
                session::LpOutcome::Optimal {
                    safe_bound, primal, ..
                } => {
                    if let Some(sb) = safe_bound {
                        let lb = ctx.objective.bound_from_safe(sb.value());
                        if state
                            .root_node
                            .bound
                            .lower
                            .as_ref()
                            .is_none_or(|old| lb > *old)
                        {
                            state.root_node.bound.lower = Some(lb);
                        }
                    }
                    if let Some(rc) = lp.take_reduced_costs() {
                        state.best_reduced_costs = Some(rc);
                    }
                    if eval::should_polish_dual_bound(
                        mip_policy.cert.mode,
                        initial_incumbent.map(|i| &i.point.objective),
                        state.root_node.bound.lower.as_ref(),
                    ) {
                        polish_root_lp_dual_bound(
                            ctx,
                            mip_policy,
                            lp,
                            initial_incumbent.map(|i| &i.point.objective),
                            &mut state.root_node.bound.lower,
                            (det_clock, global_clock, delta),
                            cancel_atomic,
                        );
                    }
                    if !has_frac_lazy
                        && let Some(inc) = initial_incumbent
                        && state
                            .root_node
                            .bound
                            .lower
                            .as_ref()
                            .is_some_and(|lb| *lb >= inc.point.objective)
                    {
                        return Ok(RootCutLoopOutcome::Optimal {
                            incumbent: inc.clone(),
                            dual_bound: state
                                .root_node
                                .bound
                                .lower
                                .clone()
                                .unwrap_or_else(|| inc.point.objective.clone()),
                            reduced_costs: state.best_reduced_costs.take().map(Box::new),
                        });
                    }
                    state.last_primals = Some(primal);
                    if state.pending_resync_after_compaction {
                        state.pending_resync_after_compaction = false;
                        resync_applied_order_after_compaction(
                            lp,
                            cut_pool,
                            &mut state.applied_dyn_rows,
                            &mut state.applied_order,
                            det_clock,
                        );
                    }
                    if let clock::CheckOutcome::Stop(reason) = check {
                        let best_dual_bound = state.root_node.bound.lower.clone();
                        return Ok(RootCutLoopOutcome::Stopped {
                            reason,
                            best_dual_bound,
                            state: resumable.then_some(state),
                        });
                    }
                }
                session::LpOutcome::Unsolved { cause, bound } => {
                    if state.last_primals.is_none() {
                        state.last_primals = lp.primal_iterate();
                    }
                    if let Some(outcome) =
                        handle_unsolved_outcome(ctx, &mut state.root_node, cause, bound, check)
                    {
                        return Ok(match outcome {
                            RootCutLoopOutcome::Stopped {
                                reason,
                                best_dual_bound,
                                ..
                            } => RootCutLoopOutcome::Stopped {
                                reason,
                                best_dual_bound,
                                state: resumable.then_some(state),
                            },
                            other => other,
                        });
                    }
                    break;
                }
            }
        }

        let Some(lp_primals) = state.last_primals.clone() else {
            break;
        };

        let t_cut = det_clock.spent_sub_ticks();
        let eff_settings = apply_oversize_pool_filtering(
            cut_settings,
            cut_pool.len(),
            &mip_policy.search.cut_loop,
        );
        let (_, dyn_nnz_now, dyn_slots_now) = lp.dynamic_cut_footprint();
        if dyn_slots_now > 0 {
            det_clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(dyn_slots_now).unwrap_or(u64::MAX),
            );
        }
        let hard_nnz_cap = pool_select::active_cut_nnz_hard_cap(initial_nnz);
        let hard_nnz_headroom = hard_nnz_cap.saturating_sub(dyn_nnz_now);
        let mut round_budget = budget;
        round_budget.nnz_remaining = round_budget.nnz_remaining.min(hard_nnz_headroom);

        let col_sides = milp_cuts::cuts::exact::read_session_col_bound_sides(prob, lp);
        let row_sides = milp_cuts::cuts::exact::read_session_row_bound_sides(prob, lp);
        let model_ctx = separate::ModelContext::new(prob, &ctx.problems.structure);
        let relax_state = separate::RelaxationState::new(&col_sides, &row_sides, &lp_primals);
        let scope = separate::SeparationScope::root(ctx.objective.base_validity, active_level);

        let active_entries: Vec<(basis::DynamicRowId, pool::PoolEntry)> = state
            .applied_dyn_rows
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
            round::CutRoundInput::new(model_ctx, relax_state, scope, round_budget, eff_settings)
                .with_cancel(cancel)
                .with_certified(mip_policy.cert.mode)
                .with_lp_footprint(initial_nnz, dyn_nnz_now);
        let round_out =
            if let Some(rem) = search::remaining_work_sub_ticks(mip_policy, global_clock) {
                if rem == 0 {
                    let best_dual_bound = state.root_node.bound.lower.clone();
                    return Ok(RootCutLoopOutcome::Stopped {
                        reason: clock::StopReason::WorkLimit,
                        best_dual_bound,
                        state: resumable.then_some(state),
                    });
                }
                let mut rem_frame = det_clock.push_stop_frame_sub_ticks(rem);
                let out = round_driver.run_with_controller(
                    cut_input,
                    &active_snaps,
                    Some(round::TableauInput {
                        session: lp,
                        mapping: &mapping,
                    }),
                    cut_pool,
                    &mut state.controller,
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
                    &mut state.controller,
                    det_clock,
                )
            };
        delta.record_phase_elapsed(metrics::Phase::RootCuts, t_cut, det_clock);
        if let clock::CheckOutcome::Stop(reason) =
            flush_clock_and_check(det_clock, global_clock, mip_policy, cancel)
        {
            let best_dual_bound = state.root_node.bound.lower.clone();
            return Ok(RootCutLoopOutcome::Stopped {
                reason,
                best_dual_bound,
                state: resumable.then_some(state),
            });
        }

        let mut active_rrefs: BTreeSet<row_origin::RowRef> =
            state.applied_dyn_rows.values().copied().collect();
        for &rref in &active_rrefs {
            if state.slack_streaks.get(&rref).copied().unwrap_or(0) == 0 {
                cut_pool.mark_active(rref);
            }
        }

        let mut added_this_round = 0_usize;
        let mut nnz_this_round = 0_usize;
        let mut batch_items: Vec<(Option<row_origin::RowRef>, cut::Cut)> = Vec::new();
        for hit in &round_out.pool_hits {
            if !active_rrefs.contains(&hit.row_ref)
                && let Some(hit_cut) = cut_pool
                    .entry(hit.row_ref)
                    .filter(|e| e.generation == hit.generation)
                    .map(|e| e.cut.clone())
                && nnz_this_round.saturating_add(hit_cut.support()) <= hard_nnz_headroom
            {
                active_rrefs.insert(hit.row_ref);
                nnz_this_round = nnz_this_round.saturating_add(hit_cut.support());
                batch_items.push((Some(hit.row_ref), hit_cut));
            }
        }
        for (idx, cut_obj) in round_out.accepted.iter().enumerate() {
            let pool_ref = round_out
                .pool_refs
                .get(idx)
                .map(|s| s.row_ref)
                .or_else(|| cut_pool.insert(cut_obj.clone()).map(|s| s.row_ref));
            if pool_ref.is_some_and(|rref| active_rrefs.contains(&rref)) {
                continue;
            }
            if nnz_this_round.saturating_add(cut_obj.support()) > hard_nnz_headroom {
                continue;
            }
            if let Some(rref) = pool_ref {
                active_rrefs.insert(rref);
            }
            nnz_this_round = nnz_this_round.saturating_add(cut_obj.support());
            batch_items.push((pool_ref, cut_obj.clone()));
        }
        nnz_this_round = 0;
        if !batch_items.is_empty() {
            let base_mark = lp.dynamic_cut_mark();
            let batch_rows: Vec<(&[(problem::column::Id, i64)], domain::Range)> = batch_items
                .iter()
                .map(|(_, c)| (c.terms(), domain::Range::AtMost(c.upper())))
                .collect();
            if let Ok(appended) = lp.append_integer_rows(&batch_rows) {
                let mut mark_offset = 0_usize;
                for (maybe_id, (pool_ref, cut_obj)) in appended.into_iter().zip(batch_items) {
                    let Some(row_id) = maybe_id else {
                        continue;
                    };
                    let cut_mark = base_mark.saturating_add(mark_offset);
                    mark_offset = mark_offset.saturating_add(1);
                    if let Some(rref) = pool_ref {
                        lp.set_dynamic_cut_ref(row_id, rref);
                        state.applied_dyn_rows.insert(row_id, rref);
                        state.applied_order.push((cut_mark, row_id, rref));
                        state.slack_streaks.insert(rref, 0);
                        cut_pool.mark_active(rref);
                    }
                    added_this_round = added_this_round.saturating_add(1);
                    nnz_this_round = nnz_this_round.saturating_add(cut_obj.terms().len());
                }
            }
        }
        state.applied_refs_total = state.applied_refs_total.saturating_add(added_this_round);

        // Separate fractional lazy callbacks up to the configured root cap.
        if has_frac_lazy
            && state.lazy_rounds_done < mip_policy.search.cut_loop.lazy_cut_root_rounds_cap.get()
        {
            state.lazy_rounds_done = state.lazy_rounds_done.saturating_add(1);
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
                            state.applied_refs_total =
                                state.applied_refs_total.saturating_add(applied);
                        }
                    }
                }
            }
        }

        if mip_policy.cuts.root_fixing.is_on() {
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
            let _ = state.controller.record_round_with_roi_work(
                0,
                0,
                (
                    round_out.work_spent,
                    round_out
                        .work_spent
                        .saturating_add(state.pending_purge_lp_work),
                ),
                state.root_node.bound.lower.as_ref(),
                initial_incumbent.map(|i| &i.point.objective),
                clock::CancelToken::any_cancelled(cancel),
            );
            state.pending_purge_lp_work = 0;
            state.rounds_done = state.rounds_done.saturating_add(1);
            break;
        }

        // Invalidate stale pre-cut primals before resolving so a quantum stop triggers a re-solve.
        state.last_primals = None;
        if let clock::CheckOutcome::Stop(reason) =
            flush_clock_and_check(det_clock, global_clock, mip_policy, cancel)
        {
            let best_dual_bound = state.root_node.bound.lower.clone();
            return Ok(RootCutLoopOutcome::Stopped {
                reason,
                best_dual_bound,
                state: resumable.then_some(state),
            });
        }
        let t_lp = det_clock.spent_sub_ticks();
        let rem_reopt =
            search::remaining_work_sub_ticks(mip_policy, global_clock).map(|r| r.max(1));
        let lp_req = root_lp_request(mip_policy, prob.constraints().len(), rem_reopt);
        let lp_res = lp.solve(lp_req, cancel_atomic, det_clock)?;
        delta.lp_solves = delta.lp_solves.saturating_add(1);
        delta.simplex_pivots = delta.simplex_pivots.saturating_add(lp.last_solve_pivots());
        let lp_work = det_clock.spent_sub_ticks().saturating_sub(t_lp);
        delta.add_phase_sub_ticks(metrics::Phase::RootLp, lp_work);
        delta.node_lp_sub_ticks = delta.node_lp_sub_ticks.saturating_add(lp_work);
        let post_lp_check = flush_clock_and_check(det_clock, global_clock, mip_policy, cancel);

        match lp_res {
            session::LpOutcome::Infeasible { verified: true, .. } => {
                return Ok(RootCutLoopOutcome::Infeasible);
            }
            session::LpOutcome::Infeasible {
                verified: false, ..
            } => break,
            session::LpOutcome::Cutoff { safe_bound } => {
                if let Some(outcome) = handle_cutoff_outcome(
                    ctx,
                    &mut state.root_node,
                    initial_incumbent,
                    has_frac_lazy,
                    safe_bound,
                ) {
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
                    if state
                        .root_node
                        .bound
                        .lower
                        .as_ref()
                        .is_none_or(|old| exact_lb > *old)
                    {
                        state.root_node.bound.lower = Some(exact_lb);
                    }
                    if eval::should_polish_dual_bound(
                        mip_policy.cert.mode,
                        initial_incumbent.map(|i| &i.point.objective),
                        state.root_node.bound.lower.as_ref(),
                    ) {
                        polish_root_lp_dual_bound(
                            ctx,
                            mip_policy,
                            lp,
                            initial_incumbent.map(|i| &i.point.objective),
                            &mut state.root_node.bound.lower,
                            (det_clock, global_clock, delta),
                            cancel_atomic,
                        );
                    }
                    if !has_frac_lazy
                        && let Some(inc) = initial_incumbent
                        && state
                            .root_node
                            .bound
                            .lower
                            .as_ref()
                            .is_some_and(|lb| *lb >= inc.point.objective)
                    {
                        return Ok(RootCutLoopOutcome::Optimal {
                            incumbent: inc.clone(),
                            dual_bound: state
                                .root_node
                                .bound
                                .lower
                                .clone()
                                .unwrap_or_else(|| inc.point.objective.clone()),
                            reduced_costs: lp
                                .take_reduced_costs()
                                .or(state.best_reduced_costs.take())
                                .map(Box::new),
                        });
                    }
                    if let Some(rc) = lp.take_reduced_costs() {
                        if mip_policy.cuts.root_fixing.is_on()
                            && mip_policy.cert.mode != policy::CertifiedMode::Vipr
                            && let Some(inc) = initial_incumbent
                            && let Some(cutoff_val) = ctx
                                .objective
                                .base_validity
                                .join(ctx.objective.cutoff_validity())
                        {
                            let existing = fixings.active_slice(active_level, None);
                            let rc_table = reduced_costs::SafeReducedCostTable::from_root_outcome(
                                active_level,
                                cutoff_val,
                                ctx.objective.offset,
                                prob,
                                &rc,
                                &existing,
                            );
                            // Table build: two column-bound sweeps, the existing-fixing overlay,
                            // and one pass over the anchored reduced costs.
                            det_clock.record(
                                clock::CounterFamily::Scan,
                                u64::try_from(
                                    prob.columns()
                                        .len()
                                        .saturating_mul(2)
                                        .saturating_add(existing.len())
                                        .saturating_add(rc.entries.len()),
                                )
                                .unwrap_or(u64::MAX),
                            );
                            if let Some(rc_table) = rc_table {
                                let face_fixings =
                                    rc_table.exact_optimal_face_fixings(&inc.point.objective);
                                // Objective-cutoff propagation: one exact gap-over-reduced-cost
                                // test per anchored entry, then one trail tightening per fixing.
                                det_clock.record(
                                    clock::CounterFamily::Propagation,
                                    u64::try_from(
                                        rc.entries.len().saturating_add(face_fixings.len()),
                                    )
                                    .unwrap_or(u64::MAX),
                                );
                                let mut rc_fixings = Vec::new();
                                for (col, side, val) in face_fixings {
                                    match root_trail.tighten(
                                        col,
                                        side,
                                        val,
                                        kernel_trail::TrailReason::ObjectiveCutoff {
                                            level: active_level,
                                        },
                                        trail::BoxOrigin::Exact,
                                        false,
                                    ) {
                                        Ok(kernel_trail::TightenOutcome::Tightened) => {
                                            let _ = lp.tighten_column(col, side, val);
                                            rc_fixings.push(reduced_costs::GlobalFixing::new(
                                                col, side, val, cutoff_val,
                                            ));
                                            state.root_node.payload.deltas.push(
                                                trail::PendingBoundDelta::new(
                                                    col,
                                                    side,
                                                    val,
                                                    trail::BoxOrigin::Exact,
                                                ),
                                            );
                                        }
                                        Ok(kernel_trail::TightenOutcome::Unchanged) => {}
                                        Ok(kernel_trail::TightenOutcome::Conflict) | Err(_) => {
                                            state.best_reduced_costs = Some(rc);
                                            return Ok(RootCutLoopOutcome::Optimal {
                                                dual_bound: inc.point.objective.clone(),
                                                incumbent: inc.clone(),
                                                reduced_costs: state
                                                    .best_reduced_costs
                                                    .take()
                                                    .map(Box::new),
                                            });
                                        }
                                    }
                                }
                                if !rc_fixings.is_empty() {
                                    let _ = fixings.merge_fixings(&rc_fixings);
                                }
                            }
                        }
                        state.best_reduced_costs = Some(rc);
                    }
                }
                state.last_primals = Some(primal.clone());
                update_cut_slack_streaks(
                    lp,
                    cut_pool,
                    &primal,
                    &state.applied_order,
                    &mut state.slack_streaks,
                    det_clock,
                );

                let has_frac =
                    if lp.has_settled_basis() && lp.basic_row_count() < prob.columns().len() {
                        let found = eval::has_fractional_integer_in(
                            prob,
                            root_trail,
                            &primal,
                            lp.basic_mip_columns(),
                        );
                        #[cfg(debug_assertions)]
                        if prob.columns().len() <= 4_096 {
                            let empty_f64: BTreeMap<problem::column::Id, f64> = BTreeMap::new();
                            let empty_u64: BTreeMap<problem::column::Id, u64> = BTreeMap::new();
                            debug_assert_eq!(
                                found,
                                !eval::collect_fractional_candidates(
                                    prob, root_trail, &primal, &empty_f64, &empty_u64,
                                )
                                .is_empty()
                            );
                        }
                        found
                    } else {
                        eval::has_fractional_integer_in(
                            prob,
                            root_trail,
                            &primal,
                            prob.columns().iter().map(|(id, _)| id),
                        )
                    };
                if !has_frac {
                    let own_lower_proven = if state.root_node.bound.lower.is_some() {
                        eval::LeafClosureProof::Proven
                    } else {
                        eval::LeafClosureProof::Unproved
                    };
                    let int_req = eval::IntegralNodeRequest {
                        ctx,
                        node: &state.root_node,
                        lp_policy: mip_policy.lp_bridge,
                        incumbent_bound: initial_incumbent.map(|i| &i.point.objective),
                        incumbent_rank: None,
                        held_limits: exact_held,
                        node_lower: state.root_node.bound.lower.as_ref(),
                        own_lower_proven,
                        objective_approx,
                        cancel: cancel_atomic,
                    };
                    if let eval::IntegralNodeDisposition::Accepted {
                        incumbent,
                        closure_proof,
                        ..
                    } = eval::evaluate_integral_node(
                        int_req,
                        &primal,
                        root_trail,
                        lp,
                        Some(cut_pool),
                        node_allocator,
                        det_clock,
                    )? && let Some(inc) = node_tasks::incumbent_from_eval_candidate(
                        ctx,
                        &incumbent.candidate,
                        milp_heur::heur::CandidateSource::Rounding,
                        None,
                        0,
                        global_clock.level_sub_ticks(),
                        search::Discovery::new(
                            milp_heur::heur::ExecutionStage::Root,
                            metrics::Phase::RootCuts,
                            global_clock.cumulative_sub_ticks(),
                        ),
                    ) {
                        if closure_proof == eval::LeafClosureProof::Proven {
                            let obj_rat = inc.point.objective.clone();
                            return Ok(RootCutLoopOutcome::Optimal {
                                dual_bound: obj_rat,
                                incumbent: inc,
                                reduced_costs: state.best_reduced_costs.take().map(Box::new),
                            });
                        }
                        return Ok(RootCutLoopOutcome::ReadyForBranch(Box::new(
                            BranchReadyState {
                                root_node: state.root_node,
                                primals: state.last_primals,
                                basis: Some(lp.capture_basis(basis::CaptureWeights::from(
                                    mip_policy.search.lex_hold.carry_warm_basis,
                                ))),
                                reduced_costs: state.best_reduced_costs,
                                cuts_applied: state.applied_refs_total,
                                zero_root_flags_on_branch_entry: mip_policy
                                    .search
                                    .cut_loop
                                    .zero_root_flags_on_branch_entry
                                    .is_on(),
                                discovered_incumbent: Some(inc),
                            },
                        )));
                    }
                }

                let total_lp_work = lp_work.saturating_add(state.pending_purge_lp_work);
                state.pending_purge_lp_work = 0;
                let decision = state.controller.record_round_with_roi_work(
                    added_this_round,
                    nnz_this_round,
                    (
                        round_out.work_spent,
                        round_out.work_spent.saturating_add(total_lp_work),
                    ),
                    state.root_node.bound.lower.as_ref(),
                    initial_incumbent.map(|i| &i.point.objective),
                    clock::CancelToken::any_cancelled(cancel),
                );
                state.rounds_done = state.rounds_done.saturating_add(1);
                if matches!(decision, scheduler::CutLoopDecision::Stop(_)) {
                    if !mip_policy.search.cut_loop.defer_purge_to_next_round.is_on() {
                        let (deactivated_in_lp, compacted) = deactivate_stale_cuts_and_age_pool(
                            mip_policy,
                            lp,
                            cut_pool,
                            &mut state.applied_dyn_rows,
                            &mut state.applied_order,
                            &mut state.slack_streaks,
                            det_clock,
                        )?;
                        if compacted {
                            reapply_trail_fixings_to_lp(prob, root_trail, lp);
                            state.pending_resync_after_compaction = true;
                        }
                        if deactivated_in_lp > 0 {
                            state.last_primals = None;
                            match resolve_after_purge(
                                PurgeResolveEnv {
                                    ctx,
                                    mip_policy,
                                    initial_incumbent,
                                    has_frac_lazy,
                                    cancel_atomic,
                                },
                                lp,
                                &mut state.root_node,
                                (det_clock, global_clock, delta, cancel),
                            )? {
                                PurgeResolveResult::StopOrClose(RootCutLoopOutcome::Stopped {
                                    reason,
                                    best_dual_bound,
                                    ..
                                }) => {
                                    return Ok(RootCutLoopOutcome::Stopped {
                                        reason,
                                        best_dual_bound,
                                        state: resumable.then_some(state),
                                    });
                                }
                                PurgeResolveResult::StopOrClose(outcome) => return Ok(outcome),
                                PurgeResolveResult::StopCutting => {}
                                PurgeResolveResult::Resolved { primals, .. } => {
                                    if primals.is_some() {
                                        state.last_primals = primals;
                                    }
                                }
                            }
                        }
                    }
                    break;
                }
            }
            session::LpOutcome::Unsolved { cause, bound } => {
                if let Some(outcome) =
                    handle_unsolved_outcome(ctx, &mut state.root_node, cause, bound, post_lp_check)
                {
                    return Ok(match outcome {
                        RootCutLoopOutcome::Stopped {
                            reason,
                            best_dual_bound,
                            ..
                        } => RootCutLoopOutcome::Stopped {
                            reason,
                            best_dual_bound,
                            state: resumable.then_some(state),
                        },
                        other => other,
                    });
                }
                break;
            }
        }

        if mip_policy.search.cut_loop.defer_purge_to_next_round.is_on() {
            state.pending_deferred_purge = true;
        }
    }

    // Explicit end-of-root purge of Basic/stale root cuts before transitioning to B&B:
    // preserves the 0-pivot basis when only Basic rows were dropped without compaction, and
    // invokes resolve_after_purge cleanly only when non-basic cuts or compaction require it.
    match purge_basic_and_slack_root_cuts_at_exit(
        PurgeResolveEnv {
            ctx,
            mip_policy,
            initial_incumbent,
            has_frac_lazy,
            cancel_atomic,
        },
        lp,
        root_trail,
        cut_pool,
        &mut state,
        (det_clock, global_clock, delta, cancel),
    )? {
        ExitPurgeOutcome::EarlyReturn(RootCutLoopOutcome::Stopped {
            reason,
            best_dual_bound,
            ..
        }) => {
            return Ok(RootCutLoopOutcome::Stopped {
                reason,
                best_dual_bound,
                state: resumable.then_some(state),
            });
        }
        ExitPurgeOutcome::EarlyReturn(outcome) => return Ok(outcome),
        ExitPurgeOutcome::Continue => {}
    }

    Ok(RootCutLoopOutcome::ReadyForBranch(Box::new(
        BranchReadyState {
            root_node: state.root_node,
            primals: state.last_primals,
            basis: Some(lp.capture_basis(basis::CaptureWeights::from(
                mip_policy.search.lex_hold.carry_warm_basis,
            ))),
            reduced_costs: state.best_reduced_costs,
            cuts_applied: state.applied_refs_total,
            zero_root_flags_on_branch_entry: mip_policy
                .search
                .cut_loop
                .zero_root_flags_on_branch_entry
                .is_on(),
            discovered_incumbent: None,
        },
    )))
}

enum ExitPurgeOutcome {
    Continue,
    EarlyReturn(RootCutLoopOutcome),
}

pub(crate) fn apply_oversize_pool_filtering(
    base_settings: settings::CutSettings,
    pool_len: usize,
    cut_loop: &policy::CutLoopPolicy,
) -> settings::CutSettings {
    let mut eff_settings = base_settings;
    if pool_len >= cut_loop.oversize_pool_trigger.get() as usize {
        eff_settings.policy.min_ortho_per_mille = cut_loop.oversize_min_ortho_per_mille;
        let base_eff = eff_settings
            .structural
            .min_efficacy
            .approximate()
            .max(eff_settings.knapsack.min_efficacy.approximate());
        let mult = f64::from(cut_loop.oversize_efficacy_mult.get()).max(1.0);
        let scaled_ppm = ((base_eff * mult) * 1_000_000.0).round() as i128;
        if let Some(scaled) = problem::value::Value::ratio(scaled_ppm.max(1), 1_000_000) {
            eff_settings.structural.min_efficacy = eff_settings.structural.min_efficacy.max(scaled);
            eff_settings.knapsack.min_efficacy = eff_settings.knapsack.min_efficacy.max(scaled);
            eff_settings.mir.min_efficacy = eff_settings.mir.min_efficacy.max(scaled);
            eff_settings.gomory.min_efficacy = eff_settings.gomory.min_efficacy.max(scaled);
            eff_settings.flow.min_efficacy = eff_settings.flow.min_efficacy.max(scaled);
        }
    }

    eff_settings
}

fn purge_basic_and_slack_root_cuts_at_exit(
    env: PurgeResolveEnv<'_>,
    lp: &mut session::LpSession,
    root_trail: &trail::BranchTrail,
    cut_pool: &mut pool::CutPool,
    state: &mut ResumableRootCutLoopState,
    clock_ctx: (
        &mut clock::DetClock,
        &mut clock::GlobalClock,
        &mut metrics::MetricsDelta,
        Option<&clock::CancelToken>,
    ),
) -> Result<ExitPurgeOutcome, search::SearchError> {
    if state.applied_order.is_empty() {
        return Ok(ExitPurgeOutcome::Continue);
    }
    let (det_clock, global_clock, delta, cancel) = clock_ctx;
    let lp_age = env.mip_policy.cuts.stagnation_rounds.get().max(4);
    let dyn_statuses: BTreeMap<basis::DynamicRowId, basis::BasisStatus> =
        lp.dynamic_row_statuses().into_iter().collect();
    det_clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(state.applied_order.len().saturating_add(dyn_statuses.len()))
            .unwrap_or(u64::MAX),
    );

    let mut purge_ids: Vec<(basis::DynamicRowId, row_origin::RowRef)> = Vec::new();
    let mut kept_order = Vec::with_capacity(state.applied_order.len());
    let mut all_basic_only = true;
    for &(mark, dyn_id, rref) in &state.applied_order {
        let status = dyn_statuses.get(&dyn_id).copied();
        let is_basic = status == Some(basis::BasisStatus::Basic);
        let is_stale = cut_pool.entry(rref).is_none()
            || state.slack_streaks.get(&rref).copied().unwrap_or(0) >= lp_age;
        if is_basic || is_stale {
            if !is_basic {
                all_basic_only = false;
            }
            purge_ids.push((dyn_id, rref));
        } else {
            kept_order.push((mark, dyn_id, rref));
        }
    }

    if purge_ids.is_empty() {
        return Ok(ExitPurgeOutcome::Continue);
    }

    let ids_only: Vec<basis::DynamicRowId> = purge_ids.iter().map(|&(id, _)| id).collect();
    let mark_before = lp.dynamic_cut_mark();
    lp.deactivate_dynamic_cuts(&ids_only)?;
    let compacted = lp.dynamic_cut_mark() < mark_before;
    state.applied_order = kept_order;
    for (dyn_id, rref) in purge_ids {
        state.applied_dyn_rows.remove(&dyn_id);
        state.slack_streaks.remove(&rref);
        cut_pool.mark_dormant(rref);
    }
    if compacted {
        reapply_trail_fixings_to_lp(&env.ctx.problems.problem, root_trail, lp);
        resync_applied_order_after_compaction(
            lp,
            cut_pool,
            &mut state.applied_dyn_rows,
            &mut state.applied_order,
            det_clock,
        );
    }

    if !all_basic_only || compacted || state.last_primals.is_none() {
        state.last_primals = None;
        match resolve_after_purge(
            env,
            lp,
            &mut state.root_node,
            (det_clock, global_clock, delta, cancel),
        )? {
            PurgeResolveResult::StopOrClose(outcome) => {
                return Ok(ExitPurgeOutcome::EarlyReturn(outcome));
            }
            PurgeResolveResult::StopCutting => {}
            PurgeResolveResult::Resolved { primals, .. } => {
                if primals.is_some() {
                    state.last_primals = primals;
                }
            }
        }
    }

    Ok(ExitPurgeOutcome::Continue)
}

enum PurgeResolveResult {
    StopOrClose(RootCutLoopOutcome),
    StopCutting,
    Resolved {
        primals: Option<Vec<f64>>,
        lp_work: u64,
    },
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

    let mut lp_pol = mip_policy.lp_bridge;
    lp_pol.max_node_pivots = policy::PositiveCount::const_new(row_pivots);
    lp_pol.node_work_cap = policy::DetBudget::from_sub_ticks(final_sub.max(1));
    session::LpRequest::from_policy(&lp_pol).with_reduced_costs(policy::Switch::On)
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
    has_frac_lazy: bool,
    safe_bound: milp_simplex::bound::Safe,
) -> Option<RootCutLoopOutcome> {
    let exact_lb = ctx.objective.bound_from_safe(safe_bound.value());
    if node.bound.lower.as_ref().is_none_or(|old| exact_lb > *old) {
        node.bound.lower = Some(exact_lb);
    }
    if !has_frac_lazy
        && let Some(inc) = initial_incumbent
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
            state: None,
        });
    }
    if let clock::CheckOutcome::Stop(reason) = global_check {
        return Some(RootCutLoopOutcome::Stopped {
            reason,
            best_dual_bound: node.bound.lower.clone(),
            state: None,
        });
    }

    None
}

struct PurgeResolveEnv<'a> {
    ctx: &'a state::LevelContext,
    mip_policy: &'a policy::MipPolicy,
    initial_incumbent: Option<&'a search::IncumbentRecord>,
    has_frac_lazy: bool,
    cancel_atomic: Option<&'a std::sync::atomic::AtomicBool>,
}

/// Never drops an LP outcome after purging cuts (`resolve_after_purge`); preserves infeasibility,
/// improved safe dual bounds, and deterministic stops cleanly.
fn resolve_after_purge(
    env: PurgeResolveEnv<'_>,
    lp: &mut session::LpSession,
    node: &mut store::StoredNode,
    clock_ctx: (
        &mut clock::DetClock,
        &mut clock::GlobalClock,
        &mut metrics::MetricsDelta,
        Option<&clock::CancelToken>,
    ),
) -> Result<PurgeResolveResult, search::SearchError> {
    let PurgeResolveEnv {
        ctx,
        mip_policy,
        initial_incumbent,
        has_frac_lazy,
        cancel_atomic,
    } = env;
    let (det_clock, global_clock, delta, cancel) = clock_ctx;
    if let clock::CheckOutcome::Stop(reason) =
        flush_clock_and_check(det_clock, global_clock, mip_policy, cancel)
    {
        return Ok(PurgeResolveResult::StopOrClose(
            RootCutLoopOutcome::Stopped {
                reason,
                best_dual_bound: node.bound.lower.clone(),
                state: None,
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
    delta.lp_solves = delta.lp_solves.saturating_add(1);
    delta.simplex_pivots = delta.simplex_pivots.saturating_add(lp.last_solve_pivots());
    let lp_delta = det_clock.spent_sub_ticks().saturating_sub(t_before);
    delta.add_phase_sub_ticks(metrics::Phase::RootLp, lp_delta);
    delta.node_lp_sub_ticks = delta.node_lp_sub_ticks.saturating_add(lp_delta);
    let check = flush_clock_and_check(det_clock, global_clock, mip_policy, cancel);

    match outcome {
        session::LpOutcome::Infeasible { .. } => Ok(PurgeResolveResult::StopOrClose(
            RootCutLoopOutcome::Infeasible,
        )),
        session::LpOutcome::Cutoff { safe_bound } => {
            if let Some(res) =
                handle_cutoff_outcome(ctx, node, initial_incumbent, has_frac_lazy, safe_bound)
            {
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
            if eval::should_polish_dual_bound(
                mip_policy.cert.mode,
                initial_incumbent.map(|i| &i.point.objective),
                node.bound.lower.as_ref(),
            ) {
                polish_root_lp_dual_bound(
                    ctx,
                    mip_policy,
                    lp,
                    initial_incumbent.map(|i| &i.point.objective),
                    &mut node.bound.lower,
                    (det_clock, global_clock, delta),
                    cancel_atomic,
                );
            }
            if !has_frac_lazy
                && let Some(inc) = initial_incumbent
                && node
                    .bound
                    .lower
                    .as_ref()
                    .is_some_and(|lb| *lb >= inc.point.objective)
            {
                return Ok(PurgeResolveResult::StopOrClose(
                    RootCutLoopOutcome::Optimal {
                        incumbent: inc.clone(),
                        dual_bound: node
                            .bound
                            .lower
                            .clone()
                            .unwrap_or_else(|| inc.point.objective.clone()),
                        reduced_costs: lp.take_reduced_costs().map(Box::new),
                    },
                ));
            }
            Ok(PurgeResolveResult::Resolved {
                primals: Some(primal),
                lp_work: lp_delta,
            })
        }
        session::LpOutcome::Unsolved { cause, bound } => {
            if let Some(res) = handle_unsolved_outcome(ctx, node, cause, bound, check) {
                return Ok(PurgeResolveResult::StopOrClose(res));
            }
            Ok(PurgeResolveResult::StopCutting)
        }
    }
}

pub(crate) fn polish_root_lp_dual_bound(
    ctx: &state::LevelContext,
    mip_policy: &policy::MipPolicy,
    lp: &mut session::LpSession,
    incumbent: Option<&number::Rational>,
    root_lb: &mut Option<number::Rational>,
    clock_ctx: (
        &mut clock::DetClock,
        &mut clock::GlobalClock,
        &mut metrics::MetricsDelta,
    ),
    cancel_atomic: Option<&std::sync::atomic::AtomicBool>,
) {
    if !eval::should_polish_dual_bound(mip_policy.cert.mode, incumbent, root_lb.as_ref()) {
        return;
    }
    let (det_clock, global_clock, delta) = clock_ctx;
    let Some(frame_cap) = search::remaining_work_sub_ticks(mip_policy, global_clock)
        .map_or(Some(u64::MAX / 2), |rem| (rem > 0).then_some(rem))
    else {
        return;
    };
    let before = det_clock.spent_sub_ticks();
    let mut frame = det_clock.push_stop_frame_sub_ticks(frame_cap);
    let pol = eval::polish_optimal_dual_bound(
        lp,
        eval::DualPolishRequest {
            ctx,
            certified: mip_policy.cert.mode,
            incumbent,
            raw_lp_bound: None,
            current_lb: root_lb.as_ref(),
            cancel: cancel_atomic,
        },
        frame.clock_mut(),
    );
    let _ = frame.finish();
    let spent = det_clock.spent_sub_ticks().saturating_sub(before);
    if spent > 0 {
        delta.add_phase_sub_ticks(metrics::Phase::RootLp, spent);
        delta.node_lp_sub_ticks = delta.node_lp_sub_ticks.saturating_add(spent);
        let d = det_clock.take_delta();
        global_clock.merge_deltas([d]);
    }
    pol.apply_monotone(root_lb);
}

fn compute_regime_round_cap(
    problem: &problem::Problem,
    cut_loop: &policy::CutLoopPolicy,
    cuts_root_rounds: u32,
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
    base.min(cuts_root_rounds).max(1)
}

/// The measured root LP cost; the clock's LP families also hold heuristic re-solves, so they
/// only stand in when the root LP was not measured.
fn measured_root_lp_sub_ticks(root_lp_sub_ticks: u64, det_clock: &clock::DetClock) -> u64 {
    match root_lp_sub_ticks {
        0 => lp_sub_ticks_from_clock(det_clock),
        measured => measured,
    }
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

fn update_cut_slack_streaks(
    lp: &session::LpSession,
    cut_pool: &mut pool::CutPool,
    primal: &[f64],
    applied_order: &[(usize, basis::DynamicRowId, row_origin::RowRef)],
    slack_streaks: &mut BTreeMap<row_origin::RowRef, u32>,
    det_clock: &mut clock::DetClock,
) {
    if applied_order.is_empty() {
        return;
    }
    let dyn_statuses: BTreeMap<basis::DynamicRowId, basis::BasisStatus> =
        lp.dynamic_row_statuses().into_iter().collect();
    let mut scan_ops = applied_order.len().saturating_add(dyn_statuses.len());
    for &(_, dyn_id, rref) in applied_order {
        let Some(entry) = cut_pool.entry(rref) else {
            slack_streaks.insert(rref, u32::MAX);
            continue;
        };
        scan_ops = scan_ops.saturating_add(entry.cut.terms().len());
        let status = dyn_statuses.get(&dyn_id).copied();
        if round::is_active_cut_slack(&entry.cut, primal, status) {
            let streak = slack_streaks.entry(rref).or_insert(0);
            *streak = streak.saturating_add(1);
        } else {
            slack_streaks.insert(rref, 0);
            cut_pool.mark_active(rref);
        }
    }
    det_clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(scan_ops).unwrap_or(u64::MAX),
    );
}

fn deactivate_stale_cuts_and_age_pool(
    mip_policy: &policy::MipPolicy,
    lp: &mut session::LpSession,
    cut_pool: &mut pool::CutPool,
    applied_dyn_rows: &mut BTreeMap<basis::DynamicRowId, row_origin::RowRef>,
    applied_order: &mut Vec<(usize, basis::DynamicRowId, row_origin::RowRef)>,
    slack_streaks: &mut BTreeMap<row_origin::RowRef, u32>,
    det_clock: &mut clock::DetClock,
) -> Result<(usize, bool), search::SearchError> {
    deactivate_stale_cuts_and_age_pool_with_age(
        mip_policy,
        lp,
        cut_pool,
        (applied_dyn_rows, applied_order, slack_streaks),
        None,
        det_clock,
    )
}

type RootCutTrackers<'a> = (
    &'a mut BTreeMap<basis::DynamicRowId, row_origin::RowRef>,
    &'a mut Vec<(usize, basis::DynamicRowId, row_origin::RowRef)>,
    &'a mut BTreeMap<row_origin::RowRef, u32>,
);

fn deactivate_stale_cuts_and_age_pool_with_age(
    mip_policy: &policy::MipPolicy,
    lp: &mut session::LpSession,
    cut_pool: &mut pool::CutPool,
    trackers: RootCutTrackers<'_>,
    lp_age_override: Option<u32>,
    det_clock: &mut clock::DetClock,
) -> Result<(usize, bool), search::SearchError> {
    let (applied_dyn_rows, applied_order, slack_streaks) = trackers;
    let base_lp_age = mip_policy.cuts.stagnation_rounds.get().max(4);
    let lp_age = lp_age_override.map_or(base_lp_age, |ov| ov.min(base_lp_age).max(1));
    let pool_age = base_lp_age.saturating_mul(2).max(8);

    det_clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(
            applied_order
                .len()
                .saturating_add(cut_pool.active_len())
                .saturating_add(cut_pool.reusable_dormant_len()),
        )
        .unwrap_or(u64::MAX),
    );

    let mut stale_ids = Vec::new();
    let mut kept_order = Vec::with_capacity(applied_order.len());
    for &(mark, dyn_id, rref) in applied_order.iter() {
        let is_stale = cut_pool.entry(rref).is_none()
            || slack_streaks.get(&rref).copied().unwrap_or(0) >= lp_age;
        if is_stale {
            stale_ids.push((dyn_id, rref));
        } else {
            kept_order.push((mark, dyn_id, rref));
        }
    }

    let deactivated = stale_ids.len();
    let mut compacted = false;
    if !stale_ids.is_empty() {
        let ids_only: Vec<basis::DynamicRowId> = stale_ids.iter().map(|&(id, _)| id).collect();
        let mark_before = lp.dynamic_cut_mark();
        lp.deactivate_dynamic_cuts(&ids_only)?;
        compacted = lp.dynamic_cut_mark() < mark_before;
        *applied_order = kept_order;
        for (dyn_id, rref) in stale_ids {
            applied_dyn_rows.remove(&dyn_id);
            slack_streaks.remove(&rref);
            cut_pool.mark_dormant(rref);
        }
    }

    // Never evict a pool entry while its RowRef remains tracked in `applied_dyn_rows`;
    // parked deactivated cuts age smoothly up to `pool_age` so they remain re-offerable.
    let live_rrefs: Vec<row_origin::RowRef> = applied_dyn_rows.values().copied().collect();
    for rref in live_rrefs {
        if cut_pool
            .entry(rref)
            .is_some_and(|e| !e.sticky && e.age >= pool_age)
        {
            cut_pool.mark_active(rref);
        }
    }
    let _purged = cut_pool.age_and_purge_reusable(pool_age);

    Ok((deactivated, compacted))
}

fn reapply_trail_fixings_to_lp(
    prob: &problem::Problem,
    root_trail: &trail::BranchTrail,
    lp: &mut session::LpSession,
) {
    for entry in root_trail.kernel().entries() {
        if prob.columns().get(entry.column).is_some() {
            let _ = lp.tighten_column(entry.column, entry.side, entry.applied);
        }
    }
}

fn resync_applied_order_after_compaction(
    lp: &session::LpSession,
    cut_pool: &pool::CutPool,
    applied_dyn_rows: &mut BTreeMap<basis::DynamicRowId, row_origin::RowRef>,
    applied_order: &mut Vec<(usize, basis::DynamicRowId, row_origin::RowRef)>,
    det_clock: &mut clock::DetClock,
) {
    let live_ids: Vec<basis::DynamicRowId> = lp
        .dynamic_row_statuses()
        .into_iter()
        .map(|(id, _)| id)
        .collect();
    if live_ids.len() == applied_order.len() {
        det_clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(applied_order.len()).unwrap_or(u64::MAX),
        );
        applied_dyn_rows.clear();
        for (idx, ((mark, dyn_id, rref), new_id)) in
            applied_order.iter_mut().zip(live_ids).enumerate()
        {
            *mark = idx;
            *dyn_id = new_id;
            applied_dyn_rows.insert(new_id, *rref);
        }
        return;
    }

    let live_pos: BTreeMap<basis::DynamicRowId, usize> = live_ids
        .iter()
        .enumerate()
        .map(|(idx, &id)| (id, idx))
        .collect();
    let active_rows = lp.active_dynamic_cut_rows();
    det_clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(active_rows.len().saturating_add(applied_order.len())).unwrap_or(u64::MAX),
    );
    type CutRowKey<'a> = ((Option<i64>, Option<i64>), &'a [(problem::column::Id, i64)]);

    let mut active_by_terms: BTreeMap<CutRowKey<'_>, Vec<usize>> = BTreeMap::new();
    for (pos, row) in active_rows.iter().enumerate() {
        active_by_terms
            .entry((row.range.bounds(), row.terms))
            .or_default()
            .push(pos);
    }
    let mut used_active = vec![false; active_rows.len()];
    let mut retained = Vec::with_capacity(applied_order.len().min(active_rows.len()));
    let mut unmatched = Vec::new();

    for &(_, dyn_id, rref) in applied_order.iter() {
        if let Some(&pos) = live_pos.get(&dyn_id) {
            if let Some(slot) = used_active.get_mut(pos) {
                *slot = true;
            }
            retained.push((pos, dyn_id, rref));
        } else {
            unmatched.push(rref);
        }
    }

    for rref in unmatched {
        let Some(entry) = cut_pool.entry(rref) else {
            continue;
        };
        let target_bounds = domain::Range::AtMost(entry.cut.upper()).bounds();
        if let Some(positions) = active_by_terms.get(&(target_bounds, entry.cut.terms()))
            && let Some(&pos) = positions
                .iter()
                .find(|&&idx| !used_active.get(idx).copied().unwrap_or(true))
            && let Some(row) = active_rows.get(pos)
        {
            if let Some(slot) = used_active.get_mut(pos) {
                *slot = true;
            }
            retained.push((pos, row.row_id, rref));
        }
    }

    retained.sort_by_key(|&(pos, _, _)| pos);
    applied_dyn_rows.clear();
    for &(_, dyn_id, rref) in &retained {
        applied_dyn_rows.insert(dyn_id, rref);
    }
    *applied_order = retained;
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use milp_core::problem::{builder, constraint, objective};
    use milp_core::{clock, domain, row_origin};
    use milp_cuts::cuts::pool;
    use milp_model::kernel::{cut, cut_proof};
    use milp_model::lp_bridge::{basis, session};
    use milp_model::policy;

    fn sample_cut(
        prob_val: milp_core::space::validity::Validity,
        terms: Vec<(milp_core::problem::column::Id, i64)>,
        upper: i64,
    ) -> cut::Cut {
        let proof = cut_proof::CutProof::combined(
            prob_val,
            cut_proof::CombinedProof::new(Vec::new(), Vec::new(), 1, cut_proof::RoundMode::Exact),
        );
        cut::Cut::new(cut::SeparatorSlot::Mir, terms, upper, proof).expect("cut")
    }

    #[test]
    fn root_lp_seed_ignores_heuristic_lp_work_on_the_clock() {
        for heur_lp in [1_u64, 1_000, 1_000_000] {
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            clk.record(clock::CounterFamily::Engine, heur_lp);
            let on_clock = super::lp_sub_ticks_from_clock(&clk);
            assert!(on_clock > 0);
            for root_lp in [1_u64, 1_000, 1_000_000] {
                assert_eq!(super::measured_root_lp_sub_ticks(root_lp, &clk), root_lp);
            }
            assert_eq!(super::measured_root_lp_sub_ticks(0, &clk), on_clock);
        }
    }

    #[test]
    fn lp_deactivation_parks_cuts_in_pool_and_never_evicts_applied_rows() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().expect("x0");
        let x1 = mb.add_binary().expect("x1");
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("row");
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = mb.build().expect("prob");
        let mip = policy::MipPolicy::default();
        let mut lp = session::LpSession::from_problem(&prob, mip.lp_bridge).expect("lp");
        let mut cut_pool = pool::CutPool::with_capacity(16);

        let c_interior = sample_cut(prob.validity(), vec![(x0, 1)], 1);
        let c_tail = sample_cut(prob.validity(), vec![(x1, 1)], 1);
        let ref_interior = cut_pool.insert(c_interior.clone()).expect("ins1").row_ref;
        let ref_tail = cut_pool.insert(c_tail.clone()).expect("ins2").row_ref;

        let mark0 = lp.dynamic_cut_mark();
        let id0 = lp
            .append_integer_row(
                c_interior.terms(),
                domain::Range::AtMost(c_interior.upper()),
            )
            .expect("app0");
        let mark1 = lp.dynamic_cut_mark();
        let id1 = lp
            .append_integer_row(c_tail.terms(), domain::Range::AtMost(c_tail.upper()))
            .expect("app1");

        let mut applied_dyn_rows: BTreeMap<basis::DynamicRowId, row_origin::RowRef> =
            BTreeMap::from([(id0, ref_interior), (id1, ref_tail)]);
        let mut applied_order = vec![(mark0, id0, ref_interior), (mark1, id1, ref_tail)];
        // Interior cut is stale (>= 4), active cut blocks tail? No, mark tail stale at 4 and
        // keep interior at 0 first, then verify tail is deactivated at lp_age=4 yet parked in pool.
        let mut slack_streaks: BTreeMap<row_origin::RowRef, u32> =
            BTreeMap::from([(ref_interior, 0), (ref_tail, 4)]);

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let (deactivated, _) = super::deactivate_stale_cuts_and_age_pool(
            &mip,
            &mut lp,
            &mut cut_pool,
            &mut applied_dyn_rows,
            &mut applied_order,
            &mut slack_streaks,
            &mut clk,
        )
        .expect("deactivate");
        assert!(clk.spent_sub_ticks() > 0);
        assert_eq!(deactivated, 1);
        assert!(
            cut_pool.entry(ref_tail).is_some(),
            "deactivated cut must stay parked in pool"
        );
        assert!(cut_pool.entry(ref_interior).is_some());

        // Interior stale cut (`streak = 10`) is deactivated while live `ref_tail` (`streak = 0`)
        // remains active in `applied_dyn_rows`, parked cleanly in `cut_pool`, and is never evicted.
        let id2 = lp
            .append_integer_row(c_tail.terms(), domain::Range::AtMost(c_tail.upper()))
            .expect("app2");
        applied_dyn_rows.insert(id2, ref_tail);
        applied_order.push((lp.dynamic_cut_mark(), id2, ref_tail));
        slack_streaks.insert(ref_interior, 10);
        slack_streaks.insert(ref_tail, 0);

        let (deact_int, _) = super::deactivate_stale_cuts_and_age_pool(
            &mip,
            &mut lp,
            &mut cut_pool,
            &mut applied_dyn_rows,
            &mut applied_order,
            &mut slack_streaks,
            &mut clk,
        )
        .expect("interior deactivate");
        assert_eq!(deact_int, 1);
        assert!(applied_dyn_rows.values().any(|&r| r == ref_tail));
        assert!(
            cut_pool.entry(ref_interior).is_some(),
            "deactivated interior cut stays parked in pool"
        );

        for _ in 0..10 {
            let _ = super::deactivate_stale_cuts_and_age_pool(
                &mip,
                &mut lp,
                &mut cut_pool,
                &mut applied_dyn_rows,
                &mut applied_order,
                &mut slack_streaks,
                &mut clk,
            )
            .expect("age");
            assert!(
                cut_pool.entry(ref_tail).is_some(),
                "CutPool entry in applied_dyn_rows must never be evicted"
            );
        }
    }

    #[test]
    fn deactivate_stale_root_cuts_preserves_live_pool_entries_and_separates_ages() {
        use std::sync::Arc;

        use milp_core::space::{node, validity};
        use milp_model::kernel::model;
        use milp_model::lp_bridge::direct;

        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let tag = constraint::Tag::new(0);
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();
        let lowered = Arc::new(direct::lower_kernel_model(&km).unwrap());
        let mip_policy = policy::MipPolicy::default();
        let mut lp = session::LpSession::from_lowered(lowered, mip_policy.lp_bridge);

        let make_cut = |col: milp_core::problem::column::Id, upper: i64| {
            let proof = cut_proof::CutProof::combined(
                validity::Validity::below(node::NodeId::new(0, 0)),
                cut_proof::CombinedProof::new(
                    vec![(
                        cut_proof::RowPremise::problem(
                            constraint::Id::new(0),
                            domain::Side::Upper,
                            1,
                            1,
                        ),
                        1,
                    )],
                    Vec::new(),
                    1,
                    cut_proof::RoundMode::Exact,
                ),
            );
            cut::Cut::new(cut::SeparatorSlot::Mir, vec![(col, 1)], upper, proof).expect("cut")
        };

        let mut cut_pool = pool::CutPool::with_capacity(16);
        let c0 = make_cut(x0, 1);
        let c1 = make_cut(x1, 1);
        let r0 = cut_pool.insert(c0.clone()).expect("s0").row_ref;
        let r1 = cut_pool.insert(c1.clone()).expect("s1").row_ref;

        let m0 = lp.dynamic_cut_mark();
        let d0 = lp
            .append_integer_row(c0.terms(), domain::Range::AtMost(c0.upper()))
            .expect("d0");
        lp.set_dynamic_cut_ref(d0, r0);
        let m1 = lp.dynamic_cut_mark();
        let d1 = lp
            .append_integer_row(c1.terms(), domain::Range::AtMost(c1.upper()))
            .expect("d1");
        lp.set_dynamic_cut_ref(d1, r1);

        let mut applied_dyn_rows: BTreeMap<basis::DynamicRowId, row_origin::RowRef> =
            BTreeMap::new();
        applied_dyn_rows.insert(d0, r0);
        applied_dyn_rows.insert(d1, r1);
        let mut applied_order = vec![(m0, d0, r0), (m1, d1, r1)];
        let mut slack_streaks = BTreeMap::new();
        slack_streaks.insert(r0, 3);
        slack_streaks.insert(r1, 0);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());

        for _ in 0..10 {
            let (deact, _) = super::deactivate_stale_cuts_and_age_pool(
                &mip_policy,
                &mut lp,
                &mut cut_pool,
                &mut applied_dyn_rows,
                &mut applied_order,
                &mut slack_streaks,
                &mut clk,
            )
            .expect("age ok");
            assert_eq!(deact, 0);
            assert!(cut_pool.entry(r0).is_some());
            assert!(cut_pool.entry(r1).is_some());
        }

        slack_streaks.insert(r1, 3);
        let (deact_3, _) = super::deactivate_stale_cuts_and_age_pool(
            &mip_policy,
            &mut lp,
            &mut cut_pool,
            &mut applied_dyn_rows,
            &mut applied_order,
            &mut slack_streaks,
            &mut clk,
        )
        .expect("streak 3 ok");
        assert_eq!(deact_3, 0, "lp_age = 4 must retain streak-3 cut in LP");

        slack_streaks.insert(r1, 4);
        let (deact_4, _) = super::deactivate_stale_cuts_and_age_pool(
            &mip_policy,
            &mut lp,
            &mut cut_pool,
            &mut applied_dyn_rows,
            &mut applied_order,
            &mut slack_streaks,
            &mut clk,
        )
        .expect("streak 4 ok");
        assert_eq!(deact_4, 1);
        assert_eq!(applied_dyn_rows.len(), 1);
        assert!(cut_pool.entry(r1).is_some());

        slack_streaks.insert(r0, 4);
        let (deact_r0, _) = super::deactivate_stale_cuts_and_age_pool(
            &mip_policy,
            &mut lp,
            &mut cut_pool,
            &mut applied_dyn_rows,
            &mut applied_order,
            &mut slack_streaks,
            &mut clk,
        )
        .expect("r0 streak 4 ok");
        assert_eq!(deact_r0, 1);
        assert!(applied_dyn_rows.is_empty());
        assert!(cut_pool.entry(r1).is_some());
    }

    #[test]
    fn resync_applied_order_retains_surviving_ids_on_length_mismatch() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().expect("x0");
        let x1 = mb.add_binary().expect("x1");
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("row");
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 2)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = mb.build().expect("prob");
        let mip = policy::MipPolicy::default();
        let mut lp = session::LpSession::from_problem(&prob, mip.lp_bridge).expect("lp");
        let mut cut_pool = pool::CutPool::with_capacity(16);

        let c_global = sample_cut(prob.validity(), vec![(x0, 1)], 1);
        let c_local = sample_cut(prob.validity(), vec![(x1, 1)], 1);
        let r_local = cut_pool.insert(c_local.clone()).expect("ins").row_ref;

        let _global_id = lp
            .append_global_integer_row(c_global.terms(), domain::Range::AtMost(c_global.upper()))
            .expect("global");
        let mark_local = lp.dynamic_cut_mark();
        let local_id = lp
            .append_integer_row(c_local.terms(), domain::Range::AtMost(c_local.upper()))
            .expect("local");

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let _ = lp
            .solve(
                session::LpRequest::from_policy(&mip.lp_bridge),
                None,
                &mut clk,
            )
            .expect("solve");

        // live_ids has length 2 (global + local), whereas applied_order has length 1 (local only).
        let mut applied_dyn_rows = BTreeMap::from([(local_id, r_local)]);
        let mut applied_order = vec![(mark_local, local_id, r_local)];

        super::resync_applied_order_after_compaction(
            &lp,
            &cut_pool,
            &mut applied_dyn_rows,
            &mut applied_order,
            &mut clk,
        );
        assert_eq!(applied_order.len(), 1);
        assert_eq!(applied_dyn_rows.get(&local_id), Some(&r_local));
    }

    #[test]
    fn oversize_efficacy_mult_scales_proportionally() {
        use milp_cuts::cuts::{exact, pool_select, settings};

        let mut mb = builder::Builder::new();
        let x0 = mb.add_integer(0, 100).expect("x0");
        let x1 = mb.add_integer(0, 100).expect("x1");
        let r0 = mb
            .add_linear_domain(
                vec![(x0, 1), (x1, 1)],
                domain::Range::AtLeast(1),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = mb.build().expect("prob");
        let col_sides = exact::read_col_bound_sides(&prob);
        let base_cfg = settings::CutSettings::from_policy(policy::CutsPolicy::default());
        let eff_floor = base_cfg.structural.min_efficacy.approximate();
        assert!((eff_floor - 1e-4).abs() < 1e-12);

        let proof = cut_proof::CutProof::combined(
            prob.validity(),
            cut_proof::CombinedProof::new(
                vec![(
                    cut_proof::RowPremise::problem(r0, domain::Side::Lower, 1, 1),
                    1,
                )],
                Vec::new(),
                1,
                cut_proof::RoundMode::Exact,
            ),
        );

        let mut cut_pool = pool::CutPool::with_capacity(16);
        for k in 0..4_i64 {
            let c = sample_cut(prob.validity(), vec![(x0, k + 1), (x1, 1)], k + 2);
            let _ = cut_pool.insert(c).expect("pool insert");
        }

        // Sweep oversize_efficacy_mult in {1, 10, 50} and verify threshold strictly equals
        // mult * eff_floor (no collapse to 0.05 -> 1.0 or 0.001 rounding cliff).
        for mult in [1_u32, 10, 50] {
            let mut cut_loop = policy::CutLoopPolicy::default();
            cut_loop.oversize_pool_trigger = policy::PositiveCount::const_new(4);
            cut_loop.oversize_efficacy_mult = policy::PositiveCount::const_new(mult);
            let eff_cfg = super::apply_oversize_pool_filtering(base_cfg, cut_pool.len(), &cut_loop);
            let expected_floor = f64::from(mult) * eff_floor;
            let actual_floor = eff_cfg.structural.min_efficacy.approximate();
            assert!(
                (actual_floor - expected_floor).abs() < 1e-9,
                "mult={mult}: expected {expected_floor}, got {actual_floor}"
            );

            // Construct cuts straddling `expected_floor` using `x0 <= 1` with norm = 1.
            // At point = [1.0 + expected_floor * 0.9, 0.0], efficacy is 0.9 * expected_floor (rejected).
            // At point = [1.0 + expected_floor * 1.1, 0.0], efficacy is 1.1 * expected_floor (accepted).
            let cand_cut = cut::Cut::new(cut::SeparatorSlot::Mir, vec![(x0, 1)], 1, proof.clone())
                .expect("cand");

            let below_pt = [1.0 + expected_floor * 0.9, 0.0];
            let below_sel = pool_select::select_cuts(
                &pool_select::SelectionRequest::new(
                    &prob, &col_sides, &below_pt, None, &eff_cfg, 8, 1_024,
                ),
                vec![cand_cut.clone()],
            );
            assert!(
                below_sel.accepted.is_empty(),
                "mult={mult}: cut with 0.9 * mult * eff_floor must be rejected"
            );

            let above_pt = [1.0 + expected_floor * 1.1, 0.0];
            let above_sel = pool_select::select_cuts(
                &pool_select::SelectionRequest::new(
                    &prob, &col_sides, &above_pt, None, &eff_cfg, 8, 1_024,
                ),
                vec![cand_cut],
            );
            assert_eq!(
                above_sel.accepted.len(),
                1,
                "mult={mult}: cut with 1.1 * mult * eff_floor must be accepted"
            );
        }
    }

    #[test]
    fn end_of_root_purge_drops_basic_cuts_to_dormant_preserving_basis() {
        use std::sync::Arc;

        use milp_model::kernel::metrics;

        use crate::branch::{state, store};

        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().expect("x0");
        let x1 = mb.add_binary().expect("x1");
        mb.add_linear_domain(
            vec![(x0, 2), (x1, 2)],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("r0");
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 3), (x1, 5)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = Arc::new(mb.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = state::LevelContext::new(bundle, 0, None);
        let mip = policy::MipPolicy::default();
        let mut lp =
            session::LpSession::from_problem(&ctx.problems.problem, mip.lp_bridge).expect("lp");
        let root_trail =
            crate::branch::trail::BranchTrail::from_problem(&ctx.problems.problem).expect("trail");
        let mut cut_pool = pool::CutPool::with_capacity(16);

        // Slack cut `x0 + x1 <= 2` (will be Basic at optimal point [0.5, 0.0]) and
        // tight active cut `-x0 <= -1` (i.e. `x0 >= 1`, binding at optimal point [1.0, 0.0]).
        let basic_cut = sample_cut(prob.validity(), vec![(x0, 1), (x1, 1)], 2);
        let tight_cut = sample_cut(prob.validity(), vec![(x0, -1)], -1);
        let r_basic = cut_pool.insert(basic_cut.clone()).expect("ins_b").row_ref;
        let r_tight = cut_pool.insert(tight_cut.clone()).expect("ins_t").row_ref;
        cut_pool.mark_active(r_basic);
        cut_pool.mark_active(r_tight);

        let m_basic = lp.dynamic_cut_mark();
        let d_basic = lp
            .append_integer_row(basic_cut.terms(), domain::Range::AtMost(basic_cut.upper()))
            .expect("d_basic");
        lp.set_dynamic_cut_ref(d_basic, r_basic);
        let m_tight = lp.dynamic_cut_mark();
        let d_tight = lp
            .append_integer_row(tight_cut.terms(), domain::Range::AtMost(tight_cut.upper()))
            .expect("d_tight");
        lp.set_dynamic_cut_ref(d_tight, r_tight);

        let mut det_clock =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut global_clock = clock::GlobalClock::new(clock::FamilyWeights::default());
        let mut delta = metrics::MetricsDelta::default();
        let session::LpOutcome::Optimal { primal, .. } = lp
            .solve(
                session::LpRequest::from_policy(&mip.lp_bridge),
                None,
                &mut det_clock,
            )
            .expect("solve")
        else {
            panic!("expected optimal");
        };

        let mut root_state = super::ResumableRootCutLoopState {
            root_node: store::StoredNode::root(milp_core::space::node::NodeId::new(0, 0), 0),
            last_primals: Some(primal),
            controller: milp_cuts::cuts::scheduler::CutLoopController::new(
                mip.cuts,
                milp_cuts::cuts::scheduler::ContextMode::Root,
                1,
                2,
                1_000,
                None,
            ),
            max_rounds: 4,
            rounds_done: 1,
            applied_refs_total: 2,
            lazy_rounds_done: 0,
            pending_deferred_purge: false,
            pending_resync_after_compaction: false,
            need_initial_lp_reseed: false,
            best_reduced_costs: None,
            applied_dyn_rows: BTreeMap::from([(d_basic, r_basic), (d_tight, r_tight)]),
            applied_order: vec![(m_basic, d_basic, r_basic), (m_tight, d_tight, r_tight)],
            slack_streaks: BTreeMap::from([(r_basic, 1), (r_tight, 0)]),
            pending_purge_lp_work: 0,
        };

        let lp_solves_before = delta.lp_solves;
        let outcome = super::purge_basic_and_slack_root_cuts_at_exit(
            super::PurgeResolveEnv {
                ctx: &ctx,
                mip_policy: &mip,
                initial_incumbent: None,
                has_frac_lazy: false,
                cancel_atomic: None,
            },
            &mut lp,
            &root_trail,
            &mut cut_pool,
            &mut root_state,
            (&mut det_clock, &mut global_clock, &mut delta, None),
        )
        .expect("exit purge");
        assert!(matches!(outcome, super::ExitPurgeOutcome::Continue));
        // Only Basic cut was deactivated without compaction -> 0 extra LP solves!
        assert_eq!(delta.lp_solves, lp_solves_before);
        assert_eq!(
            cut_pool.entry(r_basic).map(|e| e.state),
            Some(pool::PoolEntryState::Dormant)
        );
        assert_eq!(
            cut_pool.entry(r_tight).map(|e| e.state),
            Some(pool::PoolEntryState::ActiveInLp)
        );
        assert_eq!(lp.dynamic_cut_count(), 1);
    }
}
