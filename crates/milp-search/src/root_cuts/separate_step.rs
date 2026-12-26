//! Cut separation, pool application, fractional lazy callbacks, and root fixing promotion.

use std::ops::ControlFlow;

use milp_core::{clock, invariant, problem, space};
use milp_cuts::control::{self as scheduler, round};
use milp_cuts::{env as separate, settings};
use milp_model::ablation;
use milp_model::kernel::{metrics, trail as kernel_trail};

use super::prepare;
use crate::branch::{candidate_lazy, reduced_costs, state, trail};
use crate::{self as search, cut_apply};

pub(super) struct SepRoundParams<'a> {
    pub(super) round_driver: &'a round::CutRound,
    pub(super) cut_settings: settings::CutSettings,
    pub(super) ablation: &'a ablation::AblationOverrides,
    pub(super) budget: scheduler::RoundBudget,
    pub(super) round_idx: u32,
}

pub(super) enum SepRoundOutcome {
    Continue {
        added_this_round: usize,
        nnz_this_round: usize,
        work_spent: u64,
    },
    EarlyReturn(super::RootCutLoopOutcome),
}

pub(super) fn separate_and_apply_round(
    lctx: &super::CutLoopCtx<'_>,
    muts: &mut super::CutLoopMut<'_>,
    state: &mut super::ResumableRootCutLoopState,
    lp_primals: &[f64],
    params: SepRoundParams<'_>,
) -> Result<SepRoundOutcome, search::SearchError> {
    let Some((round_out, nnz_headroom)) = run_cut_round(lctx, muts, state, lp_primals, &params)?
    else {
        return Ok(SepRoundOutcome::EarlyReturn(
            super::RootCutLoopOutcome::Stopped {
                reason: clock::StopReason::WorkLimit,
                best_dual_bound: state.root_node.bound.lower.clone(),
                state: None,
            },
        ));
    };
    if let Some(stopped) = prepare::stop_if_exhausted(lctx, muts, state) {
        return Ok(SepRoundOutcome::EarlyReturn(stopped));
    }

    let (mut added_this_round, nnz_this_round) =
        apply_round_cuts(muts, state, &round_out, nnz_headroom)?;

    // Separate fractional lazy callbacks up to the configured root cap.
    let lazy_cap = lctx.mip_policy.search.cut_loop.lazy_cut_root_rounds_cap;
    if lctx.has_frac_lazy && state.counters.lazy_rounds_done < lazy_cap.get() {
        match separate_lazy_rows(lctx, muts, state, lp_primals, params.round_idx)? {
            ControlFlow::Break(outcome) => return Ok(SepRoundOutcome::EarlyReturn(outcome)),
            ControlFlow::Continue(appended_rows) => {
                added_this_round = added_this_round.saturating_add(appended_rows);
            }
        }
    }

    if lctx.mip_policy.cuts.root_fixing.is_on() {
        let promoted = promote_root_trail_fixings(
            &lctx.ctx.problems.problem,
            muts.root_trail.kernel().entries(),
            lctx.ctx.objective.base_validity,
            lctx.ctx.objective.cutoff_validity(),
        );
        if !promoted.is_empty() {
            // Updated entry count is informational; all promoted integer bounds are merged.
            let _ = muts.fixings.merge_fixings(&promoted);
        }
    }

    Ok(SepRoundOutcome::Continue {
        added_this_round,
        nnz_this_round,
        work_spent: round_out.work_spent,
    })
}

/// Separates one round within the remaining global work and charges it, returning the round with
/// the nonzeros the LP can still take; `None` when no work remains.
fn run_cut_round(
    lctx: &super::CutLoopCtx<'_>,
    muts: &mut super::CutLoopMut<'_>,
    state: &mut super::ResumableRootCutLoopState,
    lp_primals: &[f64],
    params: &SepRoundParams<'_>,
) -> Result<Option<(round::CutRoundOutcome, usize)>, search::SearchError> {
    let prob = &lctx.ctx.problems.problem;
    let t_cut = muts.det_clock.spent_sub_ticks();
    let eff_settings = super::phase::apply_oversize_pool_filtering(
        params.cut_settings,
        muts.cut_pool.len(),
        &lctx.mip_policy.search.cut_loop,
    );
    let (_, dyn_nnz_now, dyn_slots_now) = muts.lp.dynamic_cut_footprint();
    if dyn_slots_now > 0 {
        muts.det_clock.record_scan(dyn_slots_now);
    }
    let hard_nnz_headroom = cut_apply::hard_nnz_headroom(lctx.initial_nnz, dyn_nnz_now);
    let mut round_budget = params.budget;
    round_budget.nnz_remaining = round_budget.nnz_remaining.min(hard_nnz_headroom);

    let col_sides = milp_cuts::exact::read_session_col_bound_sides(prob, muts.lp);
    let row_sides = milp_cuts::exact::read_session_row_bound_sides(prob, muts.lp);
    let model_ctx = separate::ModelContext::new(prob, &lctx.ctx.problems.structure);
    let relax_state = separate::RelaxationState::new(&col_sides, &row_sides, lp_primals);
    let scope = separate::SeparationScope::guarded(
        root_validity(lctx.ctx, muts.root_trail)?,
        lctx.ctx.objective.active_level,
    );

    let active_pair_entries = state.ledger.live_entries(muts.cut_pool);
    let active_snaps = cut_apply::active_snapshots_from_pairs(&active_pair_entries);
    let mapping = cut_apply::tableau_mapping_from_pairs(&active_pair_entries);

    let cut_input =
        round::CutRoundInput::new(model_ctx, relax_state, scope, round_budget, eff_settings)
            .with_cancel(lctx.cancel)
            .with_certified(lctx.mip_policy.cert.mode)
            .with_ablation(Some(params.ablation))
            .with_lp_footprint(lctx.initial_nnz, dyn_nnz_now);
    let round_rem = search::remaining_work_sub_ticks(lctx.mip_policy, muts.global_clock);
    if round_rem == Some(0) {
        return Ok(None);
    }
    let round_out = muts
        .det_clock
        .run_with_stop(round_rem, clock::ZeroStop::FloorToOne, |active_clk| {
            params.round_driver.run_with_controller(
                cut_input,
                &active_snaps,
                Some(round::TableauInput {
                    session: muts.lp,
                    mapping: &mapping,
                }),
                muts.cut_pool,
                &mut state.controller,
                active_clk,
            )
        })
        .value;
    if let Some(err) = &round_out.error {
        return Err(cut_fault(err));
    }
    muts.delta
        .record_phase_elapsed(metrics::Phase::RootCuts, t_cut, muts.det_clock);

    Ok(Some((round_out, hard_nnz_headroom)))
}

/// Validity of cuts read off the root relaxation, narrowed by a cutoff bound on the trail.
fn root_validity(
    ctx: &state::LevelContext,
    root_trail: &trail::BranchTrail,
) -> Result<space::validity::ValidityGuard, search::SearchError> {
    let root_guard = space::validity::ValidityGuard::from_authorized(
        ctx.objective.base_validity,
        root_trail.has_sym_taint(),
    );
    if !root_trail.has_cutoff_bound() {
        return Ok(root_guard);
    }
    let cutoff =
        space::validity::ValidityGuard::from_authorized(ctx.objective.cutoff_validity(), false);
    root_guard
        .join(cutoff, None)
        .ok_or_else(|| search::SearchError::Invariant {
            detail: invariant::Error::new(&"root_cuts::separate_step::cutoff_join"),
        })
}

fn cut_fault(err: &milp_cuts::separator::CutError) -> search::SearchError {
    let site = match err {
        milp_cuts::separator::CutError::UnknownFamily { .. } => {
            &"root_cuts::separate_step::unknown_family"
        }
        milp_cuts::separator::CutError::InvalidCut(_) => &"root_cuts::separate_step::invalid_cut",
        milp_cuts::separator::CutError::SinkRejected(_) => {
            &"root_cuts::separate_step::sink_rejected"
        }
    };
    search::SearchError::Invariant {
        detail: invariant::Error::new(site),
    }
}

/// Appends the round's selected cuts to the LP and returns how many rows and nonzeros they added.
fn apply_round_cuts(
    muts: &mut super::CutLoopMut<'_>,
    state: &mut super::ResumableRootCutLoopState,
    round_out: &round::CutRoundOutcome,
    hard_nnz_headroom: usize,
) -> Result<(usize, usize), search::SearchError> {
    let mut active_rrefs = state.ledger.live_refs(muts.cut_pool);
    state.ledger.refresh_tight(muts.cut_pool);

    let mut added_this_round = 0_usize;
    let mut nnz_this_round = 0_usize;
    let batch = cut_apply::collect_bounded_batch(
        muts.cut_pool,
        &round_out.pool_hits,
        &round_out.accepted,
        &round_out.pool_refs,
        hard_nnz_headroom,
        true,
        |rref| active_rrefs.insert(rref),
    );
    if !batch.is_empty() {
        let applied = cut_apply::append_and_bind(muts.lp, muts.cut_pool, batch)?;
        for item in applied {
            if let Some(stamped) = item.stamped {
                state.ledger.track(item.row_id, stamped);
            }
            added_this_round = added_this_round.saturating_add(1);
            nnz_this_round = nnz_this_round.saturating_add(item.cut.terms().len());
        }
    }
    state.counters.applied_refs_total = state
        .counters
        .applied_refs_total
        .saturating_add(added_this_round);

    Ok((added_this_round, nnz_this_round))
}

/// Separates fractional lazy callbacks at the LP point and appends their rows, returning how many
/// it added, or the outcome when they prove the root infeasible.
fn separate_lazy_rows(
    lctx: &super::CutLoopCtx<'_>,
    muts: &mut super::CutLoopMut<'_>,
    state: &mut super::ResumableRootCutLoopState,
    lp_primals: &[f64],
    round_idx: u32,
) -> Result<ControlFlow<super::RootCutLoopOutcome, usize>, search::SearchError> {
    state.counters.lazy_rounds_done = state.counters.lazy_rounds_done.saturating_add(1);
    let t_lazy = muts.det_clock.spent_sub_ticks();
    let problems = &lctx.ctx.problems;
    let Ok(relaxed_orig) = problems
        .postsolve
        .uncrush_relaxed(&space::Relaxed::new(lp_primals.to_vec()))
    else {
        return Ok(ControlFlow::Continue(0));
    };
    let lazy_sep = candidate_lazy::LazyEvaluator::separate_fractional(
        &problems.original_problem,
        &relaxed_orig,
        muts.det_clock,
    );
    if lazy_sep.rows.is_empty() {
        muts.delta
            .record_phase_elapsed(metrics::Phase::RootCuts, t_lazy, muts.det_clock);
        return Ok(ControlFlow::Continue(0));
    }
    let apply_res = candidate_lazy::apply_lazy_rows_to_lp(
        &lazy_sep.rows,
        lctx.ctx,
        muts.cut_pool,
        muts.lp,
        u64::from(round_idx),
        muts.det_clock,
    );
    muts.delta
        .record_phase_elapsed(metrics::Phase::RootCuts, t_lazy, muts.det_clock);
    match apply_res? {
        candidate_lazy::LazyCutApplyOutcome::ProvedInfeasible => {
            Ok(ControlFlow::Break(super::RootCutLoopOutcome::Infeasible))
        }
        candidate_lazy::LazyCutApplyOutcome::Applied { appended_rows, .. } => {
            state.counters.applied_refs_total = state
                .counters
                .applied_refs_total
                .saturating_add(appended_rows);
            Ok(ControlFlow::Continue(appended_rows))
        }
        candidate_lazy::LazyCutApplyOutcome::Unrepresentable => Ok(ControlFlow::Continue(0)),
    }
}

pub(super) fn promote_root_trail_fixings(
    prob: &problem::Problem,
    entries: &[milp_model::kernel::trail::TrailEntry],
    base_validity: milp_core::space::validity::Validity,
    cutoff_validity: milp_core::space::validity::Validity,
) -> Vec<reduced_costs::GlobalFixing> {
    let joined_cutoff = base_validity.join(cutoff_validity);
    let mut seen_cutoff = false;
    entries
        .iter()
        .filter_map(|e| {
            if matches!(e.reason, kernel_trail::TrailReason::ObjectiveCutoff { .. }) {
                seen_cutoff = true;
            }
            let scope_validity = if seen_cutoff {
                joined_cutoff?
            } else {
                base_validity
            };
            prob.columns()
                .get(e.column)
                .filter(|c| c.integrality() == problem::column::Integrality::Integer)
                .map(|_| {
                    reduced_costs::GlobalFixing::new(e.column, e.side, e.applied, scope_validity)
                })
        })
        .collect()
}
