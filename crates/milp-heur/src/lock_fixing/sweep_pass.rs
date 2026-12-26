//! Initial five-corner evaluation and interval sweep pass for lock fixing.

use milp_core::clock;
use milp_model::kernel::{model, structure, trail};
use milp_model::policy;

use super::corners;
use crate::verify::completion_stage::{CompletionTarget, Findings, skeleton};
use crate::{self as heur, adapter_budget, interval_sweep, row_eval, verify};

pub(super) struct InitSweepCtx<'a> {
    pub(super) km: &'a model::Model,
    pub(super) st: &'a structure::Structure,
    pub(super) metrics: &'a super::OrderMetrics,
    pub(super) base_boxes: &'a [trail::ColBox],
    pub(super) lp_policy: &'a policy::LpBridgePolicy,
    pub(super) target: CompletionTarget,
    pub(super) budget: adapter_budget::FrameBudget,
}

pub(super) fn run_initial_sweep_pass(
    ctx: &InitSweepCtx<'_>,
    best_partial: &mut Option<(usize, Vec<i64>)>,
    found: &mut Findings,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<super::LockFixingSuiteResult>, heur::HeurError> {
    let init_sweep_rem = ctx.budget.search_left(clock);
    let frame_budget = ctx.budget.total_sub_ticks;
    if clock.is_frame_expired()
        || init_sweep_rem == Some(0)
        || !frame_budget.is_none_or(|fb| fb >= 4)
        || clock::CancelToken::any_cancelled(cancel)
    {
        return Ok(None);
    }

    let nnz = u64::try_from(ctx.km.total_nnz().max(1)).unwrap_or(1);
    let raw_sweep_cap = clock::DetClock::work_units_to_sub_ticks(nnz.saturating_mul(4).max(1_024));
    let frame_capped_sweep = frame_budget.map_or(raw_sweep_cap, |fb| raw_sweep_cap.min(fb / 4));
    let sweep_cap =
        init_sweep_rem.map_or(frame_capped_sweep, |rem| frame_capped_sweep.min(rem).max(1));
    let mut sweep_frame = clock.push_frame_sub_ticks(sweep_cap);
    let has_continuous = verify::has_continuous_columns(ctx.km);
    let mut swept_sat_vals: Option<Vec<i64>> = None;

    let mut best_corner = corners::evaluate_five_box_corners(
        ctx.km,
        ctx.st,
        &ctx.metrics.obj_coeffs,
        ctx.base_boxes,
        &mut sweep_frame,
    );
    let unwidened_sat = if !sweep_frame.is_expired()
        && let Some(mut inc) =
            row_eval::IncrementalRows::from_model(ctx.km, &best_corner, &mut sweep_frame)
    {
        if !inc.is_all_satisfied() {
            let _ = interval_sweep::sweep_in_place(
                ctx.km,
                ctx.base_boxes,
                &mut best_corner,
                &mut inc,
                &ctx.metrics.obj_coeffs,
                2,
                &mut sweep_frame,
            );
        }
        let viol = inc.total_violated();
        super::keep_less_violated(best_partial, viol, &best_corner);
        inc.is_all_satisfied()
    } else {
        false
    };
    if unwidened_sat {
        swept_sat_vals = Some(best_corner.clone());
    } else if !sweep_frame.is_expired() && has_continuous {
        let mut widened_vals = best_corner;
        if let Some(inc) = interval_sweep::sweep_widened(
            ctx.km,
            ctx.base_boxes,
            &mut widened_vals,
            &ctx.metrics.obj_coeffs,
            2,
            &mut sweep_frame,
        ) {
            super::keep_less_violated(best_partial, inc.total_violated(), &widened_vals);
            if inc.is_all_satisfied() {
                swept_sat_vals = Some(widened_vals);
            }
        }
    }
    let _ = sweep_frame.finish();

    if !clock::CancelToken::any_cancelled(cancel)
        && let Some(sat_vals) = swept_sat_vals
    {
        let outcome = skeleton::complete_or_defer_i64(
            ctx.km,
            &sat_vals,
            ctx.lp_policy,
            ctx.target,
            cancel,
            clock,
        )?;
        if found.record(outcome, clock) {
            return Ok(Some(super::LockFixingSuiteResult {
                candidate: found.best.take(),
                ..super::LockFixingSuiteResult::default()
            }));
        }
    }

    Ok(None)
}
