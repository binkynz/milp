//! Mixed-integer heuristic frame budget splitting helpers.

use milp_core::clock;
use milp_model::kernel::model;
use milp_model::policy;

use crate::{adapter, verify};

/// A quarter of the frame at least, and one completion where half the frame covers it.
const COMPLETION_RESERVE: clock::ReservePolicy = clock::ReservePolicy::NEED
    .at_least_one_in(4)
    .at_most_one_in(2);
/// Always a quarter of the frame.
const PUMP_RESERVE: clock::ReservePolicy = clock::ReservePolicy::NEED.at_least_one_in(4);

/// Tags what an unfinished computation found with why it stopped: cancellation when it was
/// signaled, else a spent budget.
pub(crate) fn cut_short<T>(
    cancel: Option<&clock::CancelToken>,
    partial: Option<T>,
) -> clock::Budgeted<T> {
    if clock::CancelToken::any_cancelled(cancel) {
        clock::Budgeted::Cancelled { partial }
    } else {
        clock::Budgeted::Incomplete { partial }
    }
}

/// Splits a local rule frame budget into `(search_cap_sub_ticks, completion_reserve_sub_ticks)`
/// when `km` contains continuous columns requiring metered exact LP completion.
///
/// Relies strictly on the local rule frame budget and model/policy constants (never global remaining
/// work) so iterative search stops with at least `max(25% of frame, min(50% of frame,
/// completion_min))` remaining for `complete_and_verify_i64`.
pub(crate) fn split_mixed_integer_frame_budget(
    km: &model::Model,
    lp_policy: &policy::LpBridgePolicy,
    frame_budget_sub_ticks: Option<u64>,
) -> Option<(u64, u64)> {
    split_mixed_integer_frame_budget_with_hint(km, lp_policy, frame_budget_sub_ticks, None)
}

/// Splits a Feasibility Pump frame like [`split_mixed_integer_frame_budget`], but always reserves a
/// quarter: the pump completes points inside its search share as it finds them, and a larger
/// reserve only costs it the projections it needs to reach one.
pub(crate) fn split_pump_frame_budget(
    km: &model::Model,
    frame_budget_sub_ticks: Option<u64>,
) -> Option<(u64, u64)> {
    let total = frame_budget_sub_ticks?;
    if !verify::has_continuous_columns(km) || total == 0 {
        return None;
    }

    Some(PUMP_RESERVE.split(total, 0))
}

/// Splits a local rule frame budget using an optional measured `lp_cost_hint_sub_ticks`.
pub(crate) fn split_mixed_integer_frame_budget_with_hint(
    km: &model::Model,
    lp_policy: &policy::LpBridgePolicy,
    frame_budget_sub_ticks: Option<u64>,
    lp_cost_hint_sub_ticks: Option<u64>,
) -> Option<(u64, u64)> {
    let total = frame_budget_sub_ticks?;
    if !verify::has_continuous_columns(km) || total == 0 {
        return None;
    }
    let completion_min = adapter::context::inline_completion_cap_sub(
        km.total_nnz(),
        km.num_cols(),
        lp_policy.node_work_cap.sub_ticks(),
        lp_cost_hint_sub_ticks,
    );

    Some(COMPLETION_RESERVE.split(total, completion_min))
}
