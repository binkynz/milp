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

/// [`split_mixed_integer_frame_budget`] for a rule that completes its points itself; a rule that
/// defers completion reserves nothing.
pub(crate) fn split_inline_frame_budget(
    km: &model::Model,
    lp_policy: &policy::LpBridgePolicy,
    frame_budget_sub_ticks: Option<u64>,
    defer_completion: bool,
) -> Option<(u64, u64)> {
    if defer_completion {
        return None;
    }

    split_mixed_integer_frame_budget(km, lp_policy, frame_budget_sub_ticks)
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

/// Work limits of one rule call, measured from the work spent when it started.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FrameBudget {
    pub(crate) start_sub_ticks: u64,
    /// Local rule frame budget, if any.
    pub(crate) total_sub_ticks: Option<u64>,
    /// Search share and completion reserve of a mixed-integer frame that completes inline.
    pub(crate) split: Option<(u64, u64)>,
}

impl FrameBudget {
    /// What is left of the first `cap` sub-ticks of the call.
    #[must_use]
    pub(crate) const fn left_of(&self, cap: u64, clock: &clock::DetClock) -> u64 {
        cap.saturating_sub(clock.spent_sub_ticks().saturating_sub(self.start_sub_ticks))
    }

    /// What is left of the whole frame; `None` when it is unbudgeted.
    #[must_use]
    pub(crate) fn total_left(&self, clock: &clock::DetClock) -> Option<u64> {
        self.total_sub_ticks.map(|total| self.left_of(total, clock))
    }

    /// Search work left before the completion reserve; `None` when the frame is not split.
    #[must_use]
    pub(crate) fn search_left(&self, clock: &clock::DetClock) -> Option<u64> {
        self.split.map(|(cap, _)| self.left_of(cap, clock))
    }
}

/// Scan operations charged in batches, one unit per `per_unit` entries.
pub(crate) struct BatchedScan {
    ops: usize,
    per_unit: usize,
}

impl BatchedScan {
    const BATCH: usize = 64;

    pub(crate) const fn new(per_unit: usize) -> Self {
        Self { ops: 0, per_unit }
    }

    /// Adds `ops` entries and charges the batch once it is full. Returns `true` if it charged.
    pub(crate) fn add(&mut self, ops: usize, clock: &mut clock::DetClock) -> bool {
        self.ops = self.ops.saturating_add(ops);
        let full = self.ops >= Self::BATCH;
        if full {
            self.flush(clock);
        }
        full
    }

    /// Charges what is left of the batch.
    pub(crate) fn flush(&mut self, clock: &mut clock::DetClock) {
        if self.ops > 0 {
            clock.record_scan(self.ops.div_ceil(self.per_unit).max(1));
            self.ops = 0;
        }
    }
}
