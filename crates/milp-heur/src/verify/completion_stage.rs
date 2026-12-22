//! Pending integer skeleton staging, setup work accounting, and budgeted LP completion.

pub(crate) mod setup;
pub(crate) mod skeleton;
mod working;

use milp_core::clock;
use milp_model::kernel::model;
use milp_model::policy;

use crate as heur;

pub use self::setup::{RootPropagationSnapshot, objective_coeffs_ops, trail_setup_ops};

pub(super) fn completion_budgets(
    km: &model::Model,
    lp_policy: &policy::LpBridgePolicy,
    work_cap_override_sub: Option<u64>,
) -> (clock::QuantizedCap, u32) {
    let default_work_cap = || {
        let nnz = u64::try_from(km.total_nnz().max(1)).unwrap_or(u64::MAX);
        let work_wu = nnz.saturating_mul(64).max(16_384);
        clock::QuantizedCap::from_sub_ticks(clock::DetClock::work_units_to_sub_ticks(work_wu))
    };
    let work_cap = work_cap_override_sub
        .map_or_else(default_work_cap, clock::QuantizedCap::from_sub_ticks)
        .min(lp_policy.node_work_cap.as_cap());
    let pivot_cap = u32::try_from(
        km.num_cols()
            .saturating_add(km.num_linear())
            .saturating_mul(16)
            .max(512),
    )
    .unwrap_or(u32::MAX)
    .min(lp_policy.max_node_pivots.get());

    (work_cap, pivot_cap)
}

/// Pure-integer-feasible coordinate skeleton awaiting continuous LP completion
/// inside a decoupled sibling clock frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingSkeleton {
    pub(crate) values: Vec<i64>,
    pub(crate) source: heur::CandidateSource,
    pub(crate) rule: Option<heur::RuleFamily>,
    pub(crate) active_slot: usize,
}

/// Outcome returned by heuristic runners supporting deferred continuous completion.
#[derive(Clone, Debug)]
pub(crate) enum RuleOutcome {
    Candidate(heur::PrimalCandidate),
    PendingSkeletons(Vec<PendingSkeleton>),
    None,
}

/// Target metadata and deferral switch for [`skeleton::complete_or_defer_i64`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct CompletionTarget {
    pub(crate) source: heur::CandidateSource,
    pub(crate) rule: Option<heur::RuleFamily>,
    pub(crate) defer_completion: bool,
    pub(crate) active_slot: usize,
    pub(crate) work_cap_override_sub_ticks: Option<u64>,
}

impl CompletionTarget {
    #[must_use]
    pub(crate) const fn new(
        source: heur::CandidateSource,
        rule: Option<heur::RuleFamily>,
        defer_completion: bool,
        active_slot: usize,
    ) -> Self {
        Self {
            source,
            rule,
            defer_completion,
            active_slot,
            work_cap_override_sub_ticks: None,
        }
    }

    #[must_use]
    pub(crate) const fn with_work_cap_sub_ticks(mut self, cap_sub_ticks: Option<u64>) -> Self {
        self.work_cap_override_sub_ticks = cap_sub_ticks;
        self
    }
}
