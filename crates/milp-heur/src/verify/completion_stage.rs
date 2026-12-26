//! Pending integer skeleton staging, setup work accounting, and budgeted LP completion.

pub(crate) mod setup;
pub(crate) mod skeleton;
mod working;

use std::borrow::Cow;

use milp_core::{clock, problem, util};
use milp_model::kernel::{model, structure};
use milp_model::policy;

use crate::{self as heur, adapter_budget};

pub use self::setup::{RootPropagationSnapshot, objective_coeffs_ops, trail_setup_ops};

pub(super) fn completion_budgets(
    km: &model::Model,
    lp_policy: &policy::LpBridgePolicy,
    work_cap_override_sub: Option<u64>,
) -> (clock::QuantizedCap, u32) {
    let default_work_cap = || {
        let nnz = util::sat_u64(km.total_nnz().max(1));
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

impl RuleOutcome {
    /// Unwraps what a rule starts from, or returns how the rule ends without it: complete when
    /// there is nothing to search, cut short when the setup ran out of budget.
    pub(crate) fn start_or_end<T>(
        start: clock::Budgeted<Option<T>>,
    ) -> Result<T, clock::Budgeted<Self>> {
        match start {
            clock::Budgeted::Complete(Some(value))
            | clock::Budgeted::Incomplete {
                partial: Some(Some(value)),
            }
            | clock::Budgeted::Cancelled {
                partial: Some(Some(value)),
            } => Ok(value),
            clock::Budgeted::Complete(None) => Err(clock::Budgeted::Complete(Self::None)),
            clock::Budgeted::Incomplete { .. } => {
                Err(clock::Budgeted::Incomplete { partial: None })
            }
            clock::Budgeted::Cancelled { .. } => Err(clock::Budgeted::Cancelled { partial: None }),
        }
    }
    /// Tags the outcome of a run, `interrupted` when a budget or cancellation cut it short. An
    /// interrupted run keeps whatever it found; one that found nothing has no partial result.
    pub(crate) fn budgeted(
        self,
        interrupted: bool,
        cancel: Option<&clock::CancelToken>,
    ) -> clock::Budgeted<Self> {
        if !interrupted {
            return clock::Budgeted::Complete(self);
        }
        let partial = match self {
            Self::None => None,
            found => Some(found),
        };
        adapter_budget::cut_short(cancel, partial)
    }
}

/// Best verified point and deferred skeletons a run has collected.
#[derive(Clone, Debug, Default)]
pub(crate) struct Findings {
    pub(crate) best: Option<heur::PrimalCandidate>,
    pub(crate) skeletons: Vec<PendingSkeleton>,
}

impl Findings {
    #[must_use]
    pub(crate) const fn is_empty(&self) -> bool {
        self.best.is_none() && self.skeletons.is_empty()
    }

    /// Keeps the candidate of `outcome` if it beats the best one, and every skeleton not seen yet.
    /// Returns `true` when the best candidate improved.
    pub(crate) fn record(&mut self, outcome: RuleOutcome, clock: &mut clock::DetClock) -> bool {
        match outcome {
            RuleOutcome::Candidate(cand) => {
                let better = self
                    .best
                    .as_ref()
                    .is_none_or(|prev| cand.objective < prev.objective);
                if better {
                    self.best = Some(cand);
                }
                better
            }
            RuleOutcome::PendingSkeletons(list) => {
                for skel in list {
                    skeleton::push_unique_skeleton(&mut self.skeletons, skel, clock);
                }
                false
            }
            RuleOutcome::None => false,
        }
    }

    /// The best candidate of the run, else the skeletons it leaves for completion.
    #[must_use]
    pub(crate) fn into_outcome(self) -> RuleOutcome {
        match self.best {
            Some(cand) => RuleOutcome::Candidate(cand),
            None if self.skeletons.is_empty() => RuleOutcome::None,
            None => RuleOutcome::PendingSkeletons(self.skeletons),
        }
    }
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

/// What a constructive rule needs before it searches a model.
pub(crate) struct CompletionContext<'a> {
    pub(crate) st: Cow<'a, structure::Structure>,
    pub(crate) ncols: usize,
    pub(crate) level_id: problem::objective::LevelId,
}

/// Borrows the caller's extracted structure, or extracts it on `clock`. `None` when the extraction
/// spends the frame.
#[must_use]
pub(crate) fn structure_or_extract<'a>(
    km: &model::Model,
    st_opt: Option<&'a structure::Structure>,
    clock: &mut clock::DetClock,
) -> Option<Cow<'a, structure::Structure>> {
    if let Some(existing) = st_opt {
        return Some(Cow::Borrowed(existing));
    }
    let extracted = structure::Structure::extract_from_model(km, clock);

    (!clock.is_frame_expired()).then_some(Cow::Owned(extracted))
}

/// Prepares a rule run that hands its points to `target`. `Complete(None)` means that the model has
/// no columns; a run that is cancelled or out of budget is cut short.
pub(crate) fn prepare_completion_context<'a>(
    km: &model::Model,
    st_opt: Option<&'a structure::Structure>,
    target: CompletionTarget,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> clock::Budgeted<Option<CompletionContext<'a>>> {
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return adapter_budget::cut_short(cancel, None);
    }
    let Some(st) = structure_or_extract(km, st_opt, clock) else {
        return adapter_budget::cut_short(cancel, None);
    };
    let ncols = km.num_cols();

    clock::Budgeted::Complete((ncols > 0).then(|| CompletionContext {
        st,
        ncols,
        level_id: setup::objective_level_id(km, target.active_slot),
    }))
}
