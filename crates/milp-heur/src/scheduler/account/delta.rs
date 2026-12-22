//! Sequential-equivalent worker deltas and event types merged into
//! [`super::super::HeurScheduler`] at deterministic barriers.

use crate::{self as heur, submip};

/// Target lane recorded by a [`RuleOutcomeEvent`] inside [`SchedulerDelta`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuleLane {
    /// Standard or periodic rule execution inside `stage`.
    Rule {
        /// Solver lifecycle stage where the rule executed.
        stage: heur::ExecutionStage,
        /// Rule identity when attributable to one [`heur::RuleFamily`].
        rule: Option<heur::RuleFamily>,
    },
    /// Isolated live-node warm-basis diving arm.
    LiveDive(milp_model::kernel::dive::DiveArm),
}

/// Ordered invocation event buffered inside a worker [`SchedulerDelta`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RuleOutcomeEvent {
    /// Account lane updated by this invocation.
    pub lane: RuleLane,
    /// Whether this invocation improved the incumbent.
    pub outcome: super::IncumbentOutcome,
    /// Relative gap closure achieved (`0.0..=1.0`).
    pub gap_closed_frac: f64,
    /// Deterministic sub-ticks spent in this invocation.
    pub work_spent_sub_ticks: u64,
    /// Tree LP axis sub-ticks at invocation time (`0` outside tree stages).
    pub lp_axis_sub_ticks: u64,
}

/// Measured sub-MIP phase reach sample buffered inside a worker [`SchedulerDelta`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubMipCostSample {
    /// Sub-MIP rule that produced this measurement.
    pub rule: heur::RuleFamily,
    /// Deterministic sub-ticks spent by the sub-MIP call.
    pub spent_sub_ticks: u64,
    /// Reach milestone achieved within the budget.
    pub(crate) reach: submip::SubMipReach,
}

/// Compact sequential-equivalent delta emitted by worker tasks and merged at barriers.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SchedulerDelta {
    /// Ordered rule invocation events replayed verbatim during barrier merge.
    pub events: Vec<RuleOutcomeEvent>,
    /// Measured sub-MIP entry and dive cost samples.
    pub cost_samples: Vec<SubMipCostSample>,
    /// Whether the one-shot deferred root heuristic pass fired.
    pub deferred_root_fired: bool,
    /// Cumulative periodic tree heuristic work spent during this delta.
    pub tree_heur_work_sub_ticks: u64,
    /// Cumulative live-node warm-basis diving work spent during this delta.
    pub live_dive_work_sub_ticks: u64,
}

impl SchedulerDelta {
    /// Constructs an empty [`SchedulerDelta`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` when no events, cost samples, work, or flags are recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
            && self.cost_samples.is_empty()
            && !self.deferred_root_fired
            && self.tree_heur_work_sub_ticks == 0
            && self.live_dive_work_sub_ticks == 0
    }

    /// Appends one standard or periodic rule invocation outcome.
    pub fn record_rule_outcome(
        &mut self,
        stage: heur::ExecutionStage,
        rule: Option<heur::RuleFamily>,
        outcome: super::IncumbentOutcome,
        gap_closed_frac: f64,
        work_spent_sub_ticks: u64,
        lp_axis_sub_ticks: u64,
    ) {
        self.events.push(RuleOutcomeEvent {
            lane: RuleLane::Rule { stage, rule },
            outcome,
            gap_closed_frac,
            work_spent_sub_ticks,
            lp_axis_sub_ticks,
        });
    }

    /// Appends one isolated live-node warm-basis dive outcome.
    pub fn record_live_dive_outcome(
        &mut self,
        arm: milp_model::kernel::dive::DiveArm,
        outcome: super::IncumbentOutcome,
        gap_closed_frac: f64,
        work_spent_sub_ticks: u64,
        lp_axis_sub_ticks: u64,
    ) {
        self.events.push(RuleOutcomeEvent {
            lane: RuleLane::LiveDive(arm),
            outcome,
            gap_closed_frac,
            work_spent_sub_ticks,
            lp_axis_sub_ticks,
        });
    }

    /// Appends one sub-MIP cost reach measurement when `reach` ran.
    pub fn record_submip_reach(
        &mut self,
        rule: heur::RuleFamily,
        spent_sub_ticks: u64,
        reach: submip::SubMipReach,
    ) {
        if !matches!(reach, submip::SubMipReach::NotRun) {
            self.cost_samples.push(SubMipCostSample {
                rule,
                spent_sub_ticks,
                reach,
            });
        }
    }

    /// Accumulates periodic tree heuristic spend.
    pub fn record_tree_work(&mut self, work_sub_ticks: u64) {
        self.tree_heur_work_sub_ticks =
            self.tree_heur_work_sub_ticks.saturating_add(work_sub_ticks);
    }

    /// Accumulates live-node warm-basis diving spend.
    pub fn record_live_dive_work(&mut self, work_sub_ticks: u64) {
        self.live_dive_work_sub_ticks =
            self.live_dive_work_sub_ticks.saturating_add(work_sub_ticks);
    }

    /// Marks that the one-shot deferred root heuristic pass has executed.
    pub fn mark_deferred_root_fired(&mut self) {
        self.deferred_root_fired = true;
    }

    /// Appends `other` in canonical order into `self`.
    pub fn merge(&mut self, other: &Self) {
        self.events.extend_from_slice(&other.events);
        self.cost_samples.extend_from_slice(&other.cost_samples);
        self.deferred_root_fired |= other.deferred_root_fired;
        self.tree_heur_work_sub_ticks = self
            .tree_heur_work_sub_ticks
            .saturating_add(other.tree_heur_work_sub_ticks);
        self.live_dive_work_sub_ticks = self
            .live_dive_work_sub_ticks
            .saturating_add(other.live_dive_work_sub_ticks);
    }

    /// Takes ownership of all buffered changes and resets `self` to empty.
    #[must_use]
    pub fn take(&mut self) -> Self {
        std::mem::take(self)
    }

    /// Returns a clone with LNS [`super::IncumbentOutcome::NoImprovement`] miss events removed, while
    /// preserving all non-LNS outcomes, LNS hits, [`SubMipCostSample`] measurements, and work
    /// totals.
    #[must_use]
    pub fn without_lns_misses(&self) -> Self {
        let events = self
            .events
            .iter()
            .copied()
            .filter(|ev| {
                !matches!(
                    ev.lane,
                    RuleLane::Rule {
                        rule: Some(r),
                        ..
                    } if r.lns_class() == heur::LnsClass::Lns
                        && ev.outcome == super::IncumbentOutcome::NoImprovement
                )
            })
            .collect();
        Self {
            events,
            cost_samples: self.cost_samples.clone(),
            deferred_root_fired: self.deferred_root_fired,
            tree_heur_work_sub_ticks: self.tree_heur_work_sub_ticks,
            live_dive_work_sub_ticks: self.live_dive_work_sub_ticks,
        }
    }
}
