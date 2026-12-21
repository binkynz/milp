//! Generalized `O(k log k)` conditional cardinality covering refutation.
//!
//! Evaluates switch budgets `sum_{s in S} y_s <= K` (`K >= 1`) derived from both
//! native cardinality constraints (`AtMost`, `AtLeast`, `Equal`) and unit binary linear rows,
//! propagating each branch with `disjunctive::SparseBranchEngine` and checking exact
//! `i128` top-`K` activity margins across arbitrary linear row lengths.
//!
//! # References
//!
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer
//!   programming problems. ORSA Journal on Computing 6(4):445-454.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.

use milp_core::{clock, problem};

use super::math;

mod conditional;
mod extract;
mod margins;
mod margins_cached;
mod prober;
mod refute;

#[cfg(test)]
mod tests;

pub(crate) use self::conditional::{ProbeRefutationContext, check_conditional_covering_refutation};
pub(crate) use self::extract::extract_covering_groups;
pub(crate) use self::refute::run_cardinality_covering_refutations;

/// Cardinality sense of a [`CoveringGroup`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum GroupSense {
    /// At most `budget_k` switches can be active (`sum y_s <= K`).
    AtMost,
    /// Exactly one switch must be active (`sum y_s == 1`, `budget_k == 1`).
    ExactlyOne,
}

/// Cardinality covering group `sum_{i=0..k} literal_i <= budget_k` (`budget_k >= 1`).
#[derive(Clone, Debug)]
pub(crate) struct CoveringGroup {
    /// Pairs `(col_slot, trigger_value)` where `y_i = 1` iff `x[col] == trigger_value`.
    pub literals: Vec<(u32, i64)>,
    /// Maximum number of active switches allowed simultaneously (`K >= 1`).
    pub budget_k: u32,
    /// Cardinality sense (`AtMost` vs `ExactlyOne`).
    pub sense: GroupSense,
    /// Optional witness constraint id.
    pub source: Option<problem::constraint::Id>,
}

/// Measured work of completed two-branch probes within one probing call.
///
/// An interrupted probe or an unfinished covering group yields nothing, so before starting
/// one, its cost is projected from the average measured so far and the unit is declined
/// when that projection exceeds the frame's remaining budget.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ProbeCost {
    spent_sub_ticks: u64,
    probes: u64,
}

impl ProbeCost {
    /// Records one completed two-branch probe that cost `sub_ticks`.
    pub(crate) const fn record(&mut self, sub_ticks: u64) {
        self.spent_sub_ticks = self.spent_sub_ticks.saturating_add(sub_ticks);
        self.probes = self.probes.saturating_add(1);
    }

    /// Returns `true` unless `count` further probes at the measured average cost exceed the
    /// remaining frame budget; with nothing measured yet the unit is always tried.
    #[must_use]
    pub(crate) fn fits(self, count: usize, clock: &clock::DetClock) -> bool {
        let Some(avg) = self.spent_sub_ticks.checked_div(self.probes) else {
            return true;
        };
        let Some(remaining) = clock.frame_budget_remaining_sub_ticks() else {
            return true;
        };
        avg.saturating_mul(u64::try_from(count).unwrap_or(u64::MAX)) <= remaining
    }
}
