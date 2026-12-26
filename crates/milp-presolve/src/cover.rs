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

use milp_core::{clock, problem, util};

use super::math;

pub(crate) mod conditional;
pub(crate) mod extract;
mod margins;
mod margins_cached;
mod probe;
pub(crate) mod prober;
pub(crate) mod refute;

#[cfg(test)]
mod tests;

/// Strictly ascending `(col_slot, (lower, upper))` entries with unique column keys.
pub(super) type SortedBounds = Vec<(u32, (i64, i64))>;

/// Builds a strictly ascending, duplicate-free [`SortedBounds`] from arbitrary entries.
///
/// When duplicate column keys occur, the last entry wins to match `BTreeMap::insert`.
pub(super) fn sorted_bounds_from_iter(
    iter: impl IntoIterator<Item = (u32, (i64, i64))>,
) -> SortedBounds {
    let mut out: SortedBounds = iter.into_iter().collect();
    out.sort_by_key(|&(col, _)| col);
    let has_dups = out
        .windows(2)
        .any(|w| w.first().map(|e| e.0) == w.get(1).map(|e| e.0));
    if !has_dups {
        return out;
    }
    let mut deduped: SortedBounds = Vec::with_capacity(out.len());
    for entry in out {
        match deduped.last_mut() {
            Some(last) if last.0 == entry.0 => *last = entry,
            _ => deduped.push(entry),
        }
    }
    deduped
}

/// Binary-searches a strictly ascending `(col_slot, (lower, upper))` slice for `col`.
#[inline]
pub(super) fn sorted_bounds_get(bounds: &[(u32, (i64, i64))], col: u32) -> Option<(i64, i64)> {
    let idx = bounds.binary_search_by_key(&col, |&(c, _)| c).ok()?;
    bounds.get(idx).map(|&(_, pair)| pair)
}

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

/// Work a probing loop may spend before its first reduction: one eighth of its frame budget,
/// but at least the additive probing floor.
///
/// Probe cost varies by orders of magnitude between models, so a warm-up counted in probes
/// alone lets a few huge propagations consume the whole frame without a result. Without a frame
/// there is no limit.
pub(crate) fn fruitless_allowance(clock: &clock::DetClock) -> u64 {
    clock
        .frame_budget_remaining_sub_ticks()
        .map_or(u64::MAX, |budget| {
            let floor = clock::DetClock::work_units_to_sub_ticks(math::PROBING_ADDITIVE_FLOOR_WU);
            (budget / 8).max(floor)
        })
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
        avg.saturating_mul(util::sat_u64(count)) <= remaining
    }
}
