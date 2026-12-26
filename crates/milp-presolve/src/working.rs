//! Mutable exact `i128` working formulation for in-place presolve reductions.
//!
//! Stores columns, linear rows, native indicators, native cardinalities, objective
//! terms, bidirectional column/row incidence lists, exact global lock counts,
//! non-reduction protection masks, substitution formulas, and reduction logs.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.

use std::collections::BTreeMap;

use milp_core::{domain, problem};

mod build;
pub(crate) mod edit;
mod revision;
mod rows;
mod state;
pub use self::revision::{InputMask, RevisionStamp, Tracked};
pub use self::rows::canonicalize_terms;
pub use self::state::{
    CliqueGuardSet, ColumnStore, DirtyQueues, FormulationStore, IncidenceIndex, ReductionLog,
    TransformLog,
};
use super::record;

/// Column/constraint reduction protection level derived from holds, lazy families, and levels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Guard {
    /// Column or row may be eliminated, substituted, tightened, or merged freely.
    #[default]
    Open,
    /// Value/slack preservation required: bounds may tighten, but elimination/merging is blocked.
    Protected,
}

/// Controls whether affine column substitution rejects protected or indicator-shadow rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OpenGuardPolicy {
    /// Abort without mutating `Working` if any incident live row is protected or an indicator shadow.
    EnforceOpen,
    /// Rewrite all live incident rows regardless of protection or indicator-shadow status.
    IgnoreGuards,
}

/// Controls whether shared reduction helpers append entries to `Working::records`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum RecordLog {
    /// Emit reduction records during forward presolve.
    Emit,
    /// Suppress record emission when replaying an existing log.
    Suppress,
}

/// Exact affine elimination formula `denom * column = rhs + sum c_j x_j` (`denom >= 1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Formula {
    /// Eliminated original column slot.
    pub column: u32,
    /// Positive integer denominator (`1` for integer pivots, `1..=64` for continuous).
    pub denom: i64,
    /// Constant numerator term.
    pub rhs: i128,
    /// Surviving `(orig_col_slot, coeff)` formula terms.
    pub terms: Vec<(u32, i64)>,
}

/// Mutable working linear constraint stored in exact `i128` side format.
#[derive(Clone, Debug)]
pub struct WorkingRow {
    /// Non-zero `(col_slot, coeff)` terms sorted by `col_slot`.
    pub terms: Vec<(u32, i64)>,
    /// Optional lower limit (`a^T x >= lower`).
    pub lower: Option<i128>,
    /// Optional upper limit (`a^T x <= upper`).
    pub upper: Option<i128>,
    /// Active liveness flag.
    pub live: bool,
    /// Reduction protection flag.
    pub guard: Guard,
    /// Origin preserved for model emission.
    pub origin: problem::constraint::Origin,
    /// Original constraint ID (`None` for presolve-synthesized shadow/promoted rows).
    pub orig_id: Option<problem::constraint::Id>,
    /// Back-link to owning working indicator index if materialized as an LP Big-M shadow row.
    pub shadow_of_indicator: Option<usize>,
}

/// Mutable working native indicator constraint (`literal == active_on [=>|<=>|<=] row`).
#[derive(Clone, Debug)]
pub struct WorkingIndicator {
    /// Trigger binary column slot.
    pub literal: u32,
    /// Polarity activating the implied constraint.
    pub active_on: problem::constraint::ActiveOn,
    /// Logical implication direction (`If`, `OnlyIf`, `Iff`).
    pub mode: problem::constraint::IndicatorMode,
    /// Non-zero `(col_slot, coeff)` payload terms sorted by `col_slot`.
    pub terms: Vec<(u32, i64)>,
    /// Optional active payload lower bound.
    pub lower: Option<i128>,
    /// Optional active payload upper bound.
    pub upper: Option<i128>,
    /// Active liveness flag.
    pub live: bool,
    /// Reduction protection flag.
    pub guard: Guard,
    /// Origin preserved for model emission.
    pub origin: problem::constraint::Origin,
    /// Original constraint identifier if present in input problem.
    pub orig_id: Option<problem::constraint::Id>,
    /// Linked LP Big-M shadow row slot if materialized inside `rows`.
    pub shadow_row: Option<usize>,
}

/// Mutable working native cardinality constraint (`sum_{c in columns} x_c [<=|>=|==] rhs`).
#[derive(Clone, Debug)]
pub struct WorkingCardinality {
    /// Sorted unique participating binary column slots.
    pub columns: Vec<u32>,
    /// Cardinality sense (`AtMost`, `AtLeast`, `Equal`).
    pub sense: problem::constraint::CardinalitySense,
    /// Exact integer right-hand side after folding fixed-1 columns.
    pub rhs: u32,
    /// Active liveness flag.
    pub live: bool,
    /// Reduction protection flag.
    pub guard: Guard,
    /// Origin preserved for model emission.
    pub origin: problem::constraint::Origin,
    /// Original constraint identifier.
    pub orig_id: Option<problem::constraint::Id>,
}

impl WorkingCardinality {
    /// Returns whether no member sum in `[min_sum, max_sum]` satisfies this constraint.
    #[must_use]
    pub(crate) const fn is_violated(&self, min_sum: u32, max_sum: u32) -> bool {
        match self.sense {
            problem::constraint::CardinalitySense::AtMost => min_sum > self.rhs,
            problem::constraint::CardinalitySense::AtLeast => max_sum < self.rhs,
            problem::constraint::CardinalitySense::Equal => {
                min_sum > self.rhs || max_sum < self.rhs
            }
        }
    }
}

/// Mutable sparse linear objective form matching original `ObjectiveId`.
#[derive(Clone, Debug, Default)]
pub struct WorkingObjective {
    /// Non-zero `(col_slot, coeff)` terms.
    pub terms: BTreeMap<u32, i128>,
    /// Additive exact constant accumulated when fixed or substituted columns are folded.
    pub constant: i128,
}

impl WorkingObjective {
    /// Returns the exact coefficient for column `slot`, or `0` when absent.
    #[must_use]
    pub fn coeff(&self, slot: u32) -> i128 {
        self.terms.get(&slot).copied().unwrap_or(0)
    }
}

/// Result of tightening or fixing a column bound in [`Working`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundUpdate {
    /// Existing bounds were already at least as tight.
    Unchanged,
    /// Lower and/or upper bound narrowed cleanly.
    Updated,
    /// Tightening caused `lower > upper` or an integer/value violation.
    Infeasible,
}

/// Parallel box run merge descriptor `orig_merged -> rep`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParallelMerge {
    /// Original column absorbed.
    pub absorbed: u32,
    /// Representative column holding run sum.
    pub rep: u32,
    /// Absorbed column's lower bound at merge time.
    pub absorbed_lower: i64,
    /// Absorbed column's upper bound at merge time.
    pub absorbed_upper: i64,
    /// Representative column's lower bound immediately prior to absorbing this column.
    pub rep_lower: i64,
}

/// Chronological variable-elimination step replayed in reverse order during postsolve.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Transform {
    /// Affine elimination formula `denom * column = rhs + sum c_j x_j`.
    Substitute(Formula),
    /// Parallel column run merge splitting `absorbed` (`[absorbed_lower, absorbed_upper]`) out of `rep`.
    Merge(ParallelMerge),
}

/// Complete mutable presolve workspace over a canonical [`problem::Problem`].
pub struct Working {
    /// Column bounds, integrality, elimination flags, guards, locks, and level membership.
    pub cols: ColumnStore,
    /// Bidirectional column-to-constraint incidence indices.
    pub inc: IncidenceIndex,
    /// Active linear rows, indicators, cardinalities, objectives, maps, and live nonzeros.
    pub form: FormulationStore,
    /// Chronological elimination transforms, column fixings, and dominated assignments.
    pub xform: TransformLog,
    /// Reduction log records, contradiction witness, counters, and probe observations.
    pub log: ReductionLog,
    /// Dirty row/column queues and binary-structure invalidation flag.
    pub dirty: DirtyQueues,
    /// Rows weakened by or backing clique-based implied reductions.
    pub cliques: CliqueGuardSet,
}

impl Working {
    /// Returns the first recorded contradiction, or falls back to a column contradiction
    /// attributed to `(column, row)`.
    #[must_use]
    pub(crate) fn take_conflict(
        &self,
        column: problem::column::Id,
        row: Option<problem::constraint::Id>,
    ) -> record::Contradiction {
        debug_assert!(
            self.log.contradiction.is_some(),
            "infeasible bound update without a recorded contradiction"
        );
        self.log
            .contradiction
            .clone()
            .unwrap_or(record::Contradiction::Column { column, row })
    }

    /// Records `contradiction` and hands it back for returning as an error.
    pub(crate) fn reject(&mut self, contradiction: record::Contradiction) -> record::Contradiction {
        self.record_contradiction(contradiction.clone());
        contradiction
    }

    /// Converts a bound update on `slot` into whether it narrowed the box, or its contradiction.
    fn update_result(
        &self,
        update: BoundUpdate,
        slot: u32,
        row: Option<problem::constraint::Id>,
    ) -> Result<bool, record::Contradiction> {
        match update {
            BoundUpdate::Unchanged => Ok(false),
            BoundUpdate::Updated => Ok(true),
            BoundUpdate::Infeasible => Err(self.take_conflict(problem::column::Id::new(slot), row)),
        }
    }

    /// Tightens one side of `slot` and returns whether its box narrowed, or the contradiction.
    pub(crate) fn try_tighten(
        &mut self,
        slot: u32,
        side: domain::Side,
        value: i64,
        fixing: record::Fixing,
        row: Option<problem::constraint::Id>,
    ) -> Result<bool, record::Contradiction> {
        let update = self.tighten_bound(slot, side, value, fixing, row);
        self.update_result(update, slot, row)
    }

    /// Fixes `slot = value` and returns whether its box narrowed, or the contradiction.
    pub(crate) fn try_fix(
        &mut self,
        slot: u32,
        value: i64,
        fixing: record::Fixing,
        row: Option<problem::constraint::Id>,
    ) -> Result<bool, record::Contradiction> {
        let update = self.fix_column(slot, value, fixing, row);
        self.update_result(update, slot, row)
    }

    /// Fixes a probed column, counting the fixing, and returns whether its box narrowed.
    pub(crate) fn try_fix_probed(
        &mut self,
        slot: u32,
        value: i64,
        row: Option<problem::constraint::Id>,
    ) -> Result<bool, record::Contradiction> {
        let changed = self.try_fix(slot, value, record::Fixing::Probed, row)?;
        let fixings = &mut self.log.counts.probing_fixings;
        *fixings = fixings.saturating_add(usize::from(changed));
        Ok(changed)
    }

    /// Tightens a probed column to `[lo, hi]`, counting each side, and returns how many narrowed.
    pub(crate) fn try_tighten_probed(
        &mut self,
        slot: u32,
        (lo, hi): (i64, i64),
        row: Option<problem::constraint::Id>,
    ) -> Result<u64, record::Contradiction> {
        let mut narrowed = 0_u64;
        for (side, value) in [(domain::Side::Lower, lo), (domain::Side::Upper, hi)] {
            if self.try_tighten(slot, side, value, record::Fixing::Probed, row)? {
                let fixings = &mut self.log.counts.probing_fixings;
                *fixings = fixings.saturating_add(1);
                narrowed = narrowed.saturating_add(1);
            }
        }
        Ok(narrowed)
    }

    /// Counts an indicator reduction and, under [`RecordLog::Emit`], records it for replay.
    pub(crate) fn note_indicator_reduced(
        &mut self,
        constraint: Option<problem::constraint::Id>,
        log: RecordLog,
    ) {
        let reduced = &mut self.log.counts.special.indicators_reduced;
        *reduced = reduced.saturating_add(1);
        if matches!(log, RecordLog::Emit)
            && let Some(constraint) = constraint
        {
            self.log
                .records
                .push(record::Record::IndicatorReduced { constraint });
        }
    }

    /// Returns whether column `slot` is binary (`Integer`, bounded `[0, 1]`).
    #[must_use]
    pub fn is_binary(&self, slot: u32) -> bool {
        let idx = slot as usize;
        let (Some(&b), Some(&o), Some(&k)) = (
            self.cols.boxes.get(idx),
            self.cols.opens.get(idx),
            self.cols.kinds.get(idx),
        ) else {
            return false;
        };
        matches!(k, problem::column::Integrality::Integer)
            && o.both_bounded()
            && b.lower() == 0
            && b.upper() == 1
    }

    /// Returns fixed integer value if column `slot` is currently finitely fixed.
    #[must_use]
    pub fn fixed_value(&self, slot: u32) -> Option<i64> {
        let idx = slot as usize;
        let (Some(&b), Some(&o)) = (self.cols.boxes.get(idx), self.cols.opens.get(idx)) else {
            return None;
        };
        if o.both_bounded() && b.is_fixed() {
            Some(b.lower())
        } else {
            None
        }
    }

    /// Returns total live linear + indicator + cardinality non-zeros in `O(1)`.
    #[must_use]
    pub const fn total_live_nnz(&self) -> usize {
        self.form.live_nnz
    }

    /// Recomputes live nonzeros from scratch (used by consistency assertions and tests).
    #[must_use]
    pub fn compute_live_nnz(&self) -> usize {
        let lin: usize = self
            .form
            .rows
            .iter()
            .filter(|r| r.live)
            .map(|r| r.terms.len())
            .sum();
        let ind: usize = self
            .form
            .indicators
            .iter()
            .filter(|i| i.live)
            .map(|i| i.terms.len().saturating_add(1))
            .sum();
        let card: usize = self
            .form
            .cardinalities
            .iter()
            .filter(|c| c.live)
            .map(|c| c.columns.len())
            .sum();
        lin.saturating_add(ind).saturating_add(card)
    }

    /// Counts uneliminated unfixed binary columns.
    #[must_use]
    pub fn count_unfixed_binaries(&self) -> usize {
        (0..self.cols.boxes.len())
            .filter(|&idx| {
                !self.cols.eliminated.get(idx).copied().unwrap_or(true)
                    && u32::try_from(idx).is_ok_and(|s| self.is_binary(s))
            })
            .count()
    }

    /// Enqueues row `r_idx` onto dirty queue if live and absent.
    pub fn mark_row_dirty(&mut self, r_idx: usize) {
        if r_idx >= self.dirty.row_in_queue.len() {
            self.dirty
                .row_in_queue
                .resize(r_idx.saturating_add(1), false);
        }
        if self.form.rows.get(r_idx).is_some_and(|r| r.live)
            && !self.dirty.row_in_queue.get(r_idx).copied().unwrap_or(true)
        {
            if let Some(f) = self.dirty.row_in_queue.get_mut(r_idx) {
                *f = true;
            }
            self.dirty.dirty_rows.push_back(r_idx);
        }
    }

    /// Enqueues all linear rows touching column `slot`.
    pub fn mark_col_rows_dirty(&mut self, slot: u32) {
        let idx = slot as usize;
        if idx >= self.dirty.col_in_queue.len() {
            self.dirty.col_in_queue.resize(idx.saturating_add(1), false);
        }
        if !self.dirty.col_in_queue.get(idx).copied().unwrap_or(true) {
            if let Some(f) = self.dirty.col_in_queue.get_mut(idx) {
                *f = true;
            }
            self.dirty.dirty_cols.push(idx);
        }
        let Some(inc_rows) = self.inc.row_inc.get_mut(idx).map(std::mem::take) else {
            return;
        };
        for &r_idx in &inc_rows {
            self.mark_row_dirty(r_idx);
        }
        if let Some(v) = self.inc.row_inc.get_mut(idx) {
            *v = inc_rows;
        }
    }

    /// Tightens one bound side (`Lower` or `Upper`) of column `slot` cleanly.
    pub fn tighten_bound(
        &mut self,
        slot: u32,
        side: domain::Side,
        val: i64,
        fixing: record::Fixing,
        witness: Option<problem::constraint::Id>,
    ) -> BoundUpdate {
        let idx = slot as usize;
        let (Some(&cur), Some(&open)) = (self.cols.boxes.get(idx), self.cols.opens.get(idx)) else {
            return BoundUpdate::Unchanged;
        };

        if !domain::Bounds::admits(i128::from(val)) {
            let crosses = match side {
                domain::Side::Lower => !open.upper_open && val > cur.upper(),
                domain::Side::Upper => !open.lower_open && val < cur.lower(),
            };
            if crosses {
                self.record_contradiction(record::Contradiction::Column {
                    column: problem::column::Id::new(slot),
                    row: witness,
                });
                return BoundUpdate::Infeasible;
            }
            return BoundUpdate::Unchanged;
        }

        let next_lo = match side {
            domain::Side::Lower => {
                if !open.lower_open && val <= cur.lower() {
                    return BoundUpdate::Unchanged;
                }
                val
            }
            domain::Side::Upper => cur.lower(),
        };
        let next_hi = match side {
            domain::Side::Upper => {
                if !open.upper_open && val >= cur.upper() {
                    return BoundUpdate::Unchanged;
                }
                val
            }
            domain::Side::Lower => cur.upper(),
        };

        let next_lo_open = open.lower_open && !matches!(side, domain::Side::Lower);
        let next_hi_open = open.upper_open && !matches!(side, domain::Side::Upper);

        if !next_lo_open && !next_hi_open && next_lo > next_hi {
            self.record_contradiction(record::Contradiction::Column {
                column: problem::column::Id::new(slot),
                row: witness,
            });
            return BoundUpdate::Infeasible;
        }

        let Ok(new_bounds) = domain::Bounds::new(next_lo, next_hi) else {
            self.record_contradiction(record::Contradiction::Column {
                column: problem::column::Id::new(slot),
                row: witness,
            });
            return BoundUpdate::Infeasible;
        };

        if let Some(b) = self.cols.boxes.get_mut(idx) {
            *b = new_bounds;
        }
        if let Some(o) = self.cols.opens.get_mut(idx) {
            o.lower_open = next_lo_open;
            o.upper_open = next_hi_open;
        }

        self.log.counts.bounds_tightened = self.log.counts.bounds_tightened.saturating_add(1);
        if self
            .cols
            .kinds
            .get(idx)
            .is_some_and(|k| matches!(k, problem::column::Integrality::Integer))
            && ((cur.lower() == 0 && cur.upper() == 1)
                || (!next_lo_open && !next_hi_open && next_lo >= 0 && next_hi <= 1))
        {
            self.dirty.binary_dirty = true;
        }
        if !next_lo_open && !next_hi_open && new_bounds.is_fixed() {
            if let Some(f) = self.xform.col_fixings.get_mut(idx) {
                *f = Some(fixing);
            }
            self.log.records.push(record::Record::ColumnFixed {
                column: problem::column::Id::new(slot),
                value: new_bounds.lower(),
                fixing,
                witness,
            });
        } else {
            self.log.records.push(record::Record::BoundTightened {
                column: problem::column::Id::new(slot),
                lower: (!next_lo_open).then_some(next_lo),
                upper: (!next_hi_open).then_some(next_hi),
                fixing,
            });
        }
        self.mark_col_rows_dirty(slot);
        BoundUpdate::Updated
    }

    /// Fixes column `slot` cleanly to `value`.
    pub fn fix_column(
        &mut self,
        slot: u32,
        value: i64,
        fixing: record::Fixing,
        witness: Option<problem::constraint::Id>,
    ) -> BoundUpdate {
        let mut status = BoundUpdate::Unchanged;
        match self.tighten_bound(slot, domain::Side::Lower, value, fixing, witness) {
            BoundUpdate::Infeasible => return BoundUpdate::Infeasible,
            BoundUpdate::Updated => status = BoundUpdate::Updated,
            BoundUpdate::Unchanged => {}
        }
        match self.tighten_bound(slot, domain::Side::Upper, value, fixing, witness) {
            BoundUpdate::Infeasible => return BoundUpdate::Infeasible,
            BoundUpdate::Updated => status = BoundUpdate::Updated,
            BoundUpdate::Unchanged => {}
        }
        status
    }
}

#[cfg(test)]
mod tests {
    use milp_core::problem;

    use super::super::working;

    fn id(slot: u32) -> problem::column::Id {
        problem::column::Id::new(slot)
    }

    #[test]
    fn canonicalize_sorted_fast_path_matches_merge_path() {
        // Sorted input takes the linear pass; the same multiset shuffled takes the merge.
        for len in [1_u32, 2, 3, 17, 64] {
            let sorted: Vec<_> = (0..len)
                .map(|s| (id(s * 2), i64::from(s % 5) - 2))
                .collect();
            let mut shuffled = sorted.clone();
            shuffled.reverse();
            let fast = working::canonicalize_terms(&sorted);
            let merged = working::canonicalize_terms(&shuffled);
            assert_eq!(fast, merged);
            let out = fast.unwrap_or_default();
            assert!(out.iter().all(|&(_, c)| c != 0));
            assert!(out.windows(2).all(|w| matches!(w, [a, b] if a.0 < b.0)));
        }
        // Duplicates fall back to the merge and cancel exactly.
        let dup = [(id(3), 4_i64), (id(1), 2), (id(3), -4)];
        assert_eq!(working::canonicalize_terms(&dup), Ok(vec![(1, 2)]));
    }

    #[test]
    fn working_objective_coeff_handles_present_and_absent_slots() {
        let mut obj = working::WorkingObjective::default();
        obj.terms.insert(2, -7);
        assert_eq!(obj.coeff(2), -7);
        assert_eq!(obj.coeff(0), 0);
        assert_eq!(obj.coeff(u32::MAX), 0);
    }
}
