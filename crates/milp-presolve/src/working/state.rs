//! Decomposed storage tables owned by [`super::Working`].

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use milp_core::{domain, index, problem};
use milp_model::kernel;

use super::super::{math, record};

/// Column domains, integrality, elimination state, protection guards, and lock counts.
#[derive(Clone, Debug)]
pub struct ColumnStore {
    /// Reference column count of original problem.
    pub num_orig_cols: usize,
    /// Active column domain bounds.
    pub boxes: super::Tracked<Vec<domain::Bounds>>,
    /// Active column open-infinity descriptors.
    pub opens: super::Tracked<Vec<math::Open>>,
    /// Column integrality kinds.
    pub kinds: super::Tracked<Vec<problem::column::Integrality>>,
    /// True once a column has been fixed, substituted, merged, or dominated.
    pub eliminated: super::Tracked<Vec<bool>>,
    /// Column protection guards (e.g. non-eliminable holds/lazy/tie columns).
    pub col_guards: super::Tracked<Vec<super::Guard>>,
    /// Recomputed global constraint+objective lock counts across ALL active forms; derived, so
    /// untracked.
    pub locks: Vec<kernel::structure::LockCounts>,
    /// Columns appearing in pinned objective level rows or tie orders.
    pub level_cols: super::Tracked<Vec<bool>>,
}

impl ColumnStore {
    /// Returns whether column `idx` appears in a pinned objective level row or tie order.
    #[must_use]
    pub fn is_level_col(&self, idx: usize) -> bool {
        self.level_cols.get(idx).copied().unwrap_or(false)
    }
}

/// Bidirectional column-to-constraint incidence indices.
#[derive(Clone, Debug)]
pub struct IncidenceIndex {
    /// Column-to-linear-row incidence index (`Vec<usize>` row indices per column).
    pub row_inc: Vec<Vec<usize>>,
    /// Column-to-indicator-trigger incidence (`Vec<usize>` indicator indices).
    pub ind_lit_inc: Vec<Vec<usize>>,
    /// Column-to-indicator-payload incidence (`Vec<usize>` indicator indices).
    pub ind_pay_inc: Vec<Vec<usize>>,
    /// Column-to-cardinality incidence (`Vec<usize>` cardinality indices).
    pub card_inc: Vec<Vec<usize>>,
}

/// Active linear rows, indicators, cardinalities, objectives, and constraint-slot maps.
#[derive(Clone, Debug)]
pub struct FormulationStore {
    /// Reference constraint count of original problem.
    pub num_orig_constraints: usize,
    /// Working linear constraints.
    pub rows: super::Tracked<Vec<super::WorkingRow>>,
    /// Working native indicator constraints.
    pub indicators: super::Tracked<Vec<super::WorkingIndicator>>,
    /// Working native cardinality constraints.
    pub cardinalities: super::Tracked<Vec<super::WorkingCardinality>>,
    /// Working objectives preserving exact multi-level objective shifts.
    pub objectives: super::Tracked<Vec<super::WorkingObjective>>,
    /// Original constraint slot -> owning working row index.
    pub orig_row_map: Vec<Option<usize>>,
    /// Synthesized row slot (`BinaryEquivalent` order) -> working row index.
    pub synthetic_row_map: index::Vec<record::SyntheticRow, usize>,
    /// Working row index -> synthesized row slot (`BinaryEquivalent` order).
    pub row_to_synthetic: BTreeMap<usize, record::SyntheticRow>,
    /// Incrementally maintained total live nonzeros across linear, indicator, and cardinality rows.
    pub live_nnz: usize,
    /// Moves with every side-only edit of `rows`, which leaves the revision of `rows` alone.
    pub(super) sides_revision: u64,
}

/// Chronological variable-elimination transforms, fixing reasons, and dominated assignments.
///
/// Substitutions and parallel merges live solely inside [`TransformLog::transforms`], eliminating
/// duplicate parallel vectors.
#[derive(Clone, Debug, Default)]
pub struct TransformLog {
    /// Combined chronological variable-elimination transforms (substitutions and merges).
    pub transforms: Vec<super::Transform>,
    /// Column fixing reason for eliminated fixed columns.
    pub col_fixings: Vec<Option<record::Fixing>>,
    /// Dominated fixed value assignment records `(col_slot, value)`.
    pub dominated: Vec<(u32, i64)>,
}

impl TransformLog {
    /// Creates an empty transform log sized for `num_cols` column fixing reasons.
    #[must_use]
    pub fn with_fixings(col_fixings: Vec<Option<record::Fixing>>) -> Self {
        Self {
            transforms: Vec::new(),
            col_fixings,
            dominated: Vec::new(),
        }
    }

    /// Appends an affine substitution transform in chronological elimination order.
    pub fn push_substitute(&mut self, formula: super::Formula) {
        self.transforms.push(super::Transform::Substitute(formula));
    }

    /// Appends a parallel column merge transform in chronological elimination order.
    pub fn push_merge(&mut self, merge: super::ParallelMerge) {
        self.transforms.push(super::Transform::Merge(merge));
    }

    /// Iterates over recorded substitution formulas in chronological elimination order.
    pub fn substitutions(&self) -> impl Iterator<Item = &super::Formula> {
        self.transforms.iter().filter_map(|t| match t {
            super::Transform::Substitute(f) => Some(f),
            super::Transform::Merge(_) => None,
        })
    }

    /// Iterates over recorded parallel merges in chronological elimination order.
    pub fn merges(&self) -> impl Iterator<Item = &super::ParallelMerge> {
        self.transforms.iter().filter_map(|t| match t {
            super::Transform::Merge(m) => Some(m),
            super::Transform::Substitute(_) => None,
        })
    }

    /// Materializes a cloned vector of recorded substitution formulas in elimination order.
    #[must_use]
    pub fn substitutions_vec(&self) -> Vec<super::Formula> {
        self.substitutions().cloned().collect()
    }

    /// Returns `true` when at least one substitution or merge transform was recorded.
    #[must_use]
    pub fn has_transforms(&self) -> bool {
        !self.transforms.is_empty()
    }

    /// Counts recorded parallel column merges.
    #[must_use]
    pub fn merge_count(&self) -> usize {
        self.merges().count()
    }
}

/// Chronological reduction log, first contradiction witness, counters, and probe notes.
#[derive(Clone, Debug, Default)]
pub struct ReductionLog {
    /// Chronological reduction log.
    pub records: Vec<record::Record>,
    /// Number of `records` that are bookkeeping rather than reductions.
    pub bookkeeping: usize,
    /// Recorded exact contradiction if primal infeasibility occurred.
    pub contradiction: Option<record::Contradiction>,
    /// Accumulated summary counters.
    pub counts: record::Counts,
    /// Probe observations collected during switch/binary probing.
    pub probe_observations: Vec<record::ProbeObservation>,
}

impl ReductionLog {
    /// Appends a bookkeeping record, which does not count as a reduction.
    pub(crate) fn push_bookkeeping(&mut self, rec: record::Record) {
        debug_assert!(rec.is_bookkeeping(), "{rec:?} is a reduction");
        self.records.push(rec);
        self.bookkeeping = self.bookkeeping.saturating_add(1);
    }

    /// Number of logged reductions, excluding bookkeeping.
    pub(crate) fn reductions(&self) -> usize {
        self.records.len().saturating_sub(self.bookkeeping)
    }
}

/// Dirty row/column work queues and binary-structure invalidation flag.
#[derive(Clone, Debug)]
pub struct DirtyQueues {
    /// Dirty linear row indices awaiting activity/clean rescan, first in first out so a row
    /// dirtied by many bound changes in one sweep is rescanned once.
    pub dirty_rows: VecDeque<usize>,
    /// Dirty linear row membership flags.
    pub row_in_queue: Vec<bool>,
    /// Dirty column indices whose bounds narrowed cleanly.
    pub dirty_cols: Vec<usize>,
    /// Dirty column membership flags.
    pub col_in_queue: Vec<bool>,
    /// True when binary bounds or structure changed since the previous clique rebuild.
    pub binary_dirty: bool,
}

/// Rows participating in clique-justified implied side removals.
#[derive(Clone, Debug)]
pub struct CliqueGuardSet {
    /// Rows that lost a side (or were retired) as implied by cliques of other rows.
    pub weakened_rows: super::Tracked<BTreeSet<usize>>,
    /// Rows whose cliques justified such a reduction, so they must keep their sides.
    pub backing_rows: super::Tracked<BTreeSet<usize>>,
}

impl super::Working {
    /// Borrows active column domain bounds.
    #[must_use]
    pub fn boxes(&self) -> &[domain::Bounds] {
        &self.cols.boxes
    }

    /// Mutably borrows active column domain bounds.
    pub fn boxes_mut(&mut self) -> &mut [domain::Bounds] {
        &mut self.cols.boxes
    }

    /// Borrows active column open-infinity descriptors.
    #[must_use]
    pub fn opens(&self) -> &[math::Open] {
        &self.cols.opens
    }

    /// Borrows column integrality kinds.
    #[must_use]
    pub fn kinds(&self) -> &[problem::column::Integrality] {
        &self.cols.kinds
    }

    /// Borrows column elimination flags.
    #[must_use]
    pub fn eliminated(&self) -> &[bool] {
        &self.cols.eliminated
    }

    /// Mutably borrows column elimination flags.
    pub fn eliminated_mut(&mut self) -> &mut [bool] {
        &mut self.cols.eliminated
    }

    /// Borrows working linear rows.
    #[must_use]
    pub fn rows(&self) -> &[super::WorkingRow] {
        &self.form.rows
    }

    /// Borrows working native indicators.
    #[must_use]
    pub fn indicators(&self) -> &[super::WorkingIndicator] {
        &self.form.indicators
    }

    /// Borrows chronological reduction records.
    #[must_use]
    pub fn records(&self) -> &[record::Record] {
        &self.log.records
    }

    /// Borrows chronological variable-elimination transforms.
    #[must_use]
    pub fn transforms(&self) -> &[super::Transform] {
        &self.xform.transforms
    }

    /// Records a parallel column merge transform.
    pub fn push_merge(&mut self, merge: super::ParallelMerge) {
        self.xform.push_merge(merge);
    }

    /// Records an affine substitution transform.
    pub fn push_substitute(&mut self, formula: super::Formula) {
        self.xform.push_substitute(formula);
    }

    /// Iterates over recorded parallel merges in elimination order.
    pub fn merges(&self) -> impl Iterator<Item = &super::ParallelMerge> {
        self.xform.merges()
    }

    /// Iterates over recorded substitution formulas in elimination order.
    pub fn substitutions(&self) -> impl Iterator<Item = &super::Formula> {
        self.xform.substitutions()
    }

    /// Counts currently uneliminated columns.
    #[must_use]
    pub fn col_count_live(&self) -> usize {
        self.cols.eliminated.iter().filter(|&&e| !e).count()
    }

    /// Resolves linear row `r_idx` to its typed [`record::RowRef`].
    ///
    /// Original rows and indicator shadow rows whose parent indicator has an original id map
    /// to [`record::RowRef::Original`]; registered synthesized linear rows map to
    /// [`record::RowRef::Synthetic`].
    pub(crate) fn row_ref(&self, r_idx: usize) -> Option<record::RowRef> {
        let row = self.form.rows.get(r_idx)?;
        if let Some(id) = row.orig_id {
            return Some(record::RowRef::Original(id));
        }
        if let Some(syn_id) = self.form.row_to_synthetic.get(&r_idx).copied() {
            return Some(record::RowRef::Synthetic(syn_id));
        }
        row.shadow_of_indicator
            .and_then(|i_idx| self.form.indicators.get(i_idx))
            .and_then(|ind| ind.orig_id)
            .map(record::RowRef::Original)
    }

    /// Logs the division of row `r_idx` by `gcd`.
    pub(crate) fn log_row_scaled(&mut self, r_idx: usize, gcd: u64) {
        self.log_row_step(
            r_idx,
            |row| record::Record::RowScaled { row, gcd },
            record::SyntheticRowChange::Scaled { gcd },
        );
    }

    /// Logs the new coefficient `coeff` of column `slot` in row `r_idx`.
    pub(crate) fn log_coefficient_tightened(&mut self, r_idx: usize, slot: u32, coeff: i64) {
        let column = problem::column::Id::new(slot);
        self.log_row_step(
            r_idx,
            |row| record::Record::CoefficientTightened { row, column, coeff },
            record::SyntheticRowChange::CoefficientTightened { column, coeff },
        );
    }

    /// Logs the removal of row `r_idx`.
    pub(crate) fn log_row_removed(&mut self, r_idx: usize) {
        self.log_row_step(
            r_idx,
            |row| record::Record::RowRemoved { row },
            record::SyntheticRowChange::Removed,
        );
    }

    /// Logs a step on row `r_idx`, except on indicator shadow rows, which no record names.
    fn log_row_step(
        &mut self,
        r_idx: usize,
        original: impl FnOnce(problem::constraint::Id) -> record::Record,
        change: record::SyntheticRowChange,
    ) {
        if let Some(row) = self.form.rows.get(r_idx).and_then(|row| row.orig_id) {
            self.log.records.push(original(row));
        } else if let Some(&synthetic_row) = self.form.row_to_synthetic.get(&r_idx) {
            self.log
                .push_bookkeeping(record::Record::SyntheticRowChanged {
                    synthetic_row,
                    change,
                });
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem};

    use crate::working;

    #[test]
    fn is_level_col_handles_flags_and_out_of_range() {
        let mut builder = problem::builder::Builder::new();
        let x0 = builder.add_binary().expect("x0");
        let x1 = builder.add_binary().expect("x1");
        builder
            .tie(problem::metadata::TieEntry::new(
                problem::metadata::TieCoordinate::new(0),
                x1,
                1,
            ))
            .expect("tie entry");
        let prob = builder.build().expect("valid problem");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let ws = working::Working::from_problem(&prob, None, &mut clk).expect("working state");
        assert!(!ws.cols.is_level_col(x0.slot()));
        assert!(ws.cols.is_level_col(x1.slot()));
        assert!(!ws.cols.is_level_col(ws.cols.level_cols.len()));
    }
}
