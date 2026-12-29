//! Reversible extended-column [`BoundOverlay`] and incremental integer [`CutRows`] with
//! monotonic non-recycled [`CutId`]s and atomic batch operations.

use milp_core::coord::{CutId, LpCol};
use milp_core::domain::{BoundSide, Coeff, Endpoint, Interval};
use milp_core::index::{CapacityError, IndexVec, TableKind};

use super::model::Model;
use crate::error::{BoundError, Error};
use crate::lp::Col;

/// Opaque backtrack point returned by `BoundOverlay::mark` or [`crate::Session::mark`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TrailMark {
    pos: usize,
    epoch: u64,
}

/// Reversible bound-tightening overlay keyed uniformly by extended [`Col`] over dense storage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BoundOverlay {
    overrides: IndexVec<Col, Option<Interval<Coeff>>>,
    override_count: usize,
    trail: Vec<(Col, Option<Interval<Coeff>>)>,
    epoch: u64,
}

impl BoundOverlay {
    /// Creates an empty overlay for `col_count` extended columns with `u32::MAX` capacity check.
    /// # Errors
    /// Returns [`Error::Capacity`] if `col_count` overflows `u32`.
    pub(crate) fn try_new(col_count: usize) -> Result<Self, Error> {
        let _ = TableKind::Columns.check_u32(col_count)?;
        Ok(Self {
            overrides: IndexVec::try_constant(col_count, None)?,
            override_count: 0,
            trail: Vec::new(),
            epoch: 0,
        })
    }

    /// Creates an empty overlay sized for `model`.
    /// # Errors
    /// Returns [`Error::Capacity`] if `model.var_count() + model.row_count()` overflows `u32`.
    pub(crate) fn from_model(model: &Model) -> Result<Self, Error> {
        let total = model
            .var_count()
            .checked_add(model.row_count())
            .ok_or_else(|| CapacityError::u32_overflow(TableKind::Columns, usize::MAX))?;
        Self::try_new(total)
    }

    /// Captures the current trail position and epoch for rollback via [`BoundOverlay::undo`].
    #[must_use]
    pub(crate) const fn mark(&self) -> TrailMark {
        TrailMark {
            pos: self.trail.len(),
            epoch: self.epoch,
        }
    }

    /// Restores all overrides pushed after `mark`. Stale marks from before `clear` are
    /// ignored without clamping or corrupting the current trail.
    pub(crate) fn undo(&mut self, mark: TrailMark) {
        self.undo_with(mark, |_, _| {});
    }

    /// Restores all overrides pushed after `mark`, invoking `on_revert(col, restored_override)`
    /// for each rolled-back trail entry so callers can patch materialized views in `O(Δ)`.
    pub(crate) fn undo_with(
        &mut self,
        mark: TrailMark,
        mut on_revert: impl FnMut(Col, Option<Interval<Coeff>>),
    ) {
        if mark.epoch != self.epoch {
            return;
        }
        let target = mark.pos.min(self.trail.len());
        while self.trail.len() > target {
            let Some((col, prev)) = self.trail.pop() else {
                break;
            };
            if let Some(slot) = self.overrides.get_mut(col) {
                match (slot.is_some(), prev.is_some()) {
                    (true, false) => self.override_count = self.override_count.saturating_sub(1),
                    (false, true) => self.override_count = self.override_count.saturating_add(1),
                    (true, true) | (false, false) => {}
                }
                *slot = prev;
                on_revert(col, prev);
            }
        }
    }

    /// Overridden interval for `col`, or `base` if untouched.
    #[must_use]
    pub(crate) fn effective(&self, col: Col, base: Interval<Coeff>) -> Interval<Coeff> {
        self.overrides.get(col).copied().flatten().unwrap_or(base)
    }
    /// Number of columns currently carrying an override.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn override_count(&self) -> usize {
        self.override_count
    }
    /// Returns `true` when no column bounds are overridden.
    #[must_use]
    pub(crate) const fn is_empty(&self) -> bool {
        self.override_count == 0
    }
    /// Clears all overrides and trail entries, advancing the trail epoch so prior marks expire.
    #[cfg(test)]
    pub(crate) fn clear(&mut self) {
        for slot in self.overrides.as_mut_slice() {
            *slot = None;
        }
        self.override_count = 0;
        self.trail.clear();
        self.epoch = self.epoch.wrapping_add(1);
    }

    fn apply(
        &mut self,
        col: Col,
        base: Interval<Coeff>,
        combine: impl FnOnce(Interval<Coeff>) -> Result<Interval<Coeff>, Error>,
    ) -> Result<bool, Error> {
        let slot = self
            .overrides
            .get_mut(col)
            .ok_or(Error::DimensionMismatch)?;
        let prev = *slot;
        let current = prev.unwrap_or(base);
        let next = combine(current)?;
        if next == current {
            return Ok(false);
        }
        self.trail.push((col, prev));
        if prev.is_none() {
            self.override_count = self.override_count.saturating_add(1);
        }
        *slot = Some(next);
        Ok(true)
    }

    /// Tightens one side of `col`'s interval relative to `base`, returning `Ok(true)` if tightened.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] or [`Error::InvalidBound`].
    pub(crate) fn tighten(
        &mut self,
        col: Col,
        side: BoundSide,
        bound: Endpoint<i64>,
        base: Interval<Coeff>,
    ) -> Result<bool, Error> {
        let bound = Model::parse_endpoint(bound)?;
        self.apply(col, base, |cur| {
            cur.tighten(side, bound)
                .map_err(|_| Error::InvalidBound(BoundError::EmptyIntersection))
        })
    }
}

/// Borrowed input specification for appending an integer cut row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CutRow<'a> {
    /// Activity bounds `[lower, upper]` of the cut row.
    pub bounds: Interval<i64>,
    /// Structural `(col, coeff)` entries of the cut row.
    pub entries: &'a [(LpCol, i64)],
}

/// Validated, normalized cut row ready for atomic insertion into [`CutRows`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ParsedCut {
    bounds: Interval<Coeff>,
    entries: Box<[(LpCol, Coeff)]>,
}

impl ParsedCut {
    /// Parses and normalizes `cut`, checking bounds, coefficient validity, column range, and
    /// duplicates without mutating any table.
    pub(crate) fn parse(var_count: usize, cut: &CutRow<'_>) -> Result<Self, Error> {
        let bounds = Model::parse_interval(cut.bounds)?;
        let entries = Model::normalize_row_entries(var_count, cut.entries)?.into_boxed_slice();
        Ok(Self { bounds, entries })
    }
}

/// One incrementally appended integer cut row stored separately from the immutable base model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StoredCut {
    id: CutId,
    bounds: Interval<Coeff>,
    entries: Box<[(LpCol, Coeff)]>,
    active: bool,
}

impl StoredCut {
    /// Identifier of this cut row (monotonic and never recycled across compactions).
    #[must_use]
    pub(crate) const fn id(&self) -> CutId {
        self.id
    }
    /// Activity bounds `[lower, upper]` of this cut row.
    #[must_use]
    pub(crate) const fn bounds(&self) -> Interval<Coeff> {
        self.bounds
    }
    /// Sorted structural `(col, coeff)` pairs with nonzero coefficients.
    #[must_use]
    pub(crate) fn entries(&self) -> &[(LpCol, Coeff)] {
        &self.entries
    }
}

/// Incremental container of appended integer cut rows with monotonic non-recycled [`CutId`]s.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CutRows {
    var_count: usize,
    next_id: u64,
    rows: Vec<StoredCut>,
    active_count: usize,
}

impl CutRows {
    /// Creates an empty cut-row table validating columns against `0..var_count`.
    #[must_use]
    pub(crate) const fn new(var_count: usize) -> Self {
        Self {
            var_count,
            next_id: 0,
            rows: Vec::new(),
            active_count: 0,
        }
    }

    /// Appends a validated integer cut row with a strictly increasing [`CutId`].
    /// # Errors
    /// Returns [`Error::InvalidBound`], [`Error::InvalidModel`], [`Error::DimensionMismatch`], or
    /// [`Error::Capacity`].
    pub(crate) fn add_row(
        &mut self,
        bounds: Interval<i64>,
        entries: &[(LpCol, i64)],
    ) -> Result<CutId, Error> {
        let parsed = ParsedCut::parse(self.var_count, &CutRow { bounds, entries })?;
        let raw = self.next_id;
        let next = raw
            .checked_add(1)
            .ok_or_else(|| CapacityError::u32_overflow(TableKind::Rows, usize::MAX))?;
        let id = CutId::new(raw);
        self.next_id = next;
        self.rows.push(StoredCut {
            id,
            bounds: parsed.bounds,
            entries: parsed.entries,
            active: true,
        });
        self.active_count = self.active_count.saturating_add(1);
        Ok(id)
    }

    /// Atomically validates and appends every cut in `cuts`, leaving `self` completely unchanged
    /// if any element fails validation or ID allocation overflows.
    /// # Errors
    /// Returns [`Error::InvalidBound`], [`Error::InvalidModel`], [`Error::DimensionMismatch`], or
    /// [`Error::Capacity`].
    pub(crate) fn add_batch(&mut self, cuts: &[CutRow<'_>]) -> Result<Vec<CutId>, Error> {
        let mut parsed = Vec::with_capacity(cuts.len());
        for cut in cuts {
            parsed.push(ParsedCut::parse(self.var_count, cut)?);
        }
        let count_u64 = u64::try_from(parsed.len())
            .map_err(|_| CapacityError::u32_overflow(TableKind::Rows, parsed.len()))?;
        let next_after = self
            .next_id
            .checked_add(count_u64)
            .ok_or_else(|| CapacityError::u32_overflow(TableKind::Rows, usize::MAX))?;
        let mut ids = Vec::with_capacity(parsed.len());
        self.rows.reserve(parsed.len());
        for cut in parsed {
            let id = CutId::new(self.next_id);
            self.next_id = self.next_id.saturating_add(1);
            self.rows.push(StoredCut {
                id,
                bounds: cut.bounds,
                entries: cut.entries,
                active: true,
            });
            ids.push(id);
        }
        debug_assert_eq!(self.next_id, next_after);
        self.active_count = self.active_count.saturating_add(ids.len());
        Ok(ids)
    }

    /// Marks `id` inactive, returning `Ok(true)` if it transitioned from active to inactive.
    /// # Errors
    /// Returns [`Error::UnknownCut`] if `id` does not exist.
    pub(crate) fn deactivate_row(&mut self, id: CutId) -> Result<bool, Error> {
        let idx = self
            .rows
            .binary_search_by_key(&id, |r| r.id)
            .map_err(|_| Error::UnknownCut(id))?;
        let row = self.rows.get_mut(idx).ok_or(Error::UnknownCut(id))?;
        if !row.active {
            return Ok(false);
        }
        row.active = false;
        self.active_count = self.active_count.saturating_sub(1);
        Ok(true)
    }

    /// Atomically validates every cut ID in `ids` and deactivates all matching active rows,
    /// returning the count transitioned from active to inactive. Leaves `self` unchanged if any
    /// ID is unknown.
    /// # Errors
    /// Returns [`Error::UnknownCut`] if any `id` in `ids` does not exist.
    pub(crate) fn deactivate_batch(&mut self, ids: &[CutId]) -> Result<usize, Error> {
        let mut indices = Vec::with_capacity(ids.len());
        for &id in ids {
            let idx = self
                .rows
                .binary_search_by_key(&id, |r| r.id)
                .map_err(|_| Error::UnknownCut(id))?;
            indices.push(idx);
        }
        let mut changed = 0_usize;
        for idx in indices {
            if let Some(row) = self.rows.get_mut(idx)
                && row.active
            {
                row.active = false;
                changed = changed.saturating_add(1);
            }
        }
        self.active_count = self.active_count.saturating_sub(changed);
        Ok(changed)
    }

    /// Looks up a cut row by `id` (active or inactive).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn row(&self, id: CutId) -> Option<&StoredCut> {
        let idx = self.rows.binary_search_by_key(&id, |r| r.id).ok()?;
        self.rows.get(idx)
    }
    /// Iterates over all currently active cut rows in insertion order.
    pub(crate) fn active_rows(&self) -> impl Iterator<Item = &StoredCut> + '_ {
        self.rows.iter().filter(|row| row.active)
    }
    /// Number of active cut rows.
    #[must_use]
    pub(crate) const fn active_count(&self) -> usize {
        self.active_count
    }
    /// Total number of stored cut rows (including inactive rows prior to compaction).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn total_count(&self) -> usize {
        self.rows.len()
    }

    /// Removes inactive rows without recycling [`CutId`]s and returns the number removed.
    pub(crate) fn compact(&mut self) -> usize {
        let before = self.rows.len();
        self.rows.retain(|row| row.active);
        let removed = before.saturating_sub(self.rows.len());
        self.active_count = self.rows.len();
        removed
    }
}
