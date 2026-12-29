//! Reversible extended-column [`BoundOverlay`] and incremental integer [`CutRows`] with
//! monotonic non-recycled [`CutId`]s.

use milp_core::coord::{CutId, LpCol};
use milp_core::domain::{BoundSide, Coeff, Endpoint, Interval};
use milp_core::index::{CapacityError, IndexVec, TableKind};

use super::model::{Model, normalize_row_entries};
use super::{parse_endpoint, parse_interval};
use crate::error::{BoundError, Error};
use crate::lp::Col;

/// Opaque backtrack point returned by `BoundOverlay::mark` or [`crate::Session::mark`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TrailMark(usize);

/// Reversible bound-tightening overlay keyed uniformly by extended [`Col`] over dense storage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundOverlay {
    overrides: IndexVec<Col, Option<Interval<Coeff>>>,
    override_count: usize,
    trail: Vec<(Col, Option<Interval<Coeff>>)>,
}

impl BoundOverlay {
    /// Creates an empty overlay for `col_count` extended columns (use [`Self::from_model`] for
    /// fallible `u32::MAX` capacity validation).
    #[must_use]
    pub fn new(col_count: usize) -> Self {
        let mut overrides = IndexVec::with_capacity(col_count);
        while overrides.len() < col_count && overrides.push(None).is_ok() {}
        Self {
            overrides,
            override_count: 0,
            trail: Vec::new(),
        }
    }

    /// Creates an empty overlay sized for `model`.
    /// # Errors
    /// Returns [`Error::Capacity`] if `model.var_count() + model.row_count()` overflows `u32`.
    pub fn from_model(model: &Model) -> Result<Self, Error> {
        let total = model
            .var_count()
            .checked_add(model.row_count())
            .ok_or_else(|| CapacityError::u32_overflow(TableKind::Columns, usize::MAX))?;
        Ok(Self {
            overrides: IndexVec::try_constant(total, None)?,
            override_count: 0,
            trail: Vec::new(),
        })
    }

    /// Captures the current trail position for rollback via [`BoundOverlay::undo`].
    #[must_use]
    pub const fn mark(&self) -> TrailMark {
        TrailMark(self.trail.len())
    }

    /// Restores all overrides pushed after `mark`.
    pub fn undo(&mut self, mark: TrailMark) {
        let target = mark.0.min(self.trail.len());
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
            }
        }
    }

    /// Overridden interval for `col`, if any.
    #[must_use]
    pub fn get(&self, col: Col) -> Option<Interval<Coeff>> {
        self.overrides.get(col).copied().flatten()
    }
    /// Overridden interval for `col`, or `base` if untouched.
    #[must_use]
    pub fn effective(&self, col: Col, base: Interval<Coeff>) -> Interval<Coeff> {
        self.get(col).unwrap_or(base)
    }
    /// Number of columns currently carrying an override.
    #[must_use]
    pub const fn override_count(&self) -> usize {
        self.override_count
    }
    /// Returns `true` when no column bounds are overridden.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.override_count == 0
    }
    /// Clears all overrides and trail entries.
    pub fn clear(&mut self) {
        for slot in self.overrides.as_mut_slice() {
            *slot = None;
        }
        self.override_count = 0;
        self.trail.clear();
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
    pub fn tighten(
        &mut self,
        col: Col,
        side: BoundSide,
        bound: Endpoint<i64>,
        base: Interval<Coeff>,
    ) -> Result<bool, Error> {
        let bound = parse_endpoint(bound)?;
        self.apply(col, base, |cur| {
            cur.tighten(side, bound)
                .map_err(|_| Error::InvalidBound(BoundError::EmptyIntersection))
        })
    }

    /// Intersects `col`'s current interval with `interval`, returning `Ok(true)` if tightened.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] or [`Error::InvalidBound`].
    pub fn tighten_interval(
        &mut self,
        col: Col,
        interval: Interval<i64>,
        base: Interval<Coeff>,
    ) -> Result<bool, Error> {
        let interval = parse_interval(interval)?;
        self.tighten_coeff_interval(col, interval, base)
    }

    /// Intersects `col`'s current interval with a pre-validated [`Coeff`] interval without
    /// round-tripping through `i64`.
    pub(crate) fn tighten_coeff_interval(
        &mut self,
        col: Col,
        interval: Interval<Coeff>,
        base: Interval<Coeff>,
    ) -> Result<bool, Error> {
        self.apply(col, base, |cur| {
            cur.intersect(&interval)
                .map_err(|_| Error::InvalidBound(BoundError::EmptyIntersection))
        })
    }
}

/// One incrementally appended integer cut row stored separately from the immutable base model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CutRow {
    id: CutId,
    bounds: Interval<Coeff>,
    cols: Vec<LpCol>,
    coeffs: Vec<Coeff>,
    active: bool,
}

impl CutRow {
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
    /// Sorted structural column indices with nonzero coefficients.
    #[must_use]
    pub(crate) fn cols(&self) -> &[LpCol] {
        &self.cols
    }
    /// Nonzero coefficients aligned with [`CutRow::cols`].
    #[must_use]
    pub(crate) fn coeffs(&self) -> &[Coeff] {
        &self.coeffs
    }
}

/// Incremental container of appended integer cut rows with monotonic non-recycled [`CutId`]s.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CutRows {
    var_count: usize,
    next_id: u64,
    rows: Vec<CutRow>,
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
        let bounds = parse_interval(bounds)?;
        let norm = normalize_row_entries(self.var_count, entries)?;
        let (cols, coeffs) = norm.into_iter().unzip();
        let raw = self.next_id;
        let next = raw
            .checked_add(1)
            .ok_or_else(|| CapacityError::u32_overflow(TableKind::Rows, usize::MAX))?;
        let id = CutId::new(raw);
        self.next_id = next;
        self.rows.push(CutRow {
            id,
            bounds,
            cols,
            coeffs,
            active: true,
        });
        self.active_count = self.active_count.saturating_add(1);
        Ok(id)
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

    /// Looks up a cut row by `id` (active or inactive).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn row(&self, id: CutId) -> Option<&CutRow> {
        let idx = self.rows.binary_search_by_key(&id, |r| r.id).ok()?;
        self.rows.get(idx)
    }
    /// Iterates over all currently active cut rows in insertion order.
    pub(crate) fn active_rows(&self) -> impl Iterator<Item = &CutRow> + '_ {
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

    /// Removes inactive rows without recycling [`CutId`]s and returns surviving `(id, id)` pairs.
    pub(crate) fn compact(&mut self) -> Vec<(CutId, CutId)> {
        self.rows.retain(|row| row.active);
        self.active_count = self.rows.len();
        self.rows.iter().map(|row| (row.id, row.id)).collect()
    }
}
