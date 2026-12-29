//! Reversible extended-column [`BoundOverlay`] and incremental integer [`CutRows`].

use std::collections::BTreeMap;

use milp_core::domain::{BoundSide, Endpoint, Interval};
use milp_core::index::{CapacityError, IndexVec, TableKind};

use super::model::{Model, normalize_row_entries};
use crate::types::{Coeff, Col, CutId, Error, LpCol};

/// Opaque backtrack point returned by [`BoundOverlay::mark`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TrailMark(usize);

/// Reversible bound-tightening overlay keyed uniformly by extended [`Col`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundOverlay {
    col_count: usize,
    overrides: BTreeMap<Col, Interval<Coeff>>,
    trail: Vec<(Col, Option<Interval<Coeff>>)>,
}

impl BoundOverlay {
    /// Creates an empty overlay for `col_count` extended columns.
    #[must_use]
    pub const fn new(col_count: usize) -> Self {
        Self {
            col_count,
            overrides: BTreeMap::new(),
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
        let _ = u32::try_from(total)
            .map_err(|_| CapacityError::u32_overflow(TableKind::Columns, total))?;
        Ok(Self::new(total))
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
            match prev {
                Some(iv) => {
                    let _ = self.overrides.insert(col, iv);
                }
                None => {
                    let _ = self.overrides.remove(&col);
                }
            }
        }
    }

    /// Overridden interval for `col`, if any.
    #[must_use]
    pub fn get(&self, col: Col) -> Option<Interval<Coeff>> {
        self.overrides.get(&col).copied()
    }
    /// Overridden interval for `col`, or `base` if untouched.
    #[must_use]
    pub fn effective(&self, col: Col, base: Interval<Coeff>) -> Interval<Coeff> {
        self.overrides.get(&col).copied().unwrap_or(base)
    }
    /// Number of columns currently carrying an override.
    #[must_use]
    pub fn override_count(&self) -> usize {
        self.overrides.len()
    }
    /// Returns `true` when no column bounds are overridden.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.overrides.is_empty()
    }
    /// Clears all overrides and trail entries.
    pub fn clear(&mut self) {
        self.overrides.clear();
        self.trail.clear();
    }

    fn apply(
        &mut self,
        col: Col,
        base: Interval<Coeff>,
        combine: impl FnOnce(Interval<Coeff>) -> Result<Interval<Coeff>, Error>,
    ) -> Result<bool, Error> {
        if col.index() >= self.col_count {
            return Err(Error::DimensionMismatch);
        }
        let prev = self.overrides.get(&col).copied();
        let current = prev.unwrap_or(base);
        let next = combine(current)?;
        if next == current {
            return Ok(false);
        }
        self.trail.push((col, prev));
        let _ = self.overrides.insert(col, next);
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
        let bound = Coeff::from_endpoint(bound)?;
        self.apply(col, base, |cur| {
            cur.tighten(side, bound)
                .map_err(|_| Error::InvalidBound("bound tightening produced empty interval"))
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
        let interval = Coeff::from_interval(interval)?;
        self.apply(col, base, |cur| {
            cur.intersect(&interval)
                .map_err(|_| Error::InvalidBound("bound intersection produced empty interval"))
        })
    }
}

/// One incrementally appended integer cut row stored separately from the immutable base model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CutRow {
    id: CutId,
    bounds: Interval<Coeff>,
    cols: Vec<LpCol>,
    coeffs: Vec<Coeff>,
    active: bool,
}

impl CutRow {
    /// Identifier of this cut row.
    #[must_use]
    pub const fn id(&self) -> CutId {
        self.id
    }
    /// Activity bounds `[lower, upper]` of this cut row.
    #[must_use]
    pub const fn bounds(&self) -> Interval<Coeff> {
        self.bounds
    }
    /// Sorted structural column indices with nonzero coefficients.
    #[must_use]
    pub fn cols(&self) -> &[LpCol] {
        &self.cols
    }
    /// Nonzero coefficients aligned with [`CutRow::cols`].
    #[must_use]
    pub fn coeffs(&self) -> &[Coeff] {
        &self.coeffs
    }
    /// Returns `true` when this cut row is currently active.
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.active
    }
}

/// Incremental container of appended integer cut rows supporting deactivation and compaction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CutRows {
    var_count: usize,
    rows: IndexVec<CutId, CutRow>,
    active_count: usize,
}

impl CutRows {
    /// Creates an empty cut-row table validating columns against `0..var_count`.
    #[must_use]
    pub fn new(var_count: usize) -> Self {
        Self {
            var_count,
            rows: IndexVec::new(),
            active_count: 0,
        }
    }

    /// Appends a validated integer cut row, dropping exact zeros and sorting by column.
    /// # Errors
    /// Returns [`Error::InvalidBound`], [`Error::InvalidModel`], [`Error::DimensionMismatch`], or
    /// [`Error::Capacity`].
    pub fn add_row(
        &mut self,
        bounds: Interval<i64>,
        entries: &[(LpCol, i64)],
    ) -> Result<CutId, Error> {
        let bounds = Coeff::from_interval(bounds)?;
        let norm = normalize_row_entries(self.var_count, entries, "duplicate column in cut row")?;
        let (cols, coeffs) = norm.into_iter().unzip();
        let next_raw = u32::try_from(self.rows.len())
            .map_err(|_| CapacityError::u32_overflow(TableKind::Rows, self.rows.len()))?;
        let id = self.rows.push(CutRow {
            id: CutId::new(next_raw),
            bounds,
            cols,
            coeffs,
            active: true,
        })?;
        self.active_count = self.active_count.saturating_add(1);
        Ok(id)
    }

    /// Marks `id` inactive, returning `Ok(true)` if it transitioned from active to inactive.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] if `id` does not exist.
    pub fn deactivate_row(&mut self, id: CutId) -> Result<bool, Error> {
        let row = self.rows.get_mut(id).ok_or(Error::DimensionMismatch)?;
        if !row.active {
            return Ok(false);
        }
        row.active = false;
        self.active_count = self.active_count.saturating_sub(1);
        Ok(true)
    }

    /// Looks up a cut row by `id` (active or inactive).
    #[must_use]
    pub fn row(&self, id: CutId) -> Option<&CutRow> {
        self.rows.get(id)
    }
    /// Iterates over all currently active cut rows in insertion order.
    pub fn active_rows(&self) -> impl Iterator<Item = &CutRow> + '_ {
        self.rows
            .iter()
            .filter_map(|(_, row)| row.active.then_some(row))
    }
    /// Number of active cut rows.
    #[must_use]
    pub const fn active_count(&self) -> usize {
        self.active_count
    }
    /// Total number of stored cut rows (including inactive rows prior to compaction).
    #[must_use]
    pub fn total_count(&self) -> usize {
        self.rows.len()
    }

    /// Removes inactive rows, assigns dense [`CutId`]s to survivors, and returns `(old_id, new_id)`.
    pub fn compact(&mut self) -> Vec<(CutId, CutId)> {
        let mut kept: IndexVec<CutId, CutRow> = IndexVec::with_capacity(self.active_count);
        let mut remap = Vec::with_capacity(self.active_count);
        for (old_id, row) in self.rows.iter() {
            if !row.active {
                continue;
            }
            let Ok(new_raw) = u32::try_from(kept.len()) else {
                break;
            };
            let new_id = CutId::new(new_raw);
            let mut cloned = row.clone();
            cloned.id = new_id;
            if kept.push(cloned).is_ok() {
                remap.push((old_id, new_id));
            }
        }
        self.active_count = kept.len();
        self.rows = kept;
        remap
    }
}
