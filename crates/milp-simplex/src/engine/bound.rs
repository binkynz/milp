//! Immutable-model bound overlay, lightweight [`WorkingView`], and opaque reversible
//! [`BoundChange`] records.
//!
//! [`Model`] is strictly immutable; incremental sessions record tightenings inside a
//! [`BoundOverlay`] stamped with an opaque session identifier and sequence counter.
//! [`BoundOverlay::restore`] checks both session ownership and that the current endpoint
//! still equals the recorded `next` value so out-of-order or foreign restores fail cleanly.

mod scaled;

use core::sync::atomic::{AtomicU64, Ordering};
use std::collections::BTreeMap;

use milp_core::domain::{BoundSide, Endpoint, Interval};
use milp_core::util::i64_to_f64;

pub(crate) use self::scaled::{ScaledLp, ScaledRange};
use crate::engine::scale::{BoundsView, Scaling};
use crate::error::Error;
use crate::model::Model;
use crate::slot::{Col, ColumnKind, LpCol, LpRow, classify_col};

static NEXT_SESSION_ID: AtomicU64 = AtomicU64::new(1);

/// Opaque session tag preventing cross-session [`BoundChange`] application.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct SessionId(u64);

impl SessionId {
    fn fresh() -> SessionId {
        SessionId(NEXT_SESSION_ID.fetch_add(1, Ordering::Relaxed))
    }
}

/// Identifies whether a bound operation targets a structural column or a row activity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Target {
    /// Structural decision variable bound.
    Col(LpCol),
    /// Constraint row activity bound.
    Row(LpRow),
}

/// Opaque reversible record describing a single tightened bound endpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BoundChange {
    session: SessionId,
    seq: u64,
    target: Target,
    side: BoundSide,
    prev: Endpoint<i64>,
    next: Endpoint<i64>,
}

impl BoundChange {
    /// Returns the column or row modified by this record.
    #[must_use]
    pub const fn target(&self) -> Target {
        self.target
    }

    /// Returns the bound side modified by this record.
    #[must_use]
    pub const fn side(&self) -> BoundSide {
        self.side
    }

    /// Returns the endpoint value before tightening.
    #[must_use]
    pub const fn prev(&self) -> Endpoint<i64> {
        self.prev
    }

    /// Returns the endpoint value after tightening.
    #[must_use]
    pub const fn next(&self) -> Endpoint<i64> {
        self.next
    }
}

/// Sparse working-bound overlay layered over an immutable [`Model`].
#[derive(Clone, Debug)]
pub(crate) struct BoundOverlay {
    session: SessionId,
    next_seq: u64,
    col_overrides: BTreeMap<LpCol, Interval<i64>>,
    row_overrides: BTreeMap<LpRow, Interval<i64>>,
    col_seqs: BTreeMap<(LpCol, BoundSide), Vec<u64>>,
    row_seqs: BTreeMap<(LpRow, BoundSide), Vec<u64>>,
}

impl BoundOverlay {
    /// Creates an empty overlay with a fresh opaque session token.
    pub(crate) fn new() -> BoundOverlay {
        BoundOverlay {
            session: SessionId::fresh(),
            next_seq: 0,
            col_overrides: BTreeMap::new(),
            row_overrides: BTreeMap::new(),
            col_seqs: BTreeMap::new(),
            row_seqs: BTreeMap::new(),
        }
    }

    /// Returns `true` when no column or row overrides are currently active.
    pub(crate) fn is_empty(&self) -> bool {
        self.col_overrides.is_empty() && self.row_overrides.is_empty()
    }

    /// Looks up the active interval for `col`, falling back to `model`.
    pub(crate) fn col_bounds(&self, model: &Model, col: LpCol) -> Option<Interval<i64>> {
        self.col_overrides
            .get(&col)
            .copied()
            .or_else(|| model.var_bounds(col).copied())
    }

    /// Looks up the active interval for `row`, falling back to `model`.
    pub(crate) fn row_bounds(&self, model: &Model, row: LpRow) -> Option<Interval<i64>> {
        self.row_overrides
            .get(&row)
            .copied()
            .or_else(|| model.row_bound(row).copied())
    }

    /// Tightens `side` of structural column `col` against `model`.
    pub(crate) fn tighten_col(
        &mut self,
        model: &Model,
        col: LpCol,
        side: BoundSide,
        bound: Endpoint<i64>,
    ) -> Result<Option<BoundChange>, Error> {
        Self::validate_endpoint(bound)?;
        let current = self
            .col_bounds(model, col)
            .ok_or(Error::DimensionMismatch)?;
        let Some((updated, prev, next)) = Self::compute_tighten(current, side, bound)? else {
            return Ok(None);
        };
        let change = self.stamp(Target::Col(col), side, prev, next)?;
        let _ = self.col_overrides.insert(col, updated);
        self.col_seqs
            .entry((col, side))
            .or_default()
            .push(change.seq);
        Ok(Some(change))
    }

    /// Tightens `side` of constraint row `row` against `model`.
    pub(crate) fn tighten_row(
        &mut self,
        model: &Model,
        row: LpRow,
        side: BoundSide,
        bound: Endpoint<i64>,
    ) -> Result<Option<BoundChange>, Error> {
        Self::validate_endpoint(bound)?;
        let current = self
            .row_bounds(model, row)
            .ok_or(Error::DimensionMismatch)?;
        let Some((updated, prev, next)) = Self::compute_tighten(current, side, bound)? else {
            return Ok(None);
        };
        let change = self.stamp(Target::Row(row), side, prev, next)?;
        let _ = self.row_overrides.insert(row, updated);
        self.row_seqs
            .entry((row, side))
            .or_default()
            .push(change.seq);
        Ok(Some(change))
    }

    /// Restores `change` after verifying session ownership, sequence order, and current
    /// endpoint equality.
    pub(crate) fn restore(&mut self, model: &Model, change: &BoundChange) -> Result<(), Error> {
        if change.session != self.session {
            return Err(Error::InvalidBound);
        }
        match change.target {
            Target::Col(col) => {
                if self
                    .col_seqs
                    .get(&(col, change.side))
                    .and_then(|stack| stack.last())
                    != Some(&change.seq)
                {
                    return Err(Error::InvalidBound);
                }
                let current = self
                    .col_bounds(model, col)
                    .ok_or(Error::DimensionMismatch)?;
                if *current.side(change.side) != change.next {
                    return Err(Error::InvalidBound);
                }
                let restored = Self::restore_interval(current, change.side, change.prev)?;
                if Some(&restored) == model.var_bounds(col) {
                    let _ = self.col_overrides.remove(&col);
                } else {
                    let _ = self.col_overrides.insert(col, restored);
                }
                let key = (col, change.side);
                if let Some(stack) = self.col_seqs.get_mut(&key) {
                    let _ = stack.pop();
                    if stack.is_empty() {
                        let _ = self.col_seqs.remove(&key);
                    }
                }
            }
            Target::Row(row) => {
                if self
                    .row_seqs
                    .get(&(row, change.side))
                    .and_then(|stack| stack.last())
                    != Some(&change.seq)
                {
                    return Err(Error::InvalidBound);
                }
                let current = self
                    .row_bounds(model, row)
                    .ok_or(Error::DimensionMismatch)?;
                if *current.side(change.side) != change.next {
                    return Err(Error::InvalidBound);
                }
                let restored = Self::restore_interval(current, change.side, change.prev)?;
                if Some(&restored) == model.row_bound(row) {
                    let _ = self.row_overrides.remove(&row);
                } else {
                    let _ = self.row_overrides.insert(row, restored);
                }
                let key = (row, change.side);
                if let Some(stack) = self.row_seqs.get_mut(&key) {
                    let _ = stack.pop();
                    if stack.is_empty() {
                        let _ = self.row_seqs.remove(&key);
                    }
                }
            }
        }
        Ok(())
    }

    fn validate_endpoint(endpoint: Endpoint<i64>) -> Result<(), Error> {
        if matches!(endpoint, Endpoint::Finite(value) if value == i64::MIN) {
            return Err(Error::InvalidBound);
        }
        Ok(())
    }

    fn compute_tighten(
        current: Interval<i64>,
        side: BoundSide,
        bound: Endpoint<i64>,
    ) -> Result<Option<TightenStep>, Error> {
        let prev = *current.side(side);
        let updated = current
            .tighten(side, bound)
            .map_err(|_| Error::InvalidBound)?;
        let next = *updated.side(side);
        if next == prev {
            Ok(None)
        } else {
            Ok(Some((updated, prev, next)))
        }
    }

    fn restore_interval(
        current: Interval<i64>,
        side: BoundSide,
        prev: Endpoint<i64>,
    ) -> Result<Interval<i64>, Error> {
        let (lower, upper) = match side {
            BoundSide::Lower => (prev, *current.upper()),
            BoundSide::Upper => (*current.lower(), prev),
        };
        Interval::new(lower, upper).map_err(|_| Error::InvalidBound)
    }

    fn stamp(
        &mut self,
        target: Target,
        side: BoundSide,
        prev: Endpoint<i64>,
        next: Endpoint<i64>,
    ) -> Result<BoundChange, Error> {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.checked_add(1).ok_or(Error::InvalidBound)?;
        Ok(BoundChange {
            session: self.session,
            seq,
            target,
            side,
            prev,
            next,
        })
    }
}

/// Lightweight `Copy` view pairing an immutable [`Model`] with an optional [`BoundOverlay`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct WorkingView<'a> {
    model: &'a Model,
    overlay: Option<&'a BoundOverlay>,
}

impl<'a> WorkingView<'a> {
    /// Creates a zero-allocation view over the unmodified bounds of `model`.
    #[must_use]
    pub(crate) const fn from_model(model: &'a Model) -> WorkingView<'a> {
        WorkingView {
            model,
            overlay: None,
        }
    }

    /// Creates a view combining immutable `model` with tightened `bounds`.
    #[must_use]
    pub(crate) const fn from_bounds(model: &'a Model, bounds: &'a BoundOverlay) -> WorkingView<'a> {
        WorkingView {
            model,
            overlay: Some(bounds),
        }
    }

    /// Returns the underlying immutable [`Model`].
    #[must_use]
    pub(crate) const fn model(self) -> &'a Model {
        self.model
    }

    /// Returns the optional active [`BoundOverlay`].
    #[must_use]
    pub(crate) const fn overlay(self) -> Option<&'a BoundOverlay> {
        self.overlay
    }

    /// Returns the number of structural variables.
    #[must_use]
    pub(crate) fn var_count(self) -> usize {
        self.model.var_count()
    }

    /// Returns the number of constraint rows.
    #[must_use]
    pub(crate) fn row_count(self) -> usize {
        self.model.row_count()
    }

    /// Returns the active exact interval for structural column `col`.
    #[must_use]
    pub(crate) fn col_bounds(self, col: LpCol) -> Option<Interval<i64>> {
        match self.overlay {
            Some(overlay) => overlay.col_bounds(self.model, col),
            None => self.model.var_bounds(col).copied(),
        }
    }

    /// Returns the active exact interval for row `row`.
    #[must_use]
    pub(crate) fn row_bounds(self, row: LpRow) -> Option<Interval<i64>> {
        match self.overlay {
            Some(overlay) => overlay.row_bounds(self.model, row),
            None => self.model.row_bound(row).copied(),
        }
    }

    /// Returns the active exact interval for extended column `col`.
    pub(crate) fn ext_col_bounds(self, col: Col) -> Result<Interval<i64>, Error> {
        match classify_col(self.var_count(), self.row_count(), col)? {
            ColumnKind::Structural(lp_col) => {
                self.col_bounds(lp_col).ok_or(Error::DimensionMismatch)
            }
            ColumnKind::Logical(lp_row) => self.row_bounds(lp_row).ok_or(Error::DimensionMismatch),
        }
    }

    /// Returns the scaled `(lower, upper)` endpoints of extended column `col`.
    pub(crate) fn scaled_col_bounds(
        self,
        col: Col,
        scaling: &Scaling,
    ) -> Result<(Option<f64>, Option<f64>), Error> {
        match classify_col(self.var_count(), self.row_count(), col)? {
            ColumnKind::Structural(lp_col) => {
                let interval = self.col_bounds(lp_col).ok_or(Error::DimensionMismatch)?;
                let lo = match interval.lower().as_finite() {
                    Some(&v) => Some(scaling.scale_primal(lp_col, i64_to_f64(v))?),
                    None => None,
                };
                let hi = match interval.upper().as_finite() {
                    Some(&v) => Some(scaling.scale_primal(lp_col, i64_to_f64(v))?),
                    None => None,
                };
                Ok((lo, hi))
            }
            ColumnKind::Logical(lp_row) => {
                let interval = self.row_bounds(lp_row).ok_or(Error::DimensionMismatch)?;
                let lo = match interval.lower().as_finite() {
                    Some(&v) => Some(scaling.scale_row_value(lp_row, i64_to_f64(v))?),
                    None => None,
                };
                let hi = match interval.upper().as_finite() {
                    Some(&v) => Some(scaling.scale_row_value(lp_row, i64_to_f64(v))?),
                    None => None,
                };
                Ok((lo, hi))
            }
        }
    }

    /// Returns the scaled endpoint on `side` for extended column `col`.
    pub(crate) fn scaled_col_bound(
        self,
        col: Col,
        side: BoundSide,
        scaling: &Scaling,
    ) -> Result<Option<f64>, Error> {
        let (lo, hi) = self.scaled_col_bounds(col, scaling)?;
        Ok(match side {
            BoundSide::Lower => lo,
            BoundSide::Upper => hi,
        })
    }
}

impl BoundsView for WorkingView<'_> {
    fn model(&self) -> &Model {
        WorkingView::model(*self)
    }

    fn col_bounds(&self, col: LpCol) -> Option<Interval<i64>> {
        WorkingView::col_bounds(*self, col)
    }

    fn row_bounds(&self, row: LpRow) -> Option<Interval<i64>> {
        WorkingView::row_bounds(*self, row)
    }
}

type TightenStep = (Interval<i64>, Endpoint<i64>, Endpoint<i64>);

#[cfg(test)]
mod tests;
