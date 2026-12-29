//! Rank-1 LP data layer: immutable [`Model`], dyadic [`Scaling`], materialized [`ScaledLp`],
//! reversible [`BoundOverlay`], incremental [`CutRows`], and unified [`WorkingView`].

mod deltas;
mod model;
mod scale;
mod scaled;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use milp_core::clock::RunControl;
use milp_core::coord::{LpCol, LpRow};
use milp_core::domain::{Coeff, Endpoint, Interval, ObjSense};
use milp_core::index::{IndexVec, TableKind, define_index_id};
use milp_core::util::u32_to_usize;

pub use self::deltas::TrailMark;
pub(crate) use self::deltas::{BoundOverlay, CutRows};
pub use self::model::{Model, ModelBuilder};
pub(crate) use self::scale::Scaling;
pub(crate) use self::scaled::{ScaledLp, ScaledRange};
use crate::error::{BoundError, Error, ModelError};
use crate::policy::Policy;

define_index_id! {
    /// Extended column index: structural (`0..var_count`), then logical (`var_count..var_count + row_count`).
    pub struct Col;
}

define_index_id! {
    /// Row position inside a square basis matrix (`0..row_count`).
    pub struct Position;
}

/// Classification of an extended [`Col`] into structural or logical space.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum ColumnKind {
    /// Structural decision variable in the base model.
    Structural(LpCol),
    /// Logical slack/surplus variable associated with a base constraint row.
    Logical(LpRow),
}

impl Col {
    /// Maps a structural variable [`LpCol`] into extended [`Col`] space.
    #[must_use]
    pub(crate) const fn structural(col: LpCol) -> Self {
        Self::new(col.get())
    }

    /// Maps a row logical variable [`LpRow`] into extended [`Col`] space.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Capacity`] if `var_count + row.index()` overflows `u32`.
    pub(crate) fn logical(var_count: usize, row: LpRow) -> Result<Self, Error> {
        let base = TableKind::Columns.check_u32(var_count)?;
        let raw = base.checked_add(row.get()).ok_or_else(|| {
            milp_core::index::CapacityError::u32_overflow(
                TableKind::Columns,
                var_count.saturating_add(row.index()),
            )
        })?;
        Ok(Self::new(raw))
    }

    /// Classifies an extended [`Col`] relative to `(var_count, row_count)`, returning `None` if out of range.
    #[must_use]
    pub(crate) fn classify(self, var_count: usize, row_count: usize) -> Option<ColumnKind> {
        let idx = self.index();
        if idx < var_count {
            return Some(ColumnKind::Structural(LpCol::new(self.get())));
        }
        let offset = idx.checked_sub(var_count)?;
        if offset < row_count {
            let raw = u32::try_from(offset).ok()?;
            debug_assert_eq!(u32_to_usize(raw), offset);
            Some(ColumnKind::Logical(LpRow::new(raw)))
        } else {
            None
        }
    }
}

/// Validates `value != i64::MIN`, mapping failures to [`Error::InvalidModel`].
pub(super) fn parse_coeff(value: i64) -> Result<Coeff, Error> {
    Coeff::new(value).map_err(|_| Error::InvalidModel(ModelError::MinIntCoeff))
}

/// Validates a finite `Endpoint<i64>` does not equal `i64::MIN`, mapping failures to
/// [`Error::InvalidBound`].
pub(super) fn parse_endpoint(endpoint: Endpoint<i64>) -> Result<Endpoint<Coeff>, Error> {
    Coeff::from_endpoint(endpoint).map_err(|_| Error::InvalidBound(BoundError::MinIntEndpoint))
}

/// Validates an `Interval<i64>` has no `i64::MIN` endpoint, mapping failures to
/// [`Error::InvalidBound`].
pub(super) fn parse_interval(interval: Interval<i64>) -> Result<Interval<Coeff>, Error> {
    Coeff::from_interval(interval).map_err(|_| Error::InvalidBound(BoundError::MinIntEndpoint))
}

/// Immutable, `Arc`-shareable bundle holding a base [`Model`], its [`Scaling`], and [`ScaledLp`].
#[derive(Clone, Debug)]
pub(crate) struct SharedLpCore {
    model: Model,
    scaling: Scaling,
    scaled: ScaledLp,
}

impl SharedLpCore {
    /// Equilibrates and materializes `model` according to `policy`.
    /// # Errors
    /// Returns [`Error`] on capacity overflow, invalid bounds, or non-finite scaled values.
    pub(crate) fn new(model: Model, policy: &Policy) -> Result<Arc<Self>, Error> {
        let view = WorkingView::from_model(&model);
        let scaling = Scaling::compute(
            view,
            policy.scaling(),
            policy.scale_max_exp(),
            policy.scale_max_passes(),
        )?;
        let scaled = ScaledLp::materialize(view, &scaling)?;
        Ok(Arc::new(Self {
            model,
            scaling,
            scaled,
        }))
    }

    /// Metered variant of [`Self::new`] charging equilibration work to `control`.
    /// # Errors
    /// Returns [`Error`] on limit stop, capacity overflow, invalid bounds, or non-finite values.
    pub(crate) fn new_metered(
        model: Model,
        policy: &Policy,
        control: &mut RunControl<'_>,
    ) -> Result<Arc<Self>, Error> {
        let view = WorkingView::from_model(&model);
        let scaling = Scaling::compute_metered(
            view,
            policy.scaling(),
            policy.scale_max_exp(),
            policy.scale_max_passes(),
            control,
        )?;
        let scaled = ScaledLp::materialize(view, &scaling)?;
        Ok(Arc::new(Self {
            model,
            scaling,
            scaled,
        }))
    }

    /// Materializes an extended cut model reusing the base matrix's column/objective scaling
    /// exponents in `O(cut_nnz)`.
    /// # Errors
    /// Returns [`Error`] on dimension mismatch, capacity overflow, or non-finite scaled values.
    pub(crate) fn with_extended_model(
        &self,
        model: Model,
        base_rows: usize,
    ) -> Result<Arc<Self>, Error> {
        let view = WorkingView::from_model(&model);
        let scaling = self.scaling.extend_with_rows(view, base_rows)?;
        let scaled = ScaledLp::materialize(view, &scaling)?;
        Ok(Arc::new(Self {
            model,
            scaling,
            scaled,
        }))
    }

    /// Immutable exact base model.
    #[must_use]
    pub(crate) const fn model(&self) -> &Model {
        &self.model
    }
    /// Dyadic scaling exponents.
    #[must_use]
    pub(crate) const fn scaling(&self) -> &Scaling {
        &self.scaling
    }
    /// Materialized scaled LP arrays.
    #[must_use]
    pub(crate) const fn scaled(&self) -> &ScaledLp {
        &self.scaled
    }
}

/// Mutable per-node or per-session LP deltas layered over an immutable [`SharedLpCore`].
#[derive(Clone, Debug)]
pub(crate) struct LpDeltas {
    /// Reversible bound tightenings keyed uniformly by extended [`Col`].
    pub bounds: BoundOverlay,
    /// Incrementally appended integer cut rows kept separate from the base model.
    pub cuts: CutRows,
    /// Optional replacement structural objective coefficients (in the model's original sense).
    pub obj_override: Option<IndexVec<LpCol, Coeff>>,
}

impl LpDeltas {
    /// Creates empty deltas sized for `model`.
    /// # Errors
    /// Returns [`Error::Capacity`] if the extended column count exceeds `u32::MAX`.
    pub(crate) fn from_model(model: &Model) -> Result<Self, Error> {
        Ok(Self {
            bounds: BoundOverlay::from_model(model)?,
            cuts: CutRows::new(model.var_count()),
            obj_override: None,
        })
    }

    /// Validates and installs a replacement structural objective vector.
    /// # Errors
    /// Replaces the objective coefficients in the delta overlay without altering the base model.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] on wrong length or [`Error::InvalidModel`] if any
    /// entry is rejected by [`Coeff::new`].
    #[cfg(test)]
    pub(crate) fn set_obj_override(
        &mut self,
        model: &Model,
        obj: &IndexVec<LpCol, i64>,
    ) -> Result<(), Error> {
        if obj.len() != model.var_count() {
            return Err(Error::DimensionMismatch);
        }
        let mut parsed = IndexVec::with_capacity(obj.len());
        for (_, &coeff) in obj.iter() {
            let _ = parsed.push(parse_coeff(coeff)?)?;
        }
        self.obj_override = Some(parsed);
        Ok(())
    }

    /// Replaces the objective coefficients from a slice, returning `Ok(true)` if changed.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] on wrong length or [`Error::InvalidModel`] if any
    /// entry is rejected by [`Coeff::new`].
    pub(crate) fn set_obj_override_slice(
        &mut self,
        model: &Model,
        obj: &[i64],
    ) -> Result<bool, Error> {
        if obj.len() != model.var_count() {
            return Err(Error::DimensionMismatch);
        }
        let mut parsed = IndexVec::with_capacity(obj.len());
        for &coeff in obj {
            let _ = parsed.push(parse_coeff(coeff)?)?;
        }
        if self.obj_override.as_ref() == Some(&parsed) {
            return Ok(false);
        }
        self.obj_override = Some(parsed);
        Ok(true)
    }

    /// Clears any objective override, reverting to the base model's objective.
    pub(crate) fn clear_obj_override(&mut self) -> bool {
        self.obj_override.take().is_some()
    }
}

/// Unified read-only view of an exact base [`Model`] with optional bound/objective overrides.
#[derive(Clone, Copy, Debug)]
pub struct WorkingView<'a> {
    model: &'a Model,
    bounds: Option<&'a BoundOverlay>,
    obj_override: Option<&'a [Coeff]>,
}

impl<'a> WorkingView<'a> {
    /// Creates a view directly over an unmodified base [`Model`].
    #[must_use]
    pub const fn from_model(model: &'a Model) -> Self {
        Self {
            model,
            bounds: None,
            obj_override: None,
        }
    }

    /// Creates a view applying optional bound overrides and objective coefficients.
    #[must_use]
    pub const fn from_parts(
        model: &'a Model,
        bounds: Option<&'a BoundOverlay>,
        obj_override: Option<&'a [Coeff]>,
    ) -> Self {
        Self {
            model,
            bounds,
            obj_override,
        }
    }

    /// Underlying immutable base model.
    #[must_use]
    pub const fn model(self) -> &'a Model {
        self.model
    }
    /// Optimization sense of the base model.
    #[must_use]
    pub const fn sense(self) -> ObjSense {
        self.model.sense()
    }
    /// Objective offset in the base model's original sense.
    #[must_use]
    pub const fn obj_offset(self) -> Coeff {
        self.model.obj_offset()
    }
    /// Objective offset oriented for minimization.
    #[must_use]
    pub fn min_obj_offset(self) -> Coeff {
        self.model.min_obj_offset()
    }

    /// Effective interval bounds of structural variable `col`.
    #[must_use]
    pub fn var_bounds(self, col: LpCol) -> Option<Interval<Coeff>> {
        let base = self.model.var_bounds(col)?;
        let ext = Col::structural(col);
        Some(self.bounds.map_or(base, |ov| ov.effective(ext, base)))
    }

    /// Effective interval bounds of constraint row `row`.
    #[must_use]
    pub fn row_bounds(self, row: LpRow) -> Option<Interval<Coeff>> {
        let base = self.model.row_bounds(row)?;
        let Ok(ext) = Col::logical(self.model.var_count(), row) else {
            return None;
        };
        Some(self.bounds.map_or(base, |ov| ov.effective(ext, base)))
    }

    /// Effective interval bounds of any extended column `col`.
    #[must_use]
    pub fn col_bounds(self, col: Col) -> Option<Interval<Coeff>> {
        match col.classify(self.model.var_count(), self.model.row_count())? {
            ColumnKind::Structural(c) => self.var_bounds(c),
            ColumnKind::Logical(r) => self.row_bounds(r),
        }
    }

    /// Effective objective coefficient of structural variable `col` in the model's original sense.
    #[must_use]
    pub fn var_obj(self, col: LpCol) -> Option<Coeff> {
        self.obj_override.map_or_else(
            || self.model.obj_coeff(col),
            |ov| ov.get(col.index()).copied(),
        )
    }

    /// Effective minimization-oriented objective coefficient of structural variable `col`.
    #[must_use]
    pub fn min_var_obj(self, col: LpCol) -> Option<Coeff> {
        let coeff = self.var_obj(col)?;
        Some(match self.model.sense() {
            ObjSense::Minimize => coeff,
            ObjSense::Maximize => -coeff,
        })
    }

    /// Effective objective coefficient of extended column `col` (`0` for logicals).
    #[must_use]
    pub fn col_obj(self, col: Col) -> Option<Coeff> {
        match col.classify(self.model.var_count(), self.model.row_count())? {
            ColumnKind::Structural(c) => self.var_obj(c),
            ColumnKind::Logical(_) => Some(Coeff::ZERO),
        }
    }

    /// Effective minimization-oriented objective coefficient of extended column `col` (`0` for logicals).
    #[must_use]
    pub fn min_col_obj(self, col: Col) -> Option<Coeff> {
        match col.classify(self.model.var_count(), self.model.row_count())? {
            ColumnKind::Structural(c) => self.min_var_obj(c),
            ColumnKind::Logical(_) => Some(Coeff::ZERO),
        }
    }

    /// `(cols, coeffs)` slices for base constraint row `row`.
    #[must_use]
    pub fn row_entries(self, row: LpRow) -> Option<(&'a [LpCol], &'a [Coeff])> {
        self.model.row(row)
    }
    /// `(rows, coeffs)` slices for structural column `col`.
    #[must_use]
    pub fn col_entries(self, col: LpCol) -> Option<(&'a [LpRow], &'a [Coeff])> {
        self.model.col(col)
    }
}
