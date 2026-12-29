//! Rank-1 LP data layer: immutable [`Model`], dyadic [`Scaling`], materialized [`ScaledLp`],
//! reversible [`BoundOverlay`], incremental [`CutRows`], and unified [`WorkingView`].

mod model;
mod overlay;
mod scale;
mod scaled;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use milp_core::domain::{Interval, ObjSense};
use milp_core::index::IndexVec;

pub use self::model::{Model, ModelBuilder};
pub use self::overlay::{BoundOverlay, CutRow, CutRows, TrailMark};
pub use self::scale::Scaling;
#[expect(
    clippy::module_name_repetitions,
    reason = "canonical public re-export name at crate root"
)]
pub use self::scaled::{ScaledLp, ScaledRange};
use crate::types::{
    Coeff, Col, ColumnKind, Error, LpCol, LpRow, Policy, classify_col, logical_col, structural_col,
};

/// Immutable, `Arc`-shareable bundle holding a base [`Model`], its [`Scaling`], and [`ScaledLp`].
#[derive(Clone, Debug)]
pub struct SharedLpCore {
    model: Model,
    scaling: Scaling,
    scaled: ScaledLp,
}

impl SharedLpCore {
    /// Equilibrates and materializes `model` according to `policy`.
    /// # Errors
    /// Returns [`Error`] on capacity overflow, invalid bounds, or non-finite scaled values.
    pub fn new(model: Model, policy: &Policy) -> Result<Arc<Self>, Error> {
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

    /// Wraps `model` with identity dyadic scaling.
    /// # Errors
    /// Returns [`Error`] on capacity overflow or non-finite scaled values.
    pub fn with_identity(model: Model) -> Result<Arc<Self>, Error> {
        let scaling = Scaling::identity(model.var_count(), model.row_count())?;
        let scaled = ScaledLp::materialize(WorkingView::from_model(&model), &scaling)?;
        Ok(Arc::new(Self {
            model,
            scaling,
            scaled,
        }))
    }

    /// Immutable exact base model.
    #[must_use]
    pub const fn model(&self) -> &Model {
        &self.model
    }
    /// Dyadic scaling exponents.
    #[must_use]
    pub const fn scaling(&self) -> &Scaling {
        &self.scaling
    }
    /// Materialized scaled LP arrays.
    #[must_use]
    pub const fn scaled(&self) -> &ScaledLp {
        &self.scaled
    }
}

/// Mutable per-node or per-session LP deltas layered over an immutable [`SharedLpCore`].
#[derive(Clone, Debug)]
#[expect(
    clippy::module_name_repetitions,
    reason = "canonical public type name re-exported at crate root"
)]
pub struct LpDeltas {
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
    pub fn from_model(model: &Model) -> Result<Self, Error> {
        Ok(Self {
            bounds: BoundOverlay::from_model(model)?,
            cuts: CutRows::new(model.var_count()),
            obj_override: None,
        })
    }

    /// Validates and installs a replacement structural objective vector.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] on wrong length or [`Error::InvalidModel`] if any
    /// entry is rejected by [`Coeff::new`].
    pub fn set_obj_override(
        &mut self,
        model: &Model,
        obj: &IndexVec<LpCol, i64>,
    ) -> Result<(), Error> {
        if obj.len() != model.var_count() {
            return Err(Error::DimensionMismatch);
        }
        let mut parsed = IndexVec::with_capacity(obj.len());
        for (_, &coeff) in obj.iter() {
            let _ = parsed.push(Coeff::new(coeff)?)?;
        }
        self.obj_override = Some(parsed);
        Ok(())
    }
}

/// Lightweight `Copy` context bundling an immutable core, active deltas, and solver policy.
#[derive(Clone, Copy, Debug)]
#[expect(
    clippy::module_name_repetitions,
    reason = "canonical public type name re-exported at crate root"
)]
pub struct LpContext<'a> {
    /// Shared immutable LP core.
    pub core: &'a SharedLpCore,
    /// Active bound, cut, and objective deltas.
    pub deltas: &'a LpDeltas,
    /// Solver tuning policy.
    pub policy: &'a Policy,
}

impl<'a> LpContext<'a> {
    /// Unified read-only [`WorkingView`] reflecting active bounds and objective.
    #[must_use]
    pub fn working_view(self) -> WorkingView<'a> {
        WorkingView::from_parts(
            self.core.model(),
            Some(&self.deltas.bounds),
            self.deltas.obj_override.as_ref().map(IndexVec::as_slice),
        )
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
        let ext = structural_col(col);
        Some(self.bounds.map_or(base, |ov| ov.effective(ext, base)))
    }

    /// Effective interval bounds of constraint row `row`.
    #[must_use]
    pub fn row_bounds(self, row: LpRow) -> Option<Interval<Coeff>> {
        let base = self.model.row_bounds(row)?;
        let Ok(ext) = logical_col(self.model.var_count(), row) else {
            return None;
        };
        Some(self.bounds.map_or(base, |ov| ov.effective(ext, base)))
    }

    /// Effective interval bounds of any extended column `col`.
    #[must_use]
    pub fn col_bounds(self, col: Col) -> Option<Interval<Coeff>> {
        match classify_col(self.model.var_count(), self.model.row_count(), col)? {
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
        match classify_col(self.model.var_count(), self.model.row_count(), col)? {
            ColumnKind::Structural(c) => self.var_obj(c),
            ColumnKind::Logical(_) => Some(Coeff::ZERO),
        }
    }

    /// Effective minimization-oriented objective coefficient of extended column `col` (`0` for logicals).
    #[must_use]
    pub fn min_col_obj(self, col: Col) -> Option<Coeff> {
        match classify_col(self.model.var_count(), self.model.row_count(), col)? {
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
