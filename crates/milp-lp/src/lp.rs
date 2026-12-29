//! Rank-2 LP data layer: immutable [`Model`], dyadic [`Scaling`], materialized [`ScaledLp`],
//! reversible [`BoundOverlay`], incremental [`CutRows`], and unified [`WorkingView`].

mod deltas;
mod model;
mod scale;
mod scaled;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use milp_core::clock::{CounterFamily, Ops, RunControl, StopKind};
use milp_core::coord::{LpCol, LpRow};
use milp_core::domain::{Coeff, Interval, ObjSense};
use milp_core::index::{IndexVec, TableKind, define_index_id};
use milp_core::units::FiniteF64;
use milp_core::util::{canonical_zero, u32_to_usize};

pub(crate) use self::deltas::{BoundOverlay, CutRows};
pub use self::deltas::{CutRow, TrailMark};
pub use self::model::{Model, ModelBuilder};
pub(crate) use self::scale::{Scaling, SignedScaleExp};
#[cfg(test)]
pub(crate) use self::scaled::BoundKind;
pub(crate) use self::scaled::{ScaledLp, ScaledRange};
use crate::error::{Error, Stage};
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
pub enum ColumnKind {
    /// Structural decision variable in the base model.
    Structural(LpCol),
    /// Logical slack/surplus variable associated with a base constraint row.
    Logical(LpRow),
}

impl Col {
    /// Maps a structural variable [`LpCol`] into extended [`Col`] space.
    #[must_use]
    pub const fn structural(col: LpCol) -> Self {
        Self::new(col.get())
    }

    /// Maps a row logical variable [`LpRow`] into extended [`Col`] space.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Capacity`] if `var_count + row.index()` overflows `u32`.
    pub fn logical(var_count: usize, row: LpRow) -> Result<Self, Error> {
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
    pub fn classify(self, var_count: usize, row_count: usize) -> Option<ColumnKind> {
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

/// Canonical sparse ray hint pairing unique sorted typed index keys with nonzero finite
/// floating-point magnitudes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RayHint<K>(Vec<(K, FiniteF64)>);

impl<K> RayHint<K> {
    /// Validates finiteness, drops exact zeros, sorts ascending by key, rejects duplicate keys,
    /// and rejects empty results.
    #[must_use]
    pub(crate) fn try_new(entries: Vec<(K, f64)>) -> Option<Self>
    where
        K: Ord,
    {
        let mut parsed = Vec::with_capacity(entries.len());
        for (key, value) in entries {
            let clean = canonical_zero(value);
            let finite = FiniteF64::new(clean).ok()?;
            parsed.push((key, finite));
        }
        parsed.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        if parsed
            .windows(2)
            .any(|pair| pair.first().map(|e| &e.0) == pair.get(1).map(|e| &e.0))
        {
            return None;
        }
        parsed.retain(|(_, val)| val.get() != 0.0);
        (!parsed.is_empty()).then_some(Self(parsed))
    }
}

impl<K> std::ops::Deref for RayHint<K> {
    type Target = [(K, FiniteF64)];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<K> AsRef<[(K, FiniteF64)]> for RayHint<K> {
    fn as_ref(&self) -> &[(K, FiniteF64)] {
        &self.0
    }
}

/// Unified result returned by rank-3/rank-4 LP engines (simplex and barrier).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum EngineOutcome<S> {
    /// Engine converged to a working-tolerance solution payload `S`.
    Solved(S),
    /// Problem appears primal-infeasible; optional sparse dual-ray hint in row space.
    PrimalInfeasible {
        /// Sparse `(row, multiplier)` hint oriented for Farkas verification, if available.
        ray_hint: Option<RayHint<LpRow>>,
    },
    /// Problem appears dual-infeasible (primal-unbounded); optional sparse primal-ray hint.
    DualInfeasible {
        /// Sparse `(col, direction)` recession-ray hint in structural space, if available.
        ray_hint: Option<RayHint<LpCol>>,
    },
    /// Execution stopped early due to a cooperative limit, cutoff, or cancellation.
    Stopped(StopKind),
    /// Numerical breakdown prevented further reliable progress in `stage`.
    Breakdown(Stage),
}

impl<S> EngineOutcome<S> {
    /// Maps cooperative limits and recoverable numerical failures into [`EngineOutcome`],
    /// propagating structural, capacity, invariant, and exact-overflow errors unchanged.
    ///
    /// # Errors
    ///
    /// Returns `Err(err)` when `err` is a non-recoverable error.
    pub(crate) fn from_error(err: Error, stage: Stage) -> Result<Self, Error> {
        match err {
            Error::LimitReached(kind) => Ok(Self::Stopped(kind)),
            Error::SingularBasis | Error::NumericalFailure { .. } => Ok(Self::Breakdown(stage)),
            Error::Invariant(_)
            | Error::Sparse(_)
            | Error::Capacity(_)
            | Error::DimensionMismatch
            | Error::UnknownCut(_)
            | Error::InvalidPolicy(_)
            | Error::InvalidModel(_)
            | Error::InvalidBound(_)
            | Error::ExactOverflow
            | Error::InvalidCertificate(_) => Err(err),
        }
    }
}

/// Amortized flops charged per [`CounterFamily::Factorisation`] op so deterministic work aligns
/// with real compute across barrier and sparse simplex.
pub(crate) const FACTOR_BLOCK_FLOPS: u64 = 256;

/// Flop accumulation threshold before flushing a cooperative factor charge and stop check.
pub(crate) const FACTOR_CHARGE_FLUSH_FLOPS: u64 = 16_384;

/// Charges `flops` to `control` under [`CounterFamily::Factorisation`] in calibrated block ops,
/// checking cooperative stop limits.
pub(crate) fn charge_factor_flops(flops: u64, control: &mut RunControl<'_>) -> Result<(), Error> {
    if flops == 0 {
        return Ok(());
    }
    control
        .charge_ops_or_stop(
            CounterFamily::Factorisation,
            Ops::new(flops.div_ceil(FACTOR_BLOCK_FLOPS).max(1)),
        )
        .map_err(Into::into)
}

/// Immutable, `Arc`-shareable bundle holding a base [`Model`], its [`Scaling`], and [`ScaledLp`].
#[derive(Clone, Debug)]
pub(crate) struct SharedLpCore {
    model: Model,
    scaling: Scaling,
    scaled: Arc<ScaledLp>,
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
        let scaled = Arc::new(ScaledLp::materialize(view, &scaling)?);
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
        let scaled = Arc::new(ScaledLp::materialize(view, &scaling)?);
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
        let scaled = Arc::new(ScaledLp::materialize(view, &scaling)?);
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
    pub(crate) fn scaled(&self) -> &ScaledLp {
        &self.scaled
    }
    /// Clones the shared `Arc<ScaledLp>` handle without copying bounds or costs.
    #[must_use]
    pub(crate) fn scaled_arc(&self) -> Arc<ScaledLp> {
        Arc::clone(&self.scaled)
    }
}

/// Mutable per-node or per-session LP deltas layered over an immutable [`SharedLpCore`].
#[derive(Clone, Debug)]
pub(crate) struct LpDeltas {
    bounds: BoundOverlay,
    cuts: CutRows,
    obj_override: Option<IndexVec<LpCol, Coeff>>,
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

    /// Read-only access to the bound overlay.
    #[must_use]
    pub(crate) const fn bounds(&self) -> &BoundOverlay {
        &self.bounds
    }

    /// Mutable access to the bound overlay.
    pub(crate) const fn bounds_mut(&mut self) -> &mut BoundOverlay {
        &mut self.bounds
    }

    /// Read-only access to appended integer cut rows.
    #[must_use]
    pub(crate) const fn cuts(&self) -> &CutRows {
        &self.cuts
    }

    /// Mutable access to appended integer cut rows.
    pub(crate) const fn cuts_mut(&mut self) -> &mut CutRows {
        &mut self.cuts
    }

    /// Optional replacement structural objective slice (in the model's original sense).
    #[must_use]
    pub(crate) fn obj_override(&self) -> Option<&[Coeff]> {
        self.obj_override.as_ref().map(IndexVec::as_slice)
    }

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
            let _ = parsed.push(Model::parse_coeff(coeff)?)?;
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
            let _ = parsed.push(Model::parse_coeff(coeff)?)?;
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
pub(crate) struct WorkingView<'a> {
    model: &'a Model,
    bounds: Option<&'a BoundOverlay>,
    obj_override: Option<&'a [Coeff]>,
}

impl<'a> WorkingView<'a> {
    /// Creates a view directly over an unmodified base [`Model`].
    #[must_use]
    pub(crate) const fn from_model(model: &'a Model) -> Self {
        Self {
            model,
            bounds: None,
            obj_override: None,
        }
    }

    /// Creates a view applying optional bound overrides and objective coefficients.
    #[must_use]
    pub(crate) const fn from_parts(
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
    pub(crate) const fn model(self) -> &'a Model {
        self.model
    }
    /// Optimization sense of the base model.
    #[must_use]
    pub(crate) const fn sense(self) -> ObjSense {
        self.model.sense()
    }
    /// Objective offset oriented for minimization.
    #[must_use]
    pub(crate) fn min_obj_offset(self) -> Coeff {
        self.model.min_obj_offset()
    }

    /// Effective interval bounds of structural variable `col`.
    #[must_use]
    pub(crate) fn var_bounds(self, col: LpCol) -> Option<Interval<Coeff>> {
        let base = self.model.var_bounds(col)?;
        let ext = Col::structural(col);
        Some(self.bounds.map_or(base, |ov| ov.effective(ext, base)))
    }

    /// Effective interval bounds of constraint row `row`.
    #[must_use]
    pub(crate) fn row_bounds(self, row: LpRow) -> Option<Interval<Coeff>> {
        let base = self.model.row_bounds(row)?;
        let Ok(ext) = Col::logical(self.model.var_count(), row) else {
            return None;
        };
        Some(self.bounds.map_or(base, |ov| ov.effective(ext, base)))
    }

    /// Effective interval bounds of any extended column `col`.
    #[must_use]
    pub(crate) fn col_bounds(self, col: Col) -> Option<Interval<Coeff>> {
        match col.classify(self.model.var_count(), self.model.row_count())? {
            ColumnKind::Structural(c) => self.var_bounds(c),
            ColumnKind::Logical(r) => self.row_bounds(r),
        }
    }

    /// Effective objective coefficient of structural variable `col` in the model's original sense.
    #[must_use]
    pub(crate) fn var_obj(self, col: LpCol) -> Option<Coeff> {
        self.obj_override.map_or_else(
            || self.model.obj_coeff(col),
            |ov| ov.get(col.index()).copied(),
        )
    }

    /// Effective minimization-oriented objective coefficient of structural variable `col`.
    #[must_use]
    pub(crate) fn min_var_obj(self, col: LpCol) -> Option<Coeff> {
        let coeff = self.var_obj(col)?;
        Some(match self.model.sense() {
            ObjSense::Minimize => coeff,
            ObjSense::Maximize => -coeff,
        })
    }

    /// Effective objective coefficient of extended column `col` (`0` for logicals).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn col_obj(self, col: Col) -> Option<Coeff> {
        match col.classify(self.model.var_count(), self.model.row_count())? {
            ColumnKind::Structural(c) => self.var_obj(c),
            ColumnKind::Logical(_) => Some(Coeff::ZERO),
        }
    }

    /// Effective minimization-oriented objective coefficient of extended column `col` (`0` for logicals).
    #[must_use]
    pub(crate) fn min_col_obj(self, col: Col) -> Option<Coeff> {
        match col.classify(self.model.var_count(), self.model.row_count())? {
            ColumnKind::Structural(c) => self.min_var_obj(c),
            ColumnKind::Logical(_) => Some(Coeff::ZERO),
        }
    }

    /// `(cols, coeffs)` slices for base constraint row `row`.
    #[must_use]
    pub(crate) fn row_entries(self, row: LpRow) -> Option<(&'a [LpCol], &'a [Coeff])> {
        self.model.row(row)
    }

    /// `(rows, coeffs)` slices for structural column `col`.
    #[must_use]
    pub(crate) fn col_entries(self, col: LpCol) -> Option<(&'a [LpRow], &'a [Coeff])> {
        self.model.col(col)
    }
}
