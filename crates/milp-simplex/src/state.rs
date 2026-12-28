//! Single-owner working simplex state, basis partition, and scratch buffers.
//!
//! Represents the bounded-variable equality form
//!
//! ```text
//! A x - I s = 0,    bounds[j] contains x[j],    row_bounds[i] contains s[i]
//! ```
//!
//! Structural variables occupy column slots `0..var_count` and logical row activity
//! variables occupy `var_count..var_count + row_count`. Because every logical column
//! is `-e_i`, logical variable `s[i]` equals the exact row activity `sum_j A[i,j] x[j]`
//! with zero sign inversion on `row_bounds`, and the reduced cost of `s[i]` equals the
//! dual multiplier `y[i]`.

use milp_core::domain::{BoundSide, Endpoint, Interval, ObjSense};
use milp_core::index::IndexVec;
use milp_core::sparse::Scattered;
use milp_core::util::{i64_to_f64, u32_to_usize};

use crate::error::Error;
use crate::model::Model;
use crate::scale::Scaling;
use crate::slot::{self, Col, Position, Row, Var};

/// Classification of an extended column index as structural variable or row logical.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ColumnKind {
    /// Original decision variable `x[var]`.
    Structural(Var),
    /// Row logical activity variable `s[row] = sum_j A[row, j] x[j]`.
    Logical(Row),
}

/// Partition status of an extended column in the active simplex basis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Status {
    /// Column occupies the given slot inside the active basis.
    Basic {
        /// Active basis slot position.
        position: Position,
    },
    /// Nonbasic column fixed temporarily at its lower bound.
    AtLower,
    /// Nonbasic column fixed temporarily at its upper bound.
    AtUpper,
    /// Nonbasic free or interior column not resting on a bound.
    SuperBasic,
    /// Column with identical finite lower and upper bounds.
    Fixed,
}

impl Status {
    /// Returns `true` when the column belongs to the active basis.
    #[must_use]
    pub const fn is_basic(self) -> bool {
        matches!(self, Status::Basic { .. })
    }

    /// Returns `true` when the column is outside the active basis.
    #[must_use]
    pub const fn is_nonbasic(self) -> bool {
        !self.is_basic()
    }

    /// Returns `true` when the column rests on a lower, upper, or fixed bound.
    #[must_use]
    pub const fn is_at_bound(self) -> bool {
        matches!(self, Status::AtLower | Status::AtUpper | Status::Fixed)
    }

    /// Returns the basis slot position when `self` is [`Status::Basic`].
    #[must_use]
    pub const fn basis_position(self) -> Option<Position> {
        match self {
            Status::Basic { position } => Some(position),
            Status::AtLower | Status::AtUpper | Status::SuperBasic | Status::Fixed => None,
        }
    }

    /// Selects the canonical nonbasic status and resting `i64` value for `interval`.
    #[must_use]
    pub(crate) const fn default_nonbasic(interval: Interval<i64>) -> (Status, i64) {
        match (*interval.lower(), *interval.upper()) {
            (Endpoint::Finite(lo), Endpoint::Finite(hi)) if lo == hi => (Status::Fixed, lo),
            (Endpoint::Finite(lo), _) => (Status::AtLower, lo),
            (Endpoint::Unbounded, Endpoint::Finite(hi)) => (Status::AtUpper, hi),
            (Endpoint::Unbounded, Endpoint::Unbounded) => (Status::SuperBasic, 0),
        }
    }

    /// Returns the magnitude by which finite `rc` violates dual feasibility past `tol`,
    /// or `0.0` when feasible or non-applicable.
    ///
    /// Callers must verify `rc.is_finite()` before treating `0.0` as dual feasible.
    #[cfg_attr(not(test), expect(dead_code, reason = "consumed by LP engine modules"))]
    #[must_use]
    pub(crate) fn dual_violation(self, rc: f64, tol: f64) -> f64 {
        match self {
            Status::AtLower if (-rc).total_cmp(&tol).is_gt() => -rc,
            Status::AtUpper if rc.total_cmp(&tol).is_gt() => rc,
            Status::SuperBasic if rc.abs().total_cmp(&tol).is_gt() => rc.abs(),
            Status::AtLower
            | Status::AtUpper
            | Status::SuperBasic
            | Status::Basic { .. }
            | Status::Fixed => 0.0,
        }
    }

    /// Returns the improving step direction (`+1.0` or `-1.0`) when finite `rc`
    /// violates dual feasibility past `tol`.
    ///
    /// Callers must verify `rc.is_finite()` before treating `None` as dual feasible.
    #[cfg_attr(not(test), expect(dead_code, reason = "consumed by LP engine modules"))]
    #[must_use]
    pub(crate) fn entering_sign(self, rc: f64, tol: f64) -> Option<f64> {
        match self {
            Status::AtLower if (-rc).total_cmp(&tol).is_gt() => Some(1.0),
            Status::AtUpper if rc.total_cmp(&tol).is_gt() => Some(-1.0),
            Status::SuperBasic if rc.abs().total_cmp(&tol).is_gt() => {
                Some(if rc.total_cmp(&0.0).is_lt() {
                    1.0
                } else {
                    -1.0
                })
            }
            Status::AtLower
            | Status::AtUpper
            | Status::SuperBasic
            | Status::Basic { .. }
            | Status::Fixed => None,
        }
    }
}

/// Converts a structural [`Var`] into its extended [`Col`] index.
#[cfg_attr(
    dylint_lib = "milp_dylint",
    expect(
        orphan_free_fn,
        reason = "public index mapping helper bridging Var and Col"
    )
)]
#[inline]
#[must_use]
pub const fn structural_col(var: Var) -> Col {
    Col::new(var.get())
}

/// Converts a row logical [`Row`] into its extended [`Col`] index.
///
/// # Errors
///
/// Returns [`Error::CapacityExceeded`] when `var_count + row.index()` exceeds `u32::MAX`.
#[cfg_attr(
    dylint_lib = "milp_dylint",
    expect(
        orphan_free_fn,
        reason = "public index mapping helper bridging Row and Col"
    )
)]
#[inline]
pub fn logical_col(var_count: usize, row: Row) -> Result<Col, Error> {
    let raw = var_count
        .checked_add(row.index())
        .ok_or(Error::CapacityExceeded {
            kind: "state.cols",
            count: usize::MAX,
            max: u32::MAX,
        })?;
    slot::key_from_usize("state.cols", raw)
}

/// Classifies `col` as structural or logical given `var_count`.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] when `col` is outside `0..var_count + row_count`.
pub fn classify_col(var_count: usize, row_count: usize, col: Col) -> Result<ColumnKind, Error> {
    let idx = col.index();
    if idx < var_count {
        return Ok(ColumnKind::Structural(slot::key_from_usize(
            "state.vars",
            idx,
        )?));
    }
    let row_idx = idx - var_count;
    if row_idx < row_count {
        return Ok(ColumnKind::Logical(slot::key_from_usize(
            "state.rows",
            row_idx,
        )?));
    }
    Err(Error::DimensionMismatch)
}

/// Checked total extended column count (`var_count + row_count <= u32::MAX`).
fn checked_col_count(var_count: usize, row_count: usize) -> Result<usize, Error> {
    let total = var_count
        .checked_add(row_count)
        .ok_or(Error::CapacityExceeded {
            kind: "state.cols",
            count: usize::MAX,
            max: u32::MAX,
        })?;
    let _ = slot::checked_len("state.cols", total)?;
    Ok(total)
}

/// Bijection between active basis slots [`Position`] and extended columns [`Col`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Partition {
    var_count: usize,
    row_count: usize,
    basic_cols: IndexVec<Position, Col>,
    col_status: IndexVec<Col, Status>,
}

impl Partition {
    /// Creates an initial all-logical basis with structural columns placed at a valid bound.
    ///
    /// # Errors
    ///
    /// Returns [`Error::CapacityExceeded`] when `var_count + row_count` exceeds `u32::MAX`.
    pub fn new_logical(
        bounds: &IndexVec<Var, Interval<i64>>,
        row_count: usize,
    ) -> Result<Partition, Error> {
        let var_count = bounds.len();
        let col_count = checked_col_count(var_count, row_count)?;
        let mut basic_cols: IndexVec<Position, Col> = IndexVec::with_capacity(row_count);
        let mut col_status: IndexVec<Col, Status> = IndexVec::with_capacity(col_count);

        for (_, interval) in bounds.iter() {
            let status = Status::default_nonbasic(*interval).0;
            let _ = col_status.push(status)?;
        }

        for row_idx in 0..row_count {
            let row = slot::key_from_usize::<Row>("state.rows", row_idx)?;
            let col = logical_col(var_count, row)?;
            let position = basic_cols.push(col)?;
            let _ = col_status.push(Status::Basic { position })?;
        }

        Ok(Partition {
            var_count,
            row_count,
            basic_cols,
            col_status,
        })
    }

    /// Returns the number of structural variables.
    #[must_use]
    pub const fn var_count(&self) -> usize {
        self.var_count
    }

    /// Returns the number of constraint rows (and basis slots).
    #[must_use]
    pub const fn row_count(&self) -> usize {
        self.row_count
    }

    /// Returns the total number of extended columns (`var_count + row_count`).
    #[must_use]
    pub fn col_count(&self) -> usize {
        self.col_status.len()
    }

    /// Returns the column table indexed by basis [`Position`].
    #[must_use]
    pub const fn basic_cols(&self) -> &IndexVec<Position, Col> {
        &self.basic_cols
    }

    /// Returns the status table indexed by extended [`Col`].
    #[must_use]
    pub const fn col_status(&self) -> &IndexVec<Col, Status> {
        &self.col_status
    }

    /// Returns the column occupying basis slot `position`.
    #[must_use]
    pub fn basic_col(&self, position: Position) -> Option<Col> {
        self.basic_cols.get(position).copied()
    }

    /// Returns the partition status of `col`.
    #[must_use]
    pub fn status(&self, col: Col) -> Option<Status> {
        self.col_status.get(col).copied()
    }

    /// Returns the basis slot position of `col` if it is currently basic.
    #[must_use]
    pub fn position_of(&self, col: Col) -> Option<Position> {
        self.status(col).and_then(Status::basis_position)
    }

    /// Returns `true` when `col` is currently in the active basis.
    #[must_use]
    pub fn is_basic(&self, col: Col) -> bool {
        self.status(col).is_some_and(Status::is_basic)
    }

    /// Updates the partition when `entering` replaces the column at `position`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `position` or `entering` is out of range,
    /// or [`Error::NumericalFailure`] if `entering` is already basic or `leaving_status`
    /// is [`Status::Basic`].
    pub fn pivot(
        &mut self,
        position: Position,
        entering: Col,
        leaving_status: Status,
    ) -> Result<Col, Error> {
        if leaving_status.is_basic() {
            return Err(Error::NumericalFailure {
                stage: "partition_pivot",
            });
        }
        let entering_status = self
            .col_status
            .get(entering)
            .ok_or(Error::DimensionMismatch)?;
        if entering_status.is_basic() {
            return Err(Error::NumericalFailure {
                stage: "partition_pivot",
            });
        }
        let basic_slot = self
            .basic_cols
            .get_mut(position)
            .ok_or(Error::DimensionMismatch)?;
        let leaving = *basic_slot;
        *basic_slot = entering;

        let leaving_entry = self
            .col_status
            .get_mut(leaving)
            .ok_or(Error::DimensionMismatch)?;
        *leaving_entry = leaving_status;

        let entering_entry = self
            .col_status
            .get_mut(entering)
            .ok_or(Error::DimensionMismatch)?;
        *entering_entry = Status::Basic { position };

        Ok(leaving)
    }

    /// Sets the nonbasic status of `col` without altering the active basis.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `col` is out of bounds, or
    /// [`Error::NumericalFailure`] if `col` is basic or `next` is [`Status::Basic`].
    pub fn set_nonbasic_status(&mut self, col: Col, next: Status) -> Result<(), Error> {
        if next.is_basic() {
            return Err(Error::NumericalFailure {
                stage: "partition_status",
            });
        }
        let slot = self
            .col_status
            .get_mut(col)
            .ok_or(Error::DimensionMismatch)?;
        if slot.is_basic() {
            return Err(Error::NumericalFailure {
                stage: "partition_status",
            });
        }
        *slot = next;
        Ok(())
    }

    /// Verifies that `basic_cols` and `col_status` form a consistent bijection.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if counts or back-pointers disagree.
    pub fn verify(&self) -> Result<(), Error> {
        if self.basic_cols.len() != self.row_count
            || self.col_status.len() != self.var_count.saturating_add(self.row_count)
        {
            return Err(Error::DimensionMismatch);
        }
        let mut basic_seen = 0_usize;
        for (pos, &col) in self.basic_cols.iter() {
            if self.col_status.get(col).copied() != Some(Status::Basic { position: pos }) {
                return Err(Error::DimensionMismatch);
            }
        }
        for (col, &status) in self.col_status.iter() {
            if let Status::Basic { position } = status {
                if self.basic_cols.get(position).copied() != Some(col) {
                    return Err(Error::DimensionMismatch);
                }
                basic_seen = basic_seen.saturating_add(1);
            }
        }
        if basic_seen != self.row_count {
            return Err(Error::DimensionMismatch);
        }
        Ok(())
    }
}

/// Reusable sparse and dense scratch buffers owned by [`State`].
#[derive(Clone, Debug)]
pub struct Scratch {
    /// Sparse right-hand-side accumulator for FTRAN solves.
    pub ftran_rhs: Scattered<Row>,
    /// Sparse output accumulator for FTRAN solves.
    pub ftran_out: Scattered<Position>,
    /// Sparse right-hand-side accumulator for BTRAN solves.
    pub btran_rhs: Scattered<Position>,
    /// Sparse output accumulator for BTRAN solves.
    pub btran_out: Scattered<Row>,
    /// Dense row-indexed floating-point workspace.
    pub row_work: IndexVec<Row, f64>,
    /// Dense basis-position-indexed floating-point workspace.
    pub pos_work: IndexVec<Position, f64>,
}

impl Scratch {
    /// Allocates zeroed scratch buffers sized for `row_count`.
    #[must_use]
    pub fn new(row_count: u32) -> Scratch {
        let len = u32_to_usize(row_count);
        let mut row_work = IndexVec::with_capacity(len);
        row_work.fill(len, 0.0);
        let mut pos_work = IndexVec::with_capacity(len);
        pos_work.fill(len, 0.0);
        Scratch {
            ftran_rhs: Scattered::new(row_count),
            ftran_out: Scattered::new(row_count),
            btran_rhs: Scattered::new(row_count),
            btran_out: Scattered::new(row_count),
            row_work,
            pos_work,
        }
    }

    /// Resizes and clears all scratch buffers for `row_count`.
    pub fn resize(&mut self, row_count: u32) {
        let len = u32_to_usize(row_count);
        self.ftran_rhs = Scattered::new(row_count);
        self.ftran_out = Scattered::new(row_count);
        self.btran_rhs = Scattered::new(row_count);
        self.btran_out = Scattered::new(row_count);
        self.row_work.fill(len, 0.0);
        self.pos_work.fill(len, 0.0);
    }
}

/// Single-owner working state for a bounded-variable simplex solve.
#[derive(Clone, Debug)]
pub struct State {
    row_count: usize,
    var_count: usize,
    sense: ObjSense,
    obj_offset: i64,
    bounds: IndexVec<Var, Interval<i64>>,
    row_bounds: IndexVec<Row, Interval<i64>>,
    exact_costs: IndexVec<Var, i64>,
    costs: IndexVec<Var, f64>,
    primal: IndexVec<Col, f64>,
    dual: IndexVec<Row, f64>,
    reduced_costs: IndexVec<Col, f64>,
    partition: Partition,
    scratch: Scratch,
}

impl State {
    /// Builds an initialized working state from `model` under dyadic `scaling`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] when `scaling` dimensions disagree with `model`,
    /// or [`Error::CapacityExceeded`] when extended column counts exceed `u32::MAX`.
    pub fn from_model(model: &Model, scaling: &Scaling) -> Result<State, Error> {
        let row_count = model.row_count();
        let var_count = model.var_count();
        if scaling.row_count() != row_count || scaling.var_count() != var_count {
            return Err(Error::DimensionMismatch);
        }
        let col_count = checked_col_count(var_count, row_count)?;

        let bounds = model.bounds().clone();
        let row_bounds = model.row_bounds().clone();
        let sense = model.sense();
        let obj_offset = model.obj_offset();

        let mut exact_costs: IndexVec<Var, i64> = IndexVec::with_capacity(var_count);
        let mut costs: IndexVec<Var, f64> = IndexVec::with_capacity(var_count);
        for (var, &raw_cost) in model.obj().iter() {
            let min_cost = match sense {
                ObjSense::Minimize => raw_cost,
                ObjSense::Maximize => raw_cost.checked_neg().ok_or(Error::InvalidCoefficient)?,
            };
            let _ = exact_costs.push(min_cost)?;
            let cost_f64 = i64_to_f64(min_cost);
            let _ = costs.push(scaling.scale_obj(var, cost_f64))?;
        }

        let partition = Partition::new_logical(&bounds, row_count)?;
        let mut primal: IndexVec<Col, f64> = IndexVec::with_capacity(col_count);
        primal.fill(col_count, 0.0);
        let mut dual: IndexVec<Row, f64> = IndexVec::with_capacity(row_count);
        dual.fill(row_count, 0.0);
        let mut reduced_costs: IndexVec<Col, f64> = IndexVec::with_capacity(col_count);
        reduced_costs.fill(col_count, 0.0);

        let row_count_u32 = slot::checked_len("state.rows", row_count)?;
        let mut state = State {
            row_count,
            var_count,
            sense,
            obj_offset,
            bounds,
            row_bounds,
            exact_costs,
            costs,
            primal,
            dual,
            reduced_costs,
            partition,
            scratch: Scratch::new(row_count_u32),
        };
        state.initialize_values(model, scaling);
        Ok(state)
    }

    /// Initializes nonbasic primal values at their active bounds, computes initial
    /// logical activities `s = A x`, and populates initial reduced costs (`y = 0`).
    fn initialize_values(&mut self, model: &Model, scaling: &Scaling) {
        for (var, &interval) in self.bounds.iter() {
            let col = structural_col(var);
            let value = match self.partition.status(col) {
                Some(Status::AtUpper) => interval.upper().as_finite().copied().unwrap_or(0),
                Some(Status::AtLower | Status::Fixed) => {
                    interval.lower().as_finite().copied().unwrap_or(0)
                }
                _ => 0,
            };
            let scaled = scaling.scale_primal(var, i64_to_f64(value));
            if let Some(slot) = self.primal.get_mut(col) {
                *slot = scaled;
            }
            let cost = self.costs.get(var).copied().unwrap_or(0.0);
            if let Some(rc_slot) = self.reduced_costs.get_mut(col) {
                *rc_slot = cost;
            }
        }

        for row_idx in 0..self.row_count {
            let Ok(row) = slot::key_from_usize::<Row>("state.rows", row_idx) else {
                break;
            };
            let mut activity = 0.0;
            if let Some((vars, coeffs)) = model.row(row) {
                for (&var, &coeff) in vars.iter().zip(coeffs) {
                    let x = self.primal.get(structural_col(var)).copied().unwrap_or(0.0);
                    let a = scaling.scale_coeff(row, var, i64_to_f64(coeff));
                    activity += a * x;
                }
            }
            if let Ok(col) = logical_col(self.var_count, row)
                && let Some(slot) = self.primal.get_mut(col)
            {
                *slot = activity;
            }
        }
    }

    /// Returns the number of constraint rows.
    #[must_use]
    pub const fn row_count(&self) -> usize {
        self.row_count
    }

    /// Returns the number of structural decision variables.
    #[must_use]
    pub const fn var_count(&self) -> usize {
        self.var_count
    }

    /// Returns the total number of extended columns (`var_count + row_count`).
    #[must_use]
    pub fn col_count(&self) -> usize {
        self.primal.len()
    }

    /// Returns the original optimization sense of the model.
    #[must_use]
    pub const fn sense(&self) -> ObjSense {
        self.sense
    }

    /// Returns the original constant objective offset.
    #[must_use]
    pub const fn obj_offset(&self) -> i64 {
        self.obj_offset
    }

    /// Returns the working exact structural variable bounds.
    #[must_use]
    pub const fn bounds(&self) -> &IndexVec<Var, Interval<i64>> {
        &self.bounds
    }

    /// Returns mutable access to the working exact structural variable bounds.
    #[must_use]
    pub const fn bounds_mut(&mut self) -> &mut IndexVec<Var, Interval<i64>> {
        &mut self.bounds
    }

    /// Returns the working exact constraint row bounds.
    #[must_use]
    pub const fn row_bounds(&self) -> &IndexVec<Row, Interval<i64>> {
        &self.row_bounds
    }

    /// Returns mutable access to the working exact constraint row bounds.
    #[must_use]
    pub const fn row_bounds_mut(&mut self) -> &mut IndexVec<Row, Interval<i64>> {
        &mut self.row_bounds
    }

    /// Returns minimization-oriented exact objective coefficients.
    #[must_use]
    pub const fn exact_costs(&self) -> &IndexVec<Var, i64> {
        &self.exact_costs
    }

    /// Returns scaled minimization-oriented floating-point costs.
    #[must_use]
    pub const fn costs(&self) -> &IndexVec<Var, f64> {
        &self.costs
    }

    /// Returns the scaled primal value table keyed by [`Col`].
    #[must_use]
    pub const fn primal(&self) -> &IndexVec<Col, f64> {
        &self.primal
    }

    /// Returns mutable access to the scaled primal value table keyed by [`Col`].
    #[must_use]
    pub const fn primal_mut(&mut self) -> &mut IndexVec<Col, f64> {
        &mut self.primal
    }

    /// Returns the scaled dual multiplier vector keyed by [`Row`].
    #[must_use]
    pub const fn dual(&self) -> &IndexVec<Row, f64> {
        &self.dual
    }

    /// Returns mutable access to the scaled dual multiplier vector keyed by [`Row`].
    #[must_use]
    pub const fn dual_mut(&mut self) -> &mut IndexVec<Row, f64> {
        &mut self.dual
    }

    /// Returns the scaled reduced cost vector keyed by [`Col`].
    #[must_use]
    pub const fn reduced_costs(&self) -> &IndexVec<Col, f64> {
        &self.reduced_costs
    }

    /// Returns mutable access to the scaled reduced cost vector keyed by [`Col`].
    #[must_use]
    pub const fn reduced_costs_mut(&mut self) -> &mut IndexVec<Col, f64> {
        &mut self.reduced_costs
    }

    /// Returns the active basis partition.
    #[must_use]
    pub const fn partition(&self) -> &Partition {
        &self.partition
    }

    /// Returns mutable access to the active basis partition.
    #[must_use]
    pub const fn partition_mut(&mut self) -> &mut Partition {
        &mut self.partition
    }

    /// Returns mutable access to reusable scratch buffers.
    #[must_use]
    pub const fn scratch_mut(&mut self) -> &mut Scratch {
        &mut self.scratch
    }

    /// Returns the exact bound interval for structural or logical column `col`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] when `col` is out of bounds.
    pub fn col_bounds(&self, col: Col) -> Result<Interval<i64>, Error> {
        match classify_col(self.var_count, self.row_count, col)? {
            ColumnKind::Structural(var) => self
                .bounds
                .get(var)
                .copied()
                .ok_or(Error::DimensionMismatch),
            ColumnKind::Logical(row) => self
                .row_bounds
                .get(row)
                .copied()
                .ok_or(Error::DimensionMismatch),
        }
    }

    /// Returns the scaled minimization cost of extended column `col` (`0.0` for logicals).
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] when `col` is out of bounds.
    pub fn col_cost(&self, col: Col) -> Result<f64, Error> {
        match classify_col(self.var_count, self.row_count, col)? {
            ColumnKind::Structural(var) => {
                self.costs.get(var).copied().ok_or(Error::DimensionMismatch)
            }
            ColumnKind::Logical(_) => Ok(0.0),
        }
    }

    /// Returns the scaled `(lower, upper)` endpoints of extended column `col`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] when `col` is out of bounds.
    pub fn scaled_col_bounds(
        &self,
        col: Col,
        scaling: &Scaling,
    ) -> Result<(Option<f64>, Option<f64>), Error> {
        match classify_col(self.var_count, self.row_count, col)? {
            ColumnKind::Structural(var) => {
                let interval = self.bounds.get(var).ok_or(Error::DimensionMismatch)?;
                let lo = interval
                    .lower()
                    .as_finite()
                    .map(|&v| scaling.scale_primal(var, i64_to_f64(v)));
                let hi = interval
                    .upper()
                    .as_finite()
                    .map(|&v| scaling.scale_primal(var, i64_to_f64(v)));
                Ok((lo, hi))
            }
            ColumnKind::Logical(row) => {
                let interval = self.row_bounds.get(row).ok_or(Error::DimensionMismatch)?;
                let lo = interval
                    .lower()
                    .as_finite()
                    .map(|&v| scaling.scale_row_value(row, i64_to_f64(v)));
                let hi = interval
                    .upper()
                    .as_finite()
                    .map(|&v| scaling.scale_row_value(row, i64_to_f64(v)));
                Ok((lo, hi))
            }
        }
    }

    /// Returns the scaled endpoint on `side` for extended column `col`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] when `col` is out of bounds.
    pub fn scaled_col_bound(
        &self,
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

    /// Resets `primal[col]` to match a bound endpoint if `col` is nonbasic at that bound.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] when `col` is out of bounds.
    pub fn sync_nonbasic_primal(&mut self, col: Col, scaling: &Scaling) -> Result<(), Error> {
        let status = self.partition.status(col).ok_or(Error::DimensionMismatch)?;
        let target = match status {
            Status::AtLower | Status::Fixed => {
                self.scaled_col_bound(col, BoundSide::Lower, scaling)?
            }
            Status::AtUpper => self.scaled_col_bound(col, BoundSide::Upper, scaling)?,
            Status::Basic { .. } | Status::SuperBasic => return Ok(()),
        };
        if let Some(value) = target
            && let Some(slot) = self.primal.get_mut(col)
        {
            *slot = value;
        }
        Ok(())
    }

    /// Synchronizes every nonbasic column primal to its active bound, setting
    /// [`Status::SuperBasic`] columns explicitly to `0.0`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] on inconsistent state dimensions.
    #[cfg_attr(not(test), expect(dead_code, reason = "consumed by LP engine modules"))]
    pub(crate) fn sync_all_nonbasic_primals(&mut self, scaling: &Scaling) -> Result<(), Error> {
        for col_idx in 0..self.col_count() {
            let col = slot::key_from_usize::<Col>("state.cols", col_idx)?;
            let status = self.partition.status(col).ok_or(Error::DimensionMismatch)?;
            let target = match status {
                Status::AtLower | Status::Fixed => {
                    self.scaled_col_bound(col, BoundSide::Lower, scaling)?
                }
                Status::AtUpper => self.scaled_col_bound(col, BoundSide::Upper, scaling)?,
                Status::SuperBasic => Some(0.0),
                Status::Basic { .. } => None,
            };
            if let Some(value) = target
                && let Some(slot_x) = self.primal.get_mut(col)
            {
                *slot_x = value;
            }
        }
        Ok(())
    }

    /// Ensures `x_j` for a structural variable satisfies its exact `Endpoint` mapping.
    #[must_use]
    pub fn var_bound_endpoint(&self, var: Var, side: BoundSide) -> Option<Endpoint<i64>> {
        self.bounds.get(var).map(|interval| *interval.side(side))
    }

    /// Verifies basic internal dimension consistency across all state tables.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if any table size disagrees with `(row_count, var_count)`.
    pub fn verify_dimensions(&self) -> Result<(), Error> {
        let col_count = checked_col_count(self.var_count, self.row_count)?;
        if self.bounds.len() != self.var_count
            || self.exact_costs.len() != self.var_count
            || self.costs.len() != self.var_count
            || self.row_bounds.len() != self.row_count
            || self.dual.len() != self.row_count
            || self.primal.len() != col_count
            || self.reduced_costs.len() != col_count
        {
            return Err(Error::DimensionMismatch);
        }
        self.partition.verify()
    }
}

#[cfg(test)]
mod tests;
