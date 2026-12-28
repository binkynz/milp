//! Single-owner working simplex state and basis partition.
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

mod partition;

use milp_core::domain::{BoundSide, Endpoint, Interval, ObjSense};
use milp_core::index::IndexVec;
use milp_core::util::i64_to_f64;

use self::partition::checked_col_count;
pub use self::partition::{
    ColumnKind, Partition, Status, classify_col, logical_col, structural_col,
};
use crate::error::Error;
use crate::model::Model;
use crate::scale::Scaling;
use crate::slot::{self, Col, Row, Var};
use crate::vector::Table;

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

        let _ = slot::checked_len("state.rows", row_count)?;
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
        };
        state.initialize_values(model, scaling)?;
        Ok(state)
    }

    /// Initializes nonbasic primal values at their active bounds, computes initial
    /// logical activities `s = A x`, and populates initial reduced costs (`y = 0`).
    fn initialize_values(&mut self, model: &Model, scaling: &Scaling) -> Result<(), Error> {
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
            *self.primal.at_mut(col)? = scaled;
            let cost = self.costs.at(var)?;
            *self.reduced_costs.at_mut(col)? = cost;
        }

        for row_idx in 0..self.row_count {
            let row = slot::key_from_usize::<Row>("state.rows", row_idx)?;
            let mut activity = 0.0;
            if let Some((vars, coeffs)) = model.row(row) {
                for (&var, &coeff) in vars.iter().zip(coeffs) {
                    let x = self.primal.at(structural_col(var))?;
                    let a = scaling.scale_coeff(row, var, i64_to_f64(coeff));
                    activity += a * x;
                }
            }
            let col = logical_col(self.var_count, row)?;
            *self.primal.at_mut(col)? = activity;
        }
        Ok(())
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
