//! Certificate recovery from a reduced model back to the original [`Model`].
//!
//! Substituted variables sit at fixed `i64` values, so primal points and rays lift by
//! index mapping alone. Dual vectors start at zero on every removed row, then the
//! recorded [`Step`]s replay in reverse: each one picks the multiplier of its removed
//! row that keeps every reduced-cost sign valid under the bounds in force before it.
//! The same replay with zero costs lifts Farkas multipliers. Every lifted certificate
//! is verified against the original model before it is returned.

use milp_core::domain::BoundSide;
use milp_core::index::IndexVec;
use milp_exact::value::Value;

use crate::cert::{
    FarkasCertificate, OptimalityCertificate, UnboundedRayCertificate, exact_reduced_cost,
};
use crate::error::Error;
use crate::model::Model;
use crate::slot::{Row, Var};

/// An exact value left the 384-bit range.
const OVERFLOW: Error = Error::NumericalFailure {
    stage: "presolve_recovery",
};

/// Bounds of the open variable that a singleton row replaced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Tightened {
    Lower,
    Upper,
    Both,
}

impl Tightened {
    /// Records that `side` was replaced on top of `earlier`.
    pub(super) fn with(earlier: Option<Tightened>, side: BoundSide) -> Tightened {
        match (earlier, side) {
            (None | Some(Tightened::Lower), BoundSide::Lower) => Tightened::Lower,
            (None | Some(Tightened::Upper), BoundSide::Upper) => Tightened::Upper,
            _ => Tightened::Both,
        }
    }
}

/// Removed row whose multiplier must be rebuilt during recovery.
///
/// Rows dropped as redundant and variables moved to a bound need no record: a zero
/// multiplier and the unchanged reduced-cost sign already certify them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Step {
    /// Row with one open variable whose bounds replaced the row.
    Singleton {
        row: Row,
        var: Var,
        coeff: i64,
        tightened: Tightened,
    },
    /// Row whose extreme activity met its bound on `side`, moving `vars` to bounds.
    Forcing {
        row: Row,
        side: BoundSide,
        vars: Vec<(Var, i64)>,
    },
}

/// Cost vector used while replaying dual multipliers.
#[derive(Clone, Copy, Debug)]
pub(super) enum Costs {
    /// The model objective, for optimality certificates.
    Objective,
    /// All zeros, for Farkas certificates.
    Zero,
}

impl Costs {
    /// Minimization-sense `cost[var] - A[:, var]^T dual`.
    fn reduced(self, model: &Model, dual: &IndexVec<Row, Value>, var: Var) -> Result<Value, Error> {
        match self {
            Costs::Objective => exact_reduced_cost(model, dual, var),
            Costs::Zero => {
                let (rows, coeffs) = model.col(var).ok_or(Error::DimensionMismatch)?;
                let mut acc = Value::ZERO;
                for (&row, &coeff) in rows.iter().zip(coeffs) {
                    let y = dual.get(row).ok_or(Error::DimensionMismatch)?;
                    if y.is_zero() {
                        continue;
                    }
                    acc = Value::from_i64(coeff)
                        .checked_mul(y)
                        .and_then(|term| acc.checked_sub(&term))
                        .ok_or(OVERFLOW)?;
                }
                Ok(acc)
            }
        }
    }
}

impl Step {
    /// Rebuilds the multiplier of the removed row, given the multipliers of all later rows.
    fn multiplier(
        &self,
        model: &Model,
        dual: &IndexVec<Row, Value>,
        costs: Costs,
    ) -> Result<(Row, Value), Error> {
        match self {
            Step::Singleton {
                row,
                var,
                coeff,
                tightened,
            } => {
                let rc = costs.reduced(model, dual, *var)?;
                let from_row = match tightened {
                    Tightened::Lower => !rc.is_negative(),
                    Tightened::Upper => rc.is_negative(),
                    Tightened::Both => true,
                };
                if rc.is_zero() || !from_row {
                    return Ok((*row, Value::ZERO));
                }
                let y = rc.checked_div(&Value::from_i64(*coeff)).ok_or(OVERFLOW)?;
                Ok((*row, y))
            }
            Step::Forcing { row, side, vars } => {
                let mut y = Value::ZERO;
                for &(var, coeff) in vars {
                    let ratio = costs
                        .reduced(model, dual, var)?
                        .checked_div(&Value::from_i64(coeff))
                        .ok_or(OVERFLOW)?;
                    y = match side {
                        BoundSide::Lower => y.max(ratio),
                        BoundSide::Upper => y.min(ratio),
                    };
                }
                Ok((*row, y))
            }
        }
    }

    /// Replays `steps` in reverse, filling the multipliers of removed rows in `dual`.
    pub(super) fn replay(
        steps: &[Step],
        model: &Model,
        dual: &mut IndexVec<Row, Value>,
        costs: Costs,
    ) -> Result<(), Error> {
        for step in steps.iter().rev() {
            let (row, y) = step.multiplier(model, dual, costs)?;
            *dual.get_mut(row).ok_or(Error::DimensionMismatch)? = y;
        }
        Ok(())
    }

    /// Lifts sparse Farkas multipliers through `steps` and certifies them on `model`.
    pub(super) fn lift_farkas(
        steps: &[Step],
        model: &Model,
        multipliers: impl IntoIterator<Item = (Row, Value)>,
    ) -> Result<FarkasCertificate, Error> {
        let mut dual: IndexVec<Row, Value> = IndexVec::new();
        dual.fill(model.row_count(), Value::ZERO);
        for (row, y) in multipliers {
            *dual.get_mut(row).ok_or(Error::DimensionMismatch)? = y;
        }
        Step::replay(steps, model, &mut dual, Costs::Zero)?;
        let nonzeros: Vec<(Row, Value)> = dual
            .iter()
            .filter(|(_, y)| !y.is_zero())
            .map(|(row, &y)| (row, y))
            .collect();
        FarkasCertificate::verify(model, &nonzeros)
    }
}

/// Opaque exact reduction stack mapping reduced-model certificates back to the original [`Model`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Postsolve {
    /// Original variable count.
    original_vars: usize,
    /// Original row count.
    original_rows: usize,
    /// Reduced variable -> original variable.
    vars: IndexVec<Var, Var>,
    /// Reduced row -> original row.
    rows: IndexVec<Row, Row>,
    /// Substituted original variables and their values.
    fixed: Vec<(Var, i64)>,
    /// Removed rows with recoverable multipliers, in reduction order.
    steps: Vec<Step>,
}

impl Postsolve {
    /// Creates the stack for `model` with nothing reduced.
    pub(super) fn identity(model: &Model) -> Result<Postsolve, Error> {
        Ok(Postsolve {
            original_vars: model.var_count(),
            original_rows: model.row_count(),
            vars: IndexVec::try_from_iter(model.bounds().keys())?,
            rows: IndexVec::try_from_iter(model.row_bounds().keys())?,
            fixed: Vec::new(),
            steps: Vec::new(),
        })
    }

    /// Creates the stack for `model` from its kept indices, substitutions, and steps.
    pub(super) fn new(
        model: &Model,
        vars: IndexVec<Var, Var>,
        rows: IndexVec<Row, Row>,
        fixed: Vec<(Var, i64)>,
        steps: Vec<Step>,
    ) -> Postsolve {
        Postsolve {
            original_vars: model.var_count(),
            original_rows: model.row_count(),
            vars,
            rows,
            fixed,
            steps,
        }
    }

    fn check_original(&self, original: &Model) -> Result<(), Error> {
        if original.var_count() == self.original_vars && original.row_count() == self.original_rows
        {
            Ok(())
        } else {
            Err(Error::DimensionMismatch)
        }
    }

    fn lift_primal(&self, reduced: &IndexVec<Var, Value>) -> Result<IndexVec<Var, Value>, Error> {
        if reduced.len() != self.vars.len() {
            return Err(Error::DimensionMismatch);
        }
        let mut primal: IndexVec<Var, Value> = IndexVec::new();
        primal.fill(self.original_vars, Value::ZERO);
        for &(var, value) in &self.fixed {
            *primal.get_mut(var).ok_or(Error::DimensionMismatch)? = Value::from_i64(value);
        }
        for (var, &x) in reduced.iter() {
            let &target = self.vars.get(var).ok_or(Error::DimensionMismatch)?;
            *primal.get_mut(target).ok_or(Error::DimensionMismatch)? = x;
        }
        Ok(primal)
    }

    /// Lifts and re-certifies an optimal certificate from the reduced model onto `original`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] if dimensions disagree or exact verification fails.
    pub fn recover_optimal(
        &self,
        original: &Model,
        cert: &OptimalityCertificate,
    ) -> Result<OptimalityCertificate, Error> {
        self.check_original(original)?;
        let primal = self.lift_primal(cert.primal())?;
        if cert.dual().len() != self.rows.len() {
            return Err(Error::DimensionMismatch);
        }
        let mut dual: IndexVec<Row, Value> = IndexVec::new();
        dual.fill(self.original_rows, Value::ZERO);
        for (row, &y) in cert.dual().iter() {
            let &target = self.rows.get(row).ok_or(Error::DimensionMismatch)?;
            *dual.get_mut(target).ok_or(Error::DimensionMismatch)? = y;
        }
        Step::replay(&self.steps, original, &mut dual, Costs::Objective)?;
        OptimalityCertificate::verify(original, primal, dual)
    }

    /// Lifts and re-certifies a Farkas infeasibility certificate onto `original`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] if dimensions disagree or exact verification fails.
    pub fn recover_infeasible(
        &self,
        original: &Model,
        cert: &FarkasCertificate,
    ) -> Result<FarkasCertificate, Error> {
        self.check_original(original)?;
        let mut multipliers: Vec<(Row, Value)> = Vec::with_capacity(cert.multipliers().len());
        for &(row, y) in cert.multipliers() {
            let &target = self.rows.get(row).ok_or(Error::DimensionMismatch)?;
            multipliers.push((target, y));
        }
        Step::lift_farkas(&self.steps, original, multipliers)
    }

    /// Lifts a reduced feasible base point and improving recession ray onto `original`,
    /// certifying the recovered ray directly on `original`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] if dimensions disagree or exact verification fails.
    pub fn recover_unbounded(
        &self,
        original: &Model,
        reduced_base: &IndexVec<Var, Value>,
        reduced_ray: &UnboundedRayCertificate,
    ) -> Result<UnboundedRayCertificate, Error> {
        self.check_original(original)?;
        let base = self.lift_primal(reduced_base)?;
        let mut direction: Vec<(Var, Value)> = Vec::with_capacity(reduced_ray.direction().len());
        for &(var, d) in reduced_ray.direction() {
            let &target = self.vars.get(var).ok_or(Error::DimensionMismatch)?;
            direction.push((target, d));
        }
        UnboundedRayCertificate::verify(original, &base, &direction)
    }
}
