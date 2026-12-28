//! Certificate and basis recovery from a reduced model back to the original [`Model`].
//!
//! Substituted variables sit at fixed `i64` values, so primal points and rays lift by
//! index mapping alone. Dual vectors start at zero on every removed row, then the
//! recorded [`Step`]s replay in reverse: each one picks the multiplier of its removed
//! row that keeps every reduced-cost sign valid under the bounds in force before it.
//! The same replay with zero costs lifts Farkas multipliers. Every [`Postsolve`] is
//! stamped with a structural [`ModelDigest`] so mismatched models are rejected before
//! recovery runs, and every lifted certificate is verified against `original`.

use milp_core::domain::BoundSide;
use milp_core::index::IndexVec;
use milp_exact::value::Value;

use crate::cert::{
    CertValue, FarkasCertificate, OptimalityCertificate, UnboundedRayCertificate,
    exact_reduced_cost,
};
use crate::engine::state::{Partition, Status};
use crate::error::{CertFailure, Error, TableKind};
use crate::model::{Model, ModelDigest};
use crate::slot::{
    Col, LpCol, LpRow, Position, ReducedCol, ReducedRow, logical_col, structural_col,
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
        row: LpRow,
        col: LpCol,
        coeff: i64,
        tightened: Tightened,
    },
    /// Row whose extreme activity met its bound on `side`, moving `cols` to bounds.
    Forcing {
        row: LpRow,
        side: BoundSide,
        cols: Vec<(LpCol, i64)>,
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
    /// Minimization-sense `cost[col] - A[:, col]^T dual`.
    fn reduced(
        self,
        model: &Model,
        dual: &IndexVec<LpRow, Value>,
        col: LpCol,
    ) -> Result<Value, Error> {
        match self {
            Costs::Objective => exact_reduced_cost(model, dual, col),
            Costs::Zero => {
                let (rows, coeffs) = model.col(col).ok_or(Error::DimensionMismatch)?;
                let mut acc = Value::ZERO;
                for (&row, &coeff) in rows.iter().zip(coeffs) {
                    let y = dual.get(row).ok_or(Error::DimensionMismatch)?;
                    if y.is_zero() {
                        continue;
                    }
                    acc = Value::from_i64(coeff)
                        .checked_mul(y)
                        .and_then(|term| acc.checked_sub(&term))
                        .ok_or(Error::ExactOverflow)?;
                }
                Ok(acc)
            }
        }
    }
    fn reduced_cert(
        self,
        model: &Model,
        dual: &IndexVec<LpRow, CertValue>,
        col: LpCol,
    ) -> Result<CertValue, Error> {
        let mut small_dual: Option<IndexVec<LpRow, Value>> =
            Some(IndexVec::with_capacity(dual.len()));
        for (_, y) in dual.iter() {
            if let (Some(buf), Some(v)) = (&mut small_dual, y.as_value()) {
                let _ = buf.push(v)?;
            } else {
                small_dual = None;
                break;
            }
        }
        if let Some(d_small) = small_dual {
            match self.reduced(model, &d_small, col) {
                Ok(rc) => return Ok(CertValue::Small(rc)),
                Err(Error::ExactOverflow) => {}
                Err(err) => return Err(err),
            }
        }
        #[cfg(feature = "bigint")]
        {
            use milp_exact::Rational;
            let mut acc = match self {
                Costs::Objective => {
                    Rational::from(model.min_obj_coeff(col).ok_or(Error::InvalidCoefficient)?)
                }
                Costs::Zero => Rational::ZERO,
            };
            let (rows, coeffs) = model.col(col).ok_or(Error::DimensionMismatch)?;
            for (&row, &coeff) in rows.iter().zip(coeffs) {
                if coeff == 0 {
                    continue;
                }
                let y = dual.get(row).ok_or(Error::DimensionMismatch)?;
                if y.is_zero() {
                    continue;
                }
                acc -= Rational::from(coeff) * y.to_rational();
            }
            Ok(CertValue::from_rational(acc))
        }
        #[cfg(not(feature = "bigint"))]
        {
            Err(Error::ExactOverflow)
        }
    }
}

impl Step {
    /// Rebuilds the multiplier of the removed row, given the multipliers of all later rows.
    fn multiplier(
        &self,
        model: &Model,
        dual: &IndexVec<LpRow, CertValue>,
        costs: Costs,
    ) -> Result<(LpRow, CertValue), Error> {
        match self {
            Step::Singleton {
                row,
                col,
                coeff,
                tightened,
            } => {
                let rc = costs.reduced_cert(model, dual, *col)?;
                let from_row = match tightened {
                    Tightened::Lower => !rc.is_negative(),
                    Tightened::Upper => rc.is_negative(),
                    Tightened::Both => true,
                };
                if rc.is_zero() || !from_row {
                    return Ok((*row, CertValue::ZERO));
                }
                if let Some(rc_v) = rc.as_value()
                    && let Some(y) = rc_v.checked_div(&Value::from_i64(*coeff))
                {
                    return Ok((*row, CertValue::Small(y)));
                }
                #[cfg(feature = "bigint")]
                {
                    use milp_exact::Rational;
                    let y = (rc.to_rational() / Rational::from(*coeff))
                        .map_err(|_| Error::ExactOverflow)?;
                    Ok((*row, CertValue::from_rational(y)))
                }
                #[cfg(not(feature = "bigint"))]
                {
                    Err(Error::ExactOverflow)
                }
            }
            Step::Forcing { row, side, cols } => {
                let mut y = CertValue::ZERO;
                for &(col, coeff) in cols {
                    let rc = costs.reduced_cert(model, dual, col)?;
                    let ratio = if let Some(rc_v) = rc.as_value()
                        && let Some(q) = rc_v.checked_div(&Value::from_i64(coeff))
                    {
                        CertValue::Small(q)
                    } else {
                        #[cfg(feature = "bigint")]
                        {
                            use milp_exact::Rational;
                            CertValue::from_rational(
                                (rc.to_rational() / Rational::from(coeff))
                                    .map_err(|_| Error::ExactOverflow)?,
                            )
                        }
                        #[cfg(not(feature = "bigint"))]
                        {
                            return Err(Error::ExactOverflow);
                        }
                    };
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
        dual: &mut IndexVec<LpRow, CertValue>,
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
        multipliers: impl IntoIterator<Item = (LpRow, CertValue)>,
    ) -> Result<FarkasCertificate, Error> {
        let mut dual: IndexVec<LpRow, CertValue> = IndexVec::new();
        dual.fill(model.row_count(), CertValue::ZERO);
        for (row, y) in multipliers {
            *dual.get_mut(row).ok_or(Error::DimensionMismatch)? = y;
        }
        Step::replay(steps, model, &mut dual, Costs::Zero)?;
        let nonzeros: Vec<(LpRow, CertValue)> = dual
            .iter()
            .filter(|(_, y)| !y.is_zero())
            .map(|(row, y)| (row, y.clone()))
            .collect();
        FarkasCertificate::verify_exact(model, &nonzeros)
    }
}

/// Structural digest and dimensions of the original unpresolved model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OriginalShape {
    digest: ModelDigest,
    vars: usize,
    rows: usize,
}

/// Digest-stamped exact reduction stack mapping reduced coordinates back to `original`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Postsolve {
    /// Digest and dimensions of the original model.
    shape: OriginalShape,
    /// Reduced column -> original column.
    cols: IndexVec<ReducedCol, LpCol>,
    /// Reduced row -> original row.
    rows: IndexVec<ReducedRow, LpRow>,
    /// Substituted original columns and their fixed values.
    fixed: Vec<(LpCol, i64)>,
    /// Removed rows with recoverable multipliers, in reduction order.
    steps: Vec<Step>,
}

impl Postsolve {
    /// Creates the stack for `model` with nothing reduced.
    pub(super) fn identity(model: &Model) -> Result<Postsolve, Error> {
        Ok(Postsolve {
            shape: OriginalShape {
                digest: model.digest(),
                vars: model.var_count(),
                rows: model.row_count(),
            },
            cols: IndexVec::try_from_iter(model.bounds().keys())?,
            rows: IndexVec::try_from_iter(model.row_bounds().keys())?,
            fixed: Vec::new(),
            steps: Vec::new(),
        })
    }

    /// Creates the stack for `model` from its kept indices, substitutions, and steps.
    pub(super) fn new(
        model: &Model,
        cols: IndexVec<ReducedCol, LpCol>,
        rows: IndexVec<ReducedRow, LpRow>,
        fixed: Vec<(LpCol, i64)>,
        steps: Vec<Step>,
    ) -> Postsolve {
        Postsolve {
            shape: OriginalShape {
                digest: model.digest(),
                vars: model.var_count(),
                rows: model.row_count(),
            },
            cols,
            rows,
            fixed,
            steps,
        }
    }

    fn check_original(&self, original: &Model) -> Result<(), Error> {
        if original.var_count() != self.shape.vars || original.row_count() != self.shape.rows {
            return Err(Error::DimensionMismatch);
        }
        if original.digest() != self.shape.digest {
            return Err(Error::InvalidCertificate {
                reason: CertFailure::ModelDigestMismatch,
            });
        }
        Ok(())
    }

    fn orig_col(&self, reduced: LpCol) -> Result<LpCol, Error> {
        let key: ReducedCol = TableKind::ModelVars.key_from_usize(reduced.index())?;
        self.cols.get(key).copied().ok_or(Error::DimensionMismatch)
    }

    fn orig_row(&self, reduced: LpRow) -> Result<LpRow, Error> {
        let key: ReducedRow = TableKind::ModelRows.key_from_usize(reduced.index())?;
        self.rows.get(key).copied().ok_or(Error::DimensionMismatch)
    }

    fn lift_primal(
        &self,
        reduced: &IndexVec<LpCol, CertValue>,
    ) -> Result<IndexVec<LpCol, CertValue>, Error> {
        if reduced.len() != self.cols.len() {
            return Err(Error::DimensionMismatch);
        }
        let mut primal: IndexVec<LpCol, CertValue> = IndexVec::new();
        primal.fill(self.shape.vars, CertValue::ZERO);
        for &(col, value) in &self.fixed {
            *primal.get_mut(col).ok_or(Error::DimensionMismatch)? = CertValue::from_i64(value);
        }
        for (red_col, x) in reduced.iter() {
            let target = self.orig_col(red_col)?;
            *primal.get_mut(target).ok_or(Error::DimensionMismatch)? = x.clone();
        }
        Ok(primal)
    }

    /// Lifts and re-certifies an optimal certificate from the reduced model onto `original`.
    pub(crate) fn recover_optimal(
        &self,
        original: &Model,
        cert: &OptimalityCertificate,
    ) -> Result<OptimalityCertificate, Error> {
        self.check_original(original)?;
        let primal = self.lift_primal(cert.primal())?;
        if cert.dual().len() != self.rows.len() {
            return Err(Error::DimensionMismatch);
        }
        let mut dual: IndexVec<LpRow, CertValue> = IndexVec::new();
        dual.fill(self.shape.rows, CertValue::ZERO);
        for (red_row, y) in cert.dual().iter() {
            let target = self.orig_row(red_row)?;
            *dual.get_mut(target).ok_or(Error::DimensionMismatch)? = y.clone();
        }
        Step::replay(&self.steps, original, &mut dual, Costs::Objective)?;
        OptimalityCertificate::verify_exact(original, primal, dual)
    }

    /// Lifts and re-certifies a Farkas infeasibility certificate onto `original`.
    pub(crate) fn recover_infeasible(
        &self,
        original: &Model,
        cert: &FarkasCertificate,
    ) -> Result<FarkasCertificate, Error> {
        self.check_original(original)?;
        let mut multipliers: Vec<(LpRow, CertValue)> = Vec::with_capacity(cert.multipliers().len());
        for (red_row, y) in cert.multipliers() {
            let target = self.orig_row(*red_row)?;
            multipliers.push((target, y.clone()));
        }
        Step::lift_farkas(&self.steps, original, multipliers)
    }

    /// Lifts a self-contained reduced unbounded ray certificate onto `original`.
    pub(crate) fn recover_unbounded(
        &self,
        original: &Model,
        reduced_ray: &UnboundedRayCertificate,
    ) -> Result<UnboundedRayCertificate, Error> {
        self.check_original(original)?;
        let base = self.lift_primal(reduced_ray.base_primal())?;
        let mut direction: Vec<(LpCol, CertValue)> =
            Vec::with_capacity(reduced_ray.direction().len());
        for (red_col, d) in reduced_ray.direction() {
            let target = self.orig_col(*red_col)?;
            direction.push((target, d.clone()));
        }
        UnboundedRayCertificate::verify_exact(original, &base, &direction)
    }

    /// Recovers a reduced basis [`Partition`] onto the unpresolved `original` model.
    ///
    /// Removed rows keep their logical slack basic, fixed/substituted variables take
    /// [`Status::Fixed`], kept nonbasic columns preserve their statuses, and kept basic
    /// structurals occupy the basis slots vacated by nonbasic kept logicals.
    pub(crate) fn recover_basis(
        &self,
        original: &Model,
        reduced_partition: &Partition,
    ) -> Result<Partition, Error> {
        self.check_original(original)?;
        let red_vars = self.cols.len();
        let red_rows = self.rows.len();
        if reduced_partition.var_count() != red_vars || reduced_partition.row_count() != red_rows {
            return Err(Error::DimensionMismatch);
        }

        let mut partition = Partition::new_logical(
            original.bounds().as_slice().iter().copied(),
            self.shape.vars,
            self.shape.rows,
        )?;

        for &(orig_col, _) in &self.fixed {
            partition.set_nonbasic_status(structural_col(orig_col), Status::Fixed)?;
        }

        let mut basic_structurals: Vec<Col> = Vec::new();
        for (red_key, &orig_col) in self.cols.iter() {
            let red_col = TableKind::ModelVars.key_from_usize::<LpCol>(red_key.index())?;
            let status = reduced_partition
                .status(structural_col(red_col))
                .ok_or(Error::DimensionMismatch)?;
            let orig_ext = structural_col(orig_col);
            if status.is_basic() {
                basic_structurals.push(orig_ext);
            } else {
                partition.set_nonbasic_status(orig_ext, status)?;
            }
        }

        let mut free_slots: Vec<(Position, Status)> = Vec::new();
        for (red_key, &orig_row) in self.rows.iter() {
            let red_row = TableKind::ModelRows.key_from_usize::<LpRow>(red_key.index())?;
            let status = reduced_partition
                .status(logical_col(red_vars, red_row)?)
                .ok_or(Error::DimensionMismatch)?;
            if status.is_nonbasic() {
                let pos = TableKind::StateRows.key_from_usize::<Position>(orig_row.index())?;
                free_slots.push((pos, status));
            }
        }

        if basic_structurals.len() != free_slots.len() {
            return Err(Error::DimensionMismatch);
        }
        for ((slot, leaving_status), entering) in free_slots.into_iter().zip(basic_structurals) {
            let _ = partition.pivot(slot, entering, leaving_status)?;
        }
        Ok(partition)
    }
}
