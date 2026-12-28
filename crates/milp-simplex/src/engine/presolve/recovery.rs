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

/// Selects whether [`Step::lift_singleton_cols`] lifts a primal point or a recession ray.
#[derive(Clone, Copy, Debug)]
pub(super) enum LiftMode {
    Primal,
    Ray,
}

/// Removed row or tightened bound whose multiplier or primal value must be rebuilt.
///
/// Rows dropped as redundant and variables fixed directly by valid dual bounds need no
/// record: a zero multiplier and unchanged dual signs already certify them.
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
    /// Active row that strictly tightened `side` of `col` via exact implied bounds.
    ImpliedBound {
        row: LpRow,
        col: LpCol,
        coeff: i64,
        side: BoundSide,
    },
    /// Free or implied-free singleton column eliminated together with its sole active row.
    SingletonCol {
        row: LpRow,
        col: LpCol,
        coeff: i64,
        side: BoundSide,
        y_min: i64,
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
    fn div_cert_i64(num: &CertValue, denom: i64) -> Result<CertValue, Error> {
        if denom == 0 {
            return Err(Error::InvalidCoefficient);
        }
        if let Some(v) = num.as_value()
            && let Some(q) = v.checked_div(&Value::from_i64(denom))
        {
            return Ok(CertValue::Small(q));
        }
        #[cfg(feature = "bigint")]
        {
            use milp_exact::Rational;
            let q =
                (num.to_rational() / Rational::from(denom)).map_err(|_| Error::ExactOverflow)?;
            Ok(CertValue::from_rational(q))
        }
        #[cfg(not(feature = "bigint"))]
        {
            Err(Error::ExactOverflow)
        }
    }

    /// Applies one dual-multiplier recovery step onto `dual`.
    fn apply(
        &self,
        model: &Model,
        dual: &mut IndexVec<LpRow, CertValue>,
        costs: Costs,
    ) -> Result<(), Error> {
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
                let y = if rc.is_zero() || !from_row {
                    CertValue::ZERO
                } else {
                    Self::div_cert_i64(&rc, *coeff)?
                };
                *dual.get_mut(*row).ok_or(Error::DimensionMismatch)? = y;
                Ok(())
            }
            Step::Forcing { row, side, cols } => {
                let mut y = CertValue::ZERO;
                for &(col, coeff) in cols {
                    if coeff == 0 {
                        continue;
                    }
                    let rc = costs.reduced_cert(model, dual, col)?;
                    let ratio = Self::div_cert_i64(&rc, coeff)?;
                    y = match side {
                        BoundSide::Lower => y.max(ratio),
                        BoundSide::Upper => y.min(ratio),
                    };
                }
                *dual.get_mut(*row).ok_or(Error::DimensionMismatch)? = y;
                Ok(())
            }
            Step::ImpliedBound {
                row,
                col,
                coeff,
                side,
            } => {
                if *coeff == 0 {
                    return Ok(());
                }
                let rc = costs.reduced_cert(model, dual, *col)?;
                let from_row = match side {
                    BoundSide::Lower => !rc.is_negative(),
                    BoundSide::Upper => rc.is_negative(),
                };
                if rc.is_zero() || !from_row {
                    return Ok(());
                }
                let delta = Self::div_cert_i64(&rc, *coeff)?;
                let cur = dual.get(*row).ok_or(Error::DimensionMismatch)?;
                let next = if let (Some(a), Some(b)) = (cur.as_value(), delta.as_value())
                    && let Some(sum) = a.checked_add(&b)
                {
                    CertValue::Small(sum)
                } else {
                    #[cfg(feature = "bigint")]
                    {
                        CertValue::from_rational(cur.to_rational() + delta.to_rational())
                    }
                    #[cfg(not(feature = "bigint"))]
                    {
                        return Err(Error::ExactOverflow);
                    }
                };
                *dual.get_mut(*row).ok_or(Error::DimensionMismatch)? = next;
                Ok(())
            }
            Step::SingletonCol { .. } => Ok(()),
        }
    }

    /// Replays `steps` in reverse, filling the multipliers of removed rows in `dual`.
    ///
    /// For [`Costs::Objective`], singleton-column multipliers are pre-seeded first so
    /// every earlier step sees the exact working reduced costs that existed when it ran.
    pub(super) fn replay(
        steps: &[Step],
        model: &Model,
        dual: &mut IndexVec<LpRow, CertValue>,
        costs: Costs,
    ) -> Result<(), Error> {
        if matches!(costs, Costs::Objective) {
            for step in steps {
                if let Step::SingletonCol { row, y_min, .. } = step {
                    *dual.get_mut(*row).ok_or(Error::DimensionMismatch)? =
                        CertValue::from_i64(*y_min);
                }
            }
        }
        for step in steps.iter().rev() {
            step.apply(model, dual, costs)?;
        }
        Ok(())
    }

    /// Reconstructs values of eliminated singleton columns in reverse elimination order.
    pub(super) fn lift_singleton_cols(
        steps: &[Step],
        model: &Model,
        values: &mut IndexVec<LpCol, CertValue>,
        mode: LiftMode,
    ) -> Result<(), Error> {
        for step in steps.iter().rev() {
            let Step::SingletonCol {
                row,
                col,
                coeff,
                side,
                ..
            } = step
            else {
                continue;
            };
            let rhs = match mode {
                LiftMode::Primal => model
                    .row_bound(*row)
                    .ok_or(Error::DimensionMismatch)?
                    .side(*side)
                    .finite()
                    .ok_or(Error::InvalidBound)?,
                LiftMode::Ray => 0,
            };
            let (cols, coeffs) = model.row(*row).ok_or(Error::DimensionMismatch)?;
            let mut acc = CertValue::from_i64(rhs);
            for (&other, &a) in cols.iter().zip(coeffs) {
                if other == *col || a == 0 {
                    continue;
                }
                let val = values.get(other).ok_or(Error::DimensionMismatch)?;
                if val.is_zero() {
                    continue;
                }
                acc = if let (Some(lhs), Some(v)) = (acc.as_value(), val.as_value())
                    && let Some(term) = Value::from_i64(a).checked_mul(&v)
                    && let Some(diff) = lhs.checked_sub(&term)
                {
                    CertValue::Small(diff)
                } else {
                    #[cfg(feature = "bigint")]
                    {
                        use milp_exact::Rational;
                        CertValue::from_rational(
                            acc.to_rational() - Rational::from(a) * val.to_rational(),
                        )
                    }
                    #[cfg(not(feature = "bigint"))]
                    {
                        return Err(Error::ExactOverflow);
                    }
                };
            }
            let recovered = Self::div_cert_i64(&acc, *coeff)?;
            *values.get_mut(*col).ok_or(Error::DimensionMismatch)? = recovered;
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
        original: &Model,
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
        Step::lift_singleton_cols(&self.steps, original, &mut primal, LiftMode::Primal)?;
        Ok(primal)
    }

    fn lift_direction(
        &self,
        original: &Model,
        reduced_dir: &[(LpCol, CertValue)],
    ) -> Result<Vec<(LpCol, CertValue)>, Error> {
        let mut dir: IndexVec<LpCol, CertValue> = IndexVec::new();
        dir.fill(self.shape.vars, CertValue::ZERO);
        for (red_col, d) in reduced_dir {
            let target = self.orig_col(*red_col)?;
            *dir.get_mut(target).ok_or(Error::DimensionMismatch)? = d.clone();
        }
        Step::lift_singleton_cols(&self.steps, original, &mut dir, LiftMode::Ray)?;
        Ok(dir
            .iter()
            .filter(|(_, d)| !d.is_zero())
            .map(|(col, d)| (col, d.clone()))
            .collect())
    }

    /// Lifts and re-certifies an optimal certificate from the reduced model onto `original`.
    pub(crate) fn recover_optimal(
        &self,
        original: &Model,
        cert: &OptimalityCertificate,
    ) -> Result<OptimalityCertificate, Error> {
        self.check_original(original)?;
        let primal = self.lift_primal(original, cert.primal())?;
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
        let base = self.lift_primal(original, reduced_ray.base_primal())?;
        let direction = self.lift_direction(original, reduced_ray.direction())?;
        UnboundedRayCertificate::verify_exact(original, &base, &direction)
    }

    /// Recovers a reduced basis [`Partition`] onto the unpresolved `original` model.
    ///
    /// Removed rows keep their logical slack basic (except singleton-column pairs, which
    /// swap the eliminated structural into its row's slot), fixed/substituted variables
    /// take [`Status::Fixed`], kept nonbasic columns preserve their statuses, and kept
    /// basic structurals occupy the basis slots vacated by nonbasic kept logicals.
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

        for step in &self.steps {
            let Step::SingletonCol { row, col, side, .. } = *step else {
                continue;
            };
            let leaving_status = if original
                .row_bound(row)
                .ok_or(Error::DimensionMismatch)?
                .is_fixed()
            {
                Status::Fixed
            } else if side == BoundSide::Lower {
                Status::AtLower
            } else {
                Status::AtUpper
            };
            let slot = TableKind::StateRows.key_from_usize::<Position>(row.index())?;
            let _ = partition.pivot(slot, structural_col(col), leaving_status)?;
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
