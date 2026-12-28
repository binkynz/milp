//! Sparse basis matrix assembly, nonbasic RHS construction, and 384-bit elimination
//! helpers for [`super::basis_solve::BasisSolver`].

use milp_core::clock::Ops;
use milp_core::index::IndexVec;
use milp_core::util::usize_to_u64;
use milp_exact::elim::{self, ColIdx};
use milp_exact::value::Value;

use super::recon::ReconMode;
use crate::cert::CertValue;
use crate::counter::RunControl;
use crate::engine::bound::WorkingView;
use crate::engine::scale::Scaling;
use crate::engine::state::{Iterate, Partition, Status};
use crate::error::{Error, Stage, TableKind};
use crate::model::Model;
use crate::slot::{self, ColumnKind, LpCol, LpRow, classify_col};

/// Nonbasic primal assignments paired with the reduced basic right-hand side.
pub(super) type PrimalRhs = (IndexVec<LpCol, Value>, Vec<Value>);

/// Classification of a failed 384-bit sparse elimination call.
pub(super) enum ElimFailure {
    Stopped,
    Overflow,
    Singular,
}

/// Builds the nonbasic structural assignments and reduced basic right-hand side `b - N x_N`.
pub(super) fn build_primal_rhs(
    view: WorkingView<'_>,
    partition: &Partition,
    iterate: &Iterate,
    scaling: &Scaling,
) -> Result<Option<PrimalRhs>, Error> {
    let model = view.model();
    let dim = model.row_count();
    let var_count = model.var_count();
    let mut nonbasic = IndexVec::constant(var_count, Value::ZERO);
    let mut rhs = vec![Value::ZERO; dim];

    for lp_col in model.bounds().keys() {
        let ext = slot::structural_col(lp_col);
        let status = partition.status(ext).ok_or(Error::DimensionMismatch)?;
        if status.is_basic() {
            continue;
        }
        let Some(val) = nonbasic_col_value(view, lp_col, ext, status, iterate, scaling)? else {
            return Ok(None);
        };
        *nonbasic.get_mut(lp_col).ok_or(Error::DimensionMismatch)? = val;
        if val.is_zero() {
            continue;
        }
        if let Some((rows, coeffs)) = model.col(lp_col) {
            for (&row, &coeff) in rows.iter().zip(coeffs) {
                let term = Value::from_i64(coeff)
                    .checked_mul(&val)
                    .ok_or(Error::ExactOverflow)?;
                let slot = rhs.get_mut(row.index()).ok_or(Error::DimensionMismatch)?;
                *slot = slot.checked_sub(&term).ok_or(Error::ExactOverflow)?;
            }
        }
    }

    for row in model.row_bounds().keys() {
        let ext = slot::logical_col(var_count, row)?;
        let status = partition.status(ext).ok_or(Error::DimensionMismatch)?;
        if status.is_basic() {
            continue;
        }
        let Some(val) = nonbasic_row_value(view, row, ext, status, iterate, scaling)? else {
            return Ok(None);
        };
        if !val.is_zero() {
            let slot = rhs.get_mut(row.index()).ok_or(Error::DimensionMismatch)?;
            *slot = slot.checked_add(&val).ok_or(Error::ExactOverflow)?;
        }
    }

    Ok(Some((nonbasic, rhs)))
}

fn nonbasic_col_value(
    view: WorkingView<'_>,
    lp_col: LpCol,
    ext: slot::Col,
    status: Status,
    iterate: &Iterate,
    scaling: &Scaling,
) -> Result<Option<Value>, Error> {
    let interval = view.col_bounds(lp_col).ok_or(Error::DimensionMismatch)?;
    Ok(match status {
        Status::AtLower | Status::Fixed => interval.lower().finite().map(Value::from_i64),
        Status::AtUpper => interval.upper().finite().map(Value::from_i64),
        Status::SuperBasic => {
            let raw = iterate
                .primal
                .get(ext)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            ReconMode::Rational.convert(scaling.unscale_primal(lp_col, raw)?)
        }
        Status::Basic { .. } => Some(Value::ZERO),
    })
}

fn nonbasic_row_value(
    view: WorkingView<'_>,
    row: LpRow,
    ext: slot::Col,
    status: Status,
    iterate: &Iterate,
    scaling: &Scaling,
) -> Result<Option<Value>, Error> {
    let interval = view.row_bounds(row).ok_or(Error::DimensionMismatch)?;
    Ok(match status {
        Status::AtLower | Status::Fixed => interval.lower().finite().map(Value::from_i64),
        Status::AtUpper => interval.upper().finite().map(Value::from_i64),
        Status::SuperBasic => {
            let raw = iterate
                .primal
                .get(ext)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            ReconMode::Rational.convert(scaling.unscale_row_value(row, raw)?)
        }
        Status::Basic { .. } => Some(Value::ZERO),
    })
}

/// Maps a 384-bit elimination error into a retryable failure class or hard crate error.
pub(super) fn classify_elim_error(err: elim::Error) -> Result<ElimFailure, Error> {
    match err {
        elim::Error::Stopped => Ok(ElimFailure::Stopped),
        elim::Error::Overflow => Ok(ElimFailure::Overflow),
        elim::Error::Singular => Ok(ElimFailure::Singular),
        elim::Error::DuplicateCol { .. } => Err(Error::DuplicateEntry),
        elim::Error::Empty
        | elim::Error::RhsLengthMismatch { .. }
        | elim::Error::ColOutOfRange { .. } => Err(Error::DimensionMismatch),
        elim::Error::FillLimitExceeded { fill, .. } => Err(Error::CapacityExceeded {
            kind: TableKind::IndexTable,
            count: fill,
            max: u32::MAX,
        }),
        _ => Err(Error::NumericalFailure {
            stage: Stage::LpCertification,
        }),
    }
}

/// Sparse basis matrix rows supporting exact transposition and 384-bit elimination.
pub(super) struct BasisMatrix {
    rows: Vec<Vec<(ColIdx, Value)>>,
}

impl BasisMatrix {
    /// Extracts the sparse row list of basis matrix `B` over 384-bit [`Value`] entries.
    pub(super) fn from_basis(model: &Model, partition: &Partition) -> Result<BasisMatrix, Error> {
        Ok(BasisMatrix {
            rows: build_basis_rows(model, partition)?,
        })
    }

    /// Transposes this square sparse row matrix of dimension `dim`.
    pub(super) fn transpose(&self, dim: usize) -> Result<BasisMatrix, Error> {
        let mut out: Vec<Vec<(ColIdx, Value)>> = vec![Vec::new(); dim];
        for (r, row_entries) in self.rows.iter().enumerate() {
            let target_col = ColIdx::new(r);
            for &(col, val) in row_entries {
                let dst = out.get_mut(col.get()).ok_or(Error::DimensionMismatch)?;
                dst.push((target_col, val));
            }
        }
        Ok(BasisMatrix { rows: out })
    }

    /// Runs cooperative 384-bit sparse elimination against `control`.
    pub(super) fn solve_elim(
        &self,
        rhs: &[Value],
        control: &mut RunControl<'_>,
    ) -> Result<Vec<Value>, elim::Error> {
        if control.is_stopped() {
            return Err(elim::Error::Stopped);
        }
        let _ = control.record_exact_check(Ops::new(usize_to_u64(self.rows.len())));
        let sol = elim::solve_sparse(&self.rows, rhs, elim::Options::default(), |ops| {
            let _ = control.record_exact_check(Ops::new(ops));
            !control.is_stopped()
        })?;
        Ok(sol.values)
    }
}

/// Extracts the sparse row list of basis matrix `B` over 384-bit [`Value`] entries.
fn build_basis_rows(
    model: &Model,
    partition: &Partition,
) -> Result<Vec<Vec<(ColIdx, Value)>>, Error> {
    let dim = model.row_count();
    let var_count = model.var_count();
    let mut rows: Vec<Vec<(ColIdx, Value)>> = vec![Vec::new(); dim];
    for (pos, &col) in partition.basic_cols().iter() {
        let c_idx = ColIdx::new(pos.index());
        match classify_col(var_count, dim, col)? {
            ColumnKind::Structural(lp_col) => {
                if let Some((col_rows, coeffs)) = model.col(lp_col) {
                    for (&r, &v) in col_rows.iter().zip(coeffs) {
                        if v != 0 {
                            let row_vec =
                                rows.get_mut(r.index()).ok_or(Error::DimensionMismatch)?;
                            row_vec.push((c_idx, Value::from_i64(v)));
                        }
                    }
                }
            }
            ColumnKind::Logical(lp_row) => {
                let row_vec = rows
                    .get_mut(lp_row.index())
                    .ok_or(Error::DimensionMismatch)?;
                row_vec.push((c_idx, Value::from_i64(-1)));
            }
        }
    }
    Ok(rows)
}

/// Extracts minimization-sense objective costs `c_B` for basic columns.
pub(super) fn build_dual_rhs(model: &Model, partition: &Partition) -> Result<Vec<Value>, Error> {
    let var_count = model.var_count();
    let dim = model.row_count();
    let mut rhs = Vec::with_capacity(dim);
    for (_, &col) in partition.basic_cols().iter() {
        let cost = match classify_col(var_count, dim, col)? {
            ColumnKind::Structural(lp_col) => Value::from_i64(
                model
                    .min_obj_coeff(lp_col)
                    .ok_or(Error::InvalidCoefficient)?,
            ),
            ColumnKind::Logical(_) => Value::ZERO,
        };
        rhs.push(cost);
    }
    Ok(rhs)
}

/// Merges nonbasic structural assignments and solved basic values into a full [`CertValue`] vector.
pub(super) fn assemble_primal(
    model: &Model,
    partition: &Partition,
    nonbasic: &IndexVec<LpCol, Value>,
    basic_vals: &[CertValue],
) -> Result<IndexVec<LpCol, CertValue>, Error> {
    let mut primal =
        IndexVec::try_from_iter(nonbasic.as_slice().iter().copied().map(CertValue::Small))?;
    let var_count = model.var_count();
    let dim = model.row_count();
    for (pos, &col) in partition.basic_cols().iter() {
        if let ColumnKind::Structural(lp_col) = classify_col(var_count, dim, col)? {
            let val = basic_vals
                .get(pos.index())
                .ok_or(Error::DimensionMismatch)?;
            *primal.get_mut(lp_col).ok_or(Error::DimensionMismatch)? = val.clone();
        }
    }
    Ok(primal)
}
