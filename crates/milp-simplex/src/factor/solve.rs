//! Hyper-sparse FTRAN (`B x = b`) and BTRAN (`B^T y = c`) triangular solves.

use milp_core::index::IndexVec;
use milp_core::sparse::Scattered;
use milp_core::util::u32_to_usize;

use super::Factorization;
use crate::error::Error;
use crate::slot::{Position, Row};

/// Applies `E_t ... E_1 L^-1 P` to `rhs`, returning the vector in permuted slot space.
pub(super) fn ftran_lower_and_etas(
    factor: &Factorization,
    rhs: &IndexVec<Row, f64>,
) -> Result<IndexVec<Position, f64>, Error> {
    if rhs.len() != factor.dim {
        return Err(Error::DimensionMismatch);
    }
    let mut work: IndexVec<Position, f64> = IndexVec::with_capacity(factor.dim);
    for (_, &orig_row) in factor.row_perm.iter() {
        let val = rhs.get(orig_row).copied().unwrap_or(0.0);
        if !val.is_finite() {
            return Err(Error::NumericalFailure {
                stage: "ftran_input",
            });
        }
        let _ = work.push(val)?;
    }
    apply_lower_forward(factor, &mut work);
    for eta in &factor.etas {
        eta.apply_forward(&mut work);
    }
    Ok(work)
}

pub(super) fn ftran(
    factor: &Factorization,
    rhs: &IndexVec<Row, f64>,
) -> Result<IndexVec<Position, f64>, Error> {
    let mut work = ftran_lower_and_etas(factor, rhs)?;
    apply_upper_backward(factor, &mut work);
    unpermute_cols(factor, &work)
}

pub(super) fn btran(
    factor: &Factorization,
    rhs: &IndexVec<Position, f64>,
) -> Result<IndexVec<Row, f64>, Error> {
    if rhs.len() != factor.dim {
        return Err(Error::DimensionMismatch);
    }
    let mut work: IndexVec<Position, f64> = IndexVec::with_capacity(factor.dim);
    for (_, &orig_col) in factor.col_perm.iter() {
        let val = rhs.get(orig_col).copied().unwrap_or(0.0);
        if !val.is_finite() {
            return Err(Error::NumericalFailure {
                stage: "btran_input",
            });
        }
        let _ = work.push(val)?;
    }
    apply_upper_transpose_forward(factor, &mut work);
    for eta in factor.etas.iter().rev() {
        eta.apply_transpose(&mut work);
    }
    apply_lower_transpose_backward(factor, &mut work);
    unpermute_rows(factor, &work)
}

pub(super) fn ftran_sparse(
    factor: &Factorization,
    rhs: &Scattered<Row>,
    out: &mut Scattered<Position>,
    work: &mut IndexVec<Position, f64>,
    zero_tol: f64,
) -> Result<(), Error> {
    if u32_to_usize(rhs.len()) != factor.dim
        || u32_to_usize(out.len()) != factor.dim
        || work.len() != factor.dim
    {
        return Err(Error::DimensionMismatch);
    }
    out.clear();
    work.fill(factor.dim, 0.0);

    for &orig_row in rhs.touched() {
        let val = rhs.get(orig_row).unwrap_or(0.0);
        if val == 0.0 {
            continue;
        }
        if !val.is_finite() {
            return Err(Error::NumericalFailure {
                stage: "ftran_input",
            });
        }
        let step = factor
            .inv_row_perm
            .get(orig_row)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        if let Some(slot_val) = work.get_mut(step) {
            *slot_val += val;
        }
    }

    apply_lower_forward(factor, work);
    for eta in &factor.etas {
        eta.apply_forward(work);
    }
    apply_upper_backward(factor, work);

    for (step, &val) in work.iter() {
        if val.abs().total_cmp(&zero_tol).is_le() {
            continue;
        }
        if !val.is_finite() {
            return Err(Error::NumericalFailure {
                stage: "ftran_output",
            });
        }
        let orig_col = factor
            .col_perm
            .get(step)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        out.set(orig_col, val)?;
    }
    work.fill(factor.dim, 0.0);
    Ok(())
}

pub(super) fn btran_sparse(
    factor: &Factorization,
    rhs: &Scattered<Position>,
    out: &mut Scattered<Row>,
    work: &mut IndexVec<Position, f64>,
    zero_tol: f64,
) -> Result<(), Error> {
    if u32_to_usize(rhs.len()) != factor.dim
        || u32_to_usize(out.len()) != factor.dim
        || work.len() != factor.dim
    {
        return Err(Error::DimensionMismatch);
    }
    out.clear();
    work.fill(factor.dim, 0.0);

    for &orig_col in rhs.touched() {
        let val = rhs.get(orig_col).unwrap_or(0.0);
        if val == 0.0 {
            continue;
        }
        if !val.is_finite() {
            return Err(Error::NumericalFailure {
                stage: "btran_input",
            });
        }
        let step = factor
            .inv_col_perm
            .get(orig_col)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        if let Some(slot_val) = work.get_mut(step) {
            *slot_val += val;
        }
    }

    apply_upper_transpose_forward(factor, work);
    for eta in factor.etas.iter().rev() {
        eta.apply_transpose(work);
    }
    apply_lower_transpose_backward(factor, work);

    for (step, &val) in work.iter() {
        if val.abs().total_cmp(&zero_tol).is_le() {
            continue;
        }
        if !val.is_finite() {
            return Err(Error::NumericalFailure {
                stage: "btran_output",
            });
        }
        let orig_row = factor
            .row_perm
            .get(step)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        out.set(orig_row, val)?;
    }
    work.fill(factor.dim, 0.0);
    Ok(())
}

fn apply_lower_forward(factor: &Factorization, work: &mut IndexVec<Position, f64>) {
    for (step, col_entries) in factor.lower_cols.iter() {
        let w_k = work.get(step).copied().unwrap_or(0.0);
        if w_k == 0.0 {
            continue;
        }
        for &(i, l_ik) in col_entries {
            if let Some(slot_val) = work.get_mut(i) {
                *slot_val -= l_ik * w_k;
            }
        }
    }
}

fn apply_upper_backward(factor: &Factorization, work: &mut IndexVec<Position, f64>) {
    for &step in factor.order.iter().rev() {
        let raw = work.get(step).copied().unwrap_or(0.0);
        if raw == 0.0 {
            continue;
        }
        let diag_inv = factor.upper_diag_inv.get(step).copied().unwrap_or(0.0);
        let scaled = raw * diag_inv;
        if let Some(slot_val) = work.get_mut(step) {
            *slot_val = scaled;
        }
        if let Some(col_entries) = factor.upper_cols.get(step) {
            for &(i, u_ik) in col_entries {
                if let Some(slot_val) = work.get_mut(i) {
                    *slot_val -= u_ik * scaled;
                }
            }
        }
    }
}

fn apply_upper_transpose_forward(factor: &Factorization, work: &mut IndexVec<Position, f64>) {
    for &step in &factor.order {
        let raw = work.get(step).copied().unwrap_or(0.0);
        if raw == 0.0 {
            continue;
        }
        let diag_inv = factor.upper_diag_inv.get(step).copied().unwrap_or(0.0);
        let scaled = raw * diag_inv;
        if let Some(slot_val) = work.get_mut(step) {
            *slot_val = scaled;
        }
        if let Some(row_entries) = factor.upper_rows.get(step) {
            for &(j, u_kj) in row_entries {
                if let Some(slot_val) = work.get_mut(j) {
                    *slot_val -= u_kj * scaled;
                }
            }
        }
    }
}

fn apply_lower_transpose_backward(factor: &Factorization, work: &mut IndexVec<Position, f64>) {
    for idx in (0..factor.dim).rev() {
        let Ok(step) = crate::slot::key_from_usize::<Position>("factor.steps", idx) else {
            break;
        };
        let Some(col_entries) = factor.lower_cols.get(step) else {
            continue;
        };
        if col_entries.is_empty() {
            continue;
        }
        let mut delta = 0.0_f64;
        for &(i, l_ik) in col_entries {
            let val = work.get(i).copied().unwrap_or(0.0);
            if val != 0.0 {
                delta += l_ik * val;
            }
        }
        if delta != 0.0
            && let Some(slot_val) = work.get_mut(step)
        {
            *slot_val -= delta;
        }
    }
}

fn unpermute_cols(
    factor: &Factorization,
    work: &IndexVec<Position, f64>,
) -> Result<IndexVec<Position, f64>, Error> {
    let mut out: IndexVec<Position, f64> = IndexVec::with_capacity(factor.dim);
    out.fill(factor.dim, 0.0);
    for (step, &orig_col) in factor.col_perm.iter() {
        let val = work.get(step).copied().unwrap_or(0.0);
        if !val.is_finite() {
            return Err(Error::NumericalFailure {
                stage: "ftran_output",
            });
        }
        if let Some(slot_val) = out.get_mut(orig_col) {
            *slot_val = val;
        }
    }
    Ok(out)
}

fn unpermute_rows(
    factor: &Factorization,
    work: &IndexVec<Position, f64>,
) -> Result<IndexVec<Row, f64>, Error> {
    let mut out: IndexVec<Row, f64> = IndexVec::with_capacity(factor.dim);
    out.fill(factor.dim, 0.0);
    for (step, &orig_row) in factor.row_perm.iter() {
        let val = work.get(step).copied().unwrap_or(0.0);
        if !val.is_finite() {
            return Err(Error::NumericalFailure {
                stage: "btran_output",
            });
        }
        if let Some(slot_val) = out.get_mut(orig_row) {
            *slot_val = val;
        }
    }
    Ok(out)
}
