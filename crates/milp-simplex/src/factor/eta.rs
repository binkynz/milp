//! Forrest-Tomlin row-eta updates preserving the upper-triangular factor `U`
//! in place via cyclic order shifting.

use std::collections::BTreeMap;

use milp_core::index::IndexVec;

use super::{Factorization, solve};
use crate::error::Error;
use crate::slot::{Position, Row};

/// Single elementary row matrix `E = I - e_target * m^T` from a Forrest-Tomlin update.
#[derive(Clone, Debug)]
pub struct RowEta {
    target: Position,
    entries: Vec<(Position, f64)>,
}

impl RowEta {
    /// Returns the pivot slot row modified by this elementary matrix.
    #[must_use]
    pub const fn target(&self) -> Position {
        self.target
    }

    /// Returns the `(source_slot, multiplier)` entries subtracted from `target`.
    #[must_use]
    pub fn entries(&self) -> &[(Position, f64)] {
        &self.entries
    }

    /// Returns the number of nonzero off-diagonal multipliers in this eta.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when this eta performs no row elimination.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Applies `E * w` in place (`w[target] -= sum mult * w[j]`).
    pub fn apply_forward(&self, work: &mut IndexVec<Position, f64>) {
        let mut delta = 0.0_f64;
        for &(source, mult) in &self.entries {
            if let Some(&val) = work.get(source)
                && val != 0.0
            {
                delta += mult * val;
            }
        }
        if delta != 0.0
            && let Some(target_slot) = work.get_mut(self.target)
        {
            *target_slot -= delta;
        }
    }

    /// Applies `E^T * w` in place (`w[j] -= mult * w[target]`).
    pub fn apply_transpose(&self, work: &mut IndexVec<Position, f64>) {
        let target_val = work.get(self.target).copied().unwrap_or(0.0);
        if target_val == 0.0 {
            return;
        }
        for &(source, mult) in &self.entries {
            if let Some(slot_val) = work.get_mut(source) {
                *slot_val -= mult * target_val;
            }
        }
    }
}

pub(super) fn update(
    factor: &mut Factorization,
    leaving: Position,
    spike: &IndexVec<Row, f64>,
    pivot_tol: f64,
    zero_tol: f64,
) -> Result<(), Error> {
    if spike.len() != factor.dim || leaving.index() >= factor.dim {
        return Err(Error::DimensionMismatch);
    }

    let slot = factor
        .inv_col_perm
        .get(leaving)
        .copied()
        .ok_or(Error::DimensionMismatch)?;
    let old_rank = factor
        .rank
        .get(slot)
        .copied()
        .ok_or(Error::DimensionMismatch)?;

    // Compute f = E_t ... E_1 L^-1 P * spike.
    let f_vec = solve::ftran_lower_and_etas(factor, spike)?;

    // Eliminate off-diagonal entries of row `slot` in ascending rank order.
    let eta_entries = eliminate_leaving_row(factor, slot, zero_tol)?;

    // Compute updated diagonal entry for column `slot`.
    let mut new_diag = f_vec.get(slot).copied().unwrap_or(0.0);
    for &(source, mult) in &eta_entries {
        let val = f_vec.get(source).copied().unwrap_or(0.0);
        new_diag -= mult * val;
    }
    if !new_diag.is_finite() {
        return Err(Error::NumericalFailure {
            stage: "forrest_tomlin_pivot",
        });
    }
    if new_diag.abs().total_cmp(&pivot_tol).is_lt() {
        return Err(Error::SingularBasis {
            rank: factor.dim.saturating_sub(1),
            dim: factor.dim,
        });
    }
    let new_diag_inv = 1.0 / new_diag;
    if !new_diag_inv.is_finite() {
        return Err(Error::NumericalFailure {
            stage: "forrest_tomlin_pivot",
        });
    }

    // Validate capacity, slots, and off-diagonal `f_vec` finiteness before mutating `factor`.
    let next_eta_count = factor
        .eta_count
        .checked_add(1)
        .ok_or(Error::CapacityExceeded {
            kind: "factor.etas",
            count: factor.etas.len().saturating_add(1),
            max: u32::MAX,
        })?;
    for (row, &val) in f_vec.iter() {
        if row != slot && !val.is_finite() {
            return Err(Error::NumericalFailure {
                stage: "forrest_tomlin_spike",
            });
        }
    }
    if factor.upper_cols.get(slot).is_none()
        || factor.upper_diag.get(slot).is_none()
        || factor.upper_diag_inv.get(slot).is_none()
    {
        return Err(Error::DimensionMismatch);
    }

    // Update U structurally: remove old row/col `slot`, shift `slot` to end, insert `f_vec`.
    replace_upper_slot(factor, slot, old_rank, &f_vec, zero_tol)?;

    *factor
        .upper_diag
        .get_mut(slot)
        .ok_or(Error::DimensionMismatch)? = new_diag;
    *factor
        .upper_diag_inv
        .get_mut(slot)
        .ok_or(Error::DimensionMismatch)? = new_diag_inv;
    let mag = new_diag.abs();
    if mag.total_cmp(&factor.max_pivot_entry).is_gt() {
        factor.max_pivot_entry = mag;
    }

    factor.eta_count = next_eta_count;
    factor.eta_nnz = factor.eta_nnz.saturating_add(eta_entries.len());
    factor.etas.push(RowEta {
        target: slot,
        entries: eta_entries,
    });
    Ok(())
}

fn eliminate_leaving_row(
    factor: &Factorization,
    slot: Position,
    zero_tol: f64,
) -> Result<Vec<(Position, f64)>, Error> {
    let mut work: BTreeMap<usize, f64> = BTreeMap::new();
    let row_entries = factor
        .upper_rows
        .get(slot)
        .ok_or(Error::DimensionMismatch)?;
    for &(col, val) in row_entries {
        let r = factor
            .rank
            .get(col)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        let entry = work.entry(r).or_insert(0.0);
        *entry += val;
    }

    let mut eta_entries: Vec<(Position, f64)> = Vec::new();
    while let Some((rank_j, val)) = work.pop_first() {
        if val.abs().total_cmp(&zero_tol).is_le() {
            continue;
        }
        let j = factor
            .order
            .get(rank_j)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        let diag_inv = factor
            .upper_diag_inv
            .get(j)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        let mult = val * diag_inv;
        if !mult.is_finite() {
            return Err(Error::NumericalFailure {
                stage: "forrest_tomlin_eta",
            });
        }
        if mult.abs().total_cmp(&zero_tol).is_le() {
            continue;
        }
        eta_entries.push((j, mult));

        if let Some(j_row) = factor.upper_rows.get(j) {
            for &(k, u_jk) in j_row {
                let rank_k = factor
                    .rank
                    .get(k)
                    .copied()
                    .ok_or(Error::DimensionMismatch)?;
                let entry = work.entry(rank_k).or_insert(0.0);
                *entry -= mult * u_jk;
            }
        }
    }
    Ok(eta_entries)
}

fn replace_upper_slot(
    factor: &mut Factorization,
    slot: Position,
    old_rank: usize,
    f_vec: &IndexVec<Position, f64>,
    zero_tol: f64,
) -> Result<(), Error> {
    // Remove old row `slot` entries from peer columns.
    let old_row = factor
        .upper_rows
        .get_mut(slot)
        .map(std::mem::take)
        .ok_or(Error::DimensionMismatch)?;
    factor.upper_nnz = factor.upper_nnz.saturating_sub(old_row.len());
    for (col, _) in old_row {
        if let Some(u_col) = factor.upper_cols.get_mut(col) {
            u_col.retain(|&(r, _)| r != slot);
        }
    }

    // Remove old column `slot` entries from peer rows.
    let old_col = factor
        .upper_cols
        .get_mut(slot)
        .map(std::mem::take)
        .ok_or(Error::DimensionMismatch)?;
    factor.upper_nnz = factor.upper_nnz.saturating_sub(old_col.len());
    for (row, _) in old_col {
        if let Some(u_row) = factor.upper_rows.get_mut(row) {
            u_row.retain(|&(c, _)| c != slot);
        }
    }

    // Shift `slot` to the end of the triangular order.
    let last_rank = factor.dim.saturating_sub(1);
    if old_rank < last_rank {
        if let Some(tail) = factor.order.get_mut(old_rank..factor.dim) {
            tail.rotate_left(1);
        }
        if let Some(moved) = factor.order.get(old_rank..last_rank) {
            for (offset, &pos) in moved.iter().enumerate() {
                if let Some(r_slot) = factor.rank.get_mut(pos) {
                    *r_slot = old_rank.saturating_add(offset);
                }
            }
        }
        if let Some(r_slot) = factor.rank.get_mut(slot) {
            *r_slot = last_rank;
        }
    }

    // Insert new strictly-upper column `slot` entries from `f_vec` (all `row != slot` have rank < last_rank).
    let mut new_col: Vec<(Position, f64)> = Vec::new();
    for (row, &val) in f_vec.iter() {
        if row == slot || val.abs().total_cmp(&zero_tol).is_le() {
            continue;
        }
        new_col.push((row, val));
        if let Some(u_row) = factor.upper_rows.get_mut(row) {
            u_row.push((slot, val));
        }
    }
    factor.upper_nnz = factor.upper_nnz.saturating_add(new_col.len());
    if let Some(col_slot) = factor.upper_cols.get_mut(slot) {
        *col_slot = new_col;
    }
    Ok(())
}
