//! Forrest-Tomlin row-eta updates preserving the upper-triangular factor `U`
//! in place via cyclic order shifting.

use std::cmp::Reverse;

use milp_core::index::IndexVec;
use milp_core::sparse::Scattered;
use milp_core::util::u32_to_usize;

use super::solve::SolveScratch;
use super::{Factorization, solve};
use crate::error::Error;
use crate::slot::{Position, Row};
use crate::vector::Table;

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
        let Some(&target_val) = work.get(self.target) else {
            return;
        };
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

/// View over the transformed spike `f = E_t ... E_1 L^-1 P * spike`, either sparse or dense.
enum TransformedSpike<'a> {
    Sparse {
        marks: &'a Scattered<Position>,
        work: &'a IndexVec<Position, f64>,
    },
    Dense(&'a IndexVec<Position, f64>),
}

impl TransformedSpike<'_> {
    fn get(&self, slot: Position) -> Result<f64, Error> {
        match self {
            TransformedSpike::Sparse { marks, work } => {
                if marks.is_marked(slot) {
                    work.at(slot)
                } else {
                    Ok(0.0)
                }
            }
            TransformedSpike::Dense(vec) => vec.at(slot),
        }
    }

    fn validate_off_diag(&self, skip: Position) -> Result<(), Error> {
        match self {
            TransformedSpike::Sparse { marks, work } => {
                for &slot in marks.touched() {
                    if slot != skip && !work.at(slot)?.is_finite() {
                        return Err(Error::NumericalFailure {
                            stage: "forrest_tomlin_spike",
                        });
                    }
                }
            }
            TransformedSpike::Dense(vec) => {
                for (slot, &val) in vec.iter() {
                    if slot != skip && !val.is_finite() {
                        return Err(Error::NumericalFailure {
                            stage: "forrest_tomlin_spike",
                        });
                    }
                }
            }
        }
        Ok(())
    }

    fn for_each_nonzero(
        &self,
        skip: Position,
        zero_tol: f64,
        mut f: impl FnMut(Position, f64) -> Result<(), Error>,
    ) -> Result<(), Error> {
        match self {
            TransformedSpike::Sparse { marks, work } => {
                for &slot in marks.touched() {
                    if slot == skip {
                        continue;
                    }
                    let val = work.at(slot)?;
                    if val.abs().total_cmp(&zero_tol).is_gt() {
                        f(slot, val)?;
                    }
                }
            }
            TransformedSpike::Dense(vec) => {
                for (slot, &val) in vec.iter() {
                    if slot != skip && val.abs().total_cmp(&zero_tol).is_gt() {
                        f(slot, val)?;
                    }
                }
            }
        }
        Ok(())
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
    let f_vec = solve::ftran_lower_and_etas(factor, spike)?;
    let mut scratch = SolveScratch::default();
    apply_transformed_update(
        factor,
        leaving,
        &TransformedSpike::Dense(&f_vec),
        pivot_tol,
        zero_tol,
        &mut scratch,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "borrows caller's reusable sparse solve workspace to avoid per-pivot allocations"
)]
pub(super) fn update_sparse(
    factor: &mut Factorization,
    leaving: Position,
    spike: &Scattered<Row>,
    pivot_tol: f64,
    zero_tol: f64,
    marks: &mut Scattered<Position>,
    work: &mut IndexVec<Position, f64>,
    scratch: &mut SolveScratch,
) -> Result<(), Error> {
    if u32_to_usize(spike.len()) != factor.dim || leaving.index() >= factor.dim {
        return Err(Error::DimensionMismatch);
    }
    let is_sparse = solve::ftran_lower_and_etas_sparse(factor, spike, marks, work, scratch)?;
    let view = if is_sparse {
        TransformedSpike::Sparse { marks, work }
    } else {
        TransformedSpike::Dense(work)
    };
    let res = apply_transformed_update(factor, leaving, &view, pivot_tol, zero_tol, scratch);
    if is_sparse {
        for &slot in marks.touched() {
            *work.at_mut(slot)? = 0.0;
        }
    } else {
        work.fill(factor.dim, 0.0);
    }
    marks.clear();
    res
}

fn apply_transformed_update(
    factor: &mut Factorization,
    leaving: Position,
    f_vec: &TransformedSpike<'_>,
    pivot_tol: f64,
    zero_tol: f64,
    scratch: &mut SolveScratch,
) -> Result<(), Error> {
    let slot = factor.inv_col_perm.at(leaving)?;
    let old_rank = factor.rank.at(slot)?;

    // Eliminate off-diagonal entries of row `slot` in ascending rank order.
    let eta_entries = eliminate_leaving_row(factor, slot, zero_tol, scratch)?;

    // Compute updated diagonal entry for column `slot`.
    let mut new_diag = f_vec.get(slot)?;
    for &(source, mult) in &eta_entries {
        new_diag -= mult * f_vec.get(source)?;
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
    f_vec.validate_off_diag(slot)?;
    if factor.upper_cols.get(slot).is_none()
        || factor.upper_diag.get(slot).is_none()
        || factor.upper_diag_inv.get(slot).is_none()
    {
        return Err(Error::DimensionMismatch);
    }

    // Update U structurally: remove old row/col `slot`, shift `slot` to end, insert `f_vec`.
    replace_upper_slot(factor, slot, old_rank, f_vec, zero_tol)?;

    *factor.upper_diag.at_mut(slot)? = new_diag;
    *factor.upper_diag_inv.at_mut(slot)? = new_diag_inv;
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

/// Eliminates off-diagonal entries of row `slot` in ascending rank order using a
/// reusable min-heap and generation-stamped accumulator (`O(touched log touched)`).
fn eliminate_leaving_row(
    factor: &Factorization,
    slot: Position,
    zero_tol: f64,
    scratch: &mut SolveScratch,
) -> Result<Vec<(Position, f64)>, Error> {
    let row_entries = factor
        .upper_rows
        .get(slot)
        .ok_or(Error::DimensionMismatch)?;
    if row_entries.is_empty() {
        return Ok(Vec::new());
    }

    let stamp = scratch.begin_eta_elim(factor.dim);
    scratch.eta_heap.reserve(row_entries.len());

    let result = (|| -> Result<Vec<(Position, f64)>, Error> {
        for &(col, val) in row_entries {
            let r = factor.rank.at(col)?;
            if let Some(acc) = scratch.eta_work.get_mut(r) {
                *acc += val;
            }
            if let Some(flag) = scratch.eta_stamp.get_mut(r)
                && *flag != stamp
            {
                *flag = stamp;
                scratch.eta_heap.push(Reverse(r));
            }
        }

        let mut eta_entries: Vec<(Position, f64)> = Vec::new();
        while let Some(Reverse(rank_j)) = scratch.eta_heap.pop() {
            let val = scratch
                .eta_work
                .get(rank_j)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            if let Some(acc) = scratch.eta_work.get_mut(rank_j) {
                *acc = 0.0;
            }
            if val.abs().total_cmp(&zero_tol).is_le() {
                continue;
            }
            let j = factor
                .order
                .get(rank_j)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            let mult = val * factor.upper_diag_inv.at(j)?;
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
                    let rank_k = factor.rank.at(k)?;
                    if let Some(acc) = scratch.eta_work.get_mut(rank_k) {
                        *acc -= mult * u_jk;
                    }
                    if let Some(flag) = scratch.eta_stamp.get_mut(rank_k)
                        && *flag != stamp
                    {
                        *flag = stamp;
                        scratch.eta_heap.push(Reverse(rank_k));
                    }
                }
            }
        }
        Ok(eta_entries)
    })();
    if result.is_err() {
        scratch.clear_eta_heap();
    }
    result
}

fn replace_upper_slot(
    factor: &mut Factorization,
    slot: Position,
    old_rank: usize,
    f_vec: &TransformedSpike<'_>,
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
        if let Some(u_col) = factor.upper_cols.get_mut(col)
            && let Some(idx) = u_col.iter().position(|&(k, _)| k == slot)
        {
            let _ = u_col.swap_remove(idx);
        }
    }

    // Remove old column `slot` entries from peer rows, retaining its allocation for `new_col`.
    let mut new_col = factor
        .upper_cols
        .get_mut(slot)
        .map(std::mem::take)
        .ok_or(Error::DimensionMismatch)?;
    factor.upper_nnz = factor.upper_nnz.saturating_sub(new_col.len());
    for &(row, _) in &new_col {
        if let Some(u_row) = factor.upper_rows.get_mut(row)
            && let Some(idx) = u_row.iter().position(|&(k, _)| k == slot)
        {
            let _ = u_row.swap_remove(idx);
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
    new_col.clear();
    f_vec.for_each_nonzero(slot, zero_tol, |row, val| {
        new_col.push((row, val));
        if let Some(u_row) = factor.upper_rows.get_mut(row) {
            u_row.push((slot, val));
        }
        Ok(())
    })?;
    factor.upper_nnz = factor.upper_nnz.saturating_add(new_col.len());
    if let Some(col_slot) = factor.upper_cols.get_mut(slot) {
        *col_slot = new_col;
    }
    Ok(())
}
