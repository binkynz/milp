//! Forrest-Tomlin row-eta updates preserving the upper-triangular factor `U`
//! in place via cyclic order shifting.

use std::cmp::Reverse;

use milp_core::index::IndexVec;
use milp_core::sparse::Scattered;
use milp_core::util::u32_to_usize;

use super::solve::EtaElimScratch;
use super::{EtaLog, Factorization, UpdateScratch, solve};
use crate::error::{Error, Stage};
use crate::slot::{LpRow, Position};

/// Single elementary row matrix `E = I - e_target * m^T` from a Forrest-Tomlin update.
#[derive(Clone, Debug)]
pub(crate) struct RowEta {
    target: Position,
    entries: Vec<(Position, f64)>,
}

impl RowEta {
    /// Returns the pivot slot row modified by this elementary matrix.
    #[must_use]
    pub(crate) const fn target(&self) -> Position {
        self.target
    }

    /// Returns the `(source_slot, multiplier)` entries subtracted from `target`.
    #[must_use]
    pub(crate) fn entries(&self) -> &[(Position, f64)] {
        &self.entries
    }

    /// Applies `E * w` in place (`w[target] -= sum mult * w[j]`).
    pub(crate) fn apply_forward(&self, work: &mut IndexVec<Position, f64>) {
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
    pub(crate) fn apply_transpose(&self, work: &mut IndexVec<Position, f64>) {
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

/// Sparse-or-swept view over `f = E_t ... E_1 L^-1 P * spike`.
struct SpikeView<'a> {
    marks: &'a Scattered<Position>,
    work: &'a IndexVec<Position, f64>,
    is_sparse: bool,
}

impl SpikeView<'_> {
    fn get(&self, slot: Position) -> Result<f64, Error> {
        if !self.is_sparse || self.marks.is_marked(slot) {
            self.work.get(slot).copied().ok_or(Error::DimensionMismatch)
        } else {
            Ok(0.0)
        }
    }

    fn validate_off_diag(&self, skip: Position) -> Result<(), Error> {
        if self.is_sparse {
            for &slot in self.marks.touched() {
                if slot != skip
                    && !self
                        .work
                        .get(slot)
                        .copied()
                        .ok_or(Error::DimensionMismatch)?
                        .is_finite()
                {
                    return Err(Error::NumericalFailure {
                        stage: Stage::ForrestTomlinSpike,
                    });
                }
            }
        } else {
            for (slot, &val) in self.work.iter() {
                if slot != skip && !val.is_finite() {
                    return Err(Error::NumericalFailure {
                        stage: Stage::ForrestTomlinSpike,
                    });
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
        if self.is_sparse {
            for &slot in self.marks.touched() {
                if slot == skip {
                    continue;
                }
                let val = self
                    .work
                    .get(slot)
                    .copied()
                    .ok_or(Error::DimensionMismatch)?;
                if val.abs().total_cmp(&zero_tol).is_gt() {
                    f(slot, val)?;
                }
            }
        } else {
            for (slot, &val) in self.work.iter() {
                if slot != skip && val.abs().total_cmp(&zero_tol).is_gt() {
                    f(slot, val)?;
                }
            }
        }
        Ok(())
    }
}

pub(super) fn update_sparse(
    factor: &mut Factorization,
    leaving: Position,
    spike: &Scattered<LpRow>,
    pivot_tol: f64,
    zero_tol: f64,
    scratch: UpdateScratch<'_>,
) -> Result<(), Error> {
    let dim = factor.dim();
    if u32_to_usize(spike.len()) != dim || leaving.index() >= dim {
        return Err(Error::DimensionMismatch);
    }
    let UpdateScratch {
        factor: scratch,
        work,
    } = scratch;
    let is_sparse = solve::ftran_lower_and_etas_sparse(
        factor,
        spike,
        &mut scratch.marks,
        work,
        &mut scratch.dfs,
    )?;
    let view = SpikeView {
        marks: &scratch.marks,
        work,
        is_sparse,
    };
    let res = apply_transformed_update(
        factor,
        leaving,
        &view,
        pivot_tol,
        zero_tol,
        &mut scratch.eta_elim,
    );
    if is_sparse {
        for &slot in scratch.marks.touched() {
            *work.get_mut(slot).ok_or(Error::DimensionMismatch)? = 0.0;
        }
    } else {
        work.fill(dim, 0.0);
    }
    scratch.marks.clear();
    res
}

fn apply_transformed_update(
    factor: &mut Factorization,
    leaving: Position,
    f_vec: &SpikeView<'_>,
    pivot_tol: f64,
    zero_tol: f64,
    eta_elim: &mut EtaElimScratch,
) -> Result<(), Error> {
    let dim = factor.dim();
    let slot = factor
        .col_perm
        .inv
        .get(leaving)
        .copied()
        .ok_or(Error::DimensionMismatch)?;
    let old_rank = factor
        .upper
        .rank
        .get(slot)
        .copied()
        .ok_or(Error::DimensionMismatch)?;

    let eta_entries = eliminate_leaving_row(factor, slot, zero_tol, eta_elim)?;

    let mut new_diag = f_vec.get(slot)?;
    for &(source, mult) in &eta_entries {
        new_diag -= mult * f_vec.get(source)?;
    }
    if !new_diag.is_finite() {
        return Err(Error::NumericalFailure {
            stage: Stage::ForrestTomlinPivot,
        });
    }
    if new_diag.abs().total_cmp(&pivot_tol).is_lt() {
        return Err(Error::SingularBasis {
            rank: dim.saturating_sub(1),
            dim,
        });
    }
    let new_diag_inv = 1.0 / new_diag;
    if !new_diag_inv.is_finite() {
        return Err(Error::NumericalFailure {
            stage: Stage::ForrestTomlinPivot,
        });
    }

    let _ = EtaLog::check_capacity(factor.etas.len().saturating_add(1))?;
    f_vec.validate_off_diag(slot)?;
    if factor.upper.cols.get(slot).is_none()
        || factor.upper.diag.get(slot).is_none()
        || factor.upper.diag_inv.get(slot).is_none()
    {
        return Err(Error::DimensionMismatch);
    }

    replace_upper_slot(factor, slot, old_rank, f_vec, zero_tol)?;

    *factor
        .upper
        .diag
        .get_mut(slot)
        .ok_or(Error::DimensionMismatch)? = new_diag;
    *factor
        .upper
        .diag_inv
        .get_mut(slot)
        .ok_or(Error::DimensionMismatch)? = new_diag_inv;
    let mag = new_diag.abs();
    if mag.total_cmp(&factor.growth.max_pivot_entry).is_gt() {
        factor.growth.max_pivot_entry = mag;
    }

    factor.etas.push(RowEta {
        target: slot,
        entries: eta_entries,
    })
}

fn eliminate_leaving_row(
    factor: &Factorization,
    slot: Position,
    zero_tol: f64,
    eta_elim: &mut EtaElimScratch,
) -> Result<Vec<(Position, f64)>, Error> {
    let row_entries = factor
        .upper
        .rows
        .get(slot)
        .ok_or(Error::DimensionMismatch)?;
    if row_entries.is_empty() {
        return Ok(Vec::new());
    }

    let stamp = eta_elim.begin(factor.dim());
    eta_elim.heap.reserve(row_entries.len());

    let result = (|| -> Result<Vec<(Position, f64)>, Error> {
        for &(col, val) in row_entries {
            let r = factor
                .upper
                .rank
                .get(col)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            if let Some(acc) = eta_elim.work.get_mut(r) {
                *acc += val;
            }
            if let Some(flag) = eta_elim.stamp.get_mut(r)
                && *flag != stamp
            {
                *flag = stamp;
                eta_elim.heap.push(Reverse(r));
            }
        }

        let mut eta_entries: Vec<(Position, f64)> = Vec::new();
        while let Some(Reverse(rank_j)) = eta_elim.heap.pop() {
            let val = eta_elim
                .work
                .get(rank_j)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            if let Some(acc) = eta_elim.work.get_mut(rank_j) {
                *acc = 0.0;
            }
            if val.abs().total_cmp(&zero_tol).is_le() {
                continue;
            }
            let j = factor
                .upper
                .order
                .get(rank_j)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            let mult = val
                * factor
                    .upper
                    .diag_inv
                    .get(j)
                    .copied()
                    .ok_or(Error::DimensionMismatch)?;
            if !mult.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: Stage::ForrestTomlinEta,
                });
            }
            if mult.abs().total_cmp(&zero_tol).is_le() {
                continue;
            }
            eta_entries.push((j, mult));

            if let Some(j_row) = factor.upper.rows.get(j) {
                for &(k, u_jk) in j_row {
                    let rank_k = factor
                        .upper
                        .rank
                        .get(k)
                        .copied()
                        .ok_or(Error::DimensionMismatch)?;
                    if let Some(acc) = eta_elim.work.get_mut(rank_k) {
                        *acc -= mult * u_jk;
                    }
                    if let Some(flag) = eta_elim.stamp.get_mut(rank_k)
                        && *flag != stamp
                    {
                        *flag = stamp;
                        eta_elim.heap.push(Reverse(rank_k));
                    }
                }
            }
        }
        Ok(eta_entries)
    })();
    if result.is_err() {
        eta_elim.clear_heap();
    }
    result
}

fn replace_upper_slot(
    factor: &mut Factorization,
    slot: Position,
    old_rank: usize,
    f_vec: &SpikeView<'_>,
    zero_tol: f64,
) -> Result<(), Error> {
    let dim = factor.dim();
    let old_row = factor
        .upper
        .rows
        .get_mut(slot)
        .map(std::mem::take)
        .ok_or(Error::DimensionMismatch)?;
    factor.upper.nnz = factor.upper.nnz.saturating_sub(old_row.len());
    for (col, _) in old_row {
        if let Some(u_col) = factor.upper.cols.get_mut(col)
            && let Some(idx) = u_col.iter().position(|&(k, _)| k == slot)
        {
            let _ = u_col.swap_remove(idx);
        }
    }

    let mut new_col = factor
        .upper
        .cols
        .get_mut(slot)
        .map(std::mem::take)
        .ok_or(Error::DimensionMismatch)?;
    factor.upper.nnz = factor.upper.nnz.saturating_sub(new_col.len());
    for &(row, _) in &new_col {
        if let Some(u_row) = factor.upper.rows.get_mut(row)
            && let Some(idx) = u_row.iter().position(|&(k, _)| k == slot)
        {
            let _ = u_row.swap_remove(idx);
        }
    }

    let last_rank = dim.saturating_sub(1);
    if old_rank < last_rank {
        if let Some(tail) = factor.upper.order.get_mut(old_rank..dim) {
            tail.rotate_left(1);
        }
        if let Some(moved) = factor.upper.order.get(old_rank..last_rank) {
            for (offset, &pos) in moved.iter().enumerate() {
                if let Some(r_slot) = factor.upper.rank.get_mut(pos) {
                    *r_slot = old_rank.saturating_add(offset);
                }
            }
        }
        if let Some(r_slot) = factor.upper.rank.get_mut(slot) {
            *r_slot = last_rank;
        }
    }

    new_col.clear();
    f_vec.for_each_nonzero(slot, zero_tol, |row, val| {
        new_col.push((row, val));
        if let Some(u_row) = factor.upper.rows.get_mut(row) {
            u_row.push((slot, val));
        }
        Ok(())
    })?;
    factor.upper.nnz = factor.upper.nnz.saturating_add(new_col.len());
    if let Some(col_slot) = factor.upper.cols.get_mut(slot) {
        *col_slot = new_col;
    }
    Ok(())
}
