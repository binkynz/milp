//! O(1) Forrest-Tomlin row-eta updates preserving the upper-triangular factor `U`
//! via monotonic-rank append with tombstones and peer-indexed swap-remove.

use std::cmp::Reverse;

use milp_core::index::IndexVec;
use milp_core::sparse::Scattered;
use milp_core::util::u32_to_usize;

use super::arena::EtaArena;
use super::solve::EtaElimScratch;
use super::{Factorization, ORDER_TOMBSTONE, UpdateScratch, solve};
use crate::error::{Error, Stage};
use crate::slot::{LpRow, Position};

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

    eliminate_leaving_row(factor, slot, zero_tol, eta_elim)?;

    let mut new_diag = f_vec.get(slot)?;
    for &(source, mult) in &eta_elim.entries {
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

    let _ = EtaArena::check_capacity(factor.etas.len().saturating_add(1))?;
    f_vec.validate_off_diag(slot)?;
    if factor.upper.diag.get(slot).is_none() || factor.upper.diag_inv.get(slot).is_none() {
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

    factor.etas.push_slice(slot, &eta_elim.entries)
}

fn eliminate_leaving_row(
    factor: &Factorization,
    slot: Position,
    zero_tol: f64,
    eta_elim: &mut EtaElimScratch,
) -> Result<(), Error> {
    eta_elim.entries.clear();
    let (row_cols, row_vals) = factor
        .upper
        .rows
        .slot(slot)
        .ok_or(Error::DimensionMismatch)?;
    if row_cols.is_empty() {
        return Ok(());
    }

    let stamp = eta_elim.begin(factor.upper.order.len());
    eta_elim.heap.reserve(row_cols.len());

    let result = (|| -> Result<(), Error> {
        for (&col, &val) in row_cols.iter().zip(row_vals) {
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
            if j == ORDER_TOMBSTONE {
                continue;
            }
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
            eta_elim.entries.push((j, mult));

            if let Some((j_cols, j_vals)) = factor.upper.rows.slot(j) {
                for (&k, &u_jk) in j_cols.iter().zip(j_vals) {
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
        Ok(())
    })();
    if result.is_err() {
        eta_elim.clear_heap();
        eta_elim.entries.clear();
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
    while let Some((col, _, c_off)) = factor.upper.rows.pop_last(slot)? {
        let (_, _, _, moved) = factor.upper.cols.swap_remove_at(col, c_off)?;
        if let Some((moved_row, moved_peer)) = moved {
            factor.upper.rows.set_peer(moved_row, moved_peer, c_off)?;
        }
    }
    while let Some((row, _, r_off)) = factor.upper.cols.pop_last(slot)? {
        let (_, _, _, moved) = factor.upper.rows.swap_remove_at(row, r_off)?;
        if let Some((moved_col, moved_peer)) = moved {
            factor.upper.cols.set_peer(moved_col, moved_peer, r_off)?;
        }
    }

    let order_len = factor.upper.order.len();
    if old_rank < order_len.saturating_sub(1) {
        *factor
            .upper
            .order
            .get_mut(old_rank)
            .ok_or(Error::DimensionMismatch)? = ORDER_TOMBSTONE;
        factor.upper.order.push(slot);
        *factor
            .upper
            .rank
            .get_mut(slot)
            .ok_or(Error::DimensionMismatch)? = order_len;
        let compact_limit = dim.saturating_mul(2).max(64);
        if factor.upper.order.len() > compact_limit {
            factor.upper.compact_order()?;
        }
    }

    f_vec.for_each_nonzero(slot, zero_tol, |row, val| {
        let c_off = factor.upper.cols.push(slot, row, val, 0)?;
        let r_off = factor.upper.rows.push(row, slot, val, c_off)?;
        factor.upper.cols.set_peer(slot, c_off, r_off)?;
        Ok(())
    })?;
    factor.upper.rows.compact_if_fragmented()?;
    factor.upper.cols.compact_if_fragmented()
}
