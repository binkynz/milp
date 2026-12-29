//! O(1) monotonic-rank Forrest-Tomlin updates with [`super::peer::PeerMatrix`]-backed upper-core
//! row/column replacements.

use milp_core::index::IndexVec;
use milp_core::sparse::Scattered;
use milp_core::util::{f64_max, u32_to_usize};

pub(super) use super::eta_arena::{CachedSpike, EtaArena, RowEta};
use super::lu::{Factorization, ORDER_TOMBSTONE};
use super::solve::{self, SolveScratch};
use super::solve_sweep::EtaElimScratch;
use crate::engine::types::{Error, LpRow, Position, Stage};

enum SpikeSrc<'a> {
    Live {
        marks: &'a Scattered<Position, f64>,
        work: &'a IndexVec<Position, f64>,
        is_sparse: bool,
    },
    Cached(&'a CachedSpike),
}

struct SpikeView<'a>(SpikeSrc<'a>);

impl SpikeView<'_> {
    fn is_sparse(&self) -> bool {
        match self.0 {
            SpikeSrc::Live { is_sparse, .. } => is_sparse,
            SpikeSrc::Cached(c) => c.is_sparse(),
        }
    }

    fn work(&self) -> &IndexVec<Position, f64> {
        match self.0 {
            SpikeSrc::Live { work, .. } => work,
            SpikeSrc::Cached(c) => c.work(),
        }
    }

    fn touched(&self) -> &[Position] {
        match self.0 {
            SpikeSrc::Live { marks, .. } => marks.touched(),
            SpikeSrc::Cached(c) => c.touched(),
        }
    }

    fn get(&self, slot: Position) -> Result<f64, Error> {
        match self.0 {
            SpikeSrc::Live {
                marks,
                work,
                is_sparse,
            } => {
                if !is_sparse || marks.is_marked(slot) {
                    work.get(slot).copied().ok_or(Error::DimensionMismatch)
                } else {
                    Ok(0.0)
                }
            }
            SpikeSrc::Cached(c) => c.get(slot),
        }
    }

    fn validate_off_diag(&self, skip: Position) -> Result<f64, Error> {
        let mut max_mag = 0.0_f64;
        if self.is_sparse() {
            let work = self.work();
            for &slot in self.touched() {
                if slot == skip {
                    continue;
                }
                let val = work.get(slot).copied().ok_or(Error::DimensionMismatch)?;
                if !val.is_finite() {
                    return Err(Error::NumericalFailure {
                        stage: Stage::Factorization,
                    });
                }
                max_mag = f64_max(max_mag, val.abs());
            }
        } else {
            for (slot, &val) in self.work().iter() {
                if slot == skip {
                    continue;
                }
                if !val.is_finite() {
                    return Err(Error::NumericalFailure {
                        stage: Stage::Factorization,
                    });
                }
                max_mag = f64_max(max_mag, val.abs());
            }
        }
        Ok(max_mag)
    }

    fn for_each_nonzero(
        &self,
        skip: Position,
        zero_tol: f64,
        mut f: impl FnMut(Position, f64) -> Result<(), Error>,
    ) -> Result<(), Error> {
        if self.is_sparse() {
            let work = self.work();
            for &slot in self.touched() {
                if slot == skip {
                    continue;
                }
                let val = work.get(slot).copied().ok_or(Error::DimensionMismatch)?;
                if val.abs().total_cmp(&zero_tol).is_gt() {
                    f(slot, val)?;
                }
            }
        } else {
            for (slot, &val) in self.work().iter() {
                if slot != skip && val.abs().total_cmp(&zero_tol).is_gt() {
                    f(slot, val)?;
                }
            }
        }
        Ok(())
    }
}

/// Performs an O(1) monotonic-rank Forrest-Tomlin update using a cached post-`L`/eta spike
/// vector captured during `ftran_for_pivot`, skipping duplicate extraction and solves.
pub(super) fn push_update_cached(
    factor: &mut Factorization,
    leaving: Position,
    cached: &CachedSpike,
    pivot_tol: f64,
    zero_tol: f64,
    eta_elim: &mut EtaElimScratch,
) -> Result<(), Error> {
    let dim = factor.dim();
    if leaving.index() >= dim || cached.work().len() != dim {
        return Err(Error::DimensionMismatch);
    }
    let view = SpikeView(SpikeSrc::Cached(cached));
    apply_transformed_update(factor, leaving, &view, pivot_tol, zero_tol, eta_elim)
}

/// Performs an O(1) monotonic-rank Forrest-Tomlin update replacing basis column `leaving` with
/// `spike`, mutating `factor` only once the new diagonal pivot passes numerical checks.
pub(super) fn push_update(
    factor: &mut Factorization,
    leaving: Position,
    spike: &Scattered<LpRow, f64>,
    pivot_tol: f64,
    zero_tol: f64,
    scratch: &mut SolveScratch,
) -> Result<(), Error> {
    let dim = factor.dim();
    if u32_to_usize(spike.len()) != dim || leaving.index() >= dim {
        return Err(Error::DimensionMismatch);
    }
    scratch.ensure_dim(dim)?;
    let is_sparse = solve::ftran_lower_and_etas(
        factor,
        spike,
        &mut scratch.marks_pos,
        &mut scratch.work,
        &mut scratch.dfs,
    )?;
    let view = SpikeView(SpikeSrc::Live {
        marks: &scratch.marks_pos,
        work: &scratch.work,
        is_sparse,
    });
    let res = apply_transformed_update(
        factor,
        leaving,
        &view,
        pivot_tol,
        zero_tol,
        &mut scratch.eta_elim,
    );
    if is_sparse {
        for &slot in scratch.marks_pos.touched() {
            if let Some(cell) = scratch.work.get_mut(slot) {
                *cell = 0.0;
            }
        }
    } else {
        scratch.work.fill(dim, 0.0);
    }
    scratch.marks_pos.clear();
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
    for &(source, mult) in eta_elim.entries() {
        new_diag -= mult * f_vec.get(source)?;
    }
    if !new_diag.is_finite() {
        return Err(Error::NumericalFailure {
            stage: Stage::Factorization,
        });
    }
    if new_diag.abs().total_cmp(&pivot_tol).is_lt() {
        return Err(Error::SingularBasis);
    }
    let new_diag_inv = 1.0 / new_diag;
    if !new_diag_inv.is_finite() {
        return Err(Error::NumericalFailure {
            stage: Stage::Factorization,
        });
    }
    let off_diag_max = f_vec.validate_off_diag(slot)?;
    factor.etas.ensure_can_push()?;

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
    let mag = f64_max(new_diag.abs(), off_diag_max);
    if mag.total_cmp(&factor.max_pivot_entry).is_gt() {
        factor.max_pivot_entry = mag;
    }
    factor.etas.push_slice(slot, eta_elim.entries())
}

fn eliminate_leaving_row(
    factor: &Factorization,
    slot: Position,
    zero_tol: f64,
    eta_elim: &mut EtaElimScratch,
) -> Result<(), Error> {
    eta_elim.clear_entries();
    let (row_cols, row_vals) = factor
        .upper
        .mat
        .row_entries(slot)
        .ok_or(Error::DimensionMismatch)?;
    if row_cols.is_empty() {
        return Ok(());
    }

    eta_elim.begin(factor.upper.order.len())?;
    eta_elim.reserve_heap(row_cols.len());

    let res = (|| -> Result<(), Error> {
        for (&col, &val) in row_cols.iter().zip(row_vals) {
            let r = factor
                .upper
                .rank
                .get(col)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            eta_elim.add(r, val)?;
        }
        while let Some((rank_j, val)) = eta_elim.pop_next()? {
            if val == 0.0 {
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
                    stage: Stage::Factorization,
                });
            }
            let row_entries = factor.upper.mat.row_entries(j);
            let row_scale = row_entries.map_or(1.0_f64, |(_, j_vals)| {
                j_vals.iter().fold(1.0_f64, |acc, &v| f64_max(acc, v.abs()))
            });
            if (mult.abs() * row_scale).total_cmp(&zero_tol).is_le() {
                continue;
            }
            eta_elim.push_entry(j, mult);
            if let Some((j_cols, j_vals)) = row_entries {
                for (&k, &u_jk) in j_cols.iter().zip(j_vals) {
                    let rank_k = factor
                        .upper
                        .rank
                        .get(k)
                        .copied()
                        .ok_or(Error::DimensionMismatch)?;
                    eta_elim.add(rank_k, -mult * u_jk)?;
                }
            }
        }
        Ok(())
    })();
    eta_elim.clear();
    if res.is_err() {
        eta_elim.clear_entries();
    }
    res
}

fn replace_upper_slot(
    factor: &mut Factorization,
    slot: Position,
    old_rank: usize,
    f_vec: &SpikeView<'_>,
    zero_tol: f64,
) -> Result<(), Error> {
    let dim = factor.dim();
    while factor.upper.mat.pop_row_entry(slot)?.is_some() {}
    while factor.upper.mat.pop_col_entry(slot)?.is_some() {}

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
        if factor.upper.order.len() > dim.saturating_mul(2).max(64) {
            factor.upper.compact_order()?;
        }
    }

    f_vec.for_each_nonzero(slot, zero_tol, |row, val| {
        let _ = factor.upper.mat.insert(row, slot, val)?;
        Ok(())
    })?;
    factor.upper.mat.compact_if_fragmented()
}
