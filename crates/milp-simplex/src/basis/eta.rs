//! O(1) monotonic-rank Forrest-Tomlin updates with [`super::peer::PeerMatrix`]-backed upper-core
//! row/column replacements.

mod arena;

use milp_core::coord::LpRow;
use milp_core::index::IndexVec;
use milp_core::sparse::Scattered;
use milp_core::util::{f64_max, u32_to_usize};

pub(super) use self::arena::{CachedSpike, EtaArena, RowEta};
use super::lu::{Factorization, ORDER_TOMBSTONE};
use super::solve::{EtaElimScratch, SolveScratch};
use crate::error::{Error, Stage};
use crate::lp::Position;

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

impl Factorization {
    /// Performs an O(1) monotonic-rank Forrest-Tomlin update using a cached post-`L`/eta spike
    /// vector captured during `ftran_for_pivot`, skipping duplicate extraction and solves.
    pub(crate) fn push_update_cached(
        &mut self,
        leaving: Position,
        cached: &CachedSpike,
        pivot_tol: f64,
        zero_tol: f64,
        eta_elim: &mut EtaElimScratch,
    ) -> Result<(), Error> {
        let dim = self.dim();
        if leaving.index() >= dim || cached.work().len() != dim {
            return Err(Error::DimensionMismatch);
        }
        let view = SpikeView(SpikeSrc::Cached(cached));
        self.apply_transformed_update(leaving, &view, pivot_tol, zero_tol, eta_elim)
    }

    /// Performs an O(1) monotonic-rank Forrest-Tomlin update replacing basis column `leaving` with
    /// `spike`, mutating `self` only once the new diagonal pivot passes numerical checks.
    pub(crate) fn push_update(
        &mut self,
        leaving: Position,
        spike: &Scattered<LpRow, f64>,
        pivot_tol: f64,
        zero_tol: f64,
        scratch: &mut SolveScratch,
    ) -> Result<(), Error> {
        let dim = self.dim();
        if u32_to_usize(spike.len()) != dim || leaving.index() >= dim {
            return Err(Error::DimensionMismatch);
        }
        scratch.ensure_dim(dim)?;
        let is_sparse = self.ftran_lower_and_etas(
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
        let res = self.apply_transformed_update(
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
        &mut self,
        leaving: Position,
        f_vec: &SpikeView<'_>,
        pivot_tol: f64,
        zero_tol: f64,
        eta_elim: &mut EtaElimScratch,
    ) -> Result<(), Error> {
        let slot = self
            .core
            .col_perm
            .inv
            .get(leaving)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        let old_rank = self
            .upper
            .rank
            .get(slot)
            .copied()
            .ok_or(Error::DimensionMismatch)?;

        self.eliminate_leaving_row(slot, zero_tol, eta_elim)?;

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
        self.etas.ensure_can_push()?;

        self.replace_upper_slot(slot, old_rank, f_vec, zero_tol)?;
        *self
            .upper
            .diag
            .get_mut(slot)
            .ok_or(Error::DimensionMismatch)? = new_diag;
        *self
            .upper
            .diag_inv
            .get_mut(slot)
            .ok_or(Error::DimensionMismatch)? = new_diag_inv;
        let mag = f64_max(new_diag.abs(), off_diag_max);
        if mag.total_cmp(&self.max_pivot_entry).is_gt() {
            self.max_pivot_entry = mag;
        }
        self.etas.push_slice(slot, eta_elim.entries())
    }

    fn eliminate_leaving_row(
        &self,
        slot: Position,
        zero_tol: f64,
        eta_elim: &mut EtaElimScratch,
    ) -> Result<(), Error> {
        eta_elim.clear_entries();
        let (row_cols, row_vals) = self
            .upper
            .mat
            .row_entries(slot)
            .ok_or(Error::DimensionMismatch)?;
        if row_cols.is_empty() {
            return Ok(());
        }

        eta_elim.begin(self.upper.order.len())?;
        eta_elim.reserve_heap(row_cols.len());

        let res = (|| -> Result<(), Error> {
            for (&col, &val) in row_cols.iter().zip(row_vals) {
                let r = self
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
                let j = self
                    .upper
                    .order
                    .get(rank_j)
                    .copied()
                    .ok_or(Error::DimensionMismatch)?;
                if j == ORDER_TOMBSTONE {
                    continue;
                }
                let mult = val
                    * self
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
                let row_entries = self.upper.mat.row_entries(j);
                let row_scale = row_entries.map_or(1.0_f64, |(_, j_vals)| {
                    j_vals.iter().fold(1.0_f64, |acc, &v| f64_max(acc, v.abs()))
                });
                if (mult.abs() * row_scale).total_cmp(&zero_tol).is_le() {
                    continue;
                }
                eta_elim.push_entry(j, mult);
                if let Some((j_cols, j_vals)) = row_entries {
                    for (&k, &u_jk) in j_cols.iter().zip(j_vals) {
                        let rank_k = self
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
        &mut self,
        slot: Position,
        old_rank: usize,
        f_vec: &SpikeView<'_>,
        zero_tol: f64,
    ) -> Result<(), Error> {
        let dim = self.dim();
        while self.upper.mat.pop_row_entry(slot)?.is_some() {}
        while self.upper.mat.pop_col_entry(slot)?.is_some() {}

        let order_len = self.upper.order.len();
        if old_rank < order_len.saturating_sub(1) {
            *self
                .upper
                .order
                .get_mut(old_rank)
                .ok_or(Error::DimensionMismatch)? = ORDER_TOMBSTONE;
            self.upper.order.push(slot);
            *self
                .upper
                .rank
                .get_mut(slot)
                .ok_or(Error::DimensionMismatch)? = order_len;
            if self.upper.order.len() > dim.saturating_mul(2).max(64) {
                self.upper.compact_order()?;
            }
        }

        f_vec.for_each_nonzero(slot, zero_tol, |row, val| {
            let _ = self.upper.mat.insert(row, slot, val)?;
            Ok(())
        })?;
        self.upper.mat.compact_if_fragmented()
    }
}
