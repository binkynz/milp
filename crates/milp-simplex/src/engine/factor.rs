//! Sparse Markowitz LU basis factorization, O(1) Forrest-Tomlin updates, and
//! hyper-sparse FTRAN/BTRAN solves backed by contiguous flat arenas.
//!
//! Stores a permuted factorization `P B Q = L U` where every dense table is an
//! [`IndexVec`] keyed by [`LpRow`] or [`Position`]. After `t` Forrest-Tomlin updates,
//! elementary row matrices `E_1, ..., E_t` satisfy `E_t ... E_1 L^-1 P B_t Q = U_t` in
//! the monotonic triangular order recorded by `upper.order` and `upper.rank`.

mod arena;
mod eta;
mod lu;
mod solve;

use milp_core::index::{IndexVec, Key};
use milp_core::sparse::{Lines, Scattered};
use milp_core::util::{u64_to_f64, usize_to_u64};

use self::arena::{EtaArena, PeerSlots, SparseSlots};
pub(crate) use self::lu::{FactorAttempt, LuWork};
pub(crate) use self::solve::{DfsScratch, EtaElimScratch};
use crate::error::Error;
#[cfg(test)]
use crate::error::TableKind;
use crate::policy::Numerics;
use crate::slot::{LpRow, Position};

/// Tombstone written into `UpperCore::order` when a slot moves to the monotonic tail.
pub(super) const ORDER_TOMBSTONE: Position = Position::new(u32::MAX);

/// Paired forward and inverse permutations between solver steps and factor keys.
#[derive(Clone, Debug)]
struct PermPair<K: Key> {
    fwd: IndexVec<Position, K>,
    inv: IndexVec<K, Position>,
}

/// Unit lower-triangular factor `L` stored in packed contiguous column and row arenas.
#[derive(Clone, Debug)]
struct LowerFactor {
    cols: SparseSlots,
    rows: SparseSlots,
}

/// Upper-triangular factor `U`, its diagonal reciprocals, and monotonic Forrest-Tomlin order.
#[derive(Clone, Debug)]
struct UpperCore {
    rows: PeerSlots<Position, Position>,
    cols: PeerSlots<Position, Position>,
    diag: IndexVec<Position, f64>,
    diag_inv: IndexVec<Position, f64>,
    order: Vec<Position>,
    rank: IndexVec<Position, usize>,
}

impl UpperCore {
    /// Returns total nonzero count including the diagonal and off-diagonal entries.
    #[inline]
    fn nnz(&self) -> usize {
        self.diag.len().saturating_add(self.rows.nnz())
    }

    /// Removes tombstones from `order` and rewrites `rank` in ascending live order.
    fn compact_order(&mut self) -> Result<(), Error> {
        let mut write = 0_usize;
        for read in 0..self.order.len() {
            let pos = self
                .order
                .get(read)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            if pos == ORDER_TOMBSTONE {
                continue;
            }
            *self.order.get_mut(write).ok_or(Error::DimensionMismatch)? = pos;
            *self.rank.get_mut(pos).ok_or(Error::DimensionMismatch)? = write;
            write = write.saturating_add(1);
        }
        self.order.truncate(write);
        Ok(())
    }
}

/// Nonzero and pivot-magnitude growth statistics tracked across updates.
#[derive(Clone, Copy, Debug)]
struct FactorGrowth {
    initial_nnz: usize,
    max_pivot_entry: f64,
}

/// Owned LU update scratch buffers kept separate from basis state.
#[derive(Clone, Debug)]
pub(crate) struct FactorScratch {
    pub(crate) marks: Scattered<Position>,
    pub(crate) dfs: DfsScratch,
    pub(crate) eta_elim: EtaElimScratch,
}

impl FactorScratch {
    /// Allocates reusable LU update scratch sized for `rows` basis slots.
    #[must_use]
    pub(crate) fn new(rows: u32) -> FactorScratch {
        FactorScratch {
            marks: Scattered::new(rows),
            dfs: DfsScratch::default(),
            eta_elim: EtaElimScratch::default(),
        }
    }
}

/// Reusable scratch buffers borrowed during a Forrest-Tomlin eta update.
pub(crate) struct UpdateScratch<'a> {
    pub(crate) factor: &'a mut FactorScratch,
    pub(crate) work: &'a mut IndexVec<Position, f64>,
}

/// Sparse Markowitz LU factorization augmented with Forrest-Tomlin row etas.
#[derive(Clone, Debug)]
pub(crate) struct Factorization {
    row_perm: PermPair<LpRow>,
    col_perm: PermPair<Position>,
    lower: LowerFactor,
    upper: UpperCore,
    etas: EtaArena,
    growth: FactorGrowth,
}

impl Factorization {
    /// Factorizes with an explicit Markowitz threshold overriding `numerics.markowitz_tol()`.
    pub(crate) fn factorize_with_tol(
        dim: usize,
        columns: &Lines<LpRow, f64>,
        numerics: &Numerics,
        markowitz_tol: f64,
    ) -> Result<Factorization, Error> {
        let mut work = LuWork::default();
        Self::factorize_with_tol_with(dim, columns, numerics, markowitz_tol, &mut work)
    }

    /// Factorizes with an explicit Markowitz threshold reusing `work` across refactors.
    pub(crate) fn factorize_with_tol_with(
        dim: usize,
        columns: &Lines<LpRow, f64>,
        numerics: &Numerics,
        markowitz_tol: f64,
        work: &mut LuWork,
    ) -> Result<Factorization, Error> {
        match Self::factorize_attempt_with(dim, columns, numerics, markowitz_tol, work)? {
            FactorAttempt::Factored(factor) => Ok(*factor),
            FactorAttempt::Singular { rank, .. } => Err(Error::SingularBasis { rank, dim }),
        }
    }

    /// Factorizes with an explicit Markowitz threshold, returning exact uncovered rows
    /// and dependent basis column slots when singular.
    pub(crate) fn factorize_attempt(
        dim: usize,
        columns: &Lines<LpRow, f64>,
        numerics: &Numerics,
        markowitz_tol: f64,
    ) -> Result<FactorAttempt, Error> {
        let mut work = LuWork::default();
        Self::factorize_attempt_with(dim, columns, numerics, markowitz_tol, &mut work)
    }

    /// Factorizes with an explicit Markowitz threshold reusing `work` across refactors.
    pub(crate) fn factorize_attempt_with(
        dim: usize,
        columns: &Lines<LpRow, f64>,
        numerics: &Numerics,
        markowitz_tol: f64,
        work: &mut LuWork,
    ) -> Result<FactorAttempt, Error> {
        lu::factorize_with_tol(dim, columns, numerics, markowitz_tol, work)
    }

    /// Returns the basis dimension `dim`.
    #[must_use]
    pub(crate) fn dim(&self) -> usize {
        self.row_perm.fwd.len()
    }

    /// Returns the number of Forrest-Tomlin row-eta updates applied since refactorization.
    #[must_use]
    pub(crate) const fn eta_count(&self) -> usize {
        self.etas.len()
    }

    /// Returns the total nonzero count across `L`, `U`, and applied etas right now.
    #[must_use]
    pub(crate) fn current_nnz(&self) -> usize {
        self.lower
            .cols
            .nnz()
            .saturating_add(self.upper.nnz())
            .saturating_add(self.etas.nnz())
    }

    /// Returns `current_nnz / max(initial_nnz, 1)` as a fill-growth ratio.
    #[must_use]
    pub(crate) fn fill_ratio(&self) -> f64 {
        let base = self.growth.initial_nnz.max(1);
        let cur = u64_to_f64(usize_to_u64(self.current_nnz()));
        let init = u64_to_f64(usize_to_u64(base));
        cur / init
    }

    /// Returns the strictly lower factor row arena `L[i, k]` sorted ascending by `k`.
    const fn lower_rows(&self) -> &SparseSlots {
        &self.lower.rows
    }

    /// Applies an in-place Forrest-Tomlin update from a sparse `spike` using reusable scratch.
    pub(crate) fn update_sparse(
        &mut self,
        leaving: Position,
        spike: &Scattered<LpRow>,
        numerics: &Numerics,
        scratch: UpdateScratch<'_>,
    ) -> Result<(), Error> {
        eta::update_sparse(
            self,
            leaving,
            spike,
            numerics.pivot_tol().get(),
            numerics.zero_tol().get(),
            scratch,
        )
    }

    /// Solves `B x = rhs` into `out`, reusing `dfs` to avoid per-call allocations.
    pub(crate) fn ftran_sparse_with(
        &self,
        rhs: &Scattered<LpRow>,
        out: &mut Scattered<Position>,
        work: &mut IndexVec<Position, f64>,
        zero_tol: f64,
        dfs: &mut DfsScratch,
    ) -> Result<(), Error> {
        solve::ftran_sparse_with(self, rhs, out, work, zero_tol, dfs)
    }

    /// Solves `B^T y = rhs` into `out`, reusing `dfs` to avoid per-call allocations.
    pub(crate) fn btran_sparse_with(
        &self,
        rhs: &Scattered<Position>,
        out: &mut Scattered<LpRow>,
        work: &mut IndexVec<Position, f64>,
        zero_tol: f64,
        dfs: &mut DfsScratch,
    ) -> Result<(), Error> {
        solve::btran_sparse_with(self, rhs, out, work, zero_tol, dfs)
    }

    #[cfg(test)]
    pub(crate) fn from_triplets(
        dim: usize,
        entries: &[(LpRow, Position, f64)],
        numerics: &Numerics,
    ) -> Result<Factorization, Error> {
        let dim_u32 = TableKind::FactorDim.checked_len(dim)?;
        let mut buckets: Vec<Vec<(LpRow, f64)>> = (0..dim).map(|_| Vec::new()).collect();
        let mut nnz = 0_usize;
        for &(row, col, val) in entries {
            if row.index() >= dim || col.index() >= dim {
                return Err(Error::DimensionMismatch);
            }
            if !val.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: crate::error::Stage::LuInput,
                });
            }
            if val != 0.0 {
                let bucket = buckets
                    .get_mut(col.index())
                    .ok_or(Error::DimensionMismatch)?;
                bucket.push((row, val));
                nnz = nnz.saturating_add(1);
            }
        }
        let mut columns = Lines::with_capacity(dim_u32, dim, nnz);
        for mut bucket in buckets {
            bucket.sort_by_key(|&(row, _)| row);
            for pair in bucket.windows(2) {
                if let [(prev, _), (next, _)] = pair
                    && prev == next
                {
                    return Err(Error::DuplicateEntry);
                }
            }
            let _ = columns.push_line(bucket)?;
        }
        Factorization::factorize_with_tol(dim, &columns, numerics, numerics.markowitz_tol().get())
    }
}

#[cfg(test)]
mod tests;
