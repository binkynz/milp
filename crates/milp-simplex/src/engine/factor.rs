//! Sparse Markowitz LU basis factorization, Forrest-Tomlin updates, and
//! hyper-sparse FTRAN/BTRAN solves.
//!
//! Stores a permuted factorization `P B Q = L U` where every dense table is an
//! [`IndexVec`] keyed by [`LpRow`] or [`Position`]. After `t` Forrest-Tomlin updates,
//! elementary row matrices `E_1, ..., E_t` satisfy `E_t ... E_1 L^-1 P B_t Q = U_t` in
//! the triangular order recorded by `upper.order` and `upper.rank`.

mod eta;
mod lu;
mod solve;

use milp_core::index::{IndexVec, Key};
use milp_core::sparse::{Lines, Scattered};
use milp_core::util::{u64_to_f64, usize_to_u64};

pub(crate) use self::eta::RowEta;
pub(crate) use self::lu::FactorAttempt;
pub(crate) use self::solve::{DfsScratch, EtaElimScratch};
use crate::error::{Error, TableKind};
use crate::policy::Numerics;
use crate::slot::{LpRow, Position};

/// Paired forward and inverse permutations between solver steps and factor keys.
#[derive(Clone, Debug)]
struct PermPair<K: Key> {
    fwd: IndexVec<Position, K>,
    inv: IndexVec<K, Position>,
}

/// Unit lower-triangular factor `L` stored in both column and row views.
#[derive(Clone, Debug)]
struct LowerFactor {
    cols: IndexVec<Position, Vec<(Position, f64)>>,
    rows: IndexVec<Position, Vec<(Position, f64)>>,
    nnz: usize,
}

/// Upper-triangular factor `U`, its diagonal reciprocals, and Forrest-Tomlin ordering.
#[derive(Clone, Debug)]
struct UpperCore {
    rows: IndexVec<Position, Vec<(Position, f64)>>,
    cols: IndexVec<Position, Vec<(Position, f64)>>,
    diag: IndexVec<Position, f64>,
    diag_inv: IndexVec<Position, f64>,
    order: Vec<Position>,
    rank: IndexVec<Position, usize>,
    nnz: usize,
}

/// Log of Forrest-Tomlin elementary row-eta updates applied since refactorization.
#[derive(Clone, Debug, Default)]
struct EtaLog {
    entries: Vec<RowEta>,
    nnz: usize,
}

impl EtaLog {
    pub(super) fn check_capacity(next_count: usize) -> Result<u32, Error> {
        u32::try_from(next_count).map_err(|_| Error::CapacityExceeded {
            kind: TableKind::FactorEtas,
            count: next_count,
            max: u32::MAX,
        })
    }

    fn push(&mut self, eta: RowEta) -> Result<(), Error> {
        let next = self.entries.len().saturating_add(1);
        let _ = Self::check_capacity(next)?;
        self.nnz = self.nnz.saturating_add(eta.entries().len());
        self.entries.push(eta);
        Ok(())
    }

    const fn len(&self) -> usize {
        self.entries.len()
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
    etas: EtaLog,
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
        match lu::factorize_with_tol(dim, columns, numerics, markowitz_tol)? {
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
        lu::factorize_with_tol(dim, columns, numerics, markowitz_tol)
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
    pub(crate) const fn current_nnz(&self) -> usize {
        self.lower
            .nnz
            .saturating_add(self.upper.nnz)
            .saturating_add(self.etas.nnz)
    }

    /// Returns `current_nnz / max(initial_nnz, 1)` as a fill-growth ratio.
    #[must_use]
    pub(crate) fn fill_ratio(&self) -> f64 {
        let base = self.growth.initial_nnz.max(1);
        let cur = u64_to_f64(usize_to_u64(self.current_nnz()));
        let init = u64_to_f64(usize_to_u64(base));
        cur / init
    }

    /// Returns the strictly lower factor rows `L[i, k]` sorted ascending by `k`.
    pub(super) const fn lower_rows(&self) -> &IndexVec<Position, Vec<(Position, f64)>> {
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
