//! Sparse Markowitz LU basis factorization, Forrest-Tomlin updates, and
//! hyper-sparse FTRAN/BTRAN solves.
//!
//! Stores a permuted factorization `P B Q = L U` where every dense table is an
//! [`IndexVec`] keyed by [`Row`] or [`Position`]:
//!
//! - `row_perm`: pivot step [`Position`] -> original [`Row`].
//! - `inv_row_perm`: original [`Row`] -> pivot step [`Position`].
//! - `col_perm`: pivot step [`Position`] -> basis column [`Position`].
//! - `inv_col_perm`: basis column [`Position`] -> pivot step [`Position`].
//! - `lower_cols`: strictly lower unit-triangular multipliers `L[i, k]` (`i > k`).
//! - `lower_rows`: row-wise transpose view of `L[i, k]` sorted ascending by `k`.
//! - `upper_rows`: strictly upper entries `U[k, j]` (`rank[j] > rank[k]`).
//! - `upper_cols`: strictly upper entries `U[i, k]` (`rank[i] < rank[k]`).
//! - `upper_diag`: diagonal entries `U[k, k]`.
//! - `upper_diag_inv`: cached reciprocals `1.0 / U[k, k]`.
//!
//! After `t` Forrest-Tomlin updates, elementary row matrices `E_1, ..., E_t`
//! satisfy `E_t ... E_1 L^-1 P B_t Q = U_t` in the triangular order recorded by
//! `order` and `rank`.

mod eta;
#[expect(
    clippy::redundant_pub_crate,
    reason = "non-public module cannot use pub items under unreachable_pub"
)]
mod lu;
#[expect(
    clippy::redundant_pub_crate,
    reason = "non-public module cannot use pub items under unreachable_pub"
)]
mod solve;

use milp_core::index::IndexVec;
use milp_core::sparse::{Lines, Scattered};
use milp_core::util::u64_to_f64;

pub use self::eta::RowEta;
pub(crate) use self::lu::FactorAttempt;
pub(crate) use self::solve::SolveScratch;
use crate::error::Error;
use crate::policy::SimplexPolicy;
use crate::slot::{self, Position, Row};

/// Sparse Markowitz LU factorization augmented with Forrest-Tomlin row etas.
#[derive(Clone, Debug)]
pub struct Factorization {
    dim: usize,
    row_perm: IndexVec<Position, Row>,
    inv_row_perm: IndexVec<Row, Position>,
    col_perm: IndexVec<Position, Position>,
    inv_col_perm: IndexVec<Position, Position>,
    lower_cols: IndexVec<Position, Vec<(Position, f64)>>,
    lower_rows: IndexVec<Position, Vec<(Position, f64)>>,
    upper_rows: IndexVec<Position, Vec<(Position, f64)>>,
    upper_cols: IndexVec<Position, Vec<(Position, f64)>>,
    upper_diag: IndexVec<Position, f64>,
    upper_diag_inv: IndexVec<Position, f64>,
    order: Vec<Position>,
    rank: IndexVec<Position, usize>,
    etas: Vec<RowEta>,
    eta_count: u32,
    initial_nnz: usize,
    lower_nnz: usize,
    upper_nnz: usize,
    eta_nnz: usize,
    max_initial_entry: f64,
    max_pivot_entry: f64,
}

impl Factorization {
    /// Factorizes the `dim × dim` basis matrix stored column-by-column in `columns`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] on mismatched dimensions,
    /// [`Error::SingularBasis`] if full rank cannot be achieved within `pivot_tol`,
    /// [`Error::NumericalFailure`] on excessive element growth or non-finite data, or
    /// [`Error::CapacityExceeded`] if indices exceed `u32::MAX`.
    pub fn factorize(
        dim: usize,
        columns: &Lines<Row, f64>,
        policy: &SimplexPolicy,
    ) -> Result<Factorization, Error> {
        lu::factorize(dim, columns, policy)
    }

    /// Factorizes with an explicit Markowitz threshold overriding `policy.markowitz_tol()`.
    pub(crate) fn factorize_with_tol(
        dim: usize,
        columns: &Lines<Row, f64>,
        policy: &SimplexPolicy,
        markowitz_tol: f64,
    ) -> Result<Factorization, Error> {
        match lu::factorize_with_tol(dim, columns, policy, markowitz_tol)? {
            lu::FactorAttempt::Factored(factor) => Ok(*factor),
            lu::FactorAttempt::Singular { rank, .. } => Err(Error::SingularBasis { rank, dim }),
        }
    }

    /// Factorizes with an explicit Markowitz threshold, returning exact uncovered rows
    /// and dependent basis column slots when singular.
    pub(crate) fn factorize_attempt(
        dim: usize,
        columns: &Lines<Row, f64>,
        policy: &SimplexPolicy,
        markowitz_tol: f64,
    ) -> Result<FactorAttempt, Error> {
        lu::factorize_with_tol(dim, columns, policy, markowitz_tol)
    }

    /// Factorizes a `dim × dim` basis matrix given as `(row, pos, value)` triplets.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::DuplicateEntry`],
    /// [`Error::SingularBasis`], [`Error::NumericalFailure`], or
    /// [`Error::CapacityExceeded`].
    pub fn from_triplets(
        dim: usize,
        entries: &[(Row, Position, f64)],
        policy: &SimplexPolicy,
    ) -> Result<Factorization, Error> {
        let dim_u32 = slot::checked_len("factor.dim", dim)?;
        let mut buckets: Vec<Vec<(Row, f64)>> = (0..dim).map(|_| Vec::new()).collect();
        let mut nnz = 0_usize;
        for &(row, col, val) in entries {
            if row.index() >= dim || col.index() >= dim {
                return Err(Error::DimensionMismatch);
            }
            if !val.is_finite() {
                return Err(Error::NumericalFailure { stage: "lu_input" });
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
        Factorization::factorize(dim, &columns, policy)
    }

    /// Returns the basis dimension `dim`.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Returns the number of Forrest-Tomlin row-eta updates applied since refactorization.
    #[must_use]
    pub const fn eta_count(&self) -> u32 {
        self.eta_count
    }

    /// Returns the total nonzero count across `L`, `U`, and applied etas right now.
    #[must_use]
    pub const fn current_nnz(&self) -> usize {
        self.lower_nnz
            .saturating_add(self.upper_nnz)
            .saturating_add(self.eta_nnz)
    }

    /// Returns the total nonzero count in `L + U` immediately after Markowitz LU.
    #[must_use]
    pub const fn initial_nnz(&self) -> usize {
        self.initial_nnz
    }

    /// Returns `current_nnz / max(initial_nnz, 1)` as a fill-growth ratio.
    #[must_use]
    pub fn fill_ratio(&self) -> f64 {
        let base = self.initial_nnz.max(1);
        let cur = u64_to_f64(milp_core::util::usize_to_u64(self.current_nnz()));
        let init = u64_to_f64(milp_core::util::usize_to_u64(base));
        cur / init
    }

    /// Returns the ratio of maximum observed pivot/entry magnitude to initial maximum.
    #[must_use]
    pub fn growth_ratio(&self) -> f64 {
        if self.max_initial_entry.total_cmp(&0.0).is_le() {
            1.0
        } else {
            self.max_pivot_entry / self.max_initial_entry
        }
    }

    /// Returns the row permutation table (`step -> Row`).
    #[must_use]
    pub const fn row_perm(&self) -> &IndexVec<Position, Row> {
        &self.row_perm
    }

    /// Returns the inverse row permutation table (`Row -> step`).
    #[must_use]
    pub const fn inv_row_perm(&self) -> &IndexVec<Row, Position> {
        &self.inv_row_perm
    }

    /// Returns the column permutation table (`step -> basis Position`).
    #[must_use]
    pub const fn col_perm(&self) -> &IndexVec<Position, Position> {
        &self.col_perm
    }

    /// Returns the inverse column permutation table (`basis Position -> step`).
    #[must_use]
    pub const fn inv_col_perm(&self) -> &IndexVec<Position, Position> {
        &self.inv_col_perm
    }

    /// Returns the strictly lower factor columns `L[i, k]`.
    #[must_use]
    pub const fn lower_cols(&self) -> &IndexVec<Position, Vec<(Position, f64)>> {
        &self.lower_cols
    }

    /// Returns the strictly lower factor rows `L[i, k]` sorted ascending by `k`.
    #[must_use]
    pub(super) const fn lower_rows(&self) -> &IndexVec<Position, Vec<(Position, f64)>> {
        &self.lower_rows
    }

    /// Returns the strictly upper factor rows `U[k, j]`.
    #[must_use]
    pub const fn upper_rows(&self) -> &IndexVec<Position, Vec<(Position, f64)>> {
        &self.upper_rows
    }

    /// Returns the strictly upper factor columns `U[i, k]`.
    #[must_use]
    pub const fn upper_cols(&self) -> &IndexVec<Position, Vec<(Position, f64)>> {
        &self.upper_cols
    }

    /// Returns the diagonal entries `U[k, k]`.
    #[must_use]
    pub const fn upper_diag(&self) -> &IndexVec<Position, f64> {
        &self.upper_diag
    }

    /// Returns the reciprocal diagonal entries `1.0 / U[k, k]`.
    #[must_use]
    pub const fn upper_diag_inv(&self) -> &IndexVec<Position, f64> {
        &self.upper_diag_inv
    }

    /// Returns the applied Forrest-Tomlin row-eta updates in forward order.
    #[must_use]
    pub fn etas(&self) -> &[RowEta] {
        &self.etas
    }

    /// Applies an in-place Forrest-Tomlin update replacing basis column `leaving` with `spike`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] on mismatched dimensions,
    /// [`Error::SingularBasis`] if the updated diagonal drops below `pivot_tol`, or
    /// [`Error::NumericalFailure`] on non-finite values.
    pub fn update(
        &mut self,
        leaving: Position,
        spike: &IndexVec<Row, f64>,
        pivot_tol: f64,
        zero_tol: f64,
    ) -> Result<(), Error> {
        eta::update(self, leaving, spike, pivot_tol, zero_tol)
    }

    /// Applies an in-place Forrest-Tomlin update from a sparse `spike` using reusable scratch.
    #[expect(
        clippy::too_many_arguments,
        reason = "borrows caller's reusable sparse solve workspace to avoid per-pivot allocations"
    )]
    pub(crate) fn update_sparse(
        &mut self,
        leaving: Position,
        spike: &Scattered<Row>,
        pivot_tol: f64,
        zero_tol: f64,
        marks: &mut Scattered<Position>,
        work: &mut IndexVec<Position, f64>,
        scratch: &mut SolveScratch,
    ) -> Result<(), Error> {
        eta::update_sparse(
            self, leaving, spike, pivot_tol, zero_tol, marks, work, scratch,
        )
    }

    /// Solves `B x = rhs` via forward/backward triangular solves and eta application.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `rhs.len() != self.dim()`, or
    /// [`Error::NumericalFailure`] if a non-finite value is produced.
    pub fn ftran(&self, rhs: &IndexVec<Row, f64>) -> Result<IndexVec<Position, f64>, Error> {
        solve::ftran(self, rhs)
    }

    /// Solves `B^T y = rhs` via transposed triangular solves and reversed eta application.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `rhs.len() != self.dim()`, or
    /// [`Error::NumericalFailure`] if a non-finite value is produced.
    pub fn btran(&self, rhs: &IndexVec<Position, f64>) -> Result<IndexVec<Row, f64>, Error> {
        solve::btran(self, rhs)
    }

    /// Solves `B x = rhs` into `out`, exploiting sparsity of `rhs` and intermediate vectors.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] on mismatched buffer lengths, or
    /// [`Error::NumericalFailure`] if a non-finite value is produced.
    pub fn ftran_sparse(
        &self,
        rhs: &Scattered<Row>,
        out: &mut Scattered<Position>,
        work: &mut IndexVec<Position, f64>,
        zero_tol: f64,
    ) -> Result<(), Error> {
        let mut scratch = SolveScratch::default();
        solve::ftran_sparse_with(self, rhs, out, work, zero_tol, &mut scratch)
    }

    /// Solves `B x = rhs` into `out`, reusing `scratch` to avoid per-call allocations.
    pub(crate) fn ftran_sparse_with(
        &self,
        rhs: &Scattered<Row>,
        out: &mut Scattered<Position>,
        work: &mut IndexVec<Position, f64>,
        zero_tol: f64,
        scratch: &mut SolveScratch,
    ) -> Result<(), Error> {
        solve::ftran_sparse_with(self, rhs, out, work, zero_tol, scratch)
    }

    /// Solves `B^T y = rhs` into `out`, exploiting sparsity of `rhs` and intermediate vectors.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] on mismatched buffer lengths, or
    /// [`Error::NumericalFailure`] if a non-finite value is produced.
    pub fn btran_sparse(
        &self,
        rhs: &Scattered<Position>,
        out: &mut Scattered<Row>,
        work: &mut IndexVec<Position, f64>,
        zero_tol: f64,
    ) -> Result<(), Error> {
        let mut scratch = SolveScratch::default();
        solve::btran_sparse_with(self, rhs, out, work, zero_tol, &mut scratch)
    }

    /// Solves `B^T y = rhs` into `out`, reusing `scratch` to avoid per-call allocations.
    pub(crate) fn btran_sparse_with(
        &self,
        rhs: &Scattered<Position>,
        out: &mut Scattered<Row>,
        work: &mut IndexVec<Position, f64>,
        zero_tol: f64,
        scratch: &mut SolveScratch,
    ) -> Result<(), Error> {
        solve::btran_sparse_with(self, rhs, out, work, zero_tol, scratch)
    }
}

#[cfg(test)]
mod tests;
