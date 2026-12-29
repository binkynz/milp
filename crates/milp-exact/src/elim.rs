//! Zero-dependency peer-indexed sparse Markowitz elimination over any [`ExactScalar`].
//!
//! Row and column indices are strongly typed ([`RowIdx`], [`ColIdx`]) to avoid index-space
//! confusion. Each nonzero entry stores its peer position in the orthogonal list so structural
//! removal and cancellation run in O(1) time. Active degrees live in deterministic degree buckets
//! (`Vec<BTreeSet<usize>>`) so singletons are dispatched immediately and ties always break toward
//! the smallest index.
//!
//! # References
//!
//! - H. M. Markowitz (1957), "The Elimination Form of the Inverse and Its Application to Linear
//!   Programming", *Management Science* 3(3):255-269.

mod matrix;

use std::{fmt, mem};

use self::matrix::PeerMatrix;
use crate::algebra::ExactScalar;
use crate::integer::word;

/// Default number of shortest active rows and columns inspected per Markowitz pivot search.
const DEFAULT_SEARCH_LIMIT: usize = 8;

/// Typed row index into an elimination system.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RowIdx(usize);

impl RowIdx {
    /// Constructs a typed row index.
    #[must_use]
    pub const fn new(index: usize) -> Self {
        Self(index)
    }

    /// Returns the raw zero-based row index.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

/// Typed column index into an elimination system.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ColIdx(usize);

impl ColIdx {
    /// Constructs a typed column index.
    #[must_use]
    pub const fn new(index: usize) -> Self {
        Self(index)
    }

    /// Returns the raw zero-based column index.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

/// Reasons sparse Markowitz elimination failed or stopped early.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// System has zero rows and zero columns.
    Empty,
    /// Right-hand side length does not match the number of rows.
    RhsLengthMismatch {
        /// Number of rows in the matrix.
        expected: usize,
        /// Number of entries in the right-hand side.
        actual: usize,
    },
    /// An entry references a column index outside `0..dimension`.
    ColOutOfRange {
        /// Row containing the invalid entry.
        row: RowIdx,
        /// Out-of-range column index.
        col: ColIdx,
    },
    /// A row contains duplicate entries for the same column.
    DuplicateCol {
        /// Row containing the duplicate entries.
        row: RowIdx,
        /// Repeated column index.
        col: ColIdx,
    },
    /// The matrix is structurally or numerically singular.
    Singular,
    /// Scalar arithmetic overflowed the backing type.
    Overflow,
    /// Net fill-in exceeded [`Options::max_fill`].
    FillLimitExceeded {
        /// Current net fill-in count.
        fill: usize,
        /// Configured limit.
        limit: usize,
    },
    /// The deterministic operation/stop callback requested termination.
    Stopped,
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => formatter.write_str("the system is empty"),
            Self::RhsLengthMismatch { expected, actual } => {
                write!(formatter, "expected {expected} rhs entries, got {actual}")
            }
            Self::ColOutOfRange { row, col } => {
                write!(
                    formatter,
                    "row {} references out-of-range column {}",
                    row.get(),
                    col.get()
                )
            }
            Self::DuplicateCol { row, col } => {
                write!(formatter, "row {} repeats column {}", row.get(), col.get())
            }
            Self::Singular => formatter.write_str("the matrix is singular"),
            Self::Overflow => formatter.write_str("exact scalar arithmetic overflowed"),
            Self::FillLimitExceeded { fill, limit } => {
                write!(formatter, "net fill {fill} exceeded limit {limit}")
            }
            Self::Stopped => formatter.write_str("elimination stopped by callback"),
        }
    }
}

impl std::error::Error for Error {}

/// Configuration for [`solve_sparse`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    /// Maximum net fill-in entries (added minus cancelled), or `None` for unlimited.
    pub max_fill: Option<usize>,
    /// Maximum number of shortest active rows and columns scanned per Markowitz pivot search.
    pub search_limit: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            max_fill: None,
            search_limit: DEFAULT_SEARCH_LIMIT,
        }
    }
}

/// Exact solution vector and deterministic statistics from [`solve_sparse`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Solution<T> {
    /// Solution values indexed by [`ColIdx::get`].
    pub values: Vec<T>,
    /// Total deterministic operation weight reported to the callback.
    pub ops: u64,
    /// Net fill-in entries created during elimination (added minus cancelled).
    pub net_fill: usize,
    /// Number of pivots handled by the row or column singleton fast path.
    pub singleton_pivots: usize,
}

/// Solves a square sparse linear system `A x = b` via peer-indexed Markowitz elimination.
///
/// Zero entries in `rows` are ignored. `on_op` is invoked before elimination and substitution
/// work with the deterministic operation weight increment; returning `false` aborts immediately
/// with [`Error::Stopped`].
///
/// # Errors
///
/// Returns [`Error`] on shape/index validation errors, singularity, scalar overflow, fill-limit
/// exhaustion, or callback cancellation.
pub fn solve_sparse<T: ExactScalar>(
    rows: &[Vec<(ColIdx, T)>],
    rhs: &[T],
    options: Options,
    mut on_op: impl FnMut(u64) -> bool,
) -> Result<Solution<T>, Error> {
    let dim = rows.len();
    if dim == 0 {
        return Err(Error::Empty);
    }
    if rhs.len() != dim {
        return Err(Error::RhsLengthMismatch {
            expected: dim,
            actual: rhs.len(),
        });
    }

    let mut tableau = Tableau::from_sparse(rows, rhs, &mut on_op)?;
    for _ in 0..dim {
        match tableau.select_pivot(options.search_limit, &mut on_op)? {
            PivotChoice::RowSingleton(row) => {
                tableau.eliminate_row_singleton(row, &mut on_op)?;
            }
            PivotChoice::ColSingleton(col) => {
                tableau.eliminate_col_singleton(col, &mut on_op)?;
            }
            PivotChoice::General { row, col } => {
                tableau.eliminate_general(row, col, options.max_fill, &mut on_op)?;
            }
        }
    }
    let values = tableau.back_substitute(&mut on_op)?;
    Ok(Solution {
        values,
        ops: tableau.ops,
        net_fill: tableau.fill.net(),
        singleton_pivots: tableau.singleton_pivots,
    })
}

/// Recorded elimination step for back-substitution.
struct Pivot<T> {
    row: RowIdx,
    col: ColIdx,
    inv: T,
    off_diag: Vec<(ColIdx, T)>,
}

/// Deterministic pivot selection result.
enum PivotChoice {
    RowSingleton(RowIdx),
    ColSingleton(ColIdx),
    General { row: RowIdx, col: ColIdx },
}

/// Cancellation-aware fill-in accounting.
#[derive(Default)]
struct FillStats {
    added: usize,
    cancelled: usize,
}

impl FillStats {
    const fn net(&self) -> usize {
        self.added.saturating_sub(self.cancelled)
    }
}

/// Active elimination tableau and recorded pivot factorization.
struct Tableau<T> {
    matrix: PeerMatrix<T>,
    rhs: Vec<T>,
    pivots: Vec<Pivot<T>>,
    fill: FillStats,
    ops: u64,
    singleton_pivots: usize,
}

impl<T: ExactScalar> Tableau<T> {
    fn charge_ops(
        ops: &mut u64,
        cost: u64,
        on_op: &mut impl FnMut(u64) -> bool,
    ) -> Result<(), Error> {
        *ops = ops.saturating_add(cost);
        if on_op(cost) {
            Ok(())
        } else {
            Err(Error::Stopped)
        }
    }

    fn from_sparse(
        rows: &[Vec<(ColIdx, T)>],
        rhs: &[T],
        on_op: &mut impl FnMut(u64) -> bool,
    ) -> Result<Self, Error> {
        let dim = rows.len();
        let mut ops = 0_u64;
        let matrix = PeerMatrix::from_sparse(rows, |cost| Self::charge_ops(&mut ops, cost, on_op))?;
        Ok(Self {
            matrix,
            rhs: rhs.to_vec(),
            pivots: Vec::with_capacity(dim),
            fill: FillStats::default(),
            ops,
            singleton_pivots: 0,
        })
    }

    fn charge(&mut self, cost: u64, on_op: &mut impl FnMut(u64) -> bool) -> Result<(), Error> {
        Self::charge_ops(&mut self.ops, cost, on_op)
    }

    fn select_pivot(
        &mut self,
        search_limit: usize,
        on_op: &mut impl FnMut(u64) -> bool,
    ) -> Result<PivotChoice, Error> {
        let (min_row_deg, min_row) = self.matrix.row_buckets.peek_min().ok_or(Error::Singular)?;
        let (min_col_deg, min_col) = self.matrix.col_buckets.peek_min().ok_or(Error::Singular)?;
        if min_row_deg == 0 || min_col_deg == 0 {
            return Err(Error::Singular);
        }
        if min_row_deg == 1 {
            return Ok(PivotChoice::RowSingleton(RowIdx::new(min_row)));
        }
        if min_col_deg == 1 {
            return Ok(PivotChoice::ColSingleton(ColIdx::new(min_col)));
        }

        let limit = search_limit.max(1);
        let floor = min_row_deg
            .saturating_sub(1)
            .saturating_mul(min_col_deg.saturating_sub(1));
        let mut best: Option<(usize, RowIdx, ColIdx)> = None;

        for (r_deg, r_raw) in self.matrix.row_buckets.take_candidates(limit) {
            let row = RowIdx::new(r_raw);
            let entries = self.matrix.rows.get(r_raw).ok_or(Error::Singular)?;
            for entry in entries {
                Self::charge_ops(&mut self.ops, 1, on_op)?;
                let c_deg = self
                    .matrix
                    .col_buckets
                    .degree(entry.col.get())
                    .ok_or(Error::Singular)?;
                let score = r_deg
                    .saturating_sub(1)
                    .saturating_mul(c_deg.saturating_sub(1));
                let candidate = (score, row, entry.col);
                if best.is_none_or(|cur| candidate < cur) {
                    best = Some(candidate);
                }
                if score <= floor {
                    return Ok(PivotChoice::General {
                        row,
                        col: entry.col,
                    });
                }
            }
        }

        for (c_deg, c_raw) in self.matrix.col_buckets.take_candidates(limit) {
            let col = ColIdx::new(c_raw);
            let entries = self.matrix.cols.get(c_raw).ok_or(Error::Singular)?;
            for entry in entries {
                Self::charge_ops(&mut self.ops, 1, on_op)?;
                let r_deg = self
                    .matrix
                    .row_buckets
                    .degree(entry.row.get())
                    .ok_or(Error::Singular)?;
                let score = r_deg
                    .saturating_sub(1)
                    .saturating_mul(c_deg.saturating_sub(1));
                let candidate = (score, entry.row, col);
                if best.is_none_or(|cur| candidate < cur) {
                    best = Some(candidate);
                }
                if score <= floor {
                    return Ok(PivotChoice::General {
                        row: entry.row,
                        col,
                    });
                }
            }
        }

        best.map(|(_, row, col)| PivotChoice::General { row, col })
            .ok_or(Error::Singular)
    }

    fn pivot_recip(value: &T) -> Result<T, Error> {
        if value.is_zero() {
            return Err(Error::Singular);
        }
        value.checked_recip().ok_or(Error::Overflow)
    }

    fn eliminate_row_singleton(
        &mut self,
        row: RowIdx,
        on_op: &mut impl FnMut(u64) -> bool,
    ) -> Result<(), Error> {
        let mut entries = mem::take(self.matrix.rows.get_mut(row.get()).ok_or(Error::Singular)?);
        let pivot_entry = entries.pop().ok_or(Error::Singular)?;
        let col = pivot_entry.col;
        let inv = Self::pivot_recip(&pivot_entry.val)?;
        let rhs_pivot = self.rhs.get(row.get()).cloned().ok_or(Error::Singular)?;

        self.matrix.row_buckets.remove(row.get());
        self.matrix.col_buckets.remove(col.get());
        let dependents = mem::take(self.matrix.cols.get_mut(col.get()).ok_or(Error::Singular)?);
        let base_words = inv.word_count().saturating_add(rhs_pivot.word_count());
        // Charge isolated row singletons even when no off-diagonal dependent rows exist.
        self.charge(base_words, on_op)?;

        for dep in dependents {
            if dep.row == row {
                continue;
            }
            let removed = self
                .matrix
                .remove_row_entry_detached(dep.row, dep.row_pos)
                .ok_or(Error::Singular)?;
            let cost = removed.val.word_count().saturating_mul(base_words);
            self.charge(cost, on_op)?;
            let factor = removed.val.checked_mul(&inv).ok_or(Error::Overflow)?;
            let term = factor.checked_mul(&rhs_pivot).ok_or(Error::Overflow)?;
            let slot = self.rhs.get_mut(dep.row.get()).ok_or(Error::Singular)?;
            *slot = slot.checked_sub(&term).ok_or(Error::Overflow)?;
            self.matrix.decrement_row_degree(dep.row);
        }

        self.pivots.push(Pivot {
            row,
            col,
            inv,
            off_diag: Vec::new(),
        });
        self.singleton_pivots += 1;
        Ok(())
    }

    fn eliminate_col_singleton(
        &mut self,
        col: ColIdx,
        on_op: &mut impl FnMut(u64) -> bool,
    ) -> Result<(), Error> {
        let mut col_entries =
            mem::take(self.matrix.cols.get_mut(col.get()).ok_or(Error::Singular)?);
        let sole = col_entries.pop().ok_or(Error::Singular)?;
        let row = sole.row;
        self.matrix.row_buckets.remove(row.get());
        self.matrix.col_buckets.remove(col.get());

        let pivot_entries = mem::take(self.matrix.rows.get_mut(row.get()).ok_or(Error::Singular)?);
        let mut inv = None;
        let mut off_diag = Vec::with_capacity(pivot_entries.len().saturating_sub(1));
        let mut cost = 1_u64;
        for entry in pivot_entries {
            cost = cost.saturating_add(entry.val.word_count());
            if entry.col == col {
                inv = Some(Self::pivot_recip(&entry.val)?);
            } else {
                self.matrix
                    .remove_col_peer(entry.col, entry.col_pos)
                    .ok_or(Error::Singular)?;
                self.matrix.decrement_col_degree(entry.col);
                off_diag.push((entry.col, entry.val));
            }
        }
        self.charge(cost, on_op)?;
        let inv = inv.ok_or(Error::Singular)?;
        self.pivots.push(Pivot {
            row,
            col,
            inv,
            off_diag,
        });
        self.singleton_pivots += 1;
        Ok(())
    }

    fn eliminate_general(
        &mut self,
        row: RowIdx,
        col: ColIdx,
        max_fill: Option<usize>,
        on_op: &mut impl FnMut(u64) -> bool,
    ) -> Result<(), Error> {
        self.matrix.row_buckets.remove(row.get());
        self.matrix.col_buckets.remove(col.get());
        let pivot_entries = mem::take(self.matrix.rows.get_mut(row.get()).ok_or(Error::Singular)?);
        let dependents = mem::take(self.matrix.cols.get_mut(col.get()).ok_or(Error::Singular)?);

        let mut inv = None;
        let mut off_diag = Vec::with_capacity(pivot_entries.len().saturating_sub(1));
        let rhs_pivot = self.rhs.get(row.get()).cloned().ok_or(Error::Singular)?;
        let mut pivot_words = rhs_pivot.word_count().saturating_add(1);
        for entry in pivot_entries {
            pivot_words = pivot_words.saturating_add(entry.val.word_count());
            if entry.col == col {
                inv = Some(Self::pivot_recip(&entry.val)?);
            } else {
                self.matrix
                    .remove_col_peer(entry.col, entry.col_pos)
                    .ok_or(Error::Singular)?;
                self.matrix.decrement_col_degree(entry.col);
                off_diag.push((entry.col, entry.val));
            }
        }
        let inv = inv.ok_or(Error::Singular)?;

        for dep in dependents {
            if dep.row == row {
                continue;
            }
            let removed = self
                .matrix
                .remove_row_entry_detached(dep.row, dep.row_pos)
                .ok_or(Error::Singular)?;
            let cost = removed.val.word_count().saturating_mul(pivot_words);
            self.charge(cost, on_op)?;
            let factor = removed.val.checked_mul(&inv).ok_or(Error::Overflow)?;
            let rhs_delta = factor.checked_mul(&rhs_pivot).ok_or(Error::Overflow)?;
            let slot = self.rhs.get_mut(dep.row.get()).ok_or(Error::Singular)?;
            *slot = slot.checked_sub(&rhs_delta).ok_or(Error::Overflow)?;

            self.update_target_row(dep.row, &factor, &off_diag)?;
            if let Some(limit) = max_fill
                && self.fill.net() > limit
            {
                return Err(Error::FillLimitExceeded {
                    fill: self.fill.net(),
                    limit,
                });
            }
        }

        self.pivots.push(Pivot {
            row,
            col,
            inv,
            off_diag,
        });
        Ok(())
    }

    fn update_target_row(
        &mut self,
        target: RowIdx,
        factor: &T,
        off_diag: &[(ColIdx, T)],
    ) -> Result<(), Error> {
        let target_row = self
            .matrix
            .rows
            .get_mut(target.get())
            .ok_or(Error::Singular)?;
        let old_deg = target_row.len().saturating_add(1);
        for (pos, entry) in target_row.iter().enumerate() {
            if let Some(mark) = self.matrix.col_marks.get_mut(entry.col.get()) {
                *mark = Some(pos);
            }
        }

        let mut to_remove: Vec<ColIdx> = Vec::new();
        let mut to_add: Vec<(ColIdx, T)> = Vec::new();
        for (col, pval) in off_diag {
            let delta = factor.checked_mul(pval).ok_or(Error::Overflow)?;
            if let Some(Some(pos)) = self.matrix.col_marks.get(col.get()).copied() {
                let entry = target_row.get_mut(pos).ok_or(Error::Singular)?;
                let updated = entry.val.checked_sub(&delta).ok_or(Error::Overflow)?;
                if updated.is_zero() {
                    to_remove.push(*col);
                } else {
                    entry.val = updated;
                }
            } else {
                let neg = delta.checked_neg().ok_or(Error::Overflow)?;
                if !neg.is_zero() {
                    to_add.push((*col, neg));
                }
            }
        }

        for col in to_remove {
            let Some(pos) = self
                .matrix
                .col_marks
                .get_mut(col.get())
                .and_then(Option::take)
            else {
                continue;
            };
            let (_, moved_col) = self
                .matrix
                .remove_entry(target, pos)
                .ok_or(Error::Singular)?;
            if let Some(moved) = moved_col
                && let Some(mark) = self.matrix.col_marks.get_mut(moved.get())
            {
                *mark = Some(pos);
            }
            self.matrix.decrement_col_degree(col);
            self.fill.cancelled = self.fill.cancelled.saturating_add(1);
        }

        if let Some(row_vec) = self.matrix.rows.get(target.get()) {
            for entry in row_vec {
                if let Some(mark) = self.matrix.col_marks.get_mut(entry.col.get()) {
                    *mark = None;
                }
            }
        }

        for (col, val) in to_add {
            self.matrix
                .insert_peer(target, col, val)
                .ok_or(Error::Singular)?;
            self.matrix.increment_col_degree(col);
            self.fill.added = self.fill.added.saturating_add(1);
        }

        let new_deg = self.matrix.rows.get(target.get()).map_or(0, Vec::len);
        if old_deg != new_deg {
            self.matrix.row_buckets.move_to(target.get(), new_deg);
        }
        Ok(())
    }

    fn back_substitute(&mut self, on_op: &mut impl FnMut(u64) -> bool) -> Result<Vec<T>, Error> {
        let mut values = vec![T::zero(); self.rhs.len()];
        let pivots = mem::take(&mut self.pivots);
        for pivot in pivots.into_iter().rev() {
            let cost = word::usize_to_u64(pivot.off_diag.len()).saturating_add(1);
            self.charge(cost, on_op)?;
            let mut sum = self
                .rhs
                .get(pivot.row.get())
                .cloned()
                .ok_or(Error::Singular)?;
            for (col, coeff) in &pivot.off_diag {
                let x = values.get(col.get()).ok_or(Error::Singular)?;
                let term = coeff.checked_mul(x).ok_or(Error::Overflow)?;
                sum = sum.checked_sub(&term).ok_or(Error::Overflow)?;
            }
            let val = sum.checked_mul(&pivot.inv).ok_or(Error::Overflow)?;
            if let Some(slot) = values.get_mut(pivot.col.get()) {
                *slot = val;
            }
        }
        Ok(values)
    }
}

#[cfg(test)]
mod tests;
