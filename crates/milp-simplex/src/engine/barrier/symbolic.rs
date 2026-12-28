//! Dense-column splitting and static CSC symbolic analysis for `A_s D_s A_s^T`.
//!
//! Splits up to [`MAX_DENSE_COLS`] dense columns out of the sparse normal equations so
//! they can be handled via a Sherman-Morrison-Woodbury Schur complement, and precomputes
//! the flat CSC sparsity pattern of `L` once per barrier solve. All elimination-tree
//! walks are iterative so stack usage is independent of problem size.

use std::ops::{ControlFlow, Range};

use milp_core::clock::{CounterFamily, Ops};
use milp_core::index::{BitSet, IndexVec};
use milp_core::sparse::Matrix;
use milp_core::util::{u32_to_usize, usize_to_u64};

use super::ordering::{Elimination, Step};
use super::standard::{StdCol, StdRow};
use crate::counter::{RunControl, StopKind};
use crate::error::Error;

/// Maximum number of dense columns split into the Sherman-Morrison-Woodbury complement.
pub(super) const MAX_DENSE_COLS: usize = 64;

/// Partition of standard-form columns into sparse normal-equation columns and dense
/// Schur-complement columns.
#[derive(Clone, Debug)]
pub(super) struct DenseSplit {
    sparse_cols: Vec<StdCol>,
    dense_cols: Vec<StdCol>,
    is_sparse: BitSet<StdCol>,
}

impl DenseSplit {
    /// Splits columns of `matrix` using [`Elimination::is_dense_column`], capping the
    /// dense set at `max_dense` densest columns with ties broken by ascending column id.
    pub(super) fn classify(
        matrix: &Matrix<StdRow, StdCol, f64>,
        max_dense: usize,
    ) -> Result<DenseSplit, Error> {
        let row_count = u32_to_usize(matrix.row_count());
        let col_count = u32_to_usize(matrix.col_count());
        let mut dense_candidates: Vec<(usize, StdCol)> = Vec::new();
        let mut is_sparse = BitSet::new(matrix.col_count());
        for raw in 0..matrix.col_count() {
            let col = StdCol::new(raw);
            let (rows, _) = matrix.col(col).ok_or(Error::DimensionMismatch)?;
            if max_dense > 0 && Elimination::is_dense_column(rows.len(), row_count) {
                dense_candidates.push((rows.len(), col));
            } else {
                is_sparse.insert(col);
            }
        }
        dense_candidates.sort_by(|&(len_a, col_a), &(len_b, col_b)| {
            len_b.cmp(&len_a).then_with(|| col_a.cmp(&col_b))
        });
        let mut dense_cols: Vec<StdCol> = Vec::with_capacity(dense_candidates.len().min(max_dense));
        for (idx, (_, col)) in dense_candidates.into_iter().enumerate() {
            if idx < max_dense {
                dense_cols.push(col);
            } else {
                is_sparse.insert(col);
            }
        }
        dense_cols.sort_unstable();
        let mut sparse_cols: Vec<StdCol> = Vec::with_capacity(col_count - dense_cols.len());
        for raw in 0..matrix.col_count() {
            let col = StdCol::new(raw);
            if is_sparse.contains(col) {
                sparse_cols.push(col);
            }
        }
        Ok(DenseSplit {
            sparse_cols,
            dense_cols,
            is_sparse,
        })
    }

    /// Places every column in `sparse_cols`, leaving `dense_cols` empty.
    pub(super) fn all_sparse(col_count: u32) -> DenseSplit {
        let count = u32_to_usize(col_count);
        let mut is_sparse = BitSet::new(col_count);
        let mut sparse_cols = Vec::with_capacity(count);
        for raw in 0..col_count {
            let col = StdCol::new(raw);
            is_sparse.insert(col);
            sparse_cols.push(col);
        }
        DenseSplit {
            sparse_cols,
            dense_cols: Vec::new(),
            is_sparse,
        }
    }

    /// Returns the sparse columns included in `M_s`.
    pub(super) fn sparse_cols(&self) -> &[StdCol] {
        &self.sparse_cols
    }

    /// Returns the dense columns handled by the Schur complement.
    pub(super) fn dense_cols(&self) -> &[StdCol] {
        &self.dense_cols
    }

    /// Returns `true` when `col` participates in `M_s`.
    pub(super) fn is_sparse(&self, col: StdCol) -> bool {
        self.is_sparse.contains(col)
    }
}

/// Elimination tree and column nonzero counts produced by symbolic pass 1.
#[derive(Debug)]
struct TreeCounts {
    parents: IndexVec<Step, Option<Step>>,
    counts: IndexVec<Step, usize>,
}

/// Static CSC sparsity pattern and elimination tree of the lower factor `L`.
#[derive(Clone, Debug)]
pub(super) struct SymbolicPattern {
    order: Elimination,
    parents: IndexVec<Step, Option<Step>>,
    col_ptrs: Vec<usize>,
    row_idx: Vec<Step>,
    split: DenseSplit,
}

impl SymbolicPattern {
    /// Analyzes the pattern of `A_s D_s A_s^T` under `order` and builds flat CSC arrays.
    ///
    /// Work is charged and stop conditions are polled after every row.
    pub(super) fn analyze(
        matrix: &Matrix<StdRow, StdCol, f64>,
        split: DenseSplit,
        order: Elimination,
        control: &mut RunControl<'_>,
    ) -> Result<ControlFlow<StopKind, SymbolicPattern>, Error> {
        let dim = u32_to_usize(matrix.row_count());
        if order.steps().len() != dim {
            return Err(Error::DimensionMismatch);
        }
        if dim == 0 {
            return Ok(ControlFlow::Continue(SymbolicPattern {
                order,
                parents: IndexVec::new(),
                col_ptrs: vec![0],
                row_idx: Vec::new(),
                split,
            }));
        }
        let Some(tree) = Self::build_tree_and_counts(matrix, &split, &order, control)? else {
            return Ok(ControlFlow::Break(
                control.stop_reason().unwrap_or(StopKind::WorkLimit),
            ));
        };
        let mut col_ptrs = Vec::with_capacity(dim.saturating_add(1));
        let mut total = 0_usize;
        col_ptrs.push(0);
        for &count in tree.counts.as_slice() {
            total = total.checked_add(count).ok_or(Error::DimensionMismatch)?;
            col_ptrs.push(total);
        }
        let Some(row_idx) =
            Self::fill_row_indices(matrix, &split, &order, &tree.parents, &col_ptrs, control)?
        else {
            return Ok(ControlFlow::Break(
                control.stop_reason().unwrap_or(StopKind::WorkLimit),
            ));
        };
        Ok(ControlFlow::Continue(SymbolicPattern {
            order,
            parents: tree.parents,
            col_ptrs,
            row_idx,
            split,
        }))
    }

    /// Pass 1: constructs the elimination tree and exact column nonzero counts of `L`.
    fn build_tree_and_counts(
        matrix: &Matrix<StdRow, StdCol, f64>,
        split: &DenseSplit,
        order: &Elimination,
        control: &mut RunControl<'_>,
    ) -> Result<Option<TreeCounts>, Error> {
        let dim = order.steps().len();
        let mut parents: IndexVec<Step, Option<Step>> = IndexVec::constant(dim, None);
        let mut visited: IndexVec<Step, Option<Step>> = IndexVec::constant(dim, None);
        let mut counts: IndexVec<Step, usize> = IndexVec::constant(dim, 0);
        for (step, &row) in order.steps().iter() {
            let mut ops = 1_u64;
            *visited.get_checked_mut(step)? = Some(step);
            let (cols, _) = matrix.row(row).ok_or(Error::DimensionMismatch)?;
            for &col in cols {
                if !split.is_sparse(col) {
                    continue;
                }
                let (rows, _) = matrix.col(col).ok_or(Error::DimensionMismatch)?;
                ops += usize_to_u64(rows.len());
                for &other in rows {
                    let mut cursor = *order.ranks().get_checked(other)?;
                    if cursor > step {
                        continue;
                    }
                    while *visited.get_checked(cursor)? != Some(step) {
                        *visited.get_checked_mut(cursor)? = Some(step);
                        *counts.get_checked_mut(cursor)? += 1;
                        cursor = *parents.get_checked_mut(cursor)?.get_or_insert(step);
                        ops += 1;
                    }
                }
            }
            let _ = control.record(CounterFamily::Factorisation, Ops::new(ops));
            if control.is_stopped() {
                return Ok(None);
            }
        }
        Ok(Some(TreeCounts { parents, counts }))
    }

    /// Pass 2: fills sorted off-diagonal row indices of each column of `L`.
    fn fill_row_indices(
        matrix: &Matrix<StdRow, StdCol, f64>,
        split: &DenseSplit,
        order: &Elimination,
        parents: &IndexVec<Step, Option<Step>>,
        col_ptrs: &[usize],
        control: &mut RunControl<'_>,
    ) -> Result<Option<Vec<Step>>, Error> {
        let dim = order.steps().len();
        let nnz = *col_ptrs.last().ok_or(Error::DimensionMismatch)?;
        let mut row_idx = vec![Step::new(0); nnz];
        let mut visited: IndexVec<Step, Option<Step>> = IndexVec::constant(dim, None);
        let mut write_pos: Vec<usize> = col_ptrs
            .get(..dim)
            .ok_or(Error::DimensionMismatch)?
            .to_vec();
        for (step, &row) in order.steps().iter() {
            let mut ops = 1_u64;
            *visited.get_checked_mut(step)? = Some(step);
            let (cols, _) = matrix.row(row).ok_or(Error::DimensionMismatch)?;
            for &col in cols {
                if !split.is_sparse(col) {
                    continue;
                }
                let (rows, _) = matrix.col(col).ok_or(Error::DimensionMismatch)?;
                ops += usize_to_u64(rows.len());
                for &other in rows {
                    let mut cursor = *order.ranks().get_checked(other)?;
                    if cursor > step {
                        continue;
                    }
                    while *visited.get_checked(cursor)? != Some(step) {
                        *visited.get_checked_mut(cursor)? = Some(step);
                        let pos = write_pos
                            .get_mut(u32_to_usize(cursor.get()))
                            .ok_or(Error::DimensionMismatch)?;
                        *row_idx.get_mut(*pos).ok_or(Error::DimensionMismatch)? = step;
                        *pos = pos.checked_add(1).ok_or(Error::DimensionMismatch)?;
                        cursor = (*parents.get_checked(cursor)?).ok_or(Error::DimensionMismatch)?;
                        ops += 1;
                    }
                }
            }
            let _ = control.record(CounterFamily::Factorisation, Ops::new(ops));
            if control.is_stopped() {
                return Ok(None);
            }
        }
        let expected_ends = col_ptrs.get(1..).ok_or(Error::DimensionMismatch)?;
        if write_pos.as_slice() != expected_ends {
            return Err(Error::DimensionMismatch);
        }
        Ok(Some(row_idx))
    }

    /// Returns the number of rows (and columns) in the normal equations.
    pub(super) fn dim(&self) -> usize {
        self.order.steps().len()
    }

    /// Returns the number of strictly lower-triangular nonzeros in `L`.
    pub(super) fn nnz(&self) -> usize {
        self.row_idx.len()
    }

    /// Returns the elimination order.
    pub(super) const fn order(&self) -> &Elimination {
        &self.order
    }

    /// Returns the elimination tree parent table.
    pub(super) const fn parents(&self) -> &IndexVec<Step, Option<Step>> {
        &self.parents
    }

    /// Returns the flat CSC column pointer table of length `dim + 1`.
    pub(super) fn col_ptrs(&self) -> &[usize] {
        &self.col_ptrs
    }

    /// Returns the flat CSC row index table of length `nnz`.
    pub(super) fn row_idx(&self) -> &[Step] {
        &self.row_idx
    }

    /// Returns the column split between `M_s` and the dense Schur complement.
    pub(super) const fn split(&self) -> &DenseSplit {
        &self.split
    }

    /// Returns the CSC slice range for column `step`.
    pub(super) fn col_range(&self, step: Step) -> Option<Range<usize>> {
        let idx = u32_to_usize(step.get());
        let start = *self.col_ptrs.get(idx)?;
        let end = *self.col_ptrs.get(idx.checked_add(1)?)?;
        Some(start..end)
    }
}
