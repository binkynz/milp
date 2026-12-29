//! Static symbolic analysis for sparse normal equations `A_s D_s A_s^T`: shared row-pattern
//! walker, elimination tree (`etree`), sorted CSC pattern of `L`, fundamental supernode layout,
//! and pre-permuted sparse column arrays for single-pass lower-triangle numeric assembly.

use milp_core::clock::{CounterFamily, Ops};
use milp_core::util::usize_to_u64;

use super::cholesky::FACTOR_BLOCK_FLOPS;
use super::ordering::cost::select_best_ordering;
use super::ordering::{Adjacency, DenseSplit, Ordering};
use super::standard::StandardForm;
use super::supernode::SupernodePattern;
use crate::engine::types::{Error, RunControl};

struct EtreePattern {
    parent: Vec<Option<usize>>,
    l_col_ptr: Vec<usize>,
    l_row_idx: Vec<usize>,
}

struct SparseCols {
    ptr: Vec<usize>,
    row: Vec<usize>,
    val: Vec<f64>,
}

/// Precomputed static symbolic `LDL^T` pattern shared across all IPM iterations with zero
/// dynamic reallocation inside the solver loop.
#[derive(Clone, Debug)]
pub(super) struct SymbolicFactor {
    pub(super) dim: usize,
    pub(super) ordering: Ordering,
    pub(super) dense: DenseSplit,
    /// Fundamental supernode layout and column-major dense panel offsets.
    pub(super) supernodes: SupernodePattern,
    /// Total nonzero count across columns assigned to the dense SMW complement.
    pub(super) dense_nnz: usize,
    /// CSC pointers into `sparse_col_row` / `sparse_col_val` (empty slice for dense columns).
    pub(super) sparse_col_ptr: Vec<usize>,
    /// Permuted row indices sorted ascending within each sparse column.
    pub(super) sparse_col_row: Vec<usize>,
    /// Coefficient values aligned with `sparse_col_row`.
    pub(super) sparse_col_val: Vec<f64>,
}

/// Visits every unique off-diagonal sparse neighbor `old_i` of original row `old_k` induced by
/// columns of `std_lp` not in `dense`, calling `visit(old_i)` once per neighbor.
pub(super) fn walk_row_pattern(
    std_lp: &StandardForm,
    dense: &DenseSplit,
    old_k: usize,
    mark: &mut [usize],
    stamp: usize,
    mut visit: impl FnMut(usize) -> Result<(), Error>,
) -> Result<usize, Error> {
    *mark.get_mut(old_k).ok_or(Error::DimensionMismatch)? = stamp;
    let (cols, _) = std_lp.row(old_k)?;
    let mut visited = 0_usize;
    for &std_col in cols {
        let col_idx = std_col.index();
        if dense.is_dense(col_idx) {
            continue;
        }
        let (rows, _) = std_lp.col(col_idx)?;
        for &row in rows {
            let old_i = row.index();
            let slot = mark.get_mut(old_i).ok_or(Error::DimensionMismatch)?;
            if *slot != stamp {
                *slot = stamp;
                visited = visited.saturating_add(1);
                visit(old_i)?;
            }
        }
    }
    Ok(visited)
}

impl SymbolicFactor {
    /// Builds the dense-column split, deterministic ordering tournament (AMD, AMF, and level-set
    /// Nested Dissection), elimination tree, static CSC `L` pattern, and supernodes for `std_lp`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::LimitReached`] when `control` stops, or [`Error::DimensionMismatch`] on
    /// malformed matrix dimensions.
    pub(super) fn build(
        std_lp: &StandardForm,
        control: &mut RunControl<'_>,
    ) -> Result<Self, Error> {
        let dense = DenseSplit::detect(std_lp, control)?;
        Self::build_with_dense(std_lp, dense, control)
    }

    /// Builds symbolic structures using an explicit [`DenseSplit`] (also used in SMW unit tests).
    ///
    /// # Errors
    ///
    /// Returns [`Error::LimitReached`] when `control` stops, or [`Error::DimensionMismatch`] on
    /// malformed matrix dimensions.
    pub(super) fn build_with_dense(
        std_lp: &StandardForm,
        dense: DenseSplit,
        control: &mut RunControl<'_>,
    ) -> Result<Self, Error> {
        let adj = build_adjacency_graph(std_lp, &dense, control)?;
        let ordering = select_best_ordering(&adj, control)?;
        Self::from_ordering(std_lp, ordering, dense, control)
    }

    /// Constructs elimination tree, CSC `L` pattern, supernodes, and pre-permuted sparse columns
    /// for a caller-supplied [`Ordering`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::LimitReached`] when `control` stops, or [`Error::DimensionMismatch`] on
    /// malformed ordering or matrix dimensions.
    pub(super) fn from_ordering(
        std_lp: &StandardForm,
        ordering: Ordering,
        dense: DenseSplit,
        control: &mut RunControl<'_>,
    ) -> Result<Self, Error> {
        let dim = std_lp.row_count;
        let perm = ordering.perm();
        let inv_perm = ordering.inv_perm();
        if perm.len() != dim || inv_perm.len() != dim {
            return Err(Error::DimensionMismatch);
        }

        let etree = build_etree_and_pattern(std_lp, perm, inv_perm, &dense, control)?;
        let supernodes =
            SupernodePattern::build(dim, &etree.parent, &etree.l_col_ptr, &etree.l_row_idx)?;
        let sup_flops = usize_to_u64(dim.saturating_add(etree.l_row_idx.len()));
        control.charge_ops_or_stop(
            CounterFamily::Factorisation,
            Ops::new(sup_flops.div_ceil(FACTOR_BLOCK_FLOPS).max(1)),
        )?;
        let cols = build_permuted_sparse_cols(std_lp, inv_perm, &dense, control)?;
        let mut dense_nnz = 0_usize;
        for &col_idx in dense.cols() {
            let (rows, _) = std_lp.col(col_idx)?;
            dense_nnz = dense_nnz.saturating_add(rows.len());
        }

        Ok(Self {
            dim,
            ordering,
            dense,
            supernodes,
            dense_nnz,
            sparse_col_ptr: cols.ptr,
            sparse_col_row: cols.row,
            sparse_col_val: cols.val,
        })
    }
}

fn build_etree_and_pattern(
    std_lp: &StandardForm,
    perm: &[usize],
    inv_perm: &[usize],
    dense: &DenseSplit,
    control: &mut RunControl<'_>,
) -> Result<EtreePattern, Error> {
    let dim = std_lp.row_count;
    let mut parent = vec![None::<usize>; dim];
    let mut col_tail = vec![usize::MAX; dim];
    let mut col_len = vec![0_usize; dim];
    let mut arena_row: Vec<usize> = Vec::new();
    let mut arena_prev: Vec<usize> = Vec::new();
    let mut row_mark = vec![0_usize; dim];
    let mut tree_mark = vec![0_usize; dim];
    let mut stamp = 0_usize;
    let mut stack = Vec::new();
    let mut upper_nbrs = Vec::new();

    for new_k in 0..dim {
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            row_mark.fill(0);
            tree_mark.fill(0);
            stamp = 1;
        }
        let old_k = *perm.get(new_k).ok_or(Error::DimensionMismatch)?;
        *tree_mark.get_mut(new_k).ok_or(Error::DimensionMismatch)? = stamp;
        stack.clear();
        upper_nbrs.clear();

        let ops = walk_row_pattern(std_lp, dense, old_k, &mut row_mark, stamp, |old_i| {
            let new_i = *inv_perm.get(old_i).ok_or(Error::DimensionMismatch)?;
            if new_i < new_k {
                upper_nbrs.push(new_i);
            }
            Ok(())
        })?;

        for &new_i in &upper_nbrs {
            let mut cur = new_i;
            loop {
                let tm = tree_mark.get_mut(cur).ok_or(Error::DimensionMismatch)?;
                if *tm == stamp {
                    break;
                }
                *tm = stamp;
                stack.push(cur);
                let par = parent.get_mut(cur).ok_or(Error::DimensionMismatch)?;
                if let Some(p) = *par {
                    cur = p;
                } else {
                    *par = Some(new_k);
                    break;
                }
            }
        }

        // Append `new_k` onto each ancestor column's flat reverse-linked arena list.
        for &j in &stack {
            let tail = col_tail.get_mut(j).ok_or(Error::DimensionMismatch)?;
            let node_id = arena_row.len();
            arena_row.push(new_k);
            arena_prev.push(*tail);
            *tail = node_id;
            let len = col_len.get_mut(j).ok_or(Error::DimensionMismatch)?;
            *len = len.saturating_add(1);
        }

        if new_k.trailing_zeros() >= 4 || ops > 64 {
            let charge = usize_to_u64(ops.saturating_add(stack.len()).max(1));
            control.charge_ops_or_stop(
                CounterFamily::Factorisation,
                Ops::new(charge.div_ceil(FACTOR_BLOCK_FLOPS)),
            )?;
        }
    }

    let mut l_col_ptr = Vec::with_capacity(dim.saturating_add(1));
    l_col_ptr.push(0);
    let mut total_nnz = 0_usize;
    for &len in &col_len {
        total_nnz = total_nnz.checked_add(len).ok_or(Error::DimensionMismatch)?;
        l_col_ptr.push(total_nnz);
    }
    // Walking each column's linked list backward yields strictly descending row indices;
    // filling each CSC slice from the back produces strictly ascending indices without sorting.
    let mut l_row_idx = vec![0_usize; total_nnz];
    for j in 0..dim {
        let start = *l_col_ptr.get(j).ok_or(Error::DimensionMismatch)?;
        let mut write = *l_col_ptr
            .get(j.saturating_add(1))
            .ok_or(Error::DimensionMismatch)?;
        let mut cur = *col_tail.get(j).ok_or(Error::DimensionMismatch)?;
        while cur != usize::MAX {
            write = write.checked_sub(1).ok_or(Error::DimensionMismatch)?;
            *l_row_idx.get_mut(write).ok_or(Error::DimensionMismatch)? =
                *arena_row.get(cur).ok_or(Error::DimensionMismatch)?;
            cur = *arena_prev.get(cur).ok_or(Error::DimensionMismatch)?;
        }
        if write != start {
            return Err(Error::DimensionMismatch);
        }
    }
    Ok(EtreePattern {
        parent,
        l_col_ptr,
        l_row_idx,
    })
}

fn build_permuted_sparse_cols(
    std_lp: &StandardForm,
    inv_perm: &[usize],
    dense: &DenseSplit,
    control: &mut RunControl<'_>,
) -> Result<SparseCols, Error> {
    let n_cols = std_lp.col_count();
    let mut ptr = Vec::with_capacity(n_cols.saturating_add(1));
    let mut row_out = Vec::with_capacity(std_lp.by_col.nnz());
    let mut val_out = Vec::with_capacity(std_lp.by_col.nnz());
    let mut buf: Vec<(usize, f64)> = Vec::new();
    let mut ops_acc = 0_u64;
    ptr.push(0);

    for col_idx in 0..n_cols {
        if !dense.is_dense(col_idx) {
            let (rows, vals) = std_lp.col(col_idx)?;
            buf.clear();
            buf.reserve(rows.len());
            for (&r, &v) in rows.iter().zip(vals) {
                if v.total_cmp(&0.0).is_ne() {
                    let new_r = *inv_perm.get(r.index()).ok_or(Error::DimensionMismatch)?;
                    buf.push((new_r, v));
                }
            }
            buf.sort_unstable_by_key(|&(r, _)| r);
            for &(r, v) in &buf {
                row_out.push(r);
                val_out.push(v);
            }
            let len = buf.len();
            let log_len = usize::BITS.saturating_sub(len.leading_zeros());
            let sort_cost = len.saturating_mul(log_len as usize);
            ops_acc =
                ops_acc.saturating_add(usize_to_u64(rows.len().saturating_add(sort_cost).max(1)));
            if ops_acc >= 4096 {
                let charge = ops_acc.div_ceil(FACTOR_BLOCK_FLOPS);
                ops_acc = 0;
                control.charge_ops_or_stop(CounterFamily::Factorisation, Ops::new(charge))?;
            }
        }
        ptr.push(row_out.len());
    }
    if ops_acc > 0 {
        control.charge_ops_or_stop(
            CounterFamily::Factorisation,
            Ops::new(ops_acc.div_ceil(FACTOR_BLOCK_FLOPS)),
        )?;
    }
    Ok(SparseCols {
        ptr,
        row: row_out,
        val: val_out,
    })
}

fn build_adjacency_graph(
    std_lp: &StandardForm,
    dense: &DenseSplit,
    control: &mut RunControl<'_>,
) -> Result<Adjacency, Error> {
    let dim = std_lp.row_count;
    let mut ptr = Vec::with_capacity(dim.saturating_add(1));
    let mut idx = Vec::with_capacity(std_lp.by_col.nnz().min(dim.saturating_mul(16)));
    let mut mark = vec![0_usize; dim];
    let mut stamp = 0_usize;
    let mut ops_acc = 0_u64;
    ptr.push(0);

    for old_k in 0..dim {
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            mark.fill(0);
            stamp = 1;
        }
        let visited = walk_row_pattern(std_lp, dense, old_k, &mut mark, stamp, |old_i| {
            idx.push(old_i);
            Ok(())
        })?;
        ptr.push(idx.len());
        ops_acc = ops_acc.saturating_add(usize_to_u64(visited.max(1)));
        if ops_acc >= 4096 || (old_k & 63) == 63 {
            let charge = ops_acc.div_ceil(FACTOR_BLOCK_FLOPS).max(1);
            ops_acc = 0;
            control.charge_ops_or_stop(CounterFamily::Factorisation, Ops::new(charge))?;
        }
    }
    if ops_acc > 0 {
        control.charge_ops_or_stop(
            CounterFamily::Factorisation,
            Ops::new(ops_acc.div_ceil(FACTOR_BLOCK_FLOPS).max(1)),
        )?;
    }
    Adjacency::new(ptr, idx)
}
