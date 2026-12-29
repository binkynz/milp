//! Static symbolic analysis for sparse normal equations `A_s D_s A_s^T`: shared row-pattern
//! walker, elimination tree (`etree`), sorted CSC pattern of `L`, fundamental supernode layout,
//! and pre-permuted sparse column storage for single-pass lower-triangle numeric assembly.

use milp_core::clock::{CounterFamily, Ops, RunControl};
use milp_core::coord::LpRow;
use milp_core::index::{IndexVec, PackedOpt, TableKind, define_index_id};
use milp_core::sparse::Lines;
use milp_core::util::usize_to_u64;

use super::ordering::{Adjacency, DenseSplit, Ordering, PermRow};
use super::standard::{StandardForm, StdCol};
use super::supernode::SupernodePattern;
use crate::error::Error;
use crate::lp::FACTOR_BLOCK_FLOPS;

define_index_id! {
    /// Node index inside the transient reverse-linked CSC pattern arena.
    struct ArenaNode;
}

struct EtreePattern {
    parent: Vec<Option<PermRow>>,
    l_col_ptr: Vec<usize>,
    l_row_idx: Vec<PermRow>,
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
    /// Pre-permuted sparse columns sorted ascending by [`PermRow`] (empty line for dense cols).
    pub(super) sparse_cols: Lines<PermRow, f64>,
}

impl SymbolicFactor {
    /// Visits every unique off-diagonal sparse neighbor `old_i` of original row `old_k` induced by
    /// columns of `std_lp` not in `dense`, calling `visit(old_i)` once per neighbor.
    pub(super) fn walk_row_pattern(
        std_lp: &StandardForm,
        dense: &DenseSplit,
        old_k: LpRow,
        mark: &mut [usize],
        stamp: usize,
        mut visit: impl FnMut(LpRow) -> Result<(), Error>,
    ) -> Result<usize, Error> {
        *mark
            .get_mut(old_k.index())
            .ok_or(Error::DimensionMismatch)? = stamp;
        let (cols, _) = std_lp.row(old_k)?;
        let mut visited = 0_usize;
        for &std_col in cols {
            if dense.is_dense(std_col) {
                continue;
            }
            let (rows, _) = std_lp.col(std_col)?;
            for &row in rows {
                let slot = mark.get_mut(row.index()).ok_or(Error::DimensionMismatch)?;
                if *slot != stamp {
                    *slot = stamp;
                    visited = visited.saturating_add(1);
                    visit(row)?;
                }
            }
        }
        Ok(visited)
    }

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
        let adj = Self::build_adjacency_graph(std_lp, &dense, control)?;
        let ordering = Ordering::select_best(&adj, control)?;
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

        let etree = Self::build_etree_and_pattern(std_lp, perm, inv_perm, &dense, control)?;
        let supernodes =
            SupernodePattern::build(dim, &etree.parent, &etree.l_col_ptr, &etree.l_row_idx)?;
        let sup_flops = usize_to_u64(dim.saturating_add(etree.l_row_idx.len()));
        control.charge_ops_or_stop(
            CounterFamily::Factorisation,
            Ops::new(sup_flops.div_ceil(FACTOR_BLOCK_FLOPS).max(1)),
        )?;
        let sparse_cols = Self::build_permuted_sparse_cols(std_lp, inv_perm, &dense, control)?;
        let mut dense_nnz = 0_usize;
        for &std_col in dense.cols() {
            let (rows, _) = std_lp.col(std_col)?;
            dense_nnz = dense_nnz.saturating_add(rows.len());
        }

        Ok(Self {
            dim,
            ordering,
            dense,
            supernodes,
            dense_nnz,
            sparse_cols,
        })
    }

    fn build_etree_and_pattern(
        std_lp: &StandardForm,
        perm: &IndexVec<PermRow, LpRow>,
        inv_perm: &IndexVec<LpRow, PermRow>,
        dense: &DenseSplit,
        control: &mut RunControl<'_>,
    ) -> Result<EtreePattern, Error> {
        let dim = std_lp.row_count;
        let mut parent = vec![None::<PermRow>; dim];
        let mut col_tail: IndexVec<PermRow, PackedOpt<ArenaNode>> =
            IndexVec::try_constant(dim, PackedOpt::NONE)?;
        let mut col_len = vec![0_usize; dim];
        let mut arena_row: IndexVec<ArenaNode, PermRow> = IndexVec::new();
        let mut arena_prev: IndexVec<ArenaNode, PackedOpt<ArenaNode>> = IndexVec::new();
        let mut row_mark = vec![0_usize; dim];
        let mut tree_mark = vec![0_usize; dim];
        let mut stamp = 0_usize;
        let mut stack: Vec<PermRow> = Vec::new();
        let mut upper_nbrs: Vec<PermRow> = Vec::new();

        for new_k_idx in 0..dim {
            let new_k = PermRow::new(TableKind::Rows.check_u32(new_k_idx)?);
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                row_mark.fill(0);
                tree_mark.fill(0);
                stamp = 1;
            }
            let old_k = *perm.get(new_k).ok_or(Error::DimensionMismatch)?;
            *tree_mark
                .get_mut(new_k_idx)
                .ok_or(Error::DimensionMismatch)? = stamp;
            stack.clear();
            upper_nbrs.clear();

            let ops =
                Self::walk_row_pattern(std_lp, dense, old_k, &mut row_mark, stamp, |old_i| {
                    let new_i = *inv_perm.get(old_i).ok_or(Error::DimensionMismatch)?;
                    if new_i < new_k {
                        upper_nbrs.push(new_i);
                    }
                    Ok(())
                })?;

            for &new_i in &upper_nbrs {
                let mut cur = new_i;
                loop {
                    let tm = tree_mark
                        .get_mut(cur.index())
                        .ok_or(Error::DimensionMismatch)?;
                    if *tm == stamp {
                        break;
                    }
                    *tm = stamp;
                    stack.push(cur);
                    let par = parent
                        .get_mut(cur.index())
                        .ok_or(Error::DimensionMismatch)?;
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
                let prev = *tail;
                let node_id = arena_row.push(new_k)?;
                let _ = arena_prev.push(prev)?;
                *tail = PackedOpt::try_from(Some(node_id))?;
                let len = col_len.get_mut(j.index()).ok_or(Error::DimensionMismatch)?;
                *len = len.saturating_add(1);
            }

            if new_k_idx.trailing_zeros() >= 4 || ops > 64 {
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
        let mut l_row_idx = vec![PermRow::new(0); total_nnz];
        for j_idx in 0..dim {
            let j = PermRow::new(TableKind::Rows.check_u32(j_idx)?);
            let start = *l_col_ptr.get(j_idx).ok_or(Error::DimensionMismatch)?;
            let mut write = *l_col_ptr
                .get(j_idx.saturating_add(1))
                .ok_or(Error::DimensionMismatch)?;
            let mut cur = col_tail.get(j).ok_or(Error::DimensionMismatch)?.get();
            while let Some(node_id) = cur {
                write = write.checked_sub(1).ok_or(Error::DimensionMismatch)?;
                *l_row_idx.get_mut(write).ok_or(Error::DimensionMismatch)? =
                    *arena_row.get(node_id).ok_or(Error::DimensionMismatch)?;
                cur = arena_prev
                    .get(node_id)
                    .ok_or(Error::DimensionMismatch)?
                    .get();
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
        inv_perm: &IndexVec<LpRow, PermRow>,
        dense: &DenseSplit,
        control: &mut RunControl<'_>,
    ) -> Result<Lines<PermRow, f64>, Error> {
        let n_cols = std_lp.col_count();
        let row_u32 = TableKind::Rows.check_u32(std_lp.row_count)?;
        let mut lines = Lines::with_capacity(row_u32, n_cols, std_lp.matrix.nnz());
        let mut buf: Vec<(PermRow, f64)> = Vec::new();
        let mut ops_acc = 0_u64;

        for col_idx in 0..n_cols {
            let std_col = StdCol::new(TableKind::Columns.check_u32(col_idx)?);
            if dense.is_dense(std_col) {
                let _ = lines.push_line(core::iter::empty())?;
                continue;
            }
            let (rows, vals) = std_lp.col(std_col)?;
            buf.clear();
            buf.reserve(rows.len());
            for (&r, &v) in rows.iter().zip(vals) {
                if v.total_cmp(&0.0).is_ne() {
                    let new_r = *inv_perm.get(r).ok_or(Error::DimensionMismatch)?;
                    buf.push((new_r, v));
                }
            }
            buf.sort_unstable_by_key(|&(r, _)| r);
            let _ = lines.push_line(buf.iter().copied())?;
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
        if ops_acc > 0 {
            control.charge_ops_or_stop(
                CounterFamily::Factorisation,
                Ops::new(ops_acc.div_ceil(FACTOR_BLOCK_FLOPS)),
            )?;
        }
        Ok(lines)
    }

    fn build_adjacency_graph(
        std_lp: &StandardForm,
        dense: &DenseSplit,
        control: &mut RunControl<'_>,
    ) -> Result<Adjacency, Error> {
        let dim = std_lp.row_count;
        let mut ptr = Vec::with_capacity(dim.saturating_add(1));
        let mut idx = Vec::with_capacity(std_lp.matrix.nnz().min(dim.saturating_mul(16)));
        let mut mark = vec![0_usize; dim];
        let mut stamp = 0_usize;
        let mut ops_acc = 0_u64;
        ptr.push(0);

        for old_k_idx in 0..dim {
            let old_k = LpRow::new(TableKind::Rows.check_u32(old_k_idx)?);
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                mark.fill(0);
                stamp = 1;
            }
            let visited =
                Self::walk_row_pattern(std_lp, dense, old_k, &mut mark, stamp, |old_i| {
                    idx.push(old_i.index());
                    Ok(())
                })?;
            ptr.push(idx.len());
            ops_acc = ops_acc.saturating_add(usize_to_u64(visited.max(1)));
            if ops_acc >= 4096 || (old_k_idx & 63) == 63 {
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
}
