//! Deterministic approximate minimum-degree (AMD) fill-reducing ordering and dense-column
//! splitting (`DenseSplit`) for the barrier normal equations `A D A^T`.

use milp_core::clock::{CounterFamily, Ops};
use milp_core::index::BitSet;
use milp_core::util::usize_to_u64;

use super::standard::{StandardForm, StdCol};
use crate::types::{Error, LpRow, RunControl};

const DEFAULT_MIN_ROWS_FOR_SPLIT: usize = 32;
const DEFAULT_MAX_DENSE_COLS: usize = 64;
const MAX_CLIQUE_DEGREE: usize = 96;

/// Permutation pair mapping between original row indices and elimination order.
///
/// `perm[new] = old` and `inv_perm[old] = new`, validated as a bijection on construction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Ordering {
    perm: Vec<usize>,
    inv_perm: Vec<usize>,
}

impl Ordering {
    /// Constructs a validated bijection `perm` / `inv_perm` on `0..perm.len()`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if lengths differ or indices do not form a bijection.
    pub(super) fn new(perm: Vec<usize>, inv_perm: Vec<usize>) -> Result<Self, Error> {
        let dim = perm.len();
        if inv_perm.len() != dim {
            return Err(Error::DimensionMismatch);
        }
        for (new_idx, &old_idx) in perm.iter().enumerate() {
            if inv_perm.get(old_idx).copied() != Some(new_idx) {
                return Err(Error::DimensionMismatch);
            }
        }
        Ok(Self { perm, inv_perm })
    }

    /// Identity permutation on `0..dim`.
    #[must_use]
    pub(super) fn identity(dim: usize) -> Self {
        let perm: Vec<usize> = (0..dim).collect();
        let inv_perm = perm.clone();
        Self { perm, inv_perm }
    }

    /// Forward permutation `perm[new] = old`.
    #[must_use]
    pub(super) fn perm(&self) -> &[usize] {
        &self.perm
    }

    /// Inverse permutation `inv_perm[old] = new`.
    #[must_use]
    pub(super) fn inv_perm(&self) -> &[usize] {
        &self.inv_perm
    }
}

/// Flat CSR symmetric adjacency graph with zero per-row heap allocations.
#[derive(Clone, Debug)]
pub(super) struct Adjacency {
    ptr: Vec<usize>,
    idx: Vec<usize>,
}

impl Adjacency {
    /// Constructs an adjacency graph from CSR arrays, validating pointer monotonicity and bounds.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] on malformed CSR offsets or out-of-range neighbors.
    pub(super) fn new(ptr: Vec<usize>, idx: Vec<usize>) -> Result<Self, Error> {
        let Some(&last) = ptr.last() else {
            return Err(Error::DimensionMismatch);
        };
        if ptr.first().copied() != Some(0) || last != idx.len() {
            return Err(Error::DimensionMismatch);
        }
        let dim = ptr.len().saturating_sub(1);
        for pair in ptr.windows(2) {
            let (Some(&a), Some(&b)) = (pair.first(), pair.get(1)) else {
                return Err(Error::DimensionMismatch);
            };
            if a > b {
                return Err(Error::DimensionMismatch);
            }
        }
        if idx.iter().any(|&v| v >= dim) {
            return Err(Error::DimensionMismatch);
        }
        Ok(Self { ptr, idx })
    }

    /// Number of vertices in the graph.
    #[must_use]
    pub(super) fn dim(&self) -> usize {
        self.ptr.len().saturating_sub(1)
    }

    /// Neighbor slice for vertex `u`.
    pub(super) fn neighbors(&self, u: usize) -> Result<&[usize], Error> {
        let start = *self.ptr.get(u).ok_or(Error::DimensionMismatch)?;
        let end = *self
            .ptr
            .get(u.saturating_add(1))
            .ok_or(Error::DimensionMismatch)?;
        self.idx.get(start..end).ok_or(Error::DimensionMismatch)
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "caller pre-validates idx < dim <= u32::MAX once at entry"
)]
const fn row_key(idx: usize) -> LpRow {
    LpRow::new(idx as u32)
}

/// Partition separating dense columns from the sparse normal-equations graph so dense columns
/// are handled via Sherman-Morrison-Woodbury instead of blowing up Cholesky fill-in.
#[derive(Clone, Debug)]
pub(super) struct DenseSplit {
    /// Standard-form column indices routed through the dense SMW update (sorted ascending).
    cols: Vec<usize>,
    mask: BitSet<StdCol>,
}

impl DenseSplit {
    /// Standard-form column indices routed through the dense SMW update (sorted ascending).
    #[must_use]
    pub(super) fn cols(&self) -> &[usize] {
        &self.cols
    }

    /// Empty split (all columns treated as sparse).
    #[must_use]
    pub(super) fn empty(col_count: u32) -> Self {
        Self {
            cols: Vec::new(),
            mask: BitSet::new(col_count),
        }
    }

    /// Returns `true` when standard-form column `idx` belongs to the dense SMW block.
    #[must_use]
    pub(super) fn is_dense(&self, idx: usize) -> bool {
        u32::try_from(idx).is_ok_and(|raw| self.mask.contains(StdCol::new(raw)))
    }

    /// Detects dense columns using default heuristics calibrated for sparse LP normal equations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if column counts overflow `u32`.
    pub(super) fn detect(std_lp: &StandardForm) -> Result<Self, Error> {
        let min_nnz = (std_lp.row_count / 10).max(20);
        let max_cols = DEFAULT_MAX_DENSE_COLS.min(std_lp.row_count / 4);
        Self::detect_with_threshold(std_lp, DEFAULT_MIN_ROWS_FOR_SPLIT, min_nnz, max_cols)
    }

    /// Detects dense columns with explicit thresholds (also used directly in unit tests).
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if column counts overflow `u32`.
    pub(super) fn detect_with_threshold(
        std_lp: &StandardForm,
        min_rows: usize,
        min_col_nnz: usize,
        max_dense_cols: usize,
    ) -> Result<Self, Error> {
        let col_u32 = u32::try_from(std_lp.col_count()).map_err(|_| Error::DimensionMismatch)?;
        if std_lp.row_count < min_rows || max_dense_cols == 0 {
            return Ok(Self::empty(col_u32));
        }

        let mut cands: Vec<(usize, usize)> = Vec::new();
        for idx in 0..std_lp.col_count() {
            let (rows, _) = std_lp.col(idx)?;
            if rows.len() >= min_col_nnz {
                cands.push((rows.len(), idx));
            }
        }
        // Deterministically pick densest columns first, breaking ties by lowest index.
        cands.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        cands.truncate(max_dense_cols);

        let mut cols: Vec<usize> = cands.into_iter().map(|(_, idx)| idx).collect();
        cols.sort_unstable();
        let mut mask = BitSet::new(col_u32);
        for &idx in &cols {
            let raw = u32::try_from(idx).map_err(|_| Error::DimensionMismatch)?;
            let _ = mask.insert(StdCol::new(raw));
        }
        Ok(Self { cols, mask })
    }
}

/// Computes a deterministic approximate minimum-degree ordering for the symmetric off-diagonal
/// adjacency lists `adj` (length `dim`), breaking ties by lowest original index.
///
/// Dense hubs exceeding `MAX_CLIQUE_DEGREE` are postponed to the end of the elimination order
/// so clique updates stay bounded in both time and memory.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] on malformed adjacency indices or [`Error::LimitReached`]
/// when `control` stops.
pub(super) fn compute_amd_ordering(
    adj: &Adjacency,
    control: &mut RunControl<'_>,
) -> Result<Ordering, Error> {
    let dim = adj.dim();
    if dim <= 2 {
        return Ok(Ordering::identity(dim));
    }
    let dim_u32 = u32::try_from(dim).map_err(|_| Error::DimensionMismatch)?;
    let mut alive = BitSet::new(dim_u32);
    let mut work_adj: Vec<Vec<usize>> = Vec::with_capacity(dim);
    let mut degree = Vec::with_capacity(dim);
    let mut postponed: Vec<usize> = Vec::new();
    let mut post_mark = BitSet::new(dim_u32);

    // Bucketed doubly-linked degree lists: push/remove are O(1); min-degree pick advances past
    // empty buckets and scans the active bucket linearly for lowest-index deterministic tie-breaks.
    let mut head = vec![usize::MAX; dim];
    let mut next = vec![usize::MAX; dim];
    let mut prev = vec![usize::MAX; dim];

    for u in 0..dim {
        let nbrs = adj.neighbors(u)?;
        work_adj.push(nbrs.to_vec());
        let u_id = row_key(u);
        let _ = alive.insert(u_id);
        let deg = nbrs.len().min(dim.saturating_sub(1));
        degree.push(deg);
        if deg > MAX_CLIQUE_DEGREE {
            postponed.push(u);
            let _ = post_mark.insert(u_id);
        } else {
            bucket_push(&mut head, &mut next, &mut prev, u, deg)?;
        }
    }

    let mut perm = Vec::with_capacity(dim);
    let mut inv_perm = vec![0_usize; dim];
    let mut mark = vec![0_usize; dim];
    let mut stamp = 0_usize;
    let mut min_deg = 0_usize;
    let mut neighbors = Vec::new();
    let mut filtered = Vec::new();

    for step in 0..dim {
        if step.trailing_zeros() >= 5 && !control.charge_ops(CounterFamily::Detection, Ops::new(32))
        {
            return Err(Error::LimitReached);
        }

        let Some(pivot) = pop_min_degree(&mut head, &mut next, &mut prev, &mut min_deg)? else {
            break;
        };
        let p_id = row_key(pivot);
        if !alive.contains(p_id) {
            continue;
        }
        alive.remove(p_id);
        *inv_perm.get_mut(pivot).ok_or(Error::DimensionMismatch)? = perm.len();
        perm.push(pivot);

        // Collect currently alive, non-postponed neighbors.
        neighbors.clear();
        let raw_nbrs = std::mem::take(work_adj.get_mut(pivot).ok_or(Error::DimensionMismatch)?);
        for v in raw_nbrs {
            if v >= dim {
                return Err(Error::DimensionMismatch);
            }
            let v_id = row_key(v);
            if alive.contains(v_id) && !post_mark.contains(v_id) {
                neighbors.push(v);
            }
        }
        if neighbors.len() > MAX_CLIQUE_DEGREE {
            continue;
        }

        // Remove pivot from neighbors and form bounded clique among active neighbors.
        let mut ops = neighbors.len();
        for &u in &neighbors {
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                mark.fill(0);
                stamp = 1;
            }
            let u_id = row_key(u);
            let old_deg = *degree.get(u).ok_or(Error::DimensionMismatch)?;
            bucket_remove(&mut head, &mut next, &mut prev, u, old_deg)?;

            let list = work_adj.get_mut(u).ok_or(Error::DimensionMismatch)?;
            filtered.clear();
            for &w in list.iter() {
                if w >= dim {
                    return Err(Error::DimensionMismatch);
                }
                if w == pivot || !alive.contains(row_key(w)) {
                    continue;
                }
                *mark.get_mut(w).ok_or(Error::DimensionMismatch)? = stamp;
                filtered.push(w);
            }
            for &w in &neighbors {
                if w != u {
                    let m = mark.get_mut(w).ok_or(Error::DimensionMismatch)?;
                    if *m != stamp {
                        *m = stamp;
                        filtered.push(w);
                        ops = ops.saturating_add(1);
                    }
                }
            }
            std::mem::swap(list, &mut filtered);
            let new_deg = list.len().min(dim.saturating_sub(1));
            *degree.get_mut(u).ok_or(Error::DimensionMismatch)? = new_deg;
            if new_deg > MAX_CLIQUE_DEGREE {
                postponed.push(u);
                let _ = post_mark.insert(u_id);
            } else {
                bucket_push(&mut head, &mut next, &mut prev, u, new_deg)?;
                if new_deg < min_deg {
                    min_deg = new_deg;
                }
            }
        }
        if ops > 64 && !control.charge_ops(CounterFamily::Detection, Ops::new(usize_to_u64(ops))) {
            return Err(Error::LimitReached);
        }
    }

    // Append postponed dense rows deterministically by (ascending degree, ascending index).
    postponed.sort_unstable();
    postponed.dedup();
    let mut postponed_ranked: Vec<(usize, usize)> = postponed
        .into_iter()
        .map(|u| {
            let d = degree.get(u).copied().ok_or(Error::DimensionMismatch)?;
            Ok((d, u))
        })
        .collect::<Result<_, Error>>()?;
    postponed_ranked.sort_unstable();
    for (_, u) in postponed_ranked {
        let u_id = row_key(u);
        if alive.contains(u_id) {
            alive.remove(u_id);
            *inv_perm.get_mut(u).ok_or(Error::DimensionMismatch)? = perm.len();
            perm.push(u);
        }
    }
    // Safety sweep for any remaining node not yet placed.
    for u in 0..dim {
        let u_id = row_key(u);
        if alive.contains(u_id) {
            alive.remove(u_id);
            *inv_perm.get_mut(u).ok_or(Error::DimensionMismatch)? = perm.len();
            perm.push(u);
        }
    }

    Ordering::new(perm, inv_perm)
}

fn bucket_push(
    head: &mut [usize],
    next: &mut [usize],
    prev: &mut [usize],
    node: usize,
    deg: usize,
) -> Result<(), Error> {
    let h = head.get_mut(deg).ok_or(Error::DimensionMismatch)?;
    let old = *h;
    *h = node;
    *prev.get_mut(node).ok_or(Error::DimensionMismatch)? = usize::MAX;
    *next.get_mut(node).ok_or(Error::DimensionMismatch)? = old;
    if old != usize::MAX {
        *prev.get_mut(old).ok_or(Error::DimensionMismatch)? = node;
    }
    Ok(())
}

fn bucket_remove(
    head: &mut [usize],
    next: &mut [usize],
    prev: &mut [usize],
    node: usize,
    deg: usize,
) -> Result<(), Error> {
    let p = *prev.get(node).ok_or(Error::DimensionMismatch)?;
    let n = *next.get(node).ok_or(Error::DimensionMismatch)?;
    if p == usize::MAX {
        let h = head.get_mut(deg).ok_or(Error::DimensionMismatch)?;
        if *h == node {
            *h = n;
        }
    } else {
        *next.get_mut(p).ok_or(Error::DimensionMismatch)? = n;
    }
    if n != usize::MAX {
        *prev.get_mut(n).ok_or(Error::DimensionMismatch)? = p;
    }
    *prev.get_mut(node).ok_or(Error::DimensionMismatch)? = usize::MAX;
    *next.get_mut(node).ok_or(Error::DimensionMismatch)? = usize::MAX;
    Ok(())
}

fn pop_min_degree(
    head: &mut [usize],
    next: &mut [usize],
    prev: &mut [usize],
    min_deg: &mut usize,
) -> Result<Option<usize>, Error> {
    let limit = head.len();
    while *min_deg < limit {
        let cur = *head.get(*min_deg).ok_or(Error::DimensionMismatch)?;
        if cur != usize::MAX {
            // Pick deterministically the lowest-index node in the minimum-degree bucket.
            let mut best = cur;
            let mut scan = *next.get(cur).ok_or(Error::DimensionMismatch)?;
            while scan != usize::MAX {
                if scan < best {
                    best = scan;
                }
                scan = *next.get(scan).ok_or(Error::DimensionMismatch)?;
            }
            bucket_remove(head, next, prev, best, *min_deg)?;
            return Ok(Some(best));
        }
        *min_deg = min_deg.saturating_add(1);
    }
    Ok(None)
}
