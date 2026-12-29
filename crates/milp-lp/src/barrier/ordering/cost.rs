//! Cheap elimination-tree column-count fill/flop estimator and deterministic multi-ordering
//! tournament selector (AMD, AMF, and level-set Nested Dissection).

use milp_core::clock::{CounterFamily, RunControl};
use milp_core::coord::LpRow;
use milp_core::index::{IndexVec, TableKind};
use milp_core::util::usize_to_u64;

use super::{Adjacency, OpsMeter, Ordering, PermRow};
use crate::error::Error;

const ND_MIN_DIM_FOR_TOURNAMENT: usize = 128;

/// Explicit DFS frame for iterative elimination-tree postorder traversal.
#[derive(Clone, Copy, Debug)]
enum PostorderFrame {
    Enter(PermRow),
    Exit(PermRow),
}

/// Estimated symbolic fill-in and factorization flop cost for a candidate ordering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OrderingCost {
    /// Sum of `col_len[j] * (col_len[j] + 1)` over all strict-lower columns `j`.
    pub(crate) flop_count: u128,
    /// Exact number of strict-lower off-diagonal nonzeros in `L`.
    pub(crate) l_nnz: usize,
}

/// Iterative postorder traversal of an elimination forest.
pub(crate) struct Postorder {
    pub(crate) order: Vec<PermRow>,
    pub(crate) inv: IndexVec<PermRow, usize>,
    /// Minimum `inv[v]` across every node `v` in `u`'s subtree (including `u`).
    pub(crate) first: IndexVec<PermRow, usize>,
}

impl Postorder {
    /// Computes an iterative postorder traversal and exact minimum subtree postorder index
    /// `first[u]` for every node in the forest represented by `parent`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] on malformed parent indices or [`Error::LimitReached`]
    /// when `control` stops.
    pub(crate) fn build(
        parent: &IndexVec<PermRow, Option<PermRow>>,
        meter: &mut OpsMeter,
        control: &mut RunControl<'_>,
    ) -> Result<Self, Error> {
        let dim = parent.len();
        let mut first_child: IndexVec<PermRow, Option<PermRow>> =
            IndexVec::try_constant(dim, None)?;
        let mut next_sib: IndexVec<PermRow, Option<PermRow>> = IndexVec::try_constant(dim, None)?;
        let mut roots = Vec::new();
        for u_idx in (0..dim).rev() {
            let u = PermRow::new(TableKind::Rows.check_u32(u_idx)?);
            meter.add(1);
            if let Some(p) = *parent.get(u).ok_or(Error::DimensionMismatch)? {
                let fc = first_child.get_mut(p).ok_or(Error::DimensionMismatch)?;
                *next_sib.get_mut(u).ok_or(Error::DimensionMismatch)? = *fc;
                *fc = Some(u);
            } else {
                roots.push(u);
            }
            meter.charge_if_large(2048, control)?;
        }

        let mut post = Vec::with_capacity(dim);
        let mut inv_post: IndexVec<PermRow, usize> = IndexVec::try_constant(dim, 0)?;
        let mut first: IndexVec<PermRow, Option<usize>> = IndexVec::try_constant(dim, None)?;
        let mut dfs: Vec<PostorderFrame> = Vec::with_capacity(dim);
        for root in roots {
            dfs.push(PostorderFrame::Enter(root));
            while let Some(frame) = dfs.pop() {
                meter.add(1);
                match frame {
                    PostorderFrame::Exit(u) => {
                        let k = post.len();
                        post.push(u);
                        *inv_post.get_mut(u).ok_or(Error::DimensionMismatch)? = k;
                        let fu = first
                            .get(u)
                            .copied()
                            .ok_or(Error::DimensionMismatch)?
                            .map_or(k, |cur| cur.min(k));
                        *first.get_mut(u).ok_or(Error::DimensionMismatch)? = Some(fu);
                        if let Some(p) = *parent.get(u).ok_or(Error::DimensionMismatch)? {
                            let fp = first.get_mut(p).ok_or(Error::DimensionMismatch)?;
                            *fp = Some(fp.map_or(fu, |cur| cur.min(fu)));
                        }
                    }
                    PostorderFrame::Enter(u) => {
                        dfs.push(PostorderFrame::Exit(u));
                        let mut child = *first_child.get(u).ok_or(Error::DimensionMismatch)?;
                        while let Some(c) = child {
                            dfs.push(PostorderFrame::Enter(c));
                            child = *next_sib.get(c).ok_or(Error::DimensionMismatch)?;
                        }
                    }
                }
                meter.charge_if_large(2048, control)?;
            }
        }
        let mut first_resolved = IndexVec::with_capacity(dim);
        for (_, &entry) in first.iter() {
            let val = entry.ok_or(Error::DimensionMismatch)?;
            let _ = first_resolved.push(val)?;
        }
        Ok(Self {
            order: post,
            inv: inv_post,
            first: first_resolved,
        })
    }
}

impl Ordering {
    /// Computes exact strict-lower column counts `l_nnz` and `sum(col_len[j] * (col_len[j] + 1))`
    /// from the elimination tree and offline lowest-common-ancestor union-find without allocating
    /// `l_row_idx`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] on malformed inputs or [`Error::LimitReached`] when
    /// `control` stops.
    pub(crate) fn estimate_cost(
        &self,
        adj: &Adjacency,
        control: &mut RunControl<'_>,
    ) -> Result<OrderingCost, Error> {
        let dim = adj.dim();
        let perm = self.perm();
        let inv_perm = self.inv_perm();
        if perm.len() != dim || inv_perm.len() != dim {
            return Err(Error::DimensionMismatch);
        }
        if dim == 0 {
            return Ok(OrderingCost {
                flop_count: 0,
                l_nnz: 0,
            });
        }

        // Phase 1: elimination tree in permuted order with path compression.
        let mut parent: IndexVec<PermRow, Option<PermRow>> = IndexVec::try_constant(dim, None)?;
        let mut ancestor: IndexVec<PermRow, Option<PermRow>> = IndexVec::try_constant(dim, None)?;
        let mut meter = OpsMeter::new(CounterFamily::Factorisation);
        for new_k_idx in 0..dim {
            let new_k = PermRow::new(TableKind::Rows.check_u32(new_k_idx)?);
            let old_k = *perm.get(new_k).ok_or(Error::DimensionMismatch)?;
            let nbrs = adj.neighbors(old_k.index())?;
            meter.add(usize_to_u64(nbrs.len().max(1)));
            for &old_i_raw in nbrs {
                let old_i = LpRow::new(TableKind::Rows.check_u32(old_i_raw)?);
                let new_i = *inv_perm.get(old_i).ok_or(Error::DimensionMismatch)?;
                if new_i < new_k {
                    let mut r = new_i;
                    loop {
                        let ar = *ancestor.get(r).ok_or(Error::DimensionMismatch)?;
                        if let Some(a) = ar {
                            if a == new_k {
                                break;
                            }
                            *ancestor.get_mut(r).ok_or(Error::DimensionMismatch)? = Some(new_k);
                            r = a;
                        } else {
                            *ancestor.get_mut(r).ok_or(Error::DimensionMismatch)? = Some(new_k);
                            *parent.get_mut(r).ok_or(Error::DimensionMismatch)? = Some(new_k);
                            break;
                        }
                    }
                }
            }
            meter.charge_if_large(2048, control)?;
        }

        // Phase 2: iterative postorder and leftmost descendant index `first[u]`.
        let Postorder {
            order: post,
            inv: inv_post,
            first,
        } = Postorder::build(&parent, &mut meter, control)?;

        // Phase 3: exact strict-lower column counts via row-subtree leaves and offline LCA.
        let mut delta: IndexVec<PermRow, i64> = IndexVec::try_constant(dim, 0)?;
        let mut maxfirst: IndexVec<PermRow, Option<usize>> = IndexVec::try_constant(dim, None)?;
        let mut prevleaf: IndexVec<PermRow, Option<PermRow>> = IndexVec::try_constant(dim, None)?;
        let mut uf: IndexVec<PermRow, PermRow> =
            IndexVec::try_from_iter((0..TableKind::Rows.check_u32(dim)?).map(PermRow::new))?;

        for &j in &post {
            let first_j = *first.get(j).ok_or(Error::DimensionMismatch)?;
            let inv_j = *inv_post.get(j).ok_or(Error::DimensionMismatch)?;
            let old_j = *perm.get(j).ok_or(Error::DimensionMismatch)?;
            let nbrs = adj.neighbors(old_j.index())?;
            meter.add(usize_to_u64(nbrs.len().max(1)));
            for &old_u_raw in nbrs {
                let old_u = LpRow::new(TableKind::Rows.check_u32(old_u_raw)?);
                let u = *inv_perm.get(old_u).ok_or(Error::DimensionMismatch)?;
                if u <= j {
                    continue;
                }
                let mf = maxfirst.get_mut(u).ok_or(Error::DimensionMismatch)?;
                if mf.is_some_and(|m| first_j <= m) {
                    continue;
                }
                *mf = Some(inv_j);
                let pl = prevleaf.get_mut(u).ok_or(Error::DimensionMismatch)?;
                let prev = *pl;
                *pl = Some(j);
                let q = if let Some(p) = prev {
                    Self::uf_find(&mut uf, p)?
                } else {
                    u
                };
                let dj = delta.get_mut(j).ok_or(Error::DimensionMismatch)?;
                *dj = dj.saturating_add(1);
                let dq = delta.get_mut(q).ok_or(Error::DimensionMismatch)?;
                *dq = dq.saturating_sub(1);
            }
            if let Some(pj) = *parent.get(j).ok_or(Error::DimensionMismatch)? {
                *uf.get_mut(j).ok_or(Error::DimensionMismatch)? = pj;
            }
            meter.charge_if_large(2048, control)?;
        }
        meter.flush(control)?;

        let mut l_nnz = 0_usize;
        let mut flop_count = 0_u128;
        for &j in &post {
            let count_j = *delta.get(j).ok_or(Error::DimensionMismatch)?;
            if let Some(pj) = *parent.get(j).ok_or(Error::DimensionMismatch)? {
                let dp = delta.get_mut(pj).ok_or(Error::DimensionMismatch)?;
                *dp = dp.saturating_add(count_j);
            }
            let c = usize::try_from(count_j).map_err(|_| Error::DimensionMismatch)?;
            l_nnz = l_nnz.saturating_add(c);
            let c_u = u128::from(usize_to_u64(c));
            flop_count = flop_count.saturating_add(c_u.saturating_mul(c_u.saturating_add(1)));
        }
        Ok(OrderingCost { flop_count, l_nnz })
    }

    fn uf_find(uf: &mut IndexVec<PermRow, PermRow>, mut x: PermRow) -> Result<PermRow, Error> {
        let mut root = x;
        loop {
            let p = *uf.get(root).ok_or(Error::DimensionMismatch)?;
            if p == root {
                break;
            }
            root = p;
        }
        while x != root {
            let slot = uf.get_mut(x).ok_or(Error::DimensionMismatch)?;
            let next = *slot;
            *slot = root;
            x = next;
        }
        Ok(root)
    }

    fn has_budget_for_candidate(control: &RunControl<'_>, amd_work: u64, dim: usize) -> bool {
        match control.remaining_budget() {
            None => true,
            Some(rem) => {
                let floor = usize_to_u64(dim).saturating_mul(16);
                rem.get() > amd_work.saturating_mul(8).max(floor)
            }
        }
    }

    /// Runs the deterministic ordering tournament (AMD, AMF, and level-set Nested Dissection),
    /// selecting the candidate with minimum `(flop_count, l_nnz, candidate_rank)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] on malformed adjacency indices or
    /// [`Error::LimitReached`] when `control` stops.
    pub(crate) fn select_best(
        adj: &Adjacency,
        control: &mut RunControl<'_>,
    ) -> Result<Self, Error> {
        let dim = adj.dim();
        if dim <= 2 {
            return Self::identity(dim);
        }

        let start_work = control.clock().now().get();
        let amd = Self::compute_amd(adj, control)?;
        let mut best_cost = amd.estimate_cost(adj, control)?;
        let mut best = amd;
        let amd_work = control.clock().now().get().saturating_sub(start_work);

        if Self::has_budget_for_candidate(control, amd_work, dim) {
            let amf = Self::compute_amf(adj, control)?;
            let cost = amf.estimate_cost(adj, control)?;
            if (cost.flop_count, cost.l_nnz) < (best_cost.flop_count, best_cost.l_nnz) {
                best_cost = cost;
                best = amf;
            }
        }

        if dim >= ND_MIN_DIM_FOR_TOURNAMENT
            && Self::has_budget_for_candidate(control, amd_work, dim)
        {
            let nd = Self::compute_nd(adj, control)?;
            let cost = nd.estimate_cost(adj, control)?;
            if (cost.flop_count, cost.l_nnz) < (best_cost.flop_count, best_cost.l_nnz) {
                best = nd;
            }
        }

        Ok(best)
    }
}
