//! Cheap elimination-tree column-count fill/flop estimator and deterministic multi-ordering
//! tournament selector (AMD, AMF, and level-set Nested Dissection).

use milp_core::clock::{CounterFamily, Ops};
use milp_core::util::usize_to_u64;

use super::super::cholesky::FACTOR_BLOCK_FLOPS;
use super::amf::compute_amf_ordering;
use super::nd::compute_nd_ordering;
use super::{Adjacency, Ordering, charge_if_large, compute_amd_ordering};
use crate::engine::types::{Error, RunControl};

const ND_MIN_DIM_FOR_TOURNAMENT: usize = 128;

/// Estimated symbolic fill-in and factorization flop cost for a candidate ordering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::engine::barrier) struct OrderingCost {
    /// Sum of `col_len[j] * (col_len[j] + 1)` over all strict-lower columns `j`.
    pub(in crate::engine::barrier) flop_count: u128,
    /// Exact number of strict-lower off-diagonal nonzeros in `L`.
    pub(in crate::engine::barrier) l_nnz: usize,
}

/// Computes exact strict-lower column counts `l_nnz` and `sum(col_len[j] * (col_len[j] + 1))`
/// from the elimination tree and offline lowest-common-ancestor union-find without allocating
/// `l_row_idx`.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] on malformed inputs or [`Error::LimitReached`] when
/// `control` stops.
pub(in crate::engine::barrier) fn estimate_ordering_cost(
    adj: &Adjacency,
    ordering: &Ordering,
    control: &mut RunControl<'_>,
) -> Result<OrderingCost, Error> {
    let dim = adj.dim();
    let perm = ordering.perm();
    let inv_perm = ordering.inv_perm();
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
    let mut parent = vec![None::<usize>; dim];
    let mut ancestor = vec![None::<usize>; dim];
    let mut ops_acc = 0_u64;
    for new_k in 0..dim {
        let old_k = *perm.get(new_k).ok_or(Error::DimensionMismatch)?;
        let nbrs = adj.neighbors(old_k)?;
        ops_acc = ops_acc.saturating_add(usize_to_u64(nbrs.len().max(1)));
        for &old_i in nbrs {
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
        charge_if_large(&mut ops_acc, 2048, CounterFamily::Factorisation, control)?;
    }

    // Phase 2: iterative postorder and leftmost descendant index `first[u]`.
    let Postorder {
        order: post,
        inv: inv_post,
        first,
    } = postorder_tree(&parent, &mut ops_acc, control)?;

    // Phase 3: exact strict-lower column counts via row-subtree leaves and offline LCA.
    let mut delta = vec![0_i64; dim];
    let mut maxfirst = vec![None::<usize>; dim];
    let mut prevleaf = vec![None::<usize>; dim];
    let mut uf: Vec<usize> = (0..dim).collect();

    for &j in &post {
        let first_j = *first.get(j).ok_or(Error::DimensionMismatch)?;
        let inv_j = *inv_post.get(j).ok_or(Error::DimensionMismatch)?;
        let old_j = *perm.get(j).ok_or(Error::DimensionMismatch)?;
        let nbrs = adj.neighbors(old_j)?;
        ops_acc = ops_acc.saturating_add(usize_to_u64(nbrs.len().max(1)));
        for &old_u in nbrs {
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
                uf_find(&mut uf, p)?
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
        charge_if_large(&mut ops_acc, 2048, CounterFamily::Factorisation, control)?;
    }
    if ops_acc > 0 {
        control.charge_ops_or_stop(
            CounterFamily::Factorisation,
            Ops::new(ops_acc.div_ceil(FACTOR_BLOCK_FLOPS).max(1)),
        )?;
    }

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

/// Iterative postorder traversal of an elimination forest.
pub(in crate::engine::barrier) struct Postorder {
    pub(in crate::engine::barrier) order: Vec<usize>,
    pub(in crate::engine::barrier) inv: Vec<usize>,
    /// Minimum `inv[v]` across every node `v` in `u`'s subtree (including `u`).
    pub(in crate::engine::barrier) first: Vec<usize>,
}

/// Computes an iterative postorder traversal and exact minimum subtree postorder index `first[u]`
/// for every node in the forest represented by `parent`.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] on malformed parent indices or [`Error::LimitReached`]
/// when `control` stops.
pub(in crate::engine::barrier) fn postorder_tree(
    parent: &[Option<usize>],
    ops_acc: &mut u64,
    control: &mut RunControl<'_>,
) -> Result<Postorder, Error> {
    let dim = parent.len();
    let mut first_child = vec![None::<usize>; dim];
    let mut next_sib = vec![None::<usize>; dim];
    let mut roots = Vec::new();
    for u in (0..dim).rev() {
        *ops_acc = ops_acc.saturating_add(1);
        if let Some(p) = *parent.get(u).ok_or(Error::DimensionMismatch)? {
            let fc = first_child.get_mut(p).ok_or(Error::DimensionMismatch)?;
            *next_sib.get_mut(u).ok_or(Error::DimensionMismatch)? = *fc;
            *fc = Some(u);
        } else {
            roots.push(u);
        }
        charge_if_large(ops_acc, 2048, CounterFamily::Factorisation, control)?;
    }

    let mut post = Vec::with_capacity(dim);
    let mut inv_post = vec![0_usize; dim];
    let mut first = vec![None::<usize>; dim];
    let mut dfs: Vec<(usize, bool)> = Vec::with_capacity(dim);
    for root in roots {
        dfs.push((root, false));
        while let Some((u, expanded)) = dfs.pop() {
            *ops_acc = ops_acc.saturating_add(1);
            if expanded {
                let k = post.len();
                post.push(u);
                *inv_post.get_mut(u).ok_or(Error::DimensionMismatch)? = k;
                // All children of `u` were already finalized and folded into `first[u]`.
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
            } else {
                dfs.push((u, true));
                let mut child = *first_child.get(u).ok_or(Error::DimensionMismatch)?;
                while let Some(c) = child {
                    dfs.push((c, false));
                    child = *next_sib.get(c).ok_or(Error::DimensionMismatch)?;
                }
            }
            charge_if_large(ops_acc, 2048, CounterFamily::Factorisation, control)?;
        }
    }
    let first_resolved = first
        .into_iter()
        .collect::<Option<Vec<usize>>>()
        .ok_or(Error::DimensionMismatch)?;
    Ok(Postorder {
        order: post,
        inv: inv_post,
        first: first_resolved,
    })
}

fn uf_find(uf: &mut [usize], mut x: usize) -> Result<usize, Error> {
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
/// Returns [`Error::DimensionMismatch`] on malformed adjacency indices or [`Error::LimitReached`]
/// when `control` stops.
pub(in crate::engine::barrier) fn select_best_ordering(
    adj: &Adjacency,
    control: &mut RunControl<'_>,
) -> Result<Ordering, Error> {
    let dim = adj.dim();
    if dim <= 2 {
        return Ok(Ordering::identity(dim));
    }

    let start_work = control.clock().now().get();
    let amd = compute_amd_ordering(adj, control)?;
    let mut best_cost = estimate_ordering_cost(adj, &amd, control)?;
    let mut best = amd;
    let amd_work = control.clock().now().get().saturating_sub(start_work);

    if has_budget_for_candidate(control, amd_work, dim) {
        let amf = compute_amf_ordering(adj, control)?;
        let cost = estimate_ordering_cost(adj, &amf, control)?;
        if (cost.flop_count, cost.l_nnz) < (best_cost.flop_count, best_cost.l_nnz) {
            best_cost = cost;
            best = amf;
        }
    }

    if dim >= ND_MIN_DIM_FOR_TOURNAMENT && has_budget_for_candidate(control, amd_work, dim) {
        let nd = compute_nd_ordering(adj, control)?;
        let cost = estimate_ordering_cost(adj, &nd, control)?;
        if (cost.flop_count, cost.l_nnz) < (best_cost.flop_count, best_cost.l_nnz) {
            best = nd;
        }
    }

    Ok(best)
}
