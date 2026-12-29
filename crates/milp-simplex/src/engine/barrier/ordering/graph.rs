//! Flat-arena quotient graph representing active variables and absorbed elimination elements
//! inside a single contiguous entry pool with periodic in-place compaction.

use milp_core::clock::CounterFamily;
use milp_core::util::usize_to_u64;

use super::{Adjacency, ElemStats, ScoreQueue, charge_if_large, flush_ops, next_stamp};
use crate::engine::types::{Error, RunControl};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NodeState {
    Var,
    Elem,
    Dead,
}

/// Reusable mark, stamp, and temporary adjacency buffers for [`QuotientGraph`] elimination,
/// kept separate from graph state to isolate allocation lifecycles.
pub(super) struct QuotientScratch {
    mark: Vec<usize>,
    stamp: usize,
    w_mark: Vec<usize>,
    w_stamp: usize,
    w_val: Vec<usize>,
    work_elems: Vec<usize>,
    work_lp: Vec<usize>,
    work_touched: Vec<usize>,
    work_elems_i: Vec<usize>,
    work_vars_i: Vec<usize>,
    ops_acc: u64,
}

impl QuotientScratch {
    /// Allocates reusable scratch buffers sized for a graph of dimension `dim`.
    #[must_use]
    pub(super) fn new(dim: usize) -> Self {
        Self {
            mark: vec![0_usize; dim],
            stamp: 0,
            w_mark: vec![0_usize; dim],
            w_stamp: 0,
            w_val: vec![0_usize; dim],
            work_elems: Vec::new(),
            work_lp: Vec::new(),
            work_touched: Vec::new(),
            work_elems_i: Vec::new(),
            work_vars_i: Vec::new(),
            ops_acc: 0,
        }
    }
}

/// Flat-arena quotient graph supporting approximate minimum-degree and minimum-fill elimination
/// without explicit pairwise clique expansion.
pub(super) struct QuotientGraph {
    dim: usize,
    pool: Vec<usize>,
    head: Vec<usize>,
    len: Vec<usize>,
    elen: Vec<usize>,
    state: Vec<NodeState>,
    live_total: usize,
    alive_count: usize,
}

impl QuotientGraph {
    /// Initializes a quotient graph from symmetric adjacency lists `adj`, deduplicating entries,
    /// stripping self-loops, and postponing dense hub vertices (`deg >= dense_thresh`) to the
    /// returned `(deg, vertex)` tail list sorted ascending for end-of-order elimination.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] on out-of-range neighbors or [`Error::LimitReached`]
    /// when `control` stops.
    pub(super) fn from_adjacency(
        adj: &Adjacency,
        dense_thresh: usize,
        scratch: &mut QuotientScratch,
        control: &mut RunControl<'_>,
    ) -> Result<(Self, Vec<(usize, usize)>), Error> {
        let dim = adj.dim();
        if scratch.mark.len() != dim {
            return Err(Error::DimensionMismatch);
        }
        let mut state = vec![NodeState::Var; dim];
        let mut postponed = Vec::new();
        let mut alive_count = dim;
        if dense_thresh < dim {
            for u in 0..dim {
                let raw_deg = adj.neighbors(u)?.len();
                if raw_deg >= dense_thresh {
                    *state.get_mut(u).ok_or(Error::DimensionMismatch)? = NodeState::Dead;
                    postponed.push((raw_deg, u));
                    alive_count = alive_count.saturating_sub(1);
                }
            }
            postponed.sort_unstable();
        }

        let mut pool = Vec::with_capacity(dim.saturating_mul(4));
        let mut head = Vec::with_capacity(dim);
        let mut len = Vec::with_capacity(dim);
        let mut ops_acc = 0_u64;

        for u in 0..dim {
            if *state.get(u).ok_or(Error::DimensionMismatch)? != NodeState::Var {
                head.push(0);
                len.push(0);
                continue;
            }
            let stamp = next_stamp(&mut scratch.mark, &mut scratch.stamp);
            let start = pool.len();
            for &v in adj.neighbors(u)? {
                if v >= dim {
                    return Err(Error::DimensionMismatch);
                }
                if v == u || *state.get(v).ok_or(Error::DimensionMismatch)? != NodeState::Var {
                    continue;
                }
                let m = scratch.mark.get_mut(v).ok_or(Error::DimensionMismatch)?;
                if *m != stamp {
                    *m = stamp;
                    pool.push(v);
                }
            }
            let deg = pool.len().saturating_sub(start);
            head.push(start);
            len.push(deg);
            ops_acc = ops_acc.saturating_add(usize_to_u64(deg.max(1)));
            charge_if_large(&mut ops_acc, 1024, CounterFamily::Factorisation, control)?;
        }
        flush_ops(&mut ops_acc, CounterFamily::Factorisation, control)?;

        let live_total = pool.len();
        Ok((
            Self {
                dim,
                pool,
                head,
                len,
                elen: vec![0_usize; dim],
                state,
                live_total,
                alive_count,
            },
            postponed,
        ))
    }

    /// Returns `true` when vertex `u` is still an active (non-postponed) variable.
    pub(super) fn is_alive(&self, u: usize) -> Result<bool, Error> {
        Ok(*self.state.get(u).ok_or(Error::DimensionMismatch)? == NodeState::Var)
    }

    /// Initial adjacency length (degree) for vertex `u`.
    pub(super) fn degree(&self, u: usize) -> Result<usize, Error> {
        self.len.get(u).copied().ok_or(Error::DimensionMismatch)
    }

    fn compact_if_needed(
        &mut self,
        needed: usize,
        ops_acc: &mut u64,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let dead_space = self.pool.len().saturating_sub(self.live_total);
        // Amortize the O(dim + live_total) compaction scan against dead entries; otherwise let
        // `Vec::extend_from_slice` grow with standard O(1) amortized doubling.
        if self.pool.len().saturating_add(needed) <= self.pool.capacity()
            || dead_space < self.live_total.saturating_add(self.dim)
        {
            return Ok(());
        }
        let target = self
            .live_total
            .saturating_mul(2)
            .saturating_add(self.dim)
            .saturating_add(needed)
            .saturating_add(64);
        let mut next_pool = Vec::with_capacity(target);
        for u in 0..self.dim {
            *ops_acc = ops_acc.saturating_add(1);
            let st = *self.state.get(u).ok_or(Error::DimensionMismatch)?;
            let l = *self.len.get(u).ok_or(Error::DimensionMismatch)?;
            if st == NodeState::Dead || l == 0 {
                *self.head.get_mut(u).ok_or(Error::DimensionMismatch)? = 0;
                charge_if_large(ops_acc, 2048, CounterFamily::Factorisation, control)?;
                continue;
            }
            let h = *self.head.get(u).ok_or(Error::DimensionMismatch)?;
            let slice = self
                .pool
                .get(h..h.saturating_add(l))
                .ok_or(Error::DimensionMismatch)?;
            let new_h = next_pool.len();
            next_pool.extend_from_slice(slice);
            *self.head.get_mut(u).ok_or(Error::DimensionMismatch)? = new_h;
            *ops_acc = ops_acc.saturating_add(usize_to_u64(l));
            charge_if_large(ops_acc, 2048, CounterFamily::Factorisation, control)?;
        }
        self.pool = next_pool;
        debug_assert!(self.head.iter().all(|&h| h <= self.pool.len()));
        Ok(())
    }

    /// Eliminates `pivot` into an element node, absorbs subsumed elements, and updates priority
    /// scores for every affected active neighbor in `queue`. Returns uncharged residual ops.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if an internal slice invariant is violated or
    /// [`Error::LimitReached`] when `control` stops.
    pub(super) fn eliminate_pivot(
        &mut self,
        pivot: usize,
        scratch: &mut QuotientScratch,
        queue: &mut ScoreQueue,
        score_fn: impl Fn(&ElemStats, usize) -> u64,
        control: &mut RunControl<'_>,
    ) -> Result<u64, Error> {
        let p_state = self.state.get_mut(pivot).ok_or(Error::DimensionMismatch)?;
        if *p_state != NodeState::Var {
            return Ok(0);
        }
        *p_state = NodeState::Dead;
        self.alive_count = self.alive_count.saturating_sub(1);

        let ph = *self.head.get(pivot).ok_or(Error::DimensionMismatch)?;
        let pl = *self.len.get(pivot).ok_or(Error::DimensionMismatch)?;
        let pel = *self.elen.get(pivot).ok_or(Error::DimensionMismatch)?;
        self.live_total = self.live_total.saturating_sub(pl);
        *self.len.get_mut(pivot).ok_or(Error::DimensionMismatch)? = 0;
        *self.elen.get_mut(pivot).ok_or(Error::DimensionMismatch)? = 0;

        let lp_stamp = next_stamp(&mut scratch.mark, &mut scratch.stamp);
        scratch.work_elems.clear();
        scratch.work_lp.clear();
        let mut ops_acc = usize_to_u64(pl.max(1));

        for idx in ph..ph.saturating_add(pel) {
            let e = *self.pool.get(idx).ok_or(Error::DimensionMismatch)?;
            if *self.state.get(e).ok_or(Error::DimensionMismatch)? == NodeState::Elem {
                scratch.work_elems.push(e);
            }
        }
        for idx in ph.saturating_add(pel)..ph.saturating_add(pl) {
            let v = *self.pool.get(idx).ok_or(Error::DimensionMismatch)?;
            if v != pivot && *self.state.get(v).ok_or(Error::DimensionMismatch)? == NodeState::Var {
                let m = scratch.mark.get_mut(v).ok_or(Error::DimensionMismatch)?;
                if *m != lp_stamp {
                    *m = lp_stamp;
                    scratch.work_lp.push(v);
                }
            }
        }
        charge_if_large(&mut ops_acc, 1024, CounterFamily::Factorisation, control)?;
        for e_idx in 0..scratch.work_elems.len() {
            let e = *scratch
                .work_elems
                .get(e_idx)
                .ok_or(Error::DimensionMismatch)?;
            let eh = *self.head.get(e).ok_or(Error::DimensionMismatch)?;
            let el = *self.len.get(e).ok_or(Error::DimensionMismatch)?;
            ops_acc = ops_acc.saturating_add(usize_to_u64(el.max(1)));
            for idx in eh..eh.saturating_add(el) {
                let v = *self.pool.get(idx).ok_or(Error::DimensionMismatch)?;
                if v != pivot
                    && *self.state.get(v).ok_or(Error::DimensionMismatch)? == NodeState::Var
                {
                    let m = scratch.mark.get_mut(v).ok_or(Error::DimensionMismatch)?;
                    if *m != lp_stamp {
                        *m = lp_stamp;
                        scratch.work_lp.push(v);
                    }
                }
            }
            *self.state.get_mut(e).ok_or(Error::DimensionMismatch)? = NodeState::Dead;
            self.live_total = self.live_total.saturating_sub(el);
            *self.len.get_mut(e).ok_or(Error::DimensionMismatch)? = 0;
            charge_if_large(&mut ops_acc, 1024, CounterFamily::Factorisation, control)?;
        }
        if scratch.work_lp.is_empty() {
            return Ok(ops_acc);
        }

        let e_new = if scratch.work_lp.len() >= 2 {
            let needed = scratch.work_lp.len();
            self.compact_if_needed(needed, &mut ops_acc, control)?;
            let start = self.pool.len();
            self.pool.extend_from_slice(&scratch.work_lp);
            *self.state.get_mut(pivot).ok_or(Error::DimensionMismatch)? = NodeState::Elem;
            *self.head.get_mut(pivot).ok_or(Error::DimensionMismatch)? = start;
            *self.len.get_mut(pivot).ok_or(Error::DimensionMismatch)? = needed;
            *self.elen.get_mut(pivot).ok_or(Error::DimensionMismatch)? = 0;
            self.live_total = self.live_total.saturating_add(needed);
            Some(pivot)
        } else {
            None
        };

        self.compute_external_weights(scratch, &mut ops_acc, control)?;
        scratch.ops_acc = ops_acc;
        self.update_neighbors(
            ElimStep { e_new, lp_stamp },
            scratch,
            queue,
            &score_fn,
            control,
        )?;
        Ok(scratch.ops_acc)
    }

    fn compute_external_weights(
        &mut self,
        scratch: &mut QuotientScratch,
        ops_acc: &mut u64,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let w_stamp = next_stamp(&mut scratch.w_mark, &mut scratch.w_stamp);
        scratch.work_touched.clear();
        for lp_idx in 0..scratch.work_lp.len() {
            let i = *scratch
                .work_lp
                .get(lp_idx)
                .ok_or(Error::DimensionMismatch)?;
            let hi = *self.head.get(i).ok_or(Error::DimensionMismatch)?;
            let eli = *self.elen.get(i).ok_or(Error::DimensionMismatch)?;
            *ops_acc = ops_acc.saturating_add(usize_to_u64(eli.max(1)));
            for idx in hi..hi.saturating_add(eli) {
                let e = *self.pool.get(idx).ok_or(Error::DimensionMismatch)?;
                if *self.state.get(e).ok_or(Error::DimensionMismatch)? != NodeState::Elem {
                    continue;
                }
                let wm = scratch.w_mark.get_mut(e).ok_or(Error::DimensionMismatch)?;
                let wv = scratch.w_val.get_mut(e).ok_or(Error::DimensionMismatch)?;
                if *wm != w_stamp {
                    *wm = w_stamp;
                    *wv = *self.len.get(e).ok_or(Error::DimensionMismatch)?;
                    scratch.work_touched.push(e);
                }
                *wv = wv.saturating_sub(1);
            }
            charge_if_large(
                &mut scratch.ops_acc,
                1024,
                CounterFamily::Factorisation,
                control,
            )?;
        }
        for t_idx in 0..scratch.work_touched.len() {
            let e = *scratch
                .work_touched
                .get(t_idx)
                .ok_or(Error::DimensionMismatch)?;
            if *scratch.w_val.get(e).ok_or(Error::DimensionMismatch)? == 0 {
                let el = *self.len.get(e).ok_or(Error::DimensionMismatch)?;
                *self.state.get_mut(e).ok_or(Error::DimensionMismatch)? = NodeState::Dead;
                self.live_total = self.live_total.saturating_sub(el);
                *self.len.get_mut(e).ok_or(Error::DimensionMismatch)? = 0;
            }
        }
        Ok(())
    }

    fn update_neighbors(
        &mut self,
        step: ElimStep,
        scratch: &mut QuotientScratch,
        queue: &mut ScoreQueue,
        score_fn: &impl Fn(&ElemStats, usize) -> u64,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let ElimStep { e_new, lp_stamp } = step;
        let lp_ext = if e_new.is_some() {
            scratch.work_lp.len().saturating_sub(1)
        } else {
            0
        };
        let max_deg = self.alive_count.saturating_sub(1);

        for lp_idx in 0..scratch.work_lp.len() {
            let i = *scratch
                .work_lp
                .get(lp_idx)
                .ok_or(Error::DimensionMismatch)?;
            let hi = *self.head.get(i).ok_or(Error::DimensionMismatch)?;
            let li = *self.len.get(i).ok_or(Error::DimensionMismatch)?;
            let eli = *self.elen.get(i).ok_or(Error::DimensionMismatch)?;
            scratch.ops_acc = scratch.ops_acc.saturating_add(usize_to_u64(li.max(1)));

            scratch.work_elems_i.clear();
            scratch.work_vars_i.clear();
            let mut sum_elem_ext = 0_usize;
            let mut seen_fill = usize_to_u64(lp_ext);
            let mut cross_fill = 0_u64;

            for idx in hi..hi.saturating_add(eli) {
                let e = *self.pool.get(idx).ok_or(Error::DimensionMismatch)?;
                if *self.state.get(e).ok_or(Error::DimensionMismatch)? == NodeState::Elem {
                    let we = *scratch.w_val.get(e).ok_or(Error::DimensionMismatch)?;
                    sum_elem_ext = sum_elem_ext.saturating_add(we);
                    let we_u = usize_to_u64(we);
                    cross_fill = cross_fill.saturating_add(seen_fill.saturating_mul(we_u));
                    seen_fill = seen_fill.saturating_add(we_u);
                    scratch.work_elems_i.push(e);
                }
            }
            if let Some(en) = e_new {
                scratch.work_elems_i.push(en);
            }
            for idx in hi.saturating_add(eli)..hi.saturating_add(li) {
                let v = *self.pool.get(idx).ok_or(Error::DimensionMismatch)?;
                if *self.state.get(v).ok_or(Error::DimensionMismatch)? == NodeState::Var
                    && *scratch.mark.get(v).ok_or(Error::DimensionMismatch)? != lp_stamp
                {
                    scratch.work_vars_i.push(v);
                }
            }

            let new_elen = scratch.work_elems_i.len();
            let vlen_ext = scratch.work_vars_i.len();
            let new_total = new_elen.saturating_add(vlen_ext);
            if new_total > li {
                return Err(Error::DimensionMismatch);
            }
            let e_dst = self
                .pool
                .get_mut(hi..hi.saturating_add(new_elen))
                .ok_or(Error::DimensionMismatch)?;
            e_dst.copy_from_slice(&scratch.work_elems_i);
            let v_dst = self
                .pool
                .get_mut(hi.saturating_add(new_elen)..hi.saturating_add(new_total))
                .ok_or(Error::DimensionMismatch)?;
            v_dst.copy_from_slice(&scratch.work_vars_i);

            self.live_total = self.live_total.saturating_sub(li.saturating_sub(new_total));
            *self.elen.get_mut(i).ok_or(Error::DimensionMismatch)? = new_elen;
            *self.len.get_mut(i).ok_or(Error::DimensionMismatch)? = new_total;

            let stats = ElemStats {
                lp_ext,
                vlen_ext,
                sum_elem_ext,
                cross_fill,
                seen_fill,
            };
            queue.update(i, score_fn(&stats, max_deg), self.alive_count, control)?;
            charge_if_large(
                &mut scratch.ops_acc,
                1024,
                CounterFamily::Factorisation,
                control,
            )?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct ElimStep {
    e_new: Option<usize>,
    lp_stamp: usize,
}
