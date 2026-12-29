//! Flat-arena quotient graph representing active variables and absorbed elimination elements
//! inside a single contiguous entry pool with periodic in-place compaction.

use milp_core::clock::{CounterFamily, RunControl};
use milp_core::util::usize_to_u64;

use super::{Adjacency, ElemStats, OpsMeter, ScoreQueue, StampMask};
use crate::error::Error;

/// Unified slot representation for a quotient-graph vertex (active variable, absorbed element,
/// or eliminated/dead vertex).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NodeSlot {
    Dead,
    Elem {
        head: usize,
        len: usize,
    },
    Var {
        head: usize,
        len: usize,
        elen: usize,
    },
}

impl NodeSlot {
    const fn is_var(self) -> bool {
        matches!(self, Self::Var { .. })
    }

    const fn is_elem(self) -> bool {
        matches!(self, Self::Elem { .. })
    }
}

/// Reusable mark, stamp, and temporary adjacency buffers for [`QuotientGraph`] elimination,
/// kept separate from graph state to isolate allocation lifecycles.
pub(super) struct QuotientScratch {
    mark: StampMask,
    w_mark: StampMask,
    w_val: Vec<usize>,
    work_elems: Vec<usize>,
    work_lp: Vec<usize>,
    work_touched: Vec<usize>,
    work_elems_i: Vec<usize>,
    work_vars_i: Vec<usize>,
    meter: OpsMeter,
}

impl QuotientScratch {
    /// Allocates reusable scratch buffers sized for a graph of dimension `dim`.
    #[must_use]
    pub(super) fn new(dim: usize) -> Self {
        Self {
            mark: StampMask::new(dim),
            w_mark: StampMask::new(dim),
            w_val: vec![0_usize; dim],
            work_elems: Vec::new(),
            work_lp: Vec::new(),
            work_touched: Vec::new(),
            work_elems_i: Vec::new(),
            work_vars_i: Vec::new(),
            meter: OpsMeter::new(CounterFamily::Factorisation),
        }
    }
}

/// Flat-arena quotient graph supporting approximate minimum-degree and minimum-fill elimination
/// without explicit pairwise clique expansion.
pub(super) struct QuotientGraph {
    dim: usize,
    pool: Vec<usize>,
    nodes: Vec<NodeSlot>,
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
        let mut nodes = vec![
            NodeSlot::Var {
                head: 0,
                len: 0,
                elen: 0,
            };
            dim
        ];
        let mut postponed = Vec::new();
        let mut alive_count = dim;
        if dense_thresh < dim {
            for u in 0..dim {
                let raw_deg = adj.neighbors(u)?.len();
                if raw_deg >= dense_thresh {
                    *nodes.get_mut(u).ok_or(Error::DimensionMismatch)? = NodeSlot::Dead;
                    postponed.push((raw_deg, u));
                    alive_count = alive_count.saturating_sub(1);
                }
            }
            postponed.sort_unstable();
        }

        let mut pool = Vec::with_capacity(dim.saturating_mul(4));
        let mut meter = OpsMeter::new(CounterFamily::Factorisation);

        for u in 0..dim {
            if !nodes.get(u).ok_or(Error::DimensionMismatch)?.is_var() {
                continue;
            }
            let stamp = scratch.mark.next_stamp();
            let start = pool.len();
            for &v in adj.neighbors(u)? {
                if v >= dim {
                    return Err(Error::DimensionMismatch);
                }
                if v == u || !nodes.get(v).ok_or(Error::DimensionMismatch)?.is_var() {
                    continue;
                }
                if scratch.mark.mark_if_unmarked(v, stamp)? {
                    pool.push(v);
                }
            }
            let deg = pool.len().saturating_sub(start);
            *nodes.get_mut(u).ok_or(Error::DimensionMismatch)? = NodeSlot::Var {
                head: start,
                len: deg,
                elen: 0,
            };
            meter.add(usize_to_u64(deg.max(1)));
            meter.charge_if_large(1024, control)?;
        }
        meter.flush(control)?;

        let live_total = pool.len();
        Ok((
            Self {
                dim,
                pool,
                nodes,
                live_total,
                alive_count,
            },
            postponed,
        ))
    }

    /// Returns `true` when vertex `u` is still an active (non-postponed) variable.
    pub(super) fn is_alive(&self, u: usize) -> Result<bool, Error> {
        Ok(self.nodes.get(u).ok_or(Error::DimensionMismatch)?.is_var())
    }

    /// Initial adjacency length (degree) for vertex `u`.
    pub(super) fn degree(&self, u: usize) -> Result<usize, Error> {
        match *self.nodes.get(u).ok_or(Error::DimensionMismatch)? {
            NodeSlot::Dead => Ok(0),
            NodeSlot::Elem { len, .. } | NodeSlot::Var { len, .. } => Ok(len),
        }
    }

    fn compact_if_needed(
        &mut self,
        needed: usize,
        meter: &mut OpsMeter,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let dead_space = self.pool.len().saturating_sub(self.live_total);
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
            meter.add(1);
            let slot = self.nodes.get_mut(u).ok_or(Error::DimensionMismatch)?;
            let (h, l) = match *slot {
                NodeSlot::Dead => {
                    meter.charge_if_large(2048, control)?;
                    continue;
                }
                NodeSlot::Elem { head, len } | NodeSlot::Var { head, len, .. } => (head, len),
            };
            if l == 0 {
                match slot {
                    NodeSlot::Elem { head, .. } | NodeSlot::Var { head, .. } => *head = 0,
                    NodeSlot::Dead => {}
                }
                meter.charge_if_large(2048, control)?;
                continue;
            }
            let slice = self
                .pool
                .get(h..h.saturating_add(l))
                .ok_or(Error::DimensionMismatch)?;
            let new_h = next_pool.len();
            next_pool.extend_from_slice(slice);
            match slot {
                NodeSlot::Elem { head, .. } | NodeSlot::Var { head, .. } => *head = new_h,
                NodeSlot::Dead => {}
            }
            meter.add(usize_to_u64(l));
            meter.charge_if_large(2048, control)?;
        }
        self.pool = next_pool;
        debug_assert!(self.nodes.iter().all(|s| match *s {
            NodeSlot::Dead => true,
            NodeSlot::Elem { head, .. } | NodeSlot::Var { head, .. } => head <= self.pool.len(),
        }));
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
        let p_slot = self.nodes.get_mut(pivot).ok_or(Error::DimensionMismatch)?;
        let NodeSlot::Var {
            head: ph,
            len: pl,
            elen: pel,
        } = *p_slot
        else {
            return Ok(0);
        };
        *p_slot = NodeSlot::Dead;
        self.alive_count = self.alive_count.saturating_sub(1);
        self.live_total = self.live_total.saturating_sub(pl);

        let lp_stamp = scratch.mark.next_stamp();
        scratch.work_elems.clear();
        scratch.work_lp.clear();
        scratch.meter = OpsMeter::new(CounterFamily::Factorisation);
        scratch.meter.add(usize_to_u64(pl.max(1)));

        for idx in ph..ph.saturating_add(pel) {
            let e = *self.pool.get(idx).ok_or(Error::DimensionMismatch)?;
            if self.nodes.get(e).ok_or(Error::DimensionMismatch)?.is_elem() {
                scratch.work_elems.push(e);
            }
        }
        for idx in ph.saturating_add(pel)..ph.saturating_add(pl) {
            let v = *self.pool.get(idx).ok_or(Error::DimensionMismatch)?;
            if v != pivot
                && self.nodes.get(v).ok_or(Error::DimensionMismatch)?.is_var()
                && scratch.mark.mark_if_unmarked(v, lp_stamp)?
            {
                scratch.work_lp.push(v);
            }
        }
        scratch.meter.charge_if_large(1024, control)?;
        for e_idx in 0..scratch.work_elems.len() {
            let e = *scratch
                .work_elems
                .get(e_idx)
                .ok_or(Error::DimensionMismatch)?;
            let NodeSlot::Elem { head: eh, len: el } =
                *self.nodes.get(e).ok_or(Error::DimensionMismatch)?
            else {
                continue;
            };
            scratch.meter.add(usize_to_u64(el.max(1)));
            for idx in eh..eh.saturating_add(el) {
                let v = *self.pool.get(idx).ok_or(Error::DimensionMismatch)?;
                if v != pivot
                    && self.nodes.get(v).ok_or(Error::DimensionMismatch)?.is_var()
                    && scratch.mark.mark_if_unmarked(v, lp_stamp)?
                {
                    scratch.work_lp.push(v);
                }
            }
            *self.nodes.get_mut(e).ok_or(Error::DimensionMismatch)? = NodeSlot::Dead;
            self.live_total = self.live_total.saturating_sub(el);
            scratch.meter.charge_if_large(1024, control)?;
        }
        if scratch.work_lp.is_empty() {
            return Ok(scratch.meter.take());
        }

        let e_new = if scratch.work_lp.len() >= 2 {
            let needed = scratch.work_lp.len();
            self.compact_if_needed(needed, &mut scratch.meter, control)?;
            let start = self.pool.len();
            self.pool.extend_from_slice(&scratch.work_lp);
            *self.nodes.get_mut(pivot).ok_or(Error::DimensionMismatch)? = NodeSlot::Elem {
                head: start,
                len: needed,
            };
            self.live_total = self.live_total.saturating_add(needed);
            Some(pivot)
        } else {
            None
        };

        self.compute_external_weights(scratch, control)?;
        self.update_neighbors(
            ElimStep { e_new, lp_stamp },
            scratch,
            queue,
            &score_fn,
            control,
        )?;
        Ok(scratch.meter.take())
    }

    fn compute_external_weights(
        &mut self,
        scratch: &mut QuotientScratch,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let w_stamp = scratch.w_mark.next_stamp();
        scratch.work_touched.clear();
        for lp_idx in 0..scratch.work_lp.len() {
            let i = *scratch
                .work_lp
                .get(lp_idx)
                .ok_or(Error::DimensionMismatch)?;
            let NodeSlot::Var {
                head: hi,
                elen: eli,
                ..
            } = *self.nodes.get(i).ok_or(Error::DimensionMismatch)?
            else {
                continue;
            };
            scratch.meter.add(usize_to_u64(eli.max(1)));
            for idx in hi..hi.saturating_add(eli) {
                let e = *self.pool.get(idx).ok_or(Error::DimensionMismatch)?;
                let NodeSlot::Elem { len: el, .. } =
                    *self.nodes.get(e).ok_or(Error::DimensionMismatch)?
                else {
                    continue;
                };
                let is_new = scratch.w_mark.mark_if_unmarked(e, w_stamp)?;
                let wv = scratch.w_val.get_mut(e).ok_or(Error::DimensionMismatch)?;
                if is_new {
                    *wv = el;
                    scratch.work_touched.push(e);
                }
                *wv = wv.saturating_sub(1);
            }
            scratch.meter.charge_if_large(1024, control)?;
        }
        for t_idx in 0..scratch.work_touched.len() {
            let e = *scratch
                .work_touched
                .get(t_idx)
                .ok_or(Error::DimensionMismatch)?;
            if *scratch.w_val.get(e).ok_or(Error::DimensionMismatch)? == 0 {
                let slot = self.nodes.get_mut(e).ok_or(Error::DimensionMismatch)?;
                if let NodeSlot::Elem { len: el, .. } = *slot {
                    *slot = NodeSlot::Dead;
                    self.live_total = self.live_total.saturating_sub(el);
                }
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
            let NodeSlot::Var {
                head: hi,
                len: li,
                elen: eli,
            } = *self.nodes.get(i).ok_or(Error::DimensionMismatch)?
            else {
                continue;
            };
            scratch.meter.add(usize_to_u64(li.max(1)));

            scratch.work_elems_i.clear();
            scratch.work_vars_i.clear();
            let mut sum_elem_ext = 0_usize;
            let mut seen_fill = usize_to_u64(lp_ext);
            let mut cross_fill = 0_u64;

            for idx in hi..hi.saturating_add(eli) {
                let e = *self.pool.get(idx).ok_or(Error::DimensionMismatch)?;
                if self.nodes.get(e).ok_or(Error::DimensionMismatch)?.is_elem() {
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
                if self.nodes.get(v).ok_or(Error::DimensionMismatch)?.is_var()
                    && !scratch.mark.is_marked(v, lp_stamp)?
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
            *self.nodes.get_mut(i).ok_or(Error::DimensionMismatch)? = NodeSlot::Var {
                head: hi,
                len: new_total,
                elen: new_elen,
            };

            let stats = ElemStats {
                lp_ext,
                vlen_ext,
                sum_elem_ext,
                cross_fill,
                seen_fill,
            };
            queue.update(i, score_fn(&stats, max_deg), self.alive_count, control)?;
            scratch.meter.charge_if_large(1024, control)?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct ElimStep {
    e_new: Option<usize>,
    lp_stamp: usize,
}
