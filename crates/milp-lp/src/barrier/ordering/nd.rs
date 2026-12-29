//! Deterministic iterative BFS level-set Nested Dissection ordering over CSR adjacency graphs.

use core::num::{NonZeroU32, NonZeroUsize};

use milp_core::clock::{CounterFamily, RunControl};
use milp_core::coord::LpRow;
use milp_core::index::{IndexVec, TableKind};
use milp_core::util::usize_to_u64;

use super::{Adjacency, OpsMeter, Ordering, PermRow, StampMask};
use crate::error::Error;

const ND_BASE_SIZE: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RegionId(NonZeroUsize);

impl RegionId {
    const ROOT: Self = Self(NonZeroUsize::MIN);
}

struct NdTask {
    start: usize,
    end: usize,
    out_start: usize,
    region: RegionId,
}

struct NdWork {
    region_id: Vec<Option<RegionId>>,
    next_region: Option<NonZeroUsize>,
    /// BFS distance encoded as `depth + 1` so `None` represents unvisited in 4 bytes.
    dist: Vec<Option<NonZeroU32>>,
    bfs_order: Vec<usize>,
    level_start: Vec<usize>,
    comp_mark: StampMask,
    comp_ranges: Vec<(usize, usize)>,
    scratch_parts: Vec<usize>,
    scratch_sep: Vec<(usize, usize)>,
    nodes_buf: Vec<usize>,
    perm: IndexVec<PermRow, LpRow>,
    inv_perm: IndexVec<LpRow, PermRow>,
}

impl NdWork {
    fn at<T: Copy>(s: &[T], i: usize) -> Result<T, Error> {
        s.get(i).copied().ok_or(Error::DimensionMismatch)
    }

    fn at_mut<T>(s: &mut [T], i: usize) -> Result<&mut T, Error> {
        s.get_mut(i).ok_or(Error::DimensionMismatch)
    }

    fn new(dim: usize) -> Result<Self, Error> {
        Ok(Self {
            region_id: vec![Some(RegionId::ROOT); dim],
            next_region: NonZeroUsize::new(2),
            dist: vec![None; dim],
            bfs_order: Vec::with_capacity(dim),
            level_start: Vec::new(),
            comp_mark: StampMask::new(dim),
            comp_ranges: Vec::new(),
            scratch_parts: Vec::new(),
            scratch_sep: Vec::new(),
            nodes_buf: (0..dim).collect(),
            perm: IndexVec::try_constant(dim, LpRow::new(0))?,
            inv_perm: IndexVec::try_constant(dim, PermRow::new(0))?,
        })
    }

    fn alloc_region(&mut self) -> Result<RegionId, Error> {
        let id = self.next_region.ok_or(Error::DimensionMismatch)?;
        self.next_region = id.checked_add(1);
        Ok(RegionId(id))
    }

    fn local_degree(&self, adj: &Adjacency, u: usize, region: RegionId) -> Result<usize, Error> {
        let mut deg = 0_usize;
        for &v in adj.neighbors(u)? {
            if v != u && NdWork::at(&self.region_id, v)? == Some(region) {
                deg = deg.saturating_add(1);
            }
        }
        Ok(deg)
    }

    fn emit_ordered(&mut self, out_start: usize) -> Result<(), Error> {
        self.scratch_sep.sort_unstable();
        for (offset, &(_, u)) in self.scratch_sep.iter().enumerate() {
            let pos = out_start.saturating_add(offset);
            let new_row = PermRow::new(TableKind::Rows.check_u32(pos)?);
            let old_row = LpRow::new(TableKind::Rows.check_u32(u)?);
            *self.perm.get_mut(new_row).ok_or(Error::DimensionMismatch)? = old_row;
            *self
                .inv_perm
                .get_mut(old_row)
                .ok_or(Error::DimensionMismatch)? = new_row;
            *NdWork::at_mut(&mut self.region_id, u)? = None;
        }
        Ok(())
    }

    fn write_base_order(
        &mut self,
        adj: &Adjacency,
        task: &NdTask,
        meter: &mut OpsMeter,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        self.scratch_sep.clear();
        for pos in task.start..task.end {
            let u = NdWork::at(&self.nodes_buf, pos)?;
            meter.add(usize_to_u64(adj.neighbors(u)?.len().max(1)));
            let deg = self.local_degree(adj, u, task.region)?;
            self.scratch_sep.push((deg, u));
            meter.charge_if_large(4096, control)?;
        }
        self.emit_ordered(task.out_start)
    }

    fn bfs_levels(
        &mut self,
        adj: &Adjacency,
        src: usize,
        region: RegionId,
        meter: &mut OpsMeter,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        self.bfs_order.clear();
        self.level_start.clear();
        self.level_start.extend([0, 1]);
        *NdWork::at_mut(&mut self.dist, src)? = Some(NonZeroU32::MIN);
        self.bfs_order.push(src);

        let (mut head, mut level_end) = (0_usize, 1_usize);
        while head < self.bfs_order.len() {
            while head < level_end {
                let u = NdWork::at(&self.bfs_order, head)?;
                head = head.saturating_add(1);
                let next_d = NdWork::at(&self.dist, u)?
                    .ok_or(Error::DimensionMismatch)?
                    .checked_add(1)
                    .ok_or(Error::DimensionMismatch)?;
                let nbrs = adj.neighbors(u)?;
                meter.add(usize_to_u64(nbrs.len().max(1)));
                for &v in nbrs {
                    if NdWork::at(&self.region_id, v)? == Some(region) {
                        let dv = NdWork::at_mut(&mut self.dist, v)?;
                        if dv.is_none() {
                            *dv = Some(next_d);
                            self.bfs_order.push(v);
                        }
                    }
                }
                meter.charge_if_large(4096, control)?;
            }
            let new_end = self.bfs_order.len();
            if new_end == level_end {
                break;
            }
            self.level_start.push(new_end);
            level_end = new_end;
        }
        Ok(())
    }

    fn clear_bfs_dist(&mut self) -> Result<(), Error> {
        for &u in &self.bfs_order {
            *NdWork::at_mut(&mut self.dist, u)? = None;
        }
        Ok(())
    }

    fn pick_min_deg_in_slice(
        &self,
        adj: &Adjacency,
        nodes: &[usize],
        region: RegionId,
        meter: &mut OpsMeter,
        control: &mut RunControl<'_>,
    ) -> Result<usize, Error> {
        let mut best_u = *nodes.first().ok_or(Error::DimensionMismatch)?;
        let mut best_deg = usize::MAX;
        for &u in nodes {
            let deg = self.local_degree(adj, u, region)?;
            meter.add(usize_to_u64(adj.neighbors(u)?.len().max(1)));
            if deg < best_deg || (deg == best_deg && u < best_u) {
                best_deg = deg;
                best_u = u;
            }
            meter.charge_if_large(4096, control)?;
        }
        Ok(best_u)
    }

    fn split_components(
        &mut self,
        adj: &Adjacency,
        task: &NdTask,
        meter: &mut OpsMeter,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let stamp = self.comp_mark.next_stamp();
        self.scratch_parts.clear();
        self.comp_ranges.clear();
        for pos in task.start..task.end {
            let seed = NdWork::at(&self.nodes_buf, pos)?;
            if NdWork::at(&self.region_id, seed)? != Some(task.region)
                || self.comp_mark.is_marked(seed, stamp)?
            {
                continue;
            }
            let c_start = self.scratch_parts.len();
            let _ = self.comp_mark.mark_if_unmarked(seed, stamp)?;
            self.scratch_parts.push(seed);
            let mut scan = c_start;
            while scan < self.scratch_parts.len() {
                let u = NdWork::at(&self.scratch_parts, scan)?;
                scan = scan.saturating_add(1);
                let nbrs = adj.neighbors(u)?;
                meter.add(usize_to_u64(nbrs.len().max(1)));
                for &v in nbrs {
                    if NdWork::at(&self.region_id, v)? == Some(task.region)
                        && self.comp_mark.mark_if_unmarked(v, stamp)?
                    {
                        self.scratch_parts.push(v);
                    }
                }
                meter.charge_if_large(4096, control)?;
            }
            self.comp_ranges.push((c_start, self.scratch_parts.len()));
        }
        Ok(())
    }

    fn choose_separator_level(&self, total: usize) -> Option<usize> {
        let num_levels = self.level_start.len().saturating_sub(1);
        if num_levels <= 2 {
            return None;
        }
        let (lo, hi, mid) = (total / 4, total.saturating_mul(3) / 4, total / 2);
        let mut best: Option<(usize, usize, usize)> = None;
        for lvl in 1..num_levels.saturating_sub(1) {
            let ls = *self.level_start.get(lvl)?;
            let le = *self.level_start.get(lvl.saturating_add(1))?;
            if ls < lo || le > hi {
                continue;
            }
            let key = (
                le.saturating_sub(ls),
                ls.saturating_add(le).abs_diff(mid.saturating_mul(2)),
                lvl,
            );
            if best.is_none_or(|b| key < b) {
                best = Some(key);
            }
        }
        best.map(|(_, _, lvl)| lvl).or(Some(num_levels / 2))
    }

    fn enqueue_components(
        &mut self,
        start: usize,
        out_start: usize,
        reuse_region: bool,
        orig_region: RegionId,
        stack: &mut Vec<NdTask>,
    ) -> Result<(), Error> {
        let total = self.scratch_parts.len();
        self.nodes_buf
            .get_mut(start..start.saturating_add(total))
            .ok_or(Error::DimensionMismatch)?
            .copy_from_slice(&self.scratch_parts);
        let mut cur_out = out_start;
        for ci in 0..self.comp_ranges.len() {
            let (cs, ce) = *self.comp_ranges.get(ci).ok_or(Error::DimensionMismatch)?;
            let sub_region = if reuse_region && ci == 0 {
                orig_region
            } else {
                let id = self.alloc_region()?;
                for pos in start.saturating_add(cs)..start.saturating_add(ce) {
                    let u = NdWork::at(&self.nodes_buf, pos)?;
                    *NdWork::at_mut(&mut self.region_id, u)? = Some(id);
                }
                id
            };
            stack.push(NdTask {
                start: start.saturating_add(cs),
                end: start.saturating_add(ce),
                out_start: cur_out,
                region: sub_region,
            });
            cur_out = cur_out.saturating_add(ce.saturating_sub(cs));
        }
        Ok(())
    }

    fn partition_task(
        &mut self,
        adj: &Adjacency,
        task: &NdTask,
        stack: &mut Vec<NdTask>,
        meter: &mut OpsMeter,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let count = task.end.saturating_sub(task.start);
        self.split_components(adj, task, meter, control)?;
        if self.comp_ranges.len() > 1 {
            return self.enqueue_components(task.start, task.out_start, true, task.region, stack);
        }

        let seed0 = {
            let slice = self
                .nodes_buf
                .get(task.start..task.end)
                .ok_or(Error::DimensionMismatch)?;
            self.pick_min_deg_in_slice(adj, slice, task.region, meter, control)?
        };
        self.bfs_levels(adj, seed0, task.region, meter, control)?;
        let last_lvl = self.level_start.len().saturating_sub(2);
        let ls = NdWork::at(&self.level_start, last_lvl)?;
        let le = NdWork::at(&self.level_start, last_lvl.saturating_add(1))?;
        let seed1 = {
            let far = self.bfs_order.get(ls..le).ok_or(Error::DimensionMismatch)?;
            self.pick_min_deg_in_slice(adj, far, task.region, meter, control)?
        };
        self.clear_bfs_dist()?;
        self.bfs_levels(adj, seed1, task.region, meter, control)?;

        let Some(sep_lvl) = self.choose_separator_level(count) else {
            self.clear_bfs_dist()?;
            return self.write_base_order(adj, task, meter, control);
        };
        let ss = NdWork::at(&self.level_start, sep_lvl)?;
        let se = NdWork::at(&self.level_start, sep_lvl.saturating_add(1))?;
        let sep_out = task
            .out_start
            .saturating_add(count)
            .saturating_sub(se.saturating_sub(ss));
        self.scratch_sep.clear();
        for pos in ss..se {
            let u = NdWork::at(&self.bfs_order, pos)?;
            let deg = self.local_degree(adj, u, task.region)?;
            meter.add(usize_to_u64(adj.neighbors(u)?.len().max(1)));
            self.scratch_sep.push((deg, u));
            meter.charge_if_large(4096, control)?;
        }
        self.clear_bfs_dist()?;
        self.emit_ordered(sep_out)?;
        self.split_components(adj, task, meter, control)?;
        self.enqueue_components(task.start, task.out_start, false, task.region, stack)
    }
}

impl Ordering {
    /// Computes a deterministic iterative BFS level-set Nested Dissection ordering.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] on malformed adjacency indices or when BFS depth exceeds
    /// `u32::MAX`, or [`Error::LimitReached`] when `control` stops.
    pub(crate) fn compute_nd(adj: &Adjacency, control: &mut RunControl<'_>) -> Result<Self, Error> {
        let dim = adj.dim();
        if dim <= 2 {
            return Self::identity(dim);
        }
        let mut work = NdWork::new(dim)?;
        let dense_thresh = Self::dense_hub_threshold(dim);
        let mut sparse_count = dim;
        if dense_thresh < dim {
            let mut hubs = Vec::new();
            let mut write = 0_usize;
            for u in 0..dim {
                let deg = adj.neighbors(u)?.len();
                if deg >= dense_thresh {
                    hubs.push((deg, u));
                    *NdWork::at_mut(&mut work.region_id, u)? = None;
                } else {
                    *NdWork::at_mut(&mut work.nodes_buf, write)? = u;
                    write = write.saturating_add(1);
                }
            }
            sparse_count = write;
            hubs.sort_unstable();
            for (offset, &(_, hub)) in hubs.iter().enumerate() {
                let pos = sparse_count.saturating_add(offset);
                let new_row = PermRow::new(TableKind::Rows.check_u32(pos)?);
                let old_row = LpRow::new(TableKind::Rows.check_u32(hub)?);
                *work.perm.get_mut(new_row).ok_or(Error::DimensionMismatch)? = old_row;
                *work
                    .inv_perm
                    .get_mut(old_row)
                    .ok_or(Error::DimensionMismatch)? = new_row;
            }
        }
        let mut stack = vec![NdTask {
            start: 0,
            end: sparse_count,
            out_start: 0,
            region: RegionId::ROOT,
        }];
        let mut meter = OpsMeter::new(CounterFamily::Factorisation);
        while let Some(task) = stack.pop() {
            let count = task.end.saturating_sub(task.start);
            if count == 0 {
                continue;
            }
            if count <= ND_BASE_SIZE {
                work.write_base_order(adj, &task, &mut meter, control)?;
            } else {
                work.partition_task(adj, &task, &mut stack, &mut meter, control)?;
            }
            meter.charge_if_large(4096, control)?;
        }
        meter.flush(control)?;
        Self::new(work.perm, work.inv_perm)
    }
}
