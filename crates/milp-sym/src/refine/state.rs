//! Internal layout, rollback trail, and trace state for ordered 1-WL partition refinement.

use std::cmp;
use std::collections::BTreeSet;

/// Ordered cell layout and `(len, start, cell)` work queue for 1-WL refinement.
pub(super) struct CellLayout {
    pub(super) perm: Vec<u32>,
    pub(super) inv_perm: Vec<u32>,
    pub(super) cell_of: Vec<usize>,
    pub(super) cell_starts: Vec<usize>,
    pub(super) cell_lens: Vec<usize>,
    pub(super) in_queue: Vec<bool>,
    /// Queued cells keyed by their current `(len, start, cell)`; exactly the cells with `in_queue`.
    pub(super) work_queue: BTreeSet<(usize, usize, usize)>,
}

impl CellLayout {
    #[must_use]
    pub(super) fn from_colors(n: usize, num_colors: usize, init_colors: &[u32]) -> Self {
        let mut by_color: Vec<(u32, u32)> = init_colors
            .iter()
            .enumerate()
            .filter_map(|(v, &c)| Some((c, u32::try_from(v).ok()?)))
            .collect();
        by_color.sort_unstable();

        let mut perm = Vec::with_capacity(n);
        let mut inv_perm = vec![0_u32; n];
        let mut cell_of = vec![0_usize; n];
        let mut cell_starts = Vec::with_capacity(num_colors);
        let mut cell_lens = Vec::with_capacity(num_colors);

        let mut pos = 0_usize;
        let mut idx = 0_usize;
        while idx < by_color.len() {
            let Some(&(c, _)) = by_color.get(idx) else {
                break;
            };
            let cell_id = cell_starts.len();
            let start = pos;
            while let Some(&(next_c, v)) = by_color.get(idx) {
                if next_c != c {
                    break;
                }
                perm.push(v);
                if let Some(ip) = inv_perm.get_mut(v as usize) {
                    *ip = u32::try_from(pos).unwrap_or(u32::MAX);
                }
                if let Some(co) = cell_of.get_mut(v as usize) {
                    *co = cell_id;
                }
                pos = pos.saturating_add(1);
                idx = idx.saturating_add(1);
            }
            cell_starts.push(start);
            cell_lens.push(pos.saturating_sub(start));
        }

        let num_cells = cell_starts.len();

        Self {
            perm,
            inv_perm,
            cell_of,
            cell_starts,
            cell_lens,
            in_queue: vec![false; n.saturating_add(1)],
            work_queue: BTreeSet::new(),
        }
        .with_queued_initial(num_cells)
    }

    pub(super) fn with_queued_initial(mut self, num_cells: usize) -> Self {
        let n = self.perm.len();
        self.in_queue.resize(n.saturating_add(1), false);
        for c in 0..num_cells {
            if c < self.in_queue.len() {
                self.enqueue_cell(c);
            }
        }

        self
    }

    #[must_use]
    pub(super) fn columns_discrete(&self, num_cols: usize) -> bool {
        for v in 0..num_cols {
            let Some(&cid) = self.cell_of.get(v) else {
                return false;
            };
            let Some(&len) = self.cell_lens.get(cid) else {
                return false;
            };
            if len > 1 {
                return false;
            }
        }

        true
    }

    #[must_use]
    pub(super) fn active_column_layout(&self, num_cols: usize) -> (Vec<u32>, Vec<usize>) {
        let mut cols = Vec::new();
        for v in 0..num_cols {
            let Some(&cid) = self.cell_of.get(v) else {
                continue;
            };
            if self.cell_lens.get(cid).copied().unwrap_or(0) >= 2
                && let Ok(col) = u32::try_from(v)
            {
                cols.push(col);
            }
        }

        let mut positions = Vec::with_capacity(cols.len());
        for (pos, &v) in self.perm.iter().enumerate() {
            let v_idx = v as usize;
            if v_idx < num_cols
                && let Some(&cid) = self.cell_of.get(v_idx)
                && self.cell_lens.get(cid).copied().unwrap_or(0) >= 2
            {
                positions.push(pos);
            }
        }

        (cols, positions)
    }

    #[must_use]
    pub(super) fn cell_vertices(&self, cell: usize) -> &[u32] {
        let (Some(&start), Some(&len)) = (self.cell_starts.get(cell), self.cell_lens.get(cell))
        else {
            return &[];
        };

        self.perm
            .get(start..start.saturating_add(len))
            .unwrap_or(&[])
    }

    #[must_use]
    pub(super) fn select_target_column_cell_in(&self, cols: &[u32]) -> Option<usize> {
        let mut best_cell: Option<((usize, usize), usize)> = None;
        for &v in cols {
            let Some(&cid) = self.cell_of.get(v as usize) else {
                continue;
            };
            let (Some(&start), Some(&len)) = (self.cell_starts.get(cid), self.cell_lens.get(cid))
            else {
                continue;
            };
            if len < 2 {
                continue;
            }
            let key = (len, start);
            if best_cell.is_none_or(|cur| key < cur.0) {
                best_cell = Some((key, cid));
            }
        }

        best_cell.map(|(_, cid)| cid)
    }

    pub(super) fn pop_smallest_cell(&mut self) -> Option<usize> {
        let (_, _, chosen) = self.work_queue.pop_first()?;
        if let Some(flag) = self.in_queue.get_mut(chosen) {
            *flag = false;
        }

        Some(chosen)
    }

    pub(super) fn queue_key(&self, cid: usize) -> (usize, usize, usize) {
        let len = self.cell_lens.get(cid).copied().unwrap_or(usize::MAX);
        let start = self.cell_starts.get(cid).copied().unwrap_or(usize::MAX);

        (len, start, cid)
    }

    pub(super) fn enqueue_cell(&mut self, cid: usize) {
        if cid >= self.in_queue.len() {
            self.in_queue.resize(cid.saturating_add(1), false);
        }
        if self.in_queue.get(cid).copied() == Some(false) {
            if let Some(flag) = self.in_queue.get_mut(cid) {
                *flag = true;
            }
            let key = self.queue_key(cid);
            self.work_queue.insert(key);
        }
    }

    pub(super) fn dequeue_cell(&mut self, cid: usize) {
        if self.in_queue.get(cid).copied() == Some(true) {
            let key = self.queue_key(cid);
            self.work_queue.remove(&key);
            if let Some(flag) = self.in_queue.get_mut(cid) {
                *flag = false;
            }
        }
    }

    /// Overwrites the span of `cid`, re-keying its queue entry when it is queued.
    pub(super) fn set_cell_span(&mut self, cid: usize, start: usize, len: usize) {
        let queued = self.in_queue.get(cid).copied() == Some(true);
        if queued {
            let old_key = self.queue_key(cid);
            self.work_queue.remove(&old_key);
        }
        if let Some(cs) = self.cell_starts.get_mut(cid) {
            *cs = start;
        }
        if let Some(cl) = self.cell_lens.get_mut(cid) {
            *cl = len;
        }
        if queued {
            let new_key = self.queue_key(cid);
            self.work_queue.insert(new_key);
        }
    }

    pub(super) fn swap_positions(&mut self, pos_a: usize, pos_b: usize) {
        if pos_a == pos_b {
            return;
        }
        let (Some(&va), Some(&vb)) = (self.perm.get(pos_a), self.perm.get(pos_b)) else {
            return;
        };
        if let Some(pa) = self.perm.get_mut(pos_a) {
            *pa = vb;
        }
        if let Some(pb) = self.perm.get_mut(pos_b) {
            *pb = va;
        }
        if let Some(ia) = self.inv_perm.get_mut(va as usize) {
            *ia = u32::try_from(pos_b).unwrap_or(u32::MAX);
        }
        if let Some(ib) = self.inv_perm.get_mut(vb as usize) {
            *ib = u32::try_from(pos_a).unwrap_or(u32::MAX);
        }
    }

    pub(super) fn clear_queue(&mut self) {
        for &(_, _, cid) in &self.work_queue {
            if let Some(flag) = self.in_queue.get_mut(cid) {
                *flag = false;
            }
        }
        self.work_queue.clear();
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct CellUndo {
    pub(super) target_cell: usize,
    pub(super) old_start: usize,
    pub(super) old_len: usize,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct VertexUndo {
    pub(super) vertex: u32,
    pub(super) pos_a: usize,
    pub(super) pos_b: usize,
    pub(super) old_cell: usize,
}

/// Checkpointable undo trail restoring [`CellLayout`] mutations in LIFO order.
pub(super) struct PartitionTrail {
    cell_undo: Vec<CellUndo>,
    vertex_undo: Vec<VertexUndo>,
    checkpoints: Vec<(usize, usize, usize)>,
}

impl PartitionTrail {
    pub(super) const fn new() -> Self {
        Self {
            cell_undo: Vec::new(),
            vertex_undo: Vec::new(),
            checkpoints: Vec::new(),
        }
    }

    pub(super) fn push_cell_undo(&mut self, undo: CellUndo) {
        self.cell_undo.push(undo);
    }

    pub(super) fn push_vertex_undo(&mut self, undo: VertexUndo) {
        self.vertex_undo.push(undo);
    }

    pub(super) fn checkpoint(&mut self, num_cells: usize) {
        self.checkpoints
            .push((num_cells, self.cell_undo.len(), self.vertex_undo.len()));
    }

    pub(super) fn rollback(&mut self, layout: &mut CellLayout) {
        let Some((prev_cells, prev_cell_undo, prev_vert_undo)) = self.checkpoints.pop() else {
            return;
        };

        while self.vertex_undo.len() > prev_vert_undo {
            let Some(undo) = self.vertex_undo.pop() else {
                break;
            };
            if undo.pos_a != undo.pos_b {
                layout.swap_positions(undo.pos_a, undo.pos_b);
            }
            if let Some(co) = layout.cell_of.get_mut(undo.vertex as usize) {
                *co = undo.old_cell;
            }
        }

        while self.cell_undo.len() > prev_cell_undo {
            let Some(cu) = self.cell_undo.pop() else {
                break;
            };
            if let Some(st) = layout.cell_starts.get_mut(cu.target_cell) {
                *st = cu.old_start;
            }
            if let Some(ln) = layout.cell_lens.get_mut(cu.target_cell) {
                *ln = cu.old_len;
            }
        }
        layout.cell_starts.truncate(prev_cells);
        layout.cell_lens.truncate(prev_cells);
        layout.clear_queue();
    }
}

/// Baseline trace buffer paired with the active recording or comparison mode.
pub(super) struct TraceState {
    baseline: Vec<super::TraceEvent>,
    mode: super::TraceMode,
}

impl TraceState {
    pub(super) const fn new() -> Self {
        Self {
            baseline: Vec::new(),
            mode: super::TraceMode::Ignore,
        }
    }

    #[must_use]
    pub(super) fn baseline_len(&self) -> usize {
        self.baseline.len()
    }

    pub(super) fn begin_record(&mut self) {
        self.baseline.clear();
        self.mode = super::TraceMode::Record;
    }

    pub(super) fn begin_record_preserve(&mut self) {
        self.mode = super::TraceMode::Record;
    }

    pub(super) fn begin_match_at(&mut self, cursor: usize) {
        self.mode = super::TraceMode::Match {
            cursor,
            status: super::TraceStatus::Equal,
        };
    }

    #[must_use]
    pub(super) const fn status(&self) -> super::TraceStatus {
        match self.mode {
            super::TraceMode::Match { status, .. } => status,
            super::TraceMode::Ignore | super::TraceMode::Record => super::TraceStatus::Equal,
        }
    }

    #[must_use]
    pub(super) const fn mode(&self) -> super::TraceMode {
        self.mode
    }

    pub(super) fn restore_mode(&mut self, mode: super::TraceMode) {
        self.mode = mode;
    }

    pub(super) fn record_or_match(&mut self, event: super::TraceEvent) {
        match &mut self.mode {
            super::TraceMode::Ignore => {}
            super::TraceMode::Record => self.baseline.push(event),
            super::TraceMode::Match { cursor, status } => {
                if !matches!(*status, super::TraceStatus::Equal) {
                    return;
                }
                let Some(&expected) = self.baseline.get(*cursor) else {
                    *status = super::TraceStatus::StrictlyBetter;
                    return;
                };
                *cursor = cursor.saturating_add(1);
                match event.cmp(&expected) {
                    cmp::Ordering::Equal => {}
                    cmp::Ordering::Less => *status = super::TraceStatus::StrictlyWorse,
                    cmp::Ordering::Greater => *status = super::TraceStatus::StrictlyBetter,
                }
            }
        }
    }
}
