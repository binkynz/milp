//! McKay smaller-half 1-WL equitable partition refinement with reversible split trail.
//!
//! # References
//!
//! - Brendan D. McKay, Adolfo Piperno (2014). Practical graph isomorphism, II. Journal of
//!   Symbolic Computation 60:94-112.
//! - Tommi Junttila, Petteri Kaski (2007). Engineering an efficient canonical labeling tool for
//!   large and sparse graphs. In ALENEX 2007, SIAM, pp. 135-149.

use std::collections::VecDeque;

use milp_core::clock;

use crate::symmetry::graph;

/// Reversible undo checkpoint for [`OrderedPartition`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct UndoMark {
    split_len: usize,
}

#[derive(Clone, Copy, Debug)]
struct UndoSplit {
    old_start: u32,
    old_len: u32,
    first_sub_len: u32,
    prev_num_cells: usize,
    prev_col_singletons: usize,
}

/// Deterministic isomorphism-invariant trace token emitted during refinement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TraceEvent {
    pub(crate) split_start: u32,
    pub(crate) sub_len: u32,
    pub(crate) sig_hash: u64,
}

/// Result of refining with an active trace comparison prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RefineVerdict {
    /// Refinement completed matching any reference trace prefix.
    Match,
    /// Refinement diverged from the reference trace prefix (sound pruning).
    TraceMismatch,
    /// Refinement exceeded the caller's deterministic work cap.
    WorkCapReached,
}

/// Contiguous permutation-based ordered vertex partition with `O(1)` cell lookup and undo trail.
#[derive(Clone, Debug)]
pub(crate) struct OrderedPartition {
    num_cols: usize,
    perm: Vec<u32>,
    inv: Vec<u32>,
    cell_of: Vec<u32>,
    cell_len: Vec<u32>,
    num_cells: usize,
    col_singletons: usize,
    splits: Vec<UndoSplit>,
    active_queue: VecDeque<u32>,
    in_active: Vec<bool>,
    touched_verts: Vec<u32>,
    mark_count: Vec<u32>,
    edge_hits: Vec<(u32, graph::EdgeKind, i64)>,
    sig_arena: Vec<(graph::EdgeKind, i64)>,
    buckets_buf: Vec<(u32, u32, u32)>,
}

impl OrderedPartition {
    /// Constructs an ordered partition from the initial degree-presplit colors of `graph`.
    pub(crate) fn from_graph(graph: &graph::SymmetryGraph) -> Self {
        let n = graph.num_vertices();
        let num_cols = graph.num_cols();
        let colors = graph.initial_colors();

        let mut perm: Vec<u32> = (0..n).filter_map(|i| u32::try_from(i).ok()).collect();
        perm.sort_unstable_by(|&a, &b| {
            let ca = colors
                .get(usize::try_from(a).unwrap_or(usize::MAX))
                .copied()
                .unwrap_or(0);
            let cb = colors
                .get(usize::try_from(b).unwrap_or(usize::MAX))
                .copied()
                .unwrap_or(0);
            ca.cmp(&cb).then_with(|| a.cmp(&b))
        });

        let mut inv = vec![0_u32; n];
        let mut cell_of = vec![0_u32; n];
        let mut cell_len = vec![0_u32; n];
        let mut active_queue = VecDeque::new();
        let mut in_active = vec![false; n];
        let mut num_cells = 0_usize;
        let mut col_singletons = 0_usize;

        let mut pos = 0_usize;
        while pos < n {
            let start = pos;
            let first_v = perm.get(pos).copied().unwrap_or(0);
            let first_color = colors
                .get(usize::try_from(first_v).unwrap_or(usize::MAX))
                .copied()
                .unwrap_or(0);
            pos = pos.saturating_add(1);
            while pos < n {
                let v = perm.get(pos).copied().unwrap_or(0);
                let c = colors
                    .get(usize::try_from(v).unwrap_or(usize::MAX))
                    .copied()
                    .unwrap_or(0);
                if c != first_color {
                    break;
                }
                pos = pos.saturating_add(1);
            }
            let len = pos.saturating_sub(start);
            let start_u32 = u32::try_from(start).unwrap_or(0);
            let len_u32 = u32::try_from(len).unwrap_or(0);
            if let Some(slot) = cell_len.get_mut(start) {
                *slot = len_u32;
            }
            for (offset, &v) in perm.get(start..pos).unwrap_or(&[]).iter().enumerate() {
                let p = start.saturating_add(offset);
                let v_slot = usize::try_from(v).unwrap_or(usize::MAX);
                if let Some(s) = inv.get_mut(v_slot) {
                    *s = u32::try_from(p).unwrap_or(0);
                }
                if let Some(s) = cell_of.get_mut(v_slot) {
                    *s = start_u32;
                }
            }
            if len == 1 && usize::try_from(first_v).unwrap_or(usize::MAX) < num_cols {
                col_singletons = col_singletons.saturating_add(1);
            }
            num_cells = num_cells.saturating_add(1);
            if let Some(flag) = in_active.get_mut(start) {
                *flag = true;
            }
            active_queue.push_back(start_u32);
        }

        Self {
            num_cols,
            perm,
            inv,
            cell_of,
            cell_len,
            num_cells,
            col_singletons,
            splits: Vec::new(),
            active_queue,
            in_active,
            touched_verts: Vec::new(),
            mark_count: vec![0_u32; n],
            edge_hits: Vec::new(),
            sig_arena: Vec::new(),
            buckets_buf: Vec::new(),
        }
    }

    pub(crate) fn mark(&self) -> UndoMark {
        UndoMark {
            split_len: self.splits.len(),
        }
    }

    pub(crate) fn all_cols_discrete(&self) -> bool {
        self.col_singletons == self.num_cols
    }

    pub(crate) fn cell_slice(&self, start: u32) -> &[u32] {
        let s = usize::try_from(start).unwrap_or(0);
        let len = usize::try_from(self.cell_len.get(s).copied().unwrap_or(0)).unwrap_or(0);
        self.perm.get(s..s.saturating_add(len)).unwrap_or(&[])
    }

    /// Returns the canonical column vertex permutation `(first_leaf_order)` once all column
    /// cells are singletons, sorted in ascending cell order `perm[0..n]`.
    pub(crate) fn collect_discrete_col_vertices(&self, out: &mut Vec<u32>) {
        out.clear();
        for &v in &self.perm {
            if usize::try_from(v).unwrap_or(usize::MAX) < self.num_cols {
                out.push(v);
            }
        }
    }

    /// Selects the smallest non-singleton column cell (breaking ties by cell start offset).
    pub(crate) fn select_target_col_cell(&self) -> Option<u32> {
        let mut best: Option<(u32, u32)> = None;
        let mut pos = 0_usize;
        while pos < self.perm.len() {
            let len = self.cell_len.get(pos).copied().unwrap_or(0);
            if len == 0 {
                break;
            }
            if len > 1
                && let Some(&first_v) = self.perm.get(pos)
                && usize::try_from(first_v).unwrap_or(usize::MAX) < self.num_cols
            {
                let start = u32::try_from(pos).unwrap_or(0);
                let cand = (len, start);
                if best.is_none_or(|b| cand < b) {
                    best = Some(cand);
                    if len == 2 {
                        break;
                    }
                }
            }
            pos = pos.saturating_add(usize::try_from(len).unwrap_or(1));
        }

        best.map(|(_, start)| start)
    }

    /// Restores the ordered partition back to `mark`.
    pub(crate) fn undo_to(&mut self, mark: UndoMark) {
        self.clear_active_queue();
        while self.splits.len() > mark.split_len {
            let Some(split) = self.splits.pop() else {
                break;
            };
            let old_s = usize::try_from(split.old_start).unwrap_or(0);
            let old_l = usize::try_from(split.old_len).unwrap_or(0);
            let first_l = usize::try_from(split.first_sub_len).unwrap_or(0);
            if let Some(slot) = self.cell_len.get_mut(old_s) {
                *slot = split.old_len;
            }
            let tail_start = old_s.saturating_add(first_l);
            let tail_end = old_s.saturating_add(old_l);
            for p in tail_start..tail_end {
                if let Some(slot) = self.cell_len.get_mut(p) {
                    *slot = 0;
                }
                if let Some(&v) = self.perm.get(p)
                    && let Some(c) = self
                        .cell_of
                        .get_mut(usize::try_from(v).unwrap_or(usize::MAX))
                {
                    *c = split.old_start;
                }
            }
            self.num_cells = split.prev_num_cells;
            self.col_singletons = split.prev_col_singletons;
        }
    }

    /// Individualizes `vertex` out of its current cell `[s .. s + len]` into `[s .. s+1]` + `[s+1 .. s+len]`.
    pub(crate) fn individualize(&mut self, vertex: u32) {
        let v_slot = usize::try_from(vertex).unwrap_or(usize::MAX);
        let old_start = self.cell_of.get(v_slot).copied().unwrap_or(0);
        let old_s = usize::try_from(old_start).unwrap_or(0);
        let old_len = self.cell_len.get(old_s).copied().unwrap_or(0);
        if old_len <= 1 {
            return;
        }

        let cur_pos = usize::try_from(self.inv.get(v_slot).copied().unwrap_or(0)).unwrap_or(0);
        self.swap_positions(old_s, cur_pos);

        let prev_num_cells = self.num_cells;
        let prev_col_singletons = self.col_singletons;
        self.splits.push(UndoSplit {
            old_start,
            old_len,
            first_sub_len: 1,
            prev_num_cells,
            prev_col_singletons,
        });

        let rest_start = old_start.saturating_add(1);
        let rest_s = usize::try_from(rest_start).unwrap_or(0);
        let rest_len = old_len.saturating_sub(1);
        if let Some(slot) = self.cell_len.get_mut(old_s) {
            *slot = 1;
        }
        if let Some(slot) = self.cell_len.get_mut(rest_s) {
            *slot = rest_len;
        }
        let end = old_s.saturating_add(usize::try_from(old_len).unwrap_or(0));
        for &u in self.perm.get(rest_s..end).unwrap_or(&[]) {
            if let Some(c) = self
                .cell_of
                .get_mut(usize::try_from(u).unwrap_or(usize::MAX))
            {
                *c = rest_start;
            }
        }
        self.num_cells = self.num_cells.saturating_add(1);
        if v_slot < self.num_cols {
            self.col_singletons = self.col_singletons.saturating_add(1);
            if rest_len == 1 {
                self.col_singletons = self.col_singletons.saturating_add(1);
            }
        }

        self.clear_active_queue();
        if let Some(flag) = self.in_active.get_mut(old_s) {
            *flag = true;
        }
        self.active_queue.push_back(old_start);
    }

    /// Runs McKay smaller-half 1-WL equitable refinement until fixpoint or trace mismatch / work cap.
    pub(crate) fn refine(
        &mut self,
        graph: &graph::SymmetryGraph,
        work_clock: &mut clock::WorkClock,
        work_budget_end: u64,
        trace_record: &mut Vec<TraceEvent>,
        reference_trace: Option<&[TraceEvent]>,
    ) -> RefineVerdict {
        while let Some(active_start) = self.active_queue.pop_front() {
            let active_s = usize::try_from(active_start).unwrap_or(0);
            if let Some(flag) = self.in_active.get_mut(active_s) {
                *flag = false;
            }
            let active_len =
                usize::try_from(self.cell_len.get(active_s).copied().unwrap_or(0)).unwrap_or(0);
            if active_len == 0 {
                continue;
            }

            if work_clock.spent_raw() >= work_budget_end {
                self.clear_active_queue();
                return RefineVerdict::WorkCapReached;
            }

            self.touched_verts.clear();
            self.edge_hits.clear();
            let mut edges_inspected = 0_u64;
            for idx in 0..active_len {
                let w = self
                    .perm
                    .get(active_s.saturating_add(idx))
                    .copied()
                    .unwrap_or(0);
                let nbrs = graph.neighbors(w);
                edges_inspected =
                    edges_inspected.saturating_add(u64::try_from(nbrs.len()).unwrap_or(0));
                for &nbr in nbrs {
                    let u_slot = usize::try_from(nbr.target).unwrap_or(usize::MAX);
                    if let Some(cnt) = self.mark_count.get_mut(u_slot) {
                        if *cnt == 0 {
                            self.touched_verts.push(nbr.target);
                        }
                        *cnt = cnt.saturating_add(1);
                    }
                    self.edge_hits.push((nbr.target, nbr.kind, nbr.weight));
                }
            }
            work_clock.record(clock::CounterFamily::Detection, edges_inspected.max(1));

            if self.edge_hits.is_empty() {
                continue;
            }

            // Build exact signature slices in `sig_arena` sorted by `(cell_of[u], u, kind, weight)`.
            self.edge_hits.sort_unstable_by(|a, b| {
                let ca = self
                    .cell_of
                    .get(usize::try_from(a.0).unwrap_or(usize::MAX))
                    .copied()
                    .unwrap_or(0);
                let cb = self
                    .cell_of
                    .get(usize::try_from(b.0).unwrap_or(usize::MAX))
                    .copied()
                    .unwrap_or(0);
                ca.cmp(&cb)
                    .then_with(|| a.0.cmp(&b.0))
                    .then_with(|| a.1.cmp(&b.1))
                    .then_with(|| a.2.cmp(&b.2))
            });

            self.sig_arena.clear();
            let mut vertex_sigs: Vec<(u32, u32, u32, u32)> =
                Vec::with_capacity(self.touched_verts.len());
            let mut hi = 0_usize;
            while hi < self.edge_hits.len() {
                let (u, _, _) =
                    self.edge_hits
                        .get(hi)
                        .copied()
                        .unwrap_or((0, graph::EdgeKind::Matrix, 0));
                let c_u = self
                    .cell_of
                    .get(usize::try_from(u).unwrap_or(usize::MAX))
                    .copied()
                    .unwrap_or(0);
                let sig_start = u32::try_from(self.sig_arena.len()).unwrap_or(0);
                while hi < self.edge_hits.len() {
                    let (u2, kind, weight) =
                        self.edge_hits
                            .get(hi)
                            .copied()
                            .unwrap_or((0, graph::EdgeKind::Matrix, 0));
                    if u2 != u {
                        break;
                    }
                    self.sig_arena.push((kind, weight));
                    hi = hi.saturating_add(1);
                }
                let sig_end = u32::try_from(self.sig_arena.len()).unwrap_or(sig_start);
                vertex_sigs.push((c_u, u, sig_start, sig_end));
            }

            // Clear touched marks for the next active cell.
            for &u in &self.touched_verts {
                if let Some(cnt) = self
                    .mark_count
                    .get_mut(usize::try_from(u).unwrap_or(usize::MAX))
                {
                    *cnt = 0;
                }
            }

            // Group touched vertices within each target cell by exact signature slice order.
            vertex_sigs.sort_unstable_by(|a, b| {
                a.0.cmp(&b.0).then_with(|| {
                    let sa = self
                        .sig_arena
                        .get(usize::try_from(a.2).unwrap_or(0)..usize::try_from(a.3).unwrap_or(0))
                        .unwrap_or(&[]);
                    let sb = self
                        .sig_arena
                        .get(usize::try_from(b.2).unwrap_or(0)..usize::try_from(b.3).unwrap_or(0))
                        .unwrap_or(&[]);
                    sa.cmp(sb).then_with(|| a.1.cmp(&b.1))
                })
            });

            let mut vi = 0_usize;
            while vi < vertex_sigs.len() {
                let target_start = vertex_sigs.get(vi).map_or(0, |x| x.0);
                let mut v_end = vi.saturating_add(1);
                while v_end < vertex_sigs.len()
                    && vertex_sigs.get(v_end).map_or(u32::MAX, |x| x.0) == target_start
                {
                    v_end = v_end.saturating_add(1);
                }
                let target_slice = vertex_sigs.get(vi..v_end).unwrap_or(&[]);
                if !self.split_target_cell(
                    target_start,
                    target_slice,
                    trace_record,
                    reference_trace,
                ) {
                    self.clear_active_queue();
                    return RefineVerdict::TraceMismatch;
                }
                vi = v_end;
            }
        }

        RefineVerdict::Match
    }

    fn split_target_cell(
        &mut self,
        target_start: u32,
        target_sigs: &[(u32, u32, u32, u32)],
        trace_record: &mut Vec<TraceEvent>,
        reference_trace: Option<&[TraceEvent]>,
    ) -> bool {
        let target_s = usize::try_from(target_start).unwrap_or(0);
        let old_len = self.cell_len.get(target_s).copied().unwrap_or(0);
        if old_len <= 1 {
            return true;
        }
        let touched_total = u32::try_from(target_sigs.len()).unwrap_or(0);
        let untouched_len = old_len.saturating_sub(touched_total);

        self.buckets_buf.clear();
        let mut bi = 0_usize;
        while bi < target_sigs.len() {
            let first = target_sigs.get(bi).copied().unwrap_or((0, 0, 0, 0));
            let first_slice = self
                .sig_arena
                .get(usize::try_from(first.2).unwrap_or(0)..usize::try_from(first.3).unwrap_or(0))
                .unwrap_or(&[]);
            let mut b_end = bi.saturating_add(1);
            while b_end < target_sigs.len() {
                let next = target_sigs.get(b_end).copied().unwrap_or((0, 0, 0, 0));
                let next_slice = self
                    .sig_arena
                    .get(usize::try_from(next.2).unwrap_or(0)..usize::try_from(next.3).unwrap_or(0))
                    .unwrap_or(&[]);
                if next_slice != first_slice {
                    break;
                }
                b_end = b_end.saturating_add(1);
            }
            let b_start_u32 = u32::try_from(bi).unwrap_or(0);
            let b_end_u32 = u32::try_from(b_end).unwrap_or(b_start_u32);
            let sig_start_u32 = first.2;
            self.buckets_buf
                .push((b_start_u32, b_end_u32, sig_start_u32));
            bi = b_end;
        }

        let num_sub = self.buckets_buf.len() + usize::from(untouched_len > 0);
        if num_sub <= 1 {
            return true;
        }

        // Reorder touched elements to the back of `target_start..target_start+old_len` in `O(m)`.
        let mut tail = target_s.saturating_add(usize::try_from(old_len).unwrap_or(0));
        for bucket_idx in (0..self.buckets_buf.len()).rev() {
            let &(b_start, b_end, _) = self.buckets_buf.get(bucket_idx).unwrap_or(&(0, 0, 0));
            let bs = usize::try_from(b_start).unwrap_or(0);
            let be = usize::try_from(b_end).unwrap_or(bs);
            for item in target_sigs.get(bs..be).unwrap_or(&[]).iter().rev() {
                tail = tail.saturating_sub(1);
                let u_slot = usize::try_from(item.1).unwrap_or(usize::MAX);
                let pos = usize::try_from(self.inv.get(u_slot).copied().unwrap_or(0)).unwrap_or(0);
                self.swap_positions(pos, tail);
            }
        }

        let mut sub_cells: Vec<(u32, u32, u64)> = Vec::with_capacity(num_sub);
        let mut cursor = target_start;
        if untouched_len > 0 {
            sub_cells.push((cursor, untouched_len, 0));
            cursor = cursor.saturating_add(untouched_len);
        }
        for &(b_start, b_end, _) in &self.buckets_buf {
            let cnt = b_end.saturating_sub(b_start);
            let item = target_sigs
                .get(usize::try_from(b_start).unwrap_or(0))
                .copied()
                .unwrap_or((0, 0, 0, 0));
            let sig = self
                .sig_arena
                .get(usize::try_from(item.2).unwrap_or(0)..usize::try_from(item.3).unwrap_or(0))
                .unwrap_or(&[]);
            let sig_hash = hash_sig(sig);
            sub_cells.push((cursor, cnt, sig_hash));
            cursor = cursor.saturating_add(cnt);
        }

        let first_sub_len = sub_cells.first().map_or(old_len, |x| x.1);
        let prev_num_cells = self.num_cells;
        let prev_col_singletons = self.col_singletons;
        self.splits.push(UndoSplit {
            old_start: target_start,
            old_len,
            first_sub_len,
            prev_num_cells,
            prev_col_singletons,
        });

        let is_col_cell = self
            .perm
            .get(target_s)
            .is_some_and(|&v| usize::try_from(v).unwrap_or(usize::MAX) < self.num_cols);

        for (idx, &(sub_start, sub_len, sig_hash)) in sub_cells.iter().enumerate() {
            let sub_s = usize::try_from(sub_start).unwrap_or(0);
            if let Some(slot) = self.cell_len.get_mut(sub_s) {
                *slot = sub_len;
            }
            if idx > 0 {
                let end = sub_s.saturating_add(usize::try_from(sub_len).unwrap_or(0));
                for &v in self.perm.get(sub_s..end).unwrap_or(&[]) {
                    if let Some(c) = self
                        .cell_of
                        .get_mut(usize::try_from(v).unwrap_or(usize::MAX))
                    {
                        *c = sub_start;
                    }
                }
            }
            if is_col_cell && sub_len == 1 {
                self.col_singletons = self.col_singletons.saturating_add(1);
            }

            let event = TraceEvent {
                split_start: target_start,
                sub_len,
                sig_hash,
            };
            if let Some(ref_trace) = reference_trace
                && ref_trace.get(trace_record.len()) != Some(&event)
            {
                self.num_cells = self.num_cells.saturating_add(num_sub.saturating_sub(1));
                return false;
            }
            trace_record.push(event);
        }
        self.num_cells = self.num_cells.saturating_add(num_sub.saturating_sub(1));

        // McKay smaller-half rule: if parent was active, enqueue every sub-cell; otherwise skip
        // one largest sub-cell (earliest sub-cell breaks size ties) and enqueue all remaining ones.
        let parent_was_active = self.in_active.get(target_s).copied().unwrap_or(false);
        let skip_idx = if parent_was_active {
            None
        } else {
            let mut max_idx = 0_usize;
            let mut max_len = 0_u32;
            for (idx, &(_, len, _)) in sub_cells.iter().enumerate() {
                if len > max_len {
                    max_len = len;
                    max_idx = idx;
                }
            }
            Some(max_idx)
        };

        for (idx, &(sub_start, _, _)) in sub_cells.iter().enumerate() {
            if skip_idx == Some(idx) {
                continue;
            }
            let sub_s = usize::try_from(sub_start).unwrap_or(0);
            if let Some(flag) = self.in_active.get_mut(sub_s)
                && !*flag
            {
                *flag = true;
                self.active_queue.push_back(sub_start);
            }
        }

        true
    }

    fn swap_positions(&mut self, a: usize, b: usize) {
        if a == b {
            return;
        }
        let va = self.perm.get(a).copied().unwrap_or(0);
        let vb = self.perm.get(b).copied().unwrap_or(0);
        if let Some(slot) = self.perm.get_mut(a) {
            *slot = vb;
        }
        if let Some(slot) = self.perm.get_mut(b) {
            *slot = va;
        }
        if let Some(slot) = self.inv.get_mut(usize::try_from(va).unwrap_or(usize::MAX)) {
            *slot = u32::try_from(b).unwrap_or(0);
        }
        if let Some(slot) = self.inv.get_mut(usize::try_from(vb).unwrap_or(usize::MAX)) {
            *slot = u32::try_from(a).unwrap_or(0);
        }
    }

    fn clear_active_queue(&mut self) {
        while let Some(s) = self.active_queue.pop_front() {
            if let Some(flag) = self
                .in_active
                .get_mut(usize::try_from(s).unwrap_or(usize::MAX))
            {
                *flag = false;
            }
        }
    }
}

fn hash_sig(sig: &[(graph::EdgeKind, i64)]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &(kind, weight) in sig {
        let k = match kind {
            graph::EdgeKind::Matrix => 1_u64,
            graph::EdgeKind::Tie => 2_u64,
            graph::EdgeKind::IndicatorLiteral => 3_u64,
            graph::EdgeKind::IndicatorForced => 4_u64,
        };
        h ^= k;
        h = h.wrapping_mul(0x0100_0000_01b3);
        h ^= weight.cast_unsigned();
        h = h.wrapping_mul(0x0100_0000_01b3);
    }

    h
}
