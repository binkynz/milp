//! Ordered colored 1-WL partition refinement with rollback and search trace.
//!
//! Uses smaller-half cell scheduling over edge-colored bipartite neighborhoods,
//! deterministic rollback trails, and isomorphism-invariant splitting trace
//! comparison (`DetClock`-metered).
//!
//! # References
//!
//! - Brendan D. McKay and Adolfo Piperno (2014). Practical graph isomorphism, II.
//!   Journal of Symbolic Computation 60:94-112.

use std::cmp;

use milp_core::clock;

use super::graph;

/// Trace matching status along a search branch relative to the leftmost leaf.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TraceStatus {
    /// Refinement sequence matches the baseline trace prefix so far.
    Equal,
    /// Refinement diverged at a strictly worse (smaller) invariant signature.
    StrictlyWorse,
    /// Refinement diverged at a strictly better (larger) invariant signature.
    StrictlyBetter,
}

/// Ordered cell-splitting invariant emitted during refinement and compared across branches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct TraceEvent {
    splitter_pos: u32,
    splitter_size: u32,
    target_start: u32,
    target_old_size: u32,
    signature_len: u32,
    split_sizes_hash: u64,
}

/// Recording or comparing mode for 1-WL search traces.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TraceMode {
    /// No trace events recorded or checked.
    #[default]
    Ignore,
    /// Append every split event to build the baseline trace.
    Record,
    /// Compare generated split events against a baseline trace prefix.
    Match {
        /// Current read cursor into the recorded baseline trace.
        cursor: usize,
        /// Outcome accumulated so far along this branch.
        status: TraceStatus,
    },
}

#[derive(Clone, Copy, Debug)]
struct CellUndo {
    target_cell: usize,
    old_start: usize,
    old_len: usize,
}

#[derive(Clone, Copy, Debug)]
struct VertexUndo {
    vertex: u32,
    pos_a: usize,
    pos_b: usize,
    old_cell: usize,
}

#[derive(Clone, Copy)]
struct SplitterSpan {
    start: usize,
    len: usize,
}

#[derive(Clone, Copy)]
struct TargetCellSpan {
    cell: usize,
    start: usize,
    len: usize,
    untouched_count: usize,
}

/// Mutable ordered partition with rollback markers, edge-color signatures, and trace log.
pub struct OrderedPartition {
    perm: Vec<u32>,
    inv_perm: Vec<u32>,
    cell_of: Vec<usize>,
    cell_starts: Vec<usize>,
    cell_lens: Vec<usize>,
    in_queue: Vec<bool>,
    work_queue: Vec<usize>,
    /// Reusable edge-color signature buffer per candidate vertex `(edge_color, neighbor_cell)`.
    nbr_sigs: Vec<(u32, usize, graph::EdgeColor)>,
    sig_starts: Vec<usize>,
    sig_flat: Vec<(graph::EdgeColor, usize)>,
    cell_undo: Vec<CellUndo>,
    vertex_undo: Vec<VertexUndo>,
    checkpoints: Vec<(usize, usize, usize)>,
    baseline_trace: Vec<TraceEvent>,
    trace_mode: TraceMode,
}

impl OrderedPartition {
    /// Initializes an ordered partition from `sym_graph.init_colors()`.
    #[must_use]
    pub fn from_graph(sym_graph: &graph::SymGraph) -> Self {
        let n = sym_graph.num_verts();
        let init_colors = sym_graph.init_colors();
        let mut by_color: Vec<(u32, u32)> = init_colors
            .iter()
            .enumerate()
            .filter_map(|(v, &c)| Some((c, u32::try_from(v).ok()?)))
            .collect();
        by_color.sort_unstable();

        let mut perm = Vec::with_capacity(n);
        let mut inv_perm = vec![0_u32; n];
        let mut cell_of = vec![0_usize; n];
        let mut cell_starts = Vec::with_capacity(sym_graph.num_colors());
        let mut cell_lens = Vec::with_capacity(sym_graph.num_colors());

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
            work_queue: Vec::new(),
            nbr_sigs: Vec::new(),
            sig_starts: Vec::new(),
            sig_flat: Vec::new(),
            cell_undo: Vec::new(),
            vertex_undo: Vec::new(),
            checkpoints: Vec::new(),
            baseline_trace: Vec::new(),
            trace_mode: TraceMode::Ignore,
        }
        .with_queued_initial(num_cells)
    }

    fn with_queued_initial(mut self, num_cells: usize) -> Self {
        let n = self.perm.len();
        self.in_queue.resize(n.saturating_add(1), false);
        for c in 0..num_cells {
            if let Some(flag) = self.in_queue.get_mut(c) {
                *flag = true;
                self.work_queue.push(c);
            }
        }

        self
    }

    /// Number of active cells in the partition.
    #[must_use]
    pub fn num_cells(&self) -> usize {
        self.cell_lens.len()
    }

    /// Returns true if every vertex is in a singleton cell.
    #[must_use]
    pub fn is_discrete(&self) -> bool {
        self.cell_lens.len() == self.perm.len()
    }

    /// Returns true if every column vertex (`0..num_cols`) is in a singleton cell.
    #[must_use]
    pub fn columns_discrete(&self, num_cols: usize) -> bool {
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

    /// Returns the elements in `cell` in partition order.
    #[must_use]
    pub fn cell_vertices(&self, cell: usize) -> &[u32] {
        let (Some(&start), Some(&len)) = (self.cell_starts.get(cell), self.cell_lens.get(cell))
        else {
            return &[];
        };

        self.perm
            .get(start..start.saturating_add(len))
            .unwrap_or(&[])
    }

    /// Cell start index and length.
    #[must_use]
    pub fn cell_span(&self, cell: usize) -> Option<(usize, usize)> {
        let start = *self.cell_starts.get(cell)?;
        let len = *self.cell_lens.get(cell)?;

        Some((start, len))
    }

    /// Cell index containing vertex `v`.
    #[must_use]
    pub fn cell_of(&self, v: usize) -> Option<usize> {
        self.cell_of.get(v).copied()
    }

    /// Total vertices.
    #[must_use]
    pub fn num_verts(&self) -> usize {
        self.perm.len()
    }

    /// Ordered vertex slice of the current partition.
    #[must_use]
    pub fn perm(&self) -> &[u32] {
        &self.perm
    }

    /// Selects the target column cell (minimum `num_cols` index cell with `len >= 2`,
    /// breaking ties by smallest cell length then smallest `cell_starts`).
    #[must_use]
    pub fn select_target_column_cell(&self, num_cols: usize) -> Option<usize> {
        let mut best_cell: Option<((usize, usize), usize)> = None;
        for v in 0..num_cols {
            let Some(&cid) = self.cell_of.get(v) else {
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

    /// Saves a rollback checkpoint onto the trail stack.
    pub fn checkpoint(&mut self) {
        self.checkpoints.push((
            self.cell_lens.len(),
            self.cell_undo.len(),
            self.vertex_undo.len(),
        ));
    }

    /// Restores the partition to the most recent checkpoint.
    pub fn rollback(&mut self) {
        let Some((prev_cells, prev_cell_undo, prev_vert_undo)) = self.checkpoints.pop() else {
            return;
        };

        while self.vertex_undo.len() > prev_vert_undo {
            let Some(undo) = self.vertex_undo.pop() else {
                break;
            };
            if undo.pos_a != undo.pos_b {
                self.swap_positions(undo.pos_a, undo.pos_b);
            }
            if let Some(co) = self.cell_of.get_mut(undo.vertex as usize) {
                *co = undo.old_cell;
            }
        }

        while self.cell_undo.len() > prev_cell_undo {
            let Some(cu) = self.cell_undo.pop() else {
                break;
            };
            if let Some(st) = self.cell_starts.get_mut(cu.target_cell) {
                *st = cu.old_start;
            }
            if let Some(ln) = self.cell_lens.get_mut(cu.target_cell) {
                *ln = cu.old_len;
            }
        }
        self.cell_starts.truncate(prev_cells);
        self.cell_lens.truncate(prev_cells);
        self.work_queue.clear();
        for flag in &mut self.in_queue {
            *flag = false;
        }
    }

    /// Returns the number of events currently recorded in the baseline trace.
    #[must_use]
    pub fn baseline_len(&self) -> usize {
        self.baseline_trace.len()
    }

    /// Clears the baseline trace and enables trace recording from root.
    pub fn begin_trace_record(&mut self) {
        self.baseline_trace.clear();
        self.trace_mode = TraceMode::Record;
    }

    /// Continues trace recording without discarding earlier baseline events.
    pub fn begin_trace_record_preserve(&mut self) {
        self.trace_mode = TraceMode::Record;
    }

    /// Switches trace mode to comparison starting at baseline offset `cursor`.
    pub fn begin_trace_match_at(&mut self, cursor: usize) {
        self.trace_mode = TraceMode::Match {
            cursor,
            status: TraceStatus::Equal,
        };
    }

    /// Disables trace checking/recording.
    pub fn clear_trace_mode(&mut self) {
        self.trace_mode = TraceMode::Ignore;
    }

    /// Returns the current trace match status.
    #[must_use]
    pub const fn trace_status(&self) -> TraceStatus {
        match self.trace_mode {
            TraceMode::Match { status, .. } => status,
            TraceMode::Ignore | TraceMode::Record => TraceStatus::Equal,
        }
    }

    /// Snapshot/restore trace state across backtracking calls.
    #[must_use]
    pub const fn trace_mode(&self) -> TraceMode {
        self.trace_mode
    }

    /// Restores trace mode after backtracking a node.
    pub fn restore_trace_mode(&mut self, mode: TraceMode) {
        self.trace_mode = mode;
    }

    /// Individualizes vertex `v` into its own singleton cell and enqueues it for refinement.
    pub fn individualize(&mut self, v: u32) -> bool {
        let v_idx = v as usize;
        let Some(&cid) = self.cell_of.get(v_idx) else {
            return false;
        };
        let (Some(&start), Some(&len)) = (self.cell_starts.get(cid), self.cell_lens.get(cid))
        else {
            return false;
        };
        if len <= 1 {
            return false;
        }
        let Some(&pos) = self.inv_perm.get(v_idx) else {
            return false;
        };
        let pos_u = pos as usize;
        self.swap_positions(start, pos_u);
        let new_cell = self.cell_lens.len();
        self.cell_undo.push(CellUndo {
            target_cell: cid,
            old_start: start,
            old_len: len,
        });
        self.vertex_undo.push(VertexUndo {
            vertex: v,
            pos_a: start,
            pos_b: pos_u,
            old_cell: cid,
        });
        if let Some(co) = self.cell_of.get_mut(v_idx) {
            *co = new_cell;
        }
        if let Some(cs) = self.cell_starts.get_mut(cid) {
            *cs = start.saturating_add(1);
        }
        if let Some(cl) = self.cell_lens.get_mut(cid) {
            *cl = len.saturating_sub(1);
        }
        self.cell_starts.push(start);
        self.cell_lens.push(1);
        if self.in_queue.len() <= new_cell {
            self.in_queue.resize(new_cell.saturating_add(1), false);
        }
        self.enqueue_cell(new_cell);

        true
    }

    /// Runs McKay smaller-half 1-WL partition refinement with exact edge colors.
    ///
    /// Stops early if the active frame expires or if trace comparison diverges
    /// strictly worse than baseline.
    pub fn refine(
        &mut self,
        sym_graph: &graph::SymGraph,
        clock: &mut clock::DetClock,
    ) -> TraceStatus {
        let mut target_touched: Vec<usize> = Vec::new();
        let mut is_touched = vec![false; self.perm.len().saturating_add(1)];

        while let Some(splitter) = self.pop_smallest_cell() {
            if matches!(
                self.trace_status(),
                TraceStatus::StrictlyWorse | TraceStatus::StrictlyBetter
            ) {
                break;
            }
            if clock.is_frame_expired() {
                break;
            }
            let (Some(&sp_start), Some(&sp_len)) =
                (self.cell_starts.get(splitter), self.cell_lens.get(splitter))
            else {
                continue;
            };
            if sp_len == 0 {
                continue;
            }

            target_touched.clear();
            self.nbr_sigs.clear();

            for pos in sp_start..sp_start.saturating_add(sp_len) {
                let Some(&u) = self.perm.get(pos) else {
                    continue;
                };
                let Some((nbrs, ecs)) = sym_graph.neighbors(u as usize) else {
                    continue;
                };
                clock.record(
                    clock::CounterFamily::Detection,
                    u64::try_from(nbrs.len()).unwrap_or(u64::MAX),
                );
                for (&v, &ec) in nbrs.iter().zip(ecs.iter()) {
                    let Some(&target_cell) = self.cell_of.get(v as usize) else {
                        continue;
                    };
                    let Some(&target_len) = self.cell_lens.get(target_cell) else {
                        continue;
                    };
                    if target_len <= 1 {
                        continue;
                    }
                    self.nbr_sigs.push((v, target_cell, ec));
                    if target_cell >= is_touched.len() {
                        is_touched.resize(target_cell.saturating_add(1), false);
                    }
                    if is_touched.get(target_cell).copied() == Some(false) {
                        if let Some(flag) = is_touched.get_mut(target_cell) {
                            *flag = true;
                        }
                        target_touched.push(target_cell);
                    }
                }
            }

            if self.nbr_sigs.is_empty() {
                continue;
            }
            for &tc in &target_touched {
                if let Some(flag) = is_touched.get_mut(tc) {
                    *flag = false;
                }
            }

            self.nbr_sigs.sort_unstable();
            target_touched
                .sort_unstable_by_key(|&c| (self.cell_starts.get(c).copied().unwrap_or(0), c));

            self.split_touched_cells(sp_start, sp_len, clock);
        }

        self.trace_status()
    }

    fn split_touched_cells(&mut self, sp_start: usize, sp_len: usize, clock: &mut clock::DetClock) {
        self.nbr_sigs.sort_unstable_by(|a, b| {
            a.1.cmp(&b.1)
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.2.cmp(&b.2))
        });

        let mut buckets: Vec<(usize, usize, usize)> = Vec::new();
        let mut i = 0_usize;
        while i < self.nbr_sigs.len() {
            let tc = self.nbr_sigs.get(i).map_or(0, |x| x.1);
            let b_start = i;
            while let Some(&(_, cell, _)) = self.nbr_sigs.get(i) {
                if cell != tc {
                    break;
                }
                i = i.saturating_add(1);
            }
            let tc_start = self.cell_starts.get(tc).copied().unwrap_or(0);
            buckets.push((tc_start, tc, b_start));
        }
        buckets.sort_unstable();

        for (t_start, tc, _) in buckets {
            let Some(&t_len) = self.cell_lens.get(tc) else {
                continue;
            };
            if t_len <= 1 {
                continue;
            }
            let range_start = self.nbr_sigs.partition_point(|x| x.1 < tc);
            let range_end = self.nbr_sigs.partition_point(|x| x.1 <= tc);
            let Some(slice) = self.nbr_sigs.get(range_start..range_end) else {
                continue;
            };

            self.sig_starts.clear();
            self.sig_flat.clear();
            let mut vertex_sig_ranges: Vec<(u32, usize, usize)> = Vec::new();

            let mut j = 0_usize;
            while j < slice.len() {
                let Some(&(v, _, _)) = slice.get(j) else {
                    break;
                };
                let s_start = self.sig_flat.len();
                while let Some(&(next_v, _, ec)) = slice.get(j) {
                    if next_v != v {
                        break;
                    }
                    if self.sig_flat.len() > s_start
                        && let Some((prev_ec, cnt)) = self.sig_flat.last_mut()
                        && *prev_ec == ec
                    {
                        *cnt = cnt.saturating_add(1);
                    } else {
                        self.sig_flat.push((ec, 1));
                    }
                    j = j.saturating_add(1);
                }
                let s_end = self.sig_flat.len();
                vertex_sig_ranges.push((v, s_start, s_end));
            }

            let num_touched_verts = vertex_sig_ranges.len();
            if num_touched_verts == 0 {
                continue;
            }
            let untouched_count = t_len.saturating_sub(num_touched_verts);

            vertex_sig_ranges.sort_unstable_by(|a, b| {
                let sa = self.sig_flat.get(a.1..a.2).unwrap_or(&[]);
                let sb = self.sig_flat.get(b.1..b.2).unwrap_or(&[]);
                sa.cmp(sb).then_with(|| a.0.cmp(&b.0))
            });

            let mut distinct_groups: Vec<(usize, usize)> = Vec::new();
            let mut g_idx = 0_usize;
            while g_idx < vertex_sig_ranges.len() {
                let (_, s0, e0) = vertex_sig_ranges.get(g_idx).copied().unwrap_or((0, 0, 0));
                let g_start = g_idx;
                g_idx = g_idx.saturating_add(1);
                while g_idx < vertex_sig_ranges.len() {
                    let (_, s1, e1) = vertex_sig_ranges.get(g_idx).copied().unwrap_or((0, 0, 0));
                    if self.sig_flat.get(s0..e0) != self.sig_flat.get(s1..e1) {
                        break;
                    }
                    g_idx = g_idx.saturating_add(1);
                }
                distinct_groups.push((g_start, g_idx.saturating_sub(g_start)));
            }

            if untouched_count == 0 && distinct_groups.len() <= 1 {
                continue;
            }

            clock.record(
                clock::CounterFamily::Detection,
                u64::try_from(t_len).unwrap_or(u64::MAX),
            );

            self.apply_cell_split(
                SplitterSpan {
                    start: sp_start,
                    len: sp_len,
                },
                TargetCellSpan {
                    cell: tc,
                    start: t_start,
                    len: t_len,
                    untouched_count,
                },
                &vertex_sig_ranges,
                &distinct_groups,
            );
            if matches!(
                self.trace_status(),
                TraceStatus::StrictlyWorse | TraceStatus::StrictlyBetter
            ) {
                break;
            }
        }
    }

    fn apply_cell_split(
        &mut self,
        sp: SplitterSpan,
        target: TargetCellSpan,
        vertex_sig_ranges: &[(u32, usize, usize)],
        distinct_groups: &[(usize, usize)],
    ) {
        let mut touched_dest = target.start.saturating_add(target.untouched_count);
        let mut split_sizes_hash = 0_u64;
        if target.untouched_count > 0 {
            split_sizes_hash = split_sizes_hash
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(u64::try_from(target.untouched_count).unwrap_or(u64::MAX));
        }

        let mut new_cell_spans: Vec<(usize, usize)> = Vec::new();
        for &(g_start, g_len) in distinct_groups {
            split_sizes_hash = split_sizes_hash
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(u64::try_from(g_len).unwrap_or(u64::MAX));
            new_cell_spans.push((touched_dest, g_len));
            for offset in 0..g_len {
                let Some(&(v, _, _)) = vertex_sig_ranges.get(g_start.saturating_add(offset)) else {
                    continue;
                };
                let cur_pos = self.inv_perm.get(v as usize).copied().unwrap_or(0) as usize;
                let dest_pos = touched_dest.saturating_add(offset);
                if cur_pos != dest_pos {
                    self.swap_positions(cur_pos, dest_pos);
                    self.vertex_undo.push(VertexUndo {
                        vertex: v,
                        pos_a: cur_pos,
                        pos_b: dest_pos,
                        old_cell: target.cell,
                    });
                }
            }
            touched_dest = touched_dest.saturating_add(g_len);
        }

        // First sub-cell keeps `target.cell` (either untouched front, or first group if untouched == 0).
        let (first_len, tail_spans) = if target.untouched_count > 0 {
            (target.untouched_count, new_cell_spans.as_slice())
        } else {
            let Some((_, first_g_len)) = new_cell_spans.first().copied() else {
                return;
            };
            (first_g_len, new_cell_spans.get(1..).unwrap_or(&[]))
        };

        if let Some(cl) = self.cell_lens.get_mut(target.cell) {
            *cl = first_len;
        }
        self.cell_undo.push(CellUndo {
            target_cell: target.cell,
            old_start: target.start,
            old_len: target.len,
        });
        let mut largest_cell = target.cell;
        let mut largest_len = first_len;
        let was_queued = self.in_queue.get(target.cell).copied().unwrap_or(false);

        for &(n_start, n_len) in tail_spans {
            let new_cell = self.cell_lens.len();
            self.cell_starts.push(n_start);
            self.cell_lens.push(n_len);
            if self.in_queue.len() <= new_cell {
                self.in_queue.resize(new_cell.saturating_add(1), false);
            }
            for pos in n_start..n_start.saturating_add(n_len) {
                if let Some(&v) = self.perm.get(pos) {
                    self.vertex_undo.push(VertexUndo {
                        vertex: v,
                        pos_a: pos,
                        pos_b: pos,
                        old_cell: target.cell,
                    });
                    if let Some(co) = self.cell_of.get_mut(v as usize) {
                        *co = new_cell;
                    }
                }
            }
            if n_len > largest_len {
                largest_len = n_len;
                largest_cell = new_cell;
            }
            self.enqueue_cell(new_cell);
        }

        // Smaller-half scheduling: if original `target.cell` was NOT queued, drop the largest
        // piece so work stays `O((V + E) log V)`.
        if was_queued {
            self.enqueue_cell(target.cell);
        } else if largest_cell != target.cell {
            self.enqueue_cell(target.cell);
            if let Some(flag) = self.in_queue.get_mut(largest_cell) {
                *flag = false;
            }
        }

        self.record_or_match_trace(TraceEvent {
            splitter_pos: u32::try_from(sp.start).unwrap_or(u32::MAX),
            splitter_size: u32::try_from(sp.len).unwrap_or(u32::MAX),
            target_start: u32::try_from(target.start).unwrap_or(u32::MAX),
            target_old_size: u32::try_from(target.len).unwrap_or(u32::MAX),
            signature_len: u32::try_from(distinct_groups.len()).unwrap_or(u32::MAX),
            split_sizes_hash,
        });
    }

    fn record_or_match_trace(&mut self, event: TraceEvent) {
        match &mut self.trace_mode {
            TraceMode::Ignore => {}
            TraceMode::Record => self.baseline_trace.push(event),
            TraceMode::Match { cursor, status } => {
                if !matches!(*status, TraceStatus::Equal) {
                    return;
                }
                let Some(&expected) = self.baseline_trace.get(*cursor) else {
                    *status = TraceStatus::StrictlyBetter;
                    return;
                };
                *cursor = cursor.saturating_add(1);
                match event.cmp(&expected) {
                    cmp::Ordering::Equal => {}
                    cmp::Ordering::Less => *status = TraceStatus::StrictlyWorse,
                    cmp::Ordering::Greater => *status = TraceStatus::StrictlyBetter,
                }
            }
        }
    }

    fn pop_smallest_cell(&mut self) -> Option<usize> {
        let mut best_pos: Option<usize> = None;
        let mut best_key: Option<(usize, usize)> = None;
        let mut write = 0_usize;

        for read in 0..self.work_queue.len() {
            let Some(&cid) = self.work_queue.get(read) else {
                continue;
            };
            if self.in_queue.get(cid).copied() != Some(true) {
                continue;
            }
            if let Some(dst) = self.work_queue.get_mut(write) {
                *dst = cid;
            }
            let len = self.cell_lens.get(cid).copied().unwrap_or(usize::MAX);
            let start = self.cell_starts.get(cid).copied().unwrap_or(usize::MAX);
            let key = (len, start);
            if best_key.is_none_or(|cur| key < cur) {
                best_key = Some(key);
                best_pos = Some(write);
            }
            write = write.saturating_add(1);
        }
        self.work_queue.truncate(write);

        let pos = best_pos?;
        let chosen = self.work_queue.swap_remove(pos);
        if let Some(flag) = self.in_queue.get_mut(chosen) {
            *flag = false;
        }

        Some(chosen)
    }

    fn enqueue_cell(&mut self, cid: usize) {
        if cid >= self.in_queue.len() {
            self.in_queue.resize(cid.saturating_add(1), false);
        }
        if self.in_queue.get(cid).copied() == Some(false) {
            if let Some(flag) = self.in_queue.get_mut(cid) {
                *flag = true;
            }
            self.work_queue.push(cid);
        }
    }

    fn swap_positions(&mut self, pos_a: usize, pos_b: usize) {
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
}
