//! Ordered colored 1-WL partition refinement with rollback and search trace.
//!
//! Uses smaller-half cell scheduling over edge-colored bipartite neighborhoods,
//! deterministic rollback trails, and isomorphism-invariant splitting trace
//! comparison (`DetClock`-metered).
//!
//! Queued cells are kept in an ordered set keyed by `(len, start, cell)`, so the
//! next splitter (smallest cell, ties broken by smallest start position) is popped
//! in `O(log Q)` instead of scanning the whole queue. Live cells occupy disjoint,
//! non-empty position ranges, so `(len, start)` is unique among queued cells and the
//! trailing cell index never decides the order. Every mutation of a queued cell's
//! span re-keys its entry, keeping the set equal to the queued cells' current keys.
//!
//! # References
//!
//! - Brendan D. McKay and Adolfo Piperno (2014). Practical graph isomorphism, II.
//!   Journal of Symbolic Computation 60:94-112.

mod state;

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
    layout: state::CellLayout,
    trail: state::PartitionTrail,
    trace: state::TraceState,
    /// Reusable edge-color signature buffer per candidate vertex `(edge_color, neighbor_cell)`.
    nbr_sigs: Vec<(u32, usize, graph::EdgeColor)>,
    sig_flat: Vec<(graph::EdgeColor, usize)>,
}

impl OrderedPartition {
    /// Initializes an ordered partition from `sym_graph.init_colors()`.
    #[must_use]
    pub fn from_graph(sym_graph: &graph::SymGraph) -> Self {
        let n = sym_graph.num_verts();
        let layout =
            state::CellLayout::from_colors(n, sym_graph.num_colors(), sym_graph.init_colors());

        Self {
            layout,
            trail: state::PartitionTrail::new(),
            trace: state::TraceState::new(),
            nbr_sigs: Vec::new(),
            sig_flat: Vec::new(),
        }
    }

    /// Returns true if every column vertex (`0..num_cols`) is in a singleton cell.
    #[must_use]
    pub fn columns_discrete(&self, num_cols: usize) -> bool {
        self.layout.columns_discrete(num_cols)
    }

    /// Returns all currently non-singleton column indices and their partition positions.
    #[must_use]
    pub fn active_column_layout(&self, num_cols: usize) -> (Vec<u32>, Vec<usize>) {
        self.layout.active_column_layout(num_cols)
    }

    /// Returns the elements in `cell` in partition order.
    #[must_use]
    pub fn cell_vertices(&self, cell: usize) -> &[u32] {
        self.layout.cell_vertices(cell)
    }

    /// Ordered vertex slice of the current partition.
    #[must_use]
    pub fn perm(&self) -> &[u32] {
        &self.layout.perm
    }

    /// Selects the target column cell among `cols` (smallest cell length `>= 2`,
    /// breaking ties by smallest `cell_starts`).
    #[must_use]
    pub fn select_target_column_cell_in(&self, cols: &[u32]) -> Option<usize> {
        self.layout.select_target_column_cell_in(cols)
    }

    /// Saves a rollback checkpoint onto the trail stack.
    pub fn checkpoint(&mut self) {
        self.trail.checkpoint(self.layout.cell_lens.len());
    }

    /// Restores the partition to the most recent checkpoint.
    pub fn rollback(&mut self) {
        self.trail.rollback(&mut self.layout);
    }

    /// Returns the number of events currently recorded in the baseline trace.
    #[must_use]
    pub fn baseline_len(&self) -> usize {
        self.trace.baseline_len()
    }

    /// Clears the baseline trace and enables trace recording from root.
    pub fn begin_trace_record(&mut self) {
        self.trace.begin_record();
    }

    /// Continues trace recording without discarding earlier baseline events.
    pub fn begin_trace_record_preserve(&mut self) {
        self.trace.begin_record_preserve();
    }

    /// Switches trace mode to comparison starting at baseline offset `cursor`.
    pub fn begin_trace_match_at(&mut self, cursor: usize) {
        self.trace.begin_match_at(cursor);
    }

    /// Returns the current trace match status.
    #[must_use]
    pub const fn trace_status(&self) -> TraceStatus {
        self.trace.status()
    }

    /// Snapshot/restore trace state across backtracking calls.
    #[must_use]
    pub const fn trace_mode(&self) -> TraceMode {
        self.trace.mode()
    }

    /// Restores trace mode after backtracking a node.
    pub fn restore_trace_mode(&mut self, mode: TraceMode) {
        self.trace.restore_mode(mode);
    }

    /// Individualizes vertex `v` into its own singleton cell and enqueues it for refinement.
    pub fn individualize(&mut self, v: u32) -> bool {
        let v_idx = v as usize;
        let Some(&cid) = self.layout.cell_of.get(v_idx) else {
            return false;
        };
        let (Some(&start), Some(&len)) = (
            self.layout.cell_starts.get(cid),
            self.layout.cell_lens.get(cid),
        ) else {
            return false;
        };
        if len <= 1 {
            return false;
        }
        let Some(&pos) = self.layout.inv_perm.get(v_idx) else {
            return false;
        };
        let pos_u = pos as usize;
        self.layout.swap_positions(start, pos_u);
        let new_cell = self.layout.cell_lens.len();
        self.trail.push_cell_undo(state::CellUndo {
            target_cell: cid,
            old_start: start,
            old_len: len,
        });
        self.trail.push_vertex_undo(state::VertexUndo {
            vertex: v,
            pos_a: start,
            pos_b: pos_u,
            old_cell: cid,
        });
        if let Some(co) = self.layout.cell_of.get_mut(v_idx) {
            *co = new_cell;
        }
        self.layout
            .set_cell_span(cid, start.saturating_add(1), len.saturating_sub(1));
        self.layout.cell_starts.push(start);
        self.layout.cell_lens.push(1);
        if self.layout.in_queue.len() <= new_cell {
            self.layout
                .in_queue
                .resize(new_cell.saturating_add(1), false);
        }
        self.layout.enqueue_cell(new_cell);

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
        while let Some(splitter) = self.layout.pop_smallest_cell() {
            if matches!(
                self.trace_status(),
                TraceStatus::StrictlyWorse | TraceStatus::StrictlyBetter
            ) {
                break;
            }
            if clock.is_frame_expired() {
                break;
            }
            let (Some(&sp_start), Some(&sp_len)) = (
                self.layout.cell_starts.get(splitter),
                self.layout.cell_lens.get(splitter),
            ) else {
                continue;
            };
            if sp_len == 0 {
                continue;
            }

            self.nbr_sigs.clear();

            for pos in sp_start..sp_start.saturating_add(sp_len) {
                let Some(&u) = self.layout.perm.get(pos) else {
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
                    let Some(&target_cell) = self.layout.cell_of.get(v as usize) else {
                        continue;
                    };
                    let Some(&target_len) = self.layout.cell_lens.get(target_cell) else {
                        continue;
                    };
                    if target_len <= 1 {
                        continue;
                    }
                    self.nbr_sigs.push((v, target_cell, ec));
                }
            }

            if self.nbr_sigs.is_empty() {
                continue;
            }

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

        let buckets = self.collect_cell_buckets();

        for (t_start, tc, _) in buckets {
            let Some(&t_len) = self.layout.cell_lens.get(tc) else {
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

            let mut vertex_sig_ranges = build_vertex_signatures(slice, &mut self.sig_flat);
            if vertex_sig_ranges.is_empty() {
                continue;
            }
            let untouched_count = t_len.saturating_sub(vertex_sig_ranges.len());

            vertex_sig_ranges.sort_unstable_by(|a, b| {
                let sa = self.sig_flat.get(a.1..a.2).unwrap_or(&[]);
                let sb = self.sig_flat.get(b.1..b.2).unwrap_or(&[]);
                sa.cmp(sb).then_with(|| a.0.cmp(&b.0))
            });

            let distinct_groups = group_identical_signatures(&self.sig_flat, &vertex_sig_ranges);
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

    fn collect_cell_buckets(&self) -> Vec<(usize, usize, usize)> {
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
            let tc_start = self.layout.cell_starts.get(tc).copied().unwrap_or(0);
            buckets.push((tc_start, tc, b_start));
        }
        buckets.sort_unstable();
        buckets
    }

    fn reorder_split_groups(
        &mut self,
        target: TargetCellSpan,
        vertex_sig_ranges: &[(u32, usize, usize)],
        distinct_groups: &[(usize, usize)],
    ) -> (u64, Vec<(usize, usize)>) {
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
                let cur_pos = self.layout.inv_perm.get(v as usize).copied().unwrap_or(0) as usize;
                let dest_pos = touched_dest.saturating_add(offset);
                if cur_pos != dest_pos {
                    self.layout.swap_positions(cur_pos, dest_pos);
                    self.trail.push_vertex_undo(state::VertexUndo {
                        vertex: v,
                        pos_a: cur_pos,
                        pos_b: dest_pos,
                        old_cell: target.cell,
                    });
                }
            }
            touched_dest = touched_dest.saturating_add(g_len);
        }

        (split_sizes_hash, new_cell_spans)
    }

    fn apply_cell_split(
        &mut self,
        sp: SplitterSpan,
        target: TargetCellSpan,
        vertex_sig_ranges: &[(u32, usize, usize)],
        distinct_groups: &[(usize, usize)],
    ) {
        let (split_sizes_hash, new_cell_spans) =
            self.reorder_split_groups(target, vertex_sig_ranges, distinct_groups);

        // First sub-cell keeps `target.cell` (either untouched front, or first group if untouched == 0).
        let (first_len, tail_spans) = if target.untouched_count > 0 {
            (target.untouched_count, new_cell_spans.as_slice())
        } else {
            let Some((_, first_g_len)) = new_cell_spans.first().copied() else {
                return;
            };
            (first_g_len, new_cell_spans.get(1..).unwrap_or(&[]))
        };

        let kept_start = self
            .layout
            .cell_starts
            .get(target.cell)
            .copied()
            .unwrap_or(target.start);
        self.layout
            .set_cell_span(target.cell, kept_start, first_len);
        self.trail.push_cell_undo(state::CellUndo {
            target_cell: target.cell,
            old_start: target.start,
            old_len: target.len,
        });
        let mut largest_cell = target.cell;
        let mut largest_len = first_len;
        let was_queued = self
            .layout
            .in_queue
            .get(target.cell)
            .copied()
            .unwrap_or(false);

        for &(n_start, n_len) in tail_spans {
            let new_cell = self.layout.cell_lens.len();
            self.layout.cell_starts.push(n_start);
            self.layout.cell_lens.push(n_len);
            if self.layout.in_queue.len() <= new_cell {
                self.layout
                    .in_queue
                    .resize(new_cell.saturating_add(1), false);
            }
            for pos in n_start..n_start.saturating_add(n_len) {
                if let Some(&v) = self.layout.perm.get(pos) {
                    self.trail.push_vertex_undo(state::VertexUndo {
                        vertex: v,
                        pos_a: pos,
                        pos_b: pos,
                        old_cell: target.cell,
                    });
                    if let Some(co) = self.layout.cell_of.get_mut(v as usize) {
                        *co = new_cell;
                    }
                }
            }
            if n_len > largest_len {
                largest_len = n_len;
                largest_cell = new_cell;
            }
            self.layout.enqueue_cell(new_cell);
        }

        // Smaller-half scheduling: if original `target.cell` was NOT queued, drop the largest
        // piece so work stays `O((V + E) log V)`.
        if was_queued {
            self.layout.enqueue_cell(target.cell);
        } else if largest_cell != target.cell {
            self.layout.enqueue_cell(target.cell);
            self.layout.dequeue_cell(largest_cell);
        }

        self.trace.record_or_match(TraceEvent {
            splitter_pos: u32::try_from(sp.start).unwrap_or(u32::MAX),
            splitter_size: u32::try_from(sp.len).unwrap_or(u32::MAX),
            target_start: u32::try_from(target.start).unwrap_or(u32::MAX),
            target_old_size: u32::try_from(target.len).unwrap_or(u32::MAX),
            signature_len: u32::try_from(distinct_groups.len()).unwrap_or(u32::MAX),
            split_sizes_hash,
        });
    }
}

fn build_vertex_signatures(
    slice: &[(u32, usize, graph::EdgeColor)],
    sig_flat: &mut Vec<(graph::EdgeColor, usize)>,
) -> Vec<(u32, usize, usize)> {
    sig_flat.clear();
    let mut vertex_sig_ranges: Vec<(u32, usize, usize)> = Vec::new();
    let mut j = 0_usize;
    while j < slice.len() {
        let Some(&(v, _, _)) = slice.get(j) else {
            break;
        };
        let s_start = sig_flat.len();
        while let Some(&(next_v, _, ec)) = slice.get(j) {
            if next_v != v {
                break;
            }
            if sig_flat.len() > s_start
                && let Some((prev_ec, cnt)) = sig_flat.last_mut()
                && *prev_ec == ec
            {
                *cnt = cnt.saturating_add(1);
            } else {
                sig_flat.push((ec, 1));
            }
            j = j.saturating_add(1);
        }
        let s_end = sig_flat.len();
        vertex_sig_ranges.push((v, s_start, s_end));
    }
    vertex_sig_ranges
}

fn group_identical_signatures(
    sig_flat: &[(graph::EdgeColor, usize)],
    vertex_sig_ranges: &[(u32, usize, usize)],
) -> Vec<(usize, usize)> {
    let mut distinct_groups: Vec<(usize, usize)> = Vec::new();
    let mut g_idx = 0_usize;
    while g_idx < vertex_sig_ranges.len() {
        let (_, s0, e0) = vertex_sig_ranges.get(g_idx).copied().unwrap_or((0, 0, 0));
        let g_start = g_idx;
        g_idx = g_idx.saturating_add(1);
        while g_idx < vertex_sig_ranges.len() {
            let (_, s1, e1) = vertex_sig_ranges.get(g_idx).copied().unwrap_or((0, 0, 0));
            if sig_flat.get(s0..e0) != sig_flat.get(s1..e1) {
                break;
            }
            g_idx = g_idx.saturating_add(1);
        }
        distinct_groups.push((g_start, g_idx.saturating_sub(g_start)));
    }
    distinct_groups
}

#[cfg(test)]
mod tests {

    impl super::OrderedPartition {
        fn num_cells(&self) -> usize {
            self.layout.cell_lens.len()
        }

        fn cell_span(&self, cell: usize) -> Option<(usize, usize)> {
            let start = *self.layout.cell_starts.get(cell)?;
            let len = *self.layout.cell_lens.get(cell)?;

            Some((start, len))
        }

        fn num_verts(&self) -> usize {
            self.layout.perm.len()
        }
    }
    use std::collections::BTreeSet;

    use super::super::refine;

    struct Lcg(u64);

    impl Lcg {
        fn below(&mut self, bound: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let hi = usize::try_from(self.0 >> 33).unwrap_or(0);
            hi.checked_rem(bound).unwrap_or(0)
        }
    }

    fn partition_from_lens(lens: &[usize]) -> refine::OrderedPartition {
        let n: usize = lens.iter().sum();
        let mut cell_of = Vec::with_capacity(n);
        let mut cell_starts = Vec::with_capacity(lens.len());
        let mut pos = 0_usize;
        for (cid, &len) in lens.iter().enumerate() {
            cell_starts.push(pos);
            for _ in 0..len {
                cell_of.push(cid);
            }
            pos += len;
        }
        let perm: Vec<u32> = (0..n).filter_map(|v| u32::try_from(v).ok()).collect();
        let layout = refine::state::CellLayout {
            inv_perm: perm.clone(),
            perm,
            cell_of,
            cell_starts,
            cell_lens: lens.to_vec(),
            in_queue: vec![false; n + 1],
            work_queue: BTreeSet::new(),
        }
        .with_queued_initial(lens.len());
        refine::OrderedPartition {
            layout,
            trail: refine::state::PartitionTrail::new(),
            trace: refine::state::TraceState::new(),
            nbr_sigs: Vec::new(),
            sig_flat: Vec::new(),
        }
    }

    /// Reference selection: linear scan for the minimum `(len, start)` queued cell.
    fn naive_smallest(p: &refine::OrderedPartition) -> Option<usize> {
        let mut best: Option<((usize, usize), usize)> = None;
        for (cid, &queued) in p.layout.in_queue.iter().enumerate() {
            if !queued {
                continue;
            }
            let key = (
                p.layout.cell_lens.get(cid).copied().unwrap_or(usize::MAX),
                p.layout.cell_starts.get(cid).copied().unwrap_or(usize::MAX),
            );
            if best.is_none_or(|cur| key < cur.0) {
                best = Some((key, cid));
            }
        }
        best.map(|(_, cid)| cid)
    }

    fn assert_queue_consistent(p: &refine::OrderedPartition) {
        let expected: BTreeSet<(usize, usize, usize)> = p
            .layout
            .in_queue
            .iter()
            .enumerate()
            .filter(|&(_, &q)| q)
            .map(|(cid, _)| p.layout.queue_key(cid))
            .collect();
        assert_eq!(expected, p.layout.work_queue);
        assert!(
            p.layout
                .work_queue
                .iter()
                .all(|&(_, _, cid)| cid < p.num_cells())
        );
    }

    fn random_split(p: &mut refine::OrderedPartition, rng: &mut Lcg) {
        let cid = rng.below(p.num_cells());
        let Some((start, len)) = p.cell_span(cid) else {
            return;
        };
        if len < 2 {
            return;
        }
        let verts = p.cell_vertices(cid).to_vec();
        let untouched = rng.below(len);
        let touched: Vec<(u32, usize, usize)> = verts
            .get(untouched..)
            .unwrap_or(&[])
            .iter()
            .map(|&v| (v, 0, 0))
            .collect();
        let mut groups = Vec::new();
        let mut g_start = 0_usize;
        while g_start < touched.len() {
            let remaining = touched.len() - g_start;
            let g_len = 1 + rng.below(remaining);
            groups.push((g_start, g_len));
            g_start += g_len;
        }
        if untouched == 0 && groups.len() <= 1 {
            return;
        }
        p.apply_cell_split(
            refine::SplitterSpan { start: 0, len: 1 },
            refine::TargetCellSpan {
                cell: cid,
                start,
                len,
                untouched_count: untouched,
            },
            &touched,
            &groups,
        );
    }

    fn run_ladder(lens: &[usize], seed: u64, steps: usize) {
        let mut p = partition_from_lens(lens);
        let mut rng = Lcg(seed);
        let n = p.num_verts();
        p.checkpoint();
        assert_queue_consistent(&p);
        for _ in 0..steps {
            match rng.below(8) {
                0 | 1 => {
                    let v = u32::try_from(rng.below(n)).unwrap_or(0);
                    p.individualize(v);
                }
                2 | 3 => random_split(&mut p, &mut rng),
                4 => {
                    p.rollback();
                    assert!(p.layout.work_queue.is_empty());
                    assert!(p.layout.in_queue.iter().all(|&q| !q));
                    p.checkpoint();
                    for cid in 0..p.num_cells() {
                        p.layout.enqueue_cell(cid);
                    }
                }
                _ => {
                    let expected = naive_smallest(&p);
                    assert_eq!(p.layout.pop_smallest_cell(), expected);
                }
            }
            assert_queue_consistent(&p);
        }
        while let Some(expected) = naive_smallest(&p) {
            assert_eq!(p.layout.pop_smallest_cell(), Some(expected));
        }
        assert_eq!(p.layout.pop_smallest_cell(), None);
    }

    #[test]
    fn ordered_queue_matches_linear_scan_across_ladder() {
        for k in 1..=3_usize {
            let uniform = vec![k + 1; 4 * k];
            let mixed: Vec<usize> = (0..6 * k).map(|i| 1 + (i * 7 + k) % (3 * k + 2)).collect();
            let single = vec![10 * k];
            for (offset, lens) in [uniform, mixed, single].iter().enumerate() {
                let seed = u64::try_from(k * 31 + offset).unwrap_or(0);
                run_ladder(lens, seed, 200 * k);
            }
        }
    }

    #[test]
    fn refine_splits_asymmetric_neighbors_without_scratch_marks() {
        use milp_core::{clock, domain, problem};

        let mut b = problem::builder::Builder::new();
        let x0 = b
            .add_column(problem::column::Column::binary().expect("x0"))
            .expect("x0");
        let x1 = b
            .add_column(problem::column::Column::binary().expect("x1"))
            .expect("x1");
        let x2 = b
            .add_column(problem::column::Column::binary().expect("x2"))
            .expect("x2");
        b.add_linear_domain(
            vec![(x0, 1), (x1, 1), (x2, 2)],
            domain::Range::between(0, 3).expect("range"),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("row");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1), (x1, 1), (x2, 1)],
            0_i64,
            problem::objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let g = super::super::graph::SymGraph::from_problem(
            &prob,
            super::super::graph::DetectionContext::default(),
            &mut clk,
        )
        .expect("graph");
        let mut part = refine::OrderedPartition::from_graph(&g);
        let status = part.refine(&g, &mut clk);
        assert_eq!(status, refine::TraceStatus::Equal);
        // x2 has edge weight 2 so it separates from the symmetric pair {x0, x1}.
        let cell_x0 = part.layout.cell_of.first().copied();
        let cell_x1 = part.layout.cell_of.get(1).copied();
        let cell_x2 = part.layout.cell_of.get(2).copied();
        assert!(cell_x0.is_some());
        assert_eq!(cell_x0, cell_x1);
        assert_ne!(cell_x0, cell_x2);
    }
}
