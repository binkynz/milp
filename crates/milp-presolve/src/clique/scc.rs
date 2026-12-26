//! Implication graph Tarjan SCC detection and binary equivalence collapse.

use std::ops::ControlFlow;

use milp_core::{clock, problem, space};
use milp_model::kernel;

use super::extract_cards;
use crate::{pacer, record, working};

/// Implication-table, model, and acceptance state left behind by a finished SCC pass.
///
/// The pass is idempotent, so it is skipped while all tracked fields still match. The stamp lives
/// next to its table in [`super::CliqueAnalysis`] because table revisions restart with each new
/// table; replacing `implications` directly requires clearing `scc_settled`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SettledRevision {
    implications: u64,
    model: working::RevisionStamp,
    allow_equivalences: bool,
}

impl SettledRevision {
    pub(super) fn current(
        ws: &working::Working,
        implications: &kernel::structure::ImplicationTable,
        acceptance: space::Acceptance,
    ) -> Self {
        Self {
            implications: implications.revision(),
            model: ws.input_revisions(),
            allow_equivalences: !matches!(acceptance, space::Acceptance::Refusing),
        }
    }

    /// Stamp for a pass that just returned, or `None` if it may have been cut short.
    pub(super) fn after_pass(
        ws: &working::Working,
        implications: &kernel::structure::ImplicationTable,
        acceptance: space::Acceptance,
        cancel: Option<&clock::CancelToken>,
        clock: &clock::DetClock,
    ) -> Option<Self> {
        (!clock::CancelToken::any_cancelled(cancel) && !clock.is_frame_expired())
            .then(|| Self::current(ws, implications, acceptance))
    }
}

/// Runs Tarjan SCC contradiction, self-forcing, and binary-equivalence extraction
/// over directed implications in `implications`, bounded smoothly by `clock` and `cancel`.
pub(super) fn harvest_implication_scc(
    ws: &mut working::Working,
    implications: &kernel::structure::ImplicationTable,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if clock::CancelToken::any_cancelled(cancel)
        || clock.is_frame_expired()
        || implications.edges().is_empty()
    {
        return Ok(false);
    }
    let lit_count = ws.cols.boxes.len().saturating_mul(2);
    if lit_count < 2 {
        return Ok(false);
    }

    let root_val = kernel::structure::global_validity();
    let mut adj: Vec<(u32, u32)> = Vec::with_capacity(implications.edges().len().saturating_mul(2));
    for edge in implications.edges() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        if edge.validity != root_val {
            continue;
        }
        let (Some(u), Some(v)) = (
            extract_cards::binary_literal_node(ws, edge.trigger),
            extract_cards::binary_literal_node(ws, edge.implied),
        ) else {
            continue;
        };
        if u == v {
            continue;
        }
        clock.record(clock::CounterFamily::Detection, 1);
        adj.push((u, v));
        adj.push((v ^ 1, u ^ 1));
    }
    if adj.is_empty() {
        return Ok(false);
    }
    let graph = ImplicationGraph::from_edges(adj);

    harvest_tarjan_equivalences(ws, lit_count, &graph, acceptance, cancel, clock)
}

/// Directed implication graph in compressed sparse-row form.
///
/// Built once from a `(source, target)` edge list that is sorted and deduplicated, so every
/// neighbour slice is strictly increasing and `sources` lists the nodes
/// with outgoing edges in ascending order. Lookups are `O(1)` slice accesses instead of
/// ordered-map searches.
pub(super) struct ImplicationGraph {
    /// `offsets[u]..offsets[u + 1]` indexes the targets of node `u`; length `node_bound + 1`.
    pub(super) offsets: Vec<usize>,
    /// Concatenated strictly increasing target lists.
    pub(super) targets: Vec<u32>,
    /// Nodes with at least one outgoing edge, ascending.
    pub(super) sources: Vec<u32>,
    /// One past the largest node referenced as a source or a target (`0` when empty).
    pub(super) node_bound: usize,
}

impl ImplicationGraph {
    pub(super) fn from_edges(edges: Vec<(u32, u32)>) -> Self {
        if edges.is_empty() {
            return Self {
                offsets: vec![0_usize],
                targets: Vec::new(),
                sources: Vec::new(),
                node_bound: 0,
            };
        }
        let max_node = edges.iter().map(|&(u, v)| u.max(v)).max().unwrap_or(0) as usize;
        let node_bound = max_node.saturating_add(1);
        let dense_limit = edges.len().saturating_mul(4).max(1_048_576);
        if node_bound > dense_limit || node_bound == usize::MAX {
            return Self::from_edges_sorted(edges, node_bound);
        }

        // O(E + V) counting-sort CSR build by source node, then per-bucket sort + dedup.
        let counts = bucket_offsets(node_bound, edges.iter().map(|&(u, _)| u));
        let mut sources: Vec<u32> = Vec::new();
        for u in 0..node_bound {
            if let (Some(&start), Some(&end)) = (counts.get(u), counts.get(u.saturating_add(1)))
                && start < end
                && let Ok(u_u32) = u32::try_from(u)
            {
                sources.push(u_u32);
            }
        }
        let mut cursor = counts.clone();
        let mut targets = vec![0_u32; edges.len()];
        for (u, v) in edges {
            if let Some(pos) = cursor.get_mut(u as usize) {
                if let Some(dst) = targets.get_mut(*pos) {
                    *dst = v;
                }
                *pos = pos.saturating_add(1);
            }
        }
        drop(cursor);

        let offsets = dedup_buckets(&mut targets, &counts, &sources, node_bound);

        Self {
            offsets,
            targets,
            sources,
            node_bound,
        }
    }

    fn from_edges_sorted(mut edges: Vec<(u32, u32)>, node_bound: usize) -> Self {
        edges.sort_unstable();
        edges.dedup();
        let offsets = bucket_offsets(node_bound, edges.iter().map(|&(u, _)| u));
        let mut sources: Vec<u32> = edges.iter().map(|&(u, _)| u).collect();
        sources.dedup();
        let targets = edges.into_iter().map(|(_, v)| v).collect();
        Self {
            offsets,
            targets,
            sources,
            node_bound,
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.targets.is_empty()
    }

    pub(super) fn node_bound(&self) -> usize {
        self.node_bound
    }

    pub(super) fn sources(&self) -> &[u32] {
        &self.sources
    }

    pub(super) fn neighbors(&self, u: u32) -> &[u32] {
        let idx = u as usize;
        match (
            self.offsets.get(idx),
            self.offsets.get(idx.saturating_add(1)),
        ) {
            (Some(&start), Some(&end)) => self.targets.get(start..end).unwrap_or(&[]),
            _ => &[],
        }
    }

    pub(super) fn has_edge(&self, u: u32, v: u32) -> bool {
        self.neighbors(u).binary_search(&v).is_ok()
    }
}

/// Returns CSR offsets (length `node_bound + 1`) of buckets keyed by `sources`.
pub(super) fn bucket_offsets(node_bound: usize, sources: impl Iterator<Item = u32>) -> Vec<usize> {
    let mut offsets = vec![0_usize; node_bound.saturating_add(1)];
    for u in sources {
        if let Some(count) = offsets.get_mut((u as usize).saturating_add(1)) {
            *count = count.saturating_add(1);
        }
    }
    let mut running = 0_usize;
    for slot in &mut offsets {
        running = running.saturating_add(*slot);
        *slot = running;
    }
    offsets
}

/// Sorts and deduplicates each source bucket of `targets` in place, compacting the survivors to
/// the front, and returns the offsets of the compacted buckets.
fn dedup_buckets(
    targets: &mut Vec<u32>,
    counts: &[usize],
    sources: &[u32],
    node_bound: usize,
) -> Vec<usize> {
    let mut offsets = vec![0_usize; node_bound.saturating_add(1)];
    let mut write = 0_usize;
    let mut prev_u = 0_usize;
    for &u in sources {
        let u_idx = u as usize;
        if let Some(fill) = offsets.get_mut(prev_u..=u_idx) {
            fill.fill(write);
        }
        let (Some(&start), Some(&end)) = (counts.get(u_idx), counts.get(u_idx.saturating_add(1)))
        else {
            prev_u = u_idx.saturating_add(1);
            continue;
        };
        let len = end.saturating_sub(start);
        if len == 1 {
            let first = targets.get(start).copied();
            if let (Some(v), Some(dst)) = (first, targets.get_mut(write)) {
                *dst = v;
            }
            write = write.saturating_add(1);
        } else if len == 2 {
            let (Some(&a), Some(&b)) = (targets.get(start), targets.get(start.saturating_add(1)))
            else {
                prev_u = u_idx.saturating_add(1);
                continue;
            };
            let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
            if let Some(dst) = targets.get_mut(write) {
                *dst = lo;
            }
            write = write.saturating_add(1);
            if hi != lo {
                if let Some(dst) = targets.get_mut(write) {
                    *dst = hi;
                }
                write = write.saturating_add(1);
            }
        } else if len >= 3 {
            if let Some(slice) = targets.get_mut(start..end) {
                slice.sort_unstable();
            }
            let mut last: Option<u32> = None;
            let mut local_write = 0_usize;
            for read in 0..len {
                let Some(v) = targets.get(start.saturating_add(read)).copied() else {
                    break;
                };
                if last != Some(v) {
                    last = Some(v);
                    if let Some(dst) = targets.get_mut(write.saturating_add(local_write)) {
                        *dst = v;
                    }
                    local_write = local_write.saturating_add(1);
                }
            }
            write = write.saturating_add(local_write);
        }
        prev_u = u_idx.saturating_add(1);
    }
    if let Some(fill) = offsets.get_mut(prev_u..=node_bound) {
        fill.fill(write);
    }
    targets.truncate(write);
    offsets
}

/// Marks a node without a discovery index, low link, component, or group.
const UNSET: u32 = u32::MAX;

/// Position of the iterative depth-first search inside one node's neighbour list.
struct Frame {
    node: u32,
    next_edge: usize,
}

/// Iterative Tarjan search state, so deep graphs never overflow the call stack.
struct TarjanSearch {
    index: Vec<u32>,
    lowlink: Vec<u32>,
    on_stack: Vec<bool>,
    /// Finished component of each node, or [`UNSET`].
    comp_of: Vec<u32>,
    stack: Vec<u32>,
    dfs_stack: Vec<Frame>,
    cur_index: u32,
    num_comps: u32,
}

impl TarjanSearch {
    fn new(total_nodes: usize) -> Self {
        Self {
            index: vec![UNSET; total_nodes],
            lowlink: vec![UNSET; total_nodes],
            on_stack: vec![false; total_nodes],
            comp_of: vec![UNSET; total_nodes],
            stack: Vec::new(),
            dfs_stack: Vec::new(),
            cur_index: 0,
            num_comps: 0,
        }
    }

    /// Searches from every node with outgoing edges in ascending order. Components finished
    /// before an interruption stay valid.
    fn run(
        &mut self,
        graph: &ImplicationGraph,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) {
        let mut edge_visits = 0_u64;
        for &start in graph.sources() {
            if pacer::interrupted(cancel, clock) {
                return;
            }
            if self.index.get(start as usize).copied() != Some(UNSET) {
                continue;
            }
            self.discover(start);
            while let Some(top) = self.dfs_stack.last_mut() {
                edge_visits = edge_visits.saturating_add(1);
                if edge_visits.is_multiple_of(8) {
                    clock.record(clock::CounterFamily::Detection, 1);
                    if pacer::interrupted(cancel, clock) {
                        return;
                    }
                }
                let u = top.node;
                if let Some(&v) = graph.neighbors(u).get(top.next_edge) {
                    top.next_edge = top.next_edge.saturating_add(1);
                    self.follow_edge(u, v);
                } else {
                    self.finish(u);
                }
            }
        }
    }

    /// Assigns `node` the next discovery index and pushes it on both stacks.
    fn discover(&mut self, node: u32) {
        if let Some(slot) = self.index.get_mut(node as usize) {
            *slot = self.cur_index;
        }
        if let Some(slot) = self.lowlink.get_mut(node as usize) {
            *slot = self.cur_index;
        }
        self.cur_index = self.cur_index.saturating_add(1);
        if let Some(slot) = self.on_stack.get_mut(node as usize) {
            *slot = true;
        }
        self.stack.push(node);
        self.dfs_stack.push(Frame { node, next_edge: 0 });
    }

    /// Discovers `v`, or lowers the low link of `u` when `v` is still on the component stack.
    fn follow_edge(&mut self, u: u32, v: u32) {
        let v_idx = v as usize;
        let Some(&v_discovery) = self.index.get(v_idx) else {
            return;
        };
        if v_discovery == UNSET {
            self.discover(v);
        } else if self.on_stack.get(v_idx).copied().unwrap_or(false)
            && let Some(slot) = self.lowlink.get_mut(u as usize)
            && v_discovery < *slot
        {
            *slot = v_discovery;
        }
    }

    /// Pops the exhausted node `u`, propagating its low link and closing the component it roots.
    fn finish(&mut self, u: u32) {
        let u_idx = u as usize;
        self.dfs_stack.pop();
        let lo_u = self.lowlink.get(u_idx).copied().unwrap_or(UNSET);
        if let Some(parent) = self.dfs_stack.last()
            && lo_u != UNSET
            && let Some(slot) = self.lowlink.get_mut(parent.node as usize)
            && lo_u < *slot
        {
            *slot = lo_u;
        }
        if lo_u == UNSET || Some(&lo_u) != self.index.get(u_idx) {
            return;
        }
        let comp_id = self.num_comps;
        self.num_comps = self.num_comps.saturating_add(1);
        while let Some(w) = self.stack.pop() {
            if let Some(slot) = self.on_stack.get_mut(w as usize) {
                *slot = false;
            }
            if let Some(slot) = self.comp_of.get_mut(w as usize) {
                *slot = comp_id;
            }
            if w == u {
                break;
            }
        }
    }
}

/// Finds strongly connected literals in `graph`, then fixes self-forcing binaries and contracts
/// equivalent ones onto a representative, keeping progress made before any interruption.
pub(super) fn harvest_tarjan_equivalences(
    ws: &mut working::Working,
    lit_count: usize,
    graph: &ImplicationGraph,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if graph.is_empty() || lit_count < 2 {
        return Ok(false);
    }
    let total_nodes = lit_count.max(graph.node_bound());
    if total_nodes >= UNSET as usize {
        return Ok(false);
    }
    let mut search = TarjanSearch::new(total_nodes);
    search.run(graph, cancel, clock);
    let comp_of = search.comp_of.get(..lit_count).unwrap_or(&search.comp_of);

    let mut progress = match fix_self_forcing(ws, comp_of, graph, cancel, clock)? {
        ControlFlow::Continue(progress) => progress,
        ControlFlow::Break(progress) => return Ok(progress),
    };
    if matches!(acceptance, space::Acceptance::Refusing) {
        return Ok(progress);
    }
    let scc_groups = equivalent_literals(comp_of, search.num_comps as usize);
    if scc_groups.is_empty() {
        return Ok(progress);
    }
    let mut substituted_cols = vec![false; ws.cols.boxes.len()];
    for rec in &ws.log.records {
        if let record::Record::BinaryEquivalent { target, .. } = rec
            && let Some(flag) = substituted_cols.get_mut(target.slot())
        {
            *flag = true;
        }
    }
    for group in scc_groups {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        if group.len() < 2 {
            continue;
        }
        clock.record(clock::CounterFamily::Detection, 1);
        progress |= contract_equivalent(ws, &group, &mut substituted_cols);
    }

    Ok(progress)
}

/// Rejects a column whose two literals share a component and fixes literals implying their own
/// negation. Returns whether anything was fixed, as `Break` when interrupted.
fn fix_self_forcing(
    ws: &mut working::Working,
    comp_of: &[u32],
    graph: &ImplicationGraph,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<ControlFlow<bool, bool>, record::Contradiction> {
    let mut progress = false;
    for col in 0..ws.cols.boxes.len() {
        if col % 32 == 0 {
            clock.record(clock::CounterFamily::Detection, 1);
            if pacer::interrupted(cancel, clock) {
                return Ok(ControlFlow::Break(progress));
            }
        }
        let pos = col.saturating_mul(2);
        let neg = pos | 1;
        let cp = comp_of.get(pos).copied().unwrap_or(UNSET);
        let cn = comp_of.get(neg).copied().unwrap_or(UNSET);
        if cp != UNSET && cp == cn {
            let col_u32 = u32::try_from(col).unwrap_or(u32::MAX);
            return Err(ws.reject(record::Contradiction::Column {
                column: problem::column::Id::new(col_u32),
                row: None,
            }));
        }
        let (Ok(pos), Ok(neg), Ok(col)) =
            (u32::try_from(pos), u32::try_from(neg), u32::try_from(col))
        else {
            continue;
        };
        let forced = if graph.has_edge(pos, neg) {
            0
        } else if graph.has_edge(neg, pos) {
            1
        } else {
            continue;
        };
        progress |= ws.try_fix(col, forced, record::Fixing::Implication, None)?;
    }
    Ok(ControlFlow::Continue(progress))
}

/// Groups literals sharing a finished component, skipping singletons, in component order.
fn equivalent_literals(comp_of: &[u32], n_comps: usize) -> Vec<Vec<u32>> {
    let mut comp_sizes = vec![0_u32; n_comps];
    for &cid in comp_of {
        if cid != UNSET
            && let Some(sz) = comp_sizes.get_mut(cid as usize)
        {
            *sz = sz.saturating_add(1);
        }
    }
    let mut comp_to_group = vec![UNSET; n_comps];
    let mut scc_groups: Vec<Vec<u32>> = Vec::new();
    for (cid, &sz) in comp_sizes.iter().enumerate() {
        if sz >= 2
            && let Ok(g_idx) = u32::try_from(scc_groups.len())
        {
            if let Some(slot) = comp_to_group.get_mut(cid) {
                *slot = g_idx;
            }
            scc_groups.push(Vec::with_capacity(sz as usize));
        }
    }
    for (lit_idx, &cid) in comp_of.iter().enumerate() {
        if cid != UNSET
            && let Some(&g_idx) = comp_to_group.get(cid as usize)
            && g_idx != UNSET
            && let Some(group) = scc_groups.get_mut(g_idx as usize)
            && let Ok(lit_u32) = u32::try_from(lit_idx)
        {
            group.push(lit_u32);
        }
    }
    scc_groups
}

/// Links every substitutable literal of `group` to its first unsubstituted binary through an
/// equality row, returning whether any was linked.
fn contract_equivalent(
    ws: &mut working::Working,
    group: &[u32],
    substituted_cols: &mut [bool],
) -> bool {
    let mut progress = false;
    let Some(&rep_lit) = group.iter().find(|&&lit| {
        let col = lit / 2;
        ws.is_binary(col) && !substituted_cols.get(col as usize).copied().unwrap_or(true)
    }) else {
        return false;
    };
    let rep_col = rep_lit / 2;
    for &other_lit in group {
        let other_col = other_lit / 2;
        if other_col == rep_col
            || !ws.is_binary(other_col)
            || ws.cols.col_guards.get(other_col as usize).copied()
                == Some(working::Guard::Protected)
            || substituted_cols
                .get(other_col as usize)
                .copied()
                .unwrap_or(true)
        {
            continue;
        }
        if let Some(flag) = substituted_cols.get_mut(other_col as usize) {
            *flag = true;
        }
        // Same polarity (`other_lit % 2 == rep_lit % 2`) => `other - rep = 0`; else `other + rep = 1`.
        let same = (other_lit & 1) == (rep_lit & 1);
        let (rep_coeff, rhs_val) = if same {
            (-1_i64, 0_i128)
        } else {
            (1_i64, 1_i128)
        };
        let eq_row = working::WorkingRow {
            terms: if other_col < rep_col {
                vec![(other_col, 1), (rep_col, rep_coeff)]
            } else {
                vec![(rep_col, rep_coeff), (other_col, 1)]
            },
            lower: Some(rhs_val),
            upper: Some(rhs_val),
            live: true,
            guard: working::Guard::Open,
            origin: problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            orig_id: None,
            shadow_of_indicator: None,
        };
        ws.push_linear_row(eq_row);
        ws.log.records.push(record::Record::BinaryEquivalent {
            target: problem::column::Id::new(other_col),
            source: problem::column::Id::new(rep_col),
            relation: if same {
                record::Relation::Equal
            } else {
                record::Relation::Complement
            },
        });
        progress = true;
    }
    progress
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn counting_csr_matches_sorted_csr(
            edges in prop::collection::vec((0_u32..40, 0_u32..40), 0..200),
        ) {
            let max_node = edges.iter().map(|&(u, v)| u.max(v)).max().unwrap_or(0) as usize;
            let node_bound = if edges.is_empty() {
                0
            } else {
                max_node.saturating_add(1)
            };
            let fast = super::ImplicationGraph::from_edges(edges.clone());
            let slow = super::ImplicationGraph::from_edges_sorted(edges, node_bound);
            prop_assert_eq!(fast.node_bound, slow.node_bound);
            prop_assert_eq!(fast.sources, slow.sources);
            prop_assert_eq!(fast.offsets, slow.offsets);
            prop_assert_eq!(fast.targets, slow.targets);
        }
    }
}
