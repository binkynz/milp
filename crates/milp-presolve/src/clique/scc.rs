//! Implication graph Tarjan SCC detection and binary equivalence collapse.

use std::collections::BTreeMap;

use milp_core::{clock, problem, space};
use milp_model::kernel;

use super::extract_cards;
use crate::{record, working};

/// Runs Tarjan SCC contradiction, self-forcing, and binary-equivalence extraction
/// over directed implications in `implications`, bounded smoothly by `clock` and `cancel`.
pub(crate) fn harvest_implication_scc(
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
    let mut adj: Vec<(u32, u32)> = Vec::new();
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
    pub(super) fn from_edges(mut edges: Vec<(u32, u32)>) -> Self {
        edges.sort_unstable();
        edges.dedup();
        let node_bound = edges
            .iter()
            .map(|&(u, v)| u.max(v))
            .max()
            .map_or(0, |m| (m as usize).saturating_add(1));
        let mut offsets = vec![0_usize; node_bound.saturating_add(1)];
        let mut sources: Vec<u32> = Vec::new();
        for &(u, _) in &edges {
            if let Some(count) = offsets.get_mut((u as usize).saturating_add(1)) {
                *count = count.saturating_add(1);
            }
            if sources.last() != Some(&u) {
                sources.push(u);
            }
        }
        let mut running = 0_usize;
        for slot in &mut offsets {
            running = running.saturating_add(*slot);
            *slot = running;
        }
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

    let mut index: Vec<Option<u32>> = vec![None; total_nodes];
    let mut lowlink: Vec<Option<u32>> = vec![None; total_nodes];
    let mut on_stack = vec![false; total_nodes];
    let mut comp_of: Vec<Option<u32>> = vec![None; total_nodes];
    let mut stack = Vec::new();
    let mut cur_index = 0_u32;
    let mut num_comps = 0_u32;

    // Iterative Tarjan DFS over nodes with outgoing edges (ascending) so deep graphs never overflow stack.
    let active_nodes = graph.sources();

    struct Frame {
        node: u32,
        next_edge: usize,
    }
    let mut dfs_stack: Vec<Frame> = Vec::new();
    let mut edge_visits = 0_u64;
    let mut dfs_aborted = false;

    for start in active_nodes.iter().copied() {
        if dfs_aborted || clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        if index.get(start as usize).copied() != Some(None) {
            continue;
        }
        if let Some(slot) = index.get_mut(start as usize) {
            *slot = Some(cur_index);
        }
        if let Some(slot) = lowlink.get_mut(start as usize) {
            *slot = Some(cur_index);
        }
        cur_index = cur_index.saturating_add(1);
        if let Some(slot) = on_stack.get_mut(start as usize) {
            *slot = true;
        }
        stack.push(start);
        dfs_stack.push(Frame {
            node: start,
            next_edge: 0,
        });

        while let Some(top) = dfs_stack.last_mut() {
            edge_visits = edge_visits.saturating_add(1);
            if edge_visits.is_multiple_of(8) {
                clock.record(clock::CounterFamily::Detection, 1);
                if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                    dfs_aborted = true;
                    break;
                }
            }
            let u = top.node;
            let nbrs = graph.neighbors(u);
            if let Some(&v) = nbrs.get(top.next_edge) {
                top.next_edge = top.next_edge.saturating_add(1);
                let v_idx = v as usize;
                match index.get(v_idx).copied() {
                    Some(None) => {
                        if let Some(slot) = index.get_mut(v_idx) {
                            *slot = Some(cur_index);
                        }
                        if let Some(slot) = lowlink.get_mut(v_idx) {
                            *slot = Some(cur_index);
                        }
                        cur_index = cur_index.saturating_add(1);
                        if let Some(slot) = on_stack.get_mut(v_idx) {
                            *slot = true;
                        }
                        stack.push(v);
                        dfs_stack.push(Frame {
                            node: v,
                            next_edge: 0,
                        });
                    }
                    Some(Some(v_discovery)) => {
                        if on_stack.get(v_idx).copied().unwrap_or(false)
                            && let Some(Some(lo_u)) = lowlink.get(u as usize).copied()
                            && v_discovery < lo_u
                            && let Some(slot) = lowlink.get_mut(u as usize)
                        {
                            *slot = Some(v_discovery);
                        }
                    }
                    None => {}
                }
            } else {
                let u_idx = u as usize;
                let popped_node = u;
                dfs_stack.pop();
                let lo_u = lowlink.get(u_idx).copied().flatten();
                if let Some(parent) = dfs_stack.last()
                    && let Some(lo_u_val) = lo_u
                {
                    let p_idx = parent.node as usize;
                    if let Some(Some(lo_p)) = lowlink.get(p_idx).copied()
                        && lo_u_val < lo_p
                        && let Some(slot) = lowlink.get_mut(p_idx)
                    {
                        *slot = Some(lo_u_val);
                    }
                }
                if lo_u.is_some() && lo_u == index.get(u_idx).copied().flatten() {
                    let comp_id = num_comps;
                    num_comps = num_comps.saturating_add(1);
                    while let Some(w) = stack.pop() {
                        if let Some(slot) = on_stack.get_mut(w as usize) {
                            *slot = false;
                        }
                        if let Some(slot) = comp_of.get_mut(w as usize) {
                            *slot = Some(comp_id);
                        }
                        if w == popped_node {
                            break;
                        }
                    }
                }
            }
        }
    }

    // Check contradictions (`x` and `!x` in same SCC) and direct self-forcing (`x -> !x`).
    let mut progress = false;
    let num_cols = ws.cols.boxes.len();
    for col in 0..num_cols {
        if col % 32 == 0 {
            clock.record(clock::CounterFamily::Detection, 1);
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return Ok(progress);
            }
        }
        let pos = col.saturating_mul(2);
        let neg = pos | 1;
        let cp = comp_of.get(pos).copied().flatten();
        let cn = comp_of.get(neg).copied().flatten();
        if let (Some(cp_id), Some(cn_id)) = (cp, cn)
            && cp_id == cn_id
        {
            let col_u32 = u32::try_from(col).unwrap_or(u32::MAX);
            let c = record::Contradiction::Column {
                column: problem::column::Id::new(col_u32),
                row: None,
            };
            ws.record_contradiction(c.clone());
            return Err(c);
        }
        let Ok(pos_u32) = u32::try_from(pos) else {
            continue;
        };
        let Ok(neg_u32) = u32::try_from(neg) else {
            continue;
        };
        let Ok(col_u32) = u32::try_from(col) else {
            continue;
        };
        if graph.has_edge(pos_u32, neg_u32) {
            match ws.fix_column(col_u32, 0, record::Fixing::Implication, None) {
                working::BoundUpdate::Infeasible => {
                    return Err(ws.log.contradiction.clone().unwrap_or(
                        record::Contradiction::Column {
                            column: problem::column::Id::new(col_u32),
                            row: None,
                        },
                    ));
                }
                working::BoundUpdate::Updated => progress = true,
                working::BoundUpdate::Unchanged => {}
            }
        } else if graph.has_edge(neg_u32, pos_u32) {
            match ws.fix_column(col_u32, 1, record::Fixing::Implication, None) {
                working::BoundUpdate::Infeasible => {
                    return Err(ws.log.contradiction.clone().unwrap_or(
                        record::Contradiction::Column {
                            column: problem::column::Id::new(col_u32),
                            row: None,
                        },
                    ));
                }
                working::BoundUpdate::Updated => progress = true,
                working::BoundUpdate::Unchanged => {}
            }
        }
    }

    if matches!(acceptance, space::Acceptance::Refusing) {
        return Ok(progress);
    }

    // Group real binary literals sharing a finished SCC -> lowest un-substituted binary becomes representative.
    let mut scc_groups: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for (lit_idx, cid_opt) in comp_of.iter().take(lit_count).enumerate() {
        if let Some(cid) = cid_opt
            && let Ok(lit_u32) = u32::try_from(lit_idx)
        {
            scc_groups.entry(*cid).or_default().push(lit_u32);
        }
    }
    let mut substituted_cols = vec![false; num_cols];
    for rec in &ws.log.records {
        if let record::Record::BinaryEquivalent { target, .. } = rec
            && let Some(flag) = substituted_cols.get_mut(target.slot())
        {
            *flag = true;
        }
    }
    for group in scc_groups.into_values() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        if group.len() < 2 {
            continue;
        }
        clock.record(clock::CounterFamily::Detection, 1);
        let Some(&rep_lit) = group.iter().find(|&&lit| {
            let col = lit / 2;
            ws.is_binary(col) && !substituted_cols.get(col as usize).copied().unwrap_or(true)
        }) else {
            continue;
        };
        let rep_col = rep_lit / 2;
        for &other_lit in &group {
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
    }

    Ok(progress)
}
