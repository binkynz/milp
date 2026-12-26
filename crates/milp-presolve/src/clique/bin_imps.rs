//! Order-preserving `O(E + V)` deduplication for directed binary implication edges.
//!
//! Pair cliques can emit millions of `(trigger_node, implied_node)` edges whose
//! targets are not sorted per trigger. Bucketing by trigger with a flat stamp
//! table removes duplicates in linear time without `BTreeSet` overhead, binary
//! searches, or per-trigger heap allocations, while preserving exact
//! first-occurrence insertion order.

use std::collections::BTreeSet;

use milp_core::{domain, problem};
use milp_model::kernel;

use super::scc;

/// One un-deduplicated directed binary-to-binary implication edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BinImpEdge {
    pub(super) trigger: u32,
    pub(super) implied: u32,
    pub(super) support: Option<problem::constraint::Id>,
}

/// Flat buffer of binary-to-binary implication edges awaiting linear-time dedup.
pub(super) struct BinImpBuffer {
    edges: Vec<BinImpEdge>,
}

impl BinImpBuffer {
    /// Creates an empty buffer reserved for `capacity` edges.
    pub(super) fn with_capacity(capacity: usize) -> Self {
        Self {
            edges: Vec::with_capacity(capacity),
        }
    }

    /// Appends `trigger -> implied` unless both refer to the same binary column.
    pub(super) fn push(
        &mut self,
        trigger: u32,
        implied: u32,
        support: Option<problem::constraint::Id>,
    ) {
        if trigger / 2 == implied / 2 {
            return;
        }
        self.edges.push(BinImpEdge {
            trigger,
            implied,
            support,
        });
    }

    /// Deduplicates `self` in first-occurrence order into `out`, then appends
    /// every edge in `extra` that does not duplicate an edge emitted from `self`.
    pub(super) fn flush_with_extra(
        self,
        lit_count: usize,
        extra: &kernel::structure::ImplicationTable,
        out: &mut kernel::structure::ImplicationTable,
    ) {
        let edges = self.edges;
        if edges.is_empty() {
            append_edges(extra.edges(), out);
            return;
        }

        let max_node = edges
            .iter()
            .map(|e| e.trigger.max(e.implied))
            .max()
            .unwrap_or(0) as usize;
        let node_bound = lit_count.max(max_node.saturating_add(1));
        let dense_limit = edges.len().saturating_mul(4).max(1_048_576);
        // Edge indices are stored as `u32`, so larger inputs also take the sparse path.
        if node_bound > dense_limit
            || node_bound == usize::MAX
            || u32::try_from(edges.len().saturating_sub(1)).is_err()
        {
            flush_sparse_fallback(edges, extra, out);
            return;
        }

        let buckets = TriggerBuckets::scatter(&edges, node_bound);
        let mut seen = NodeStamps::new(node_bound);
        let keep = buckets.first_occurrences(edges.len(), &mut seen);
        let root_val = kernel::structure::global_validity();
        for (e, kept) in edges.iter().zip(keep.iter().copied()) {
            if kept {
                let _ = out.insert(kernel::structure::ImplicationEdge {
                    trigger: node_to_trail(e.trigger),
                    implied: node_to_trail(e.implied),
                    support: e.support,
                    validity: root_val,
                });
            }
        }

        if extra.edges().is_empty() {
            return;
        }
        let extra_keep = buckets.unseen_extra(extra.edges(), &mut seen);
        for (&edge, kept) in extra.edges().iter().zip(extra_keep) {
            if kept {
                let _ = out.insert(edge);
            }
        }
    }
}

fn append_edges(
    edges: &[kernel::structure::ImplicationEdge],
    out: &mut kernel::structure::ImplicationTable,
) {
    for &edge in edges {
        let _ = out.insert(edge);
    }
}

/// Resettable node membership set.
struct NodeStamps {
    stamp: Vec<u32>,
    cur: u32,
}

impl NodeStamps {
    fn new(node_bound: usize) -> Self {
        Self {
            stamp: vec![0; node_bound],
            cur: 0,
        }
    }

    fn clear(&mut self) {
        if self.cur == u32::MAX {
            self.stamp.fill(0);
            self.cur = 1;
        } else {
            self.cur = self.cur.saturating_add(1);
        }
    }

    /// Adds `node`, returning whether it is in range and was absent.
    fn insert(&mut self, node: u32) -> bool {
        match self.stamp.get_mut(node as usize) {
            Some(st) if *st != self.cur => {
                *st = self.cur;
                true
            }
            _ => false,
        }
    }

    fn contains(&self, node: u32) -> bool {
        self.stamp.get(node as usize).copied() == Some(self.cur)
    }
}

/// Edges scattered into one bucket per trigger node, in ascending edge order within a bucket.
struct TriggerBuckets {
    offsets: Vec<usize>,
    /// `(implied node, edge index)` entries.
    flat: Vec<(u32, u32)>,
    node_bound: usize,
}

impl TriggerBuckets {
    /// Counting-sorts `edges` by trigger; every edge index must fit `u32`.
    fn scatter(edges: &[BinImpEdge], node_bound: usize) -> Self {
        let offsets = scc::bucket_offsets(node_bound, edges.iter().map(|e| e.trigger));
        let mut cursor = offsets.clone();
        let mut flat: Vec<(u32, u32)> = vec![(0, 0); edges.len()];
        for (e, orig_idx) in edges.iter().zip(0_u32..) {
            if let Some(pos) = cursor.get_mut(e.trigger as usize) {
                if let Some(dst) = flat.get_mut(*pos) {
                    *dst = (e.implied, orig_idx);
                }
                *pos = pos.saturating_add(1);
            }
        }
        Self {
            offsets,
            flat,
            node_bound,
        }
    }

    fn bucket(&self, trigger: usize) -> &[(u32, u32)] {
        match (
            self.offsets.get(trigger),
            self.offsets.get(trigger.saturating_add(1)),
        ) {
            (Some(&start), Some(&end)) => self.flat.get(start..end).unwrap_or(&[]),
            _ => &[],
        }
    }

    /// Flags the edges that are the first of their `(trigger, implied)` pair.
    ///
    /// Scattering preserves ascending edge order within a bucket, so the first sighting of a
    /// target inside its bucket is its first global occurrence.
    fn first_occurrences(&self, num_edges: usize, seen: &mut NodeStamps) -> Vec<bool> {
        let mut keep = vec![false; num_edges];
        for trigger in 0..self.node_bound {
            let bucket = self.bucket(trigger);
            if bucket.is_empty() {
                continue;
            }
            seen.clear();
            for &(implied, orig_idx) in bucket {
                if seen.insert(implied)
                    && let Some(flag) = keep.get_mut(orig_idx as usize)
                {
                    *flag = true;
                }
            }
        }
        keep
    }

    /// Flags the edges of the small `extra` table that no bucket already contains, grouping them
    /// by trigger so each bucket is stamped once.
    fn unseen_extra(
        &self,
        extra: &[kernel::structure::ImplicationEdge],
        seen: &mut NodeStamps,
    ) -> Vec<bool> {
        let mut keep = vec![true; extra.len()];
        let mut by_trigger: Vec<(u32, u32, usize)> = Vec::new();
        for (e_idx, edge) in extra.iter().enumerate() {
            if let (Some(trig), Some(imp)) = (
                trail_to_binary_node(edge.trigger),
                trail_to_binary_node(edge.implied),
            ) && !self.bucket(trig as usize).is_empty()
            {
                by_trigger.push((trig, imp, e_idx));
            }
        }
        by_trigger.sort_unstable();
        for group in by_trigger.chunk_by(|a, b| a.0 == b.0) {
            let Some(&(trig, _, _)) = group.first() else {
                continue;
            };
            seen.clear();
            for &(implied, _) in self.bucket(trig as usize) {
                seen.insert(implied);
            }
            for &(_, imp, e_idx) in group {
                if seen.contains(imp)
                    && let Some(flag) = keep.get_mut(e_idx)
                {
                    *flag = false;
                }
            }
        }
        keep
    }
}

fn flush_sparse_fallback(
    edges: Vec<BinImpEdge>,
    extra: &kernel::structure::ImplicationTable,
    out: &mut kernel::structure::ImplicationTable,
) {
    let root_val = kernel::structure::global_validity();
    let mut seen: BTreeSet<(u32, domain::Side, i64, u32, domain::Side, i64)> = BTreeSet::new();
    for e in edges {
        let trigger = node_to_trail(e.trigger);
        let implied = node_to_trail(e.implied);
        let key = (
            trigger.column.get(),
            trigger.side,
            trigger.value,
            implied.column.get(),
            implied.side,
            implied.value,
        );
        if seen.insert(key) {
            let _ = out.insert(kernel::structure::ImplicationEdge {
                trigger,
                implied,
                support: e.support,
                validity: root_val,
            });
        }
    }
    for &edge in extra.edges() {
        let key = (
            edge.trigger.column.get(),
            edge.trigger.side,
            edge.trigger.value,
            edge.implied.column.get(),
            edge.implied.side,
            edge.implied.value,
        );
        if seen.insert(key) {
            let _ = out.insert(edge);
        }
    }
}

pub(super) fn node_to_trail(node: u32) -> kernel::trail::Literal {
    let col = problem::column::Id::new(node / 2);
    if (node & 1) == 0 {
        kernel::trail::Literal::lower(col, 1)
    } else {
        kernel::trail::Literal::upper(col, 0)
    }
}

fn trail_to_binary_node(lit: kernel::trail::Literal) -> Option<u32> {
    let slot = u32::try_from(lit.column.slot()).ok()?;
    match (lit.side, lit.value) {
        (domain::Side::Lower, 1) => slot.checked_mul(2),
        (domain::Side::Upper, 0) => slot.checked_mul(2).map(|v| v | 1),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use proptest::prelude::*;

    use milp_core::{domain, problem};
    use milp_model::kernel;

    fn edge_key(
        e: &kernel::structure::ImplicationEdge,
    ) -> (u32, domain::Side, i64, u32, domain::Side, i64) {
        (
            e.trigger.column.get(),
            e.trigger.side,
            e.trigger.value,
            e.implied.column.get(),
            e.implied.side,
            e.implied.value,
        )
    }

    #[test]
    fn preserves_first_occurrence_and_filters_extra_duplicates() {
        let mut buf = super::BinImpBuffer::with_capacity(8);
        buf.push(0, 3, Some(problem::constraint::Id::new(10)));
        buf.push(2, 1, Some(problem::constraint::Id::new(11)));
        buf.push(0, 3, Some(problem::constraint::Id::new(12))); // dup
        buf.push(4, 5, Some(problem::constraint::Id::new(13))); // same col, skipped
        buf.push(0, 5, Some(problem::constraint::Id::new(14)));

        let root_val = kernel::structure::global_validity();
        let mut extra = kernel::structure::ImplicationTable::new();
        // Duplicate of (0, 3) with different support -> dropped.
        let _ = extra.insert(kernel::structure::ImplicationEdge {
            trigger: super::node_to_trail(0),
            implied: super::node_to_trail(3),
            support: Some(problem::constraint::Id::new(99)),
            validity: root_val,
        });
        // New binary edge (4, 1) -> kept.
        let _ = extra.insert(kernel::structure::ImplicationEdge {
            trigger: super::node_to_trail(4),
            implied: super::node_to_trail(1),
            support: Some(problem::constraint::Id::new(20)),
            validity: root_val,
        });
        // Scalar edge on same trigger column -> kept.
        let _ = extra.insert(kernel::structure::ImplicationEdge {
            trigger: super::node_to_trail(0),
            implied: kernel::trail::Literal::upper(problem::column::Id::new(7), 5),
            support: Some(problem::constraint::Id::new(21)),
            validity: root_val,
        });

        let mut out = kernel::structure::ImplicationTable::new();
        buf.flush_with_extra(8, &extra, &mut out);
        let got: Vec<_> = out.edges().iter().map(|e| e.support).collect();
        assert_eq!(
            got,
            vec![
                Some(problem::constraint::Id::new(10)),
                Some(problem::constraint::Id::new(11)),
                Some(problem::constraint::Id::new(14)),
                Some(problem::constraint::Id::new(20)),
                Some(problem::constraint::Id::new(21)),
            ]
        );
    }

    proptest! {
        #[test]
        fn matches_btreeset_reference_order(
            edges in prop::collection::vec((0_u32..16, 0_u32..16, 0_u32..50), 0..120),
            extra_edges in prop::collection::vec((0_u32..16, 0_u32..16, any::<bool>()), 0..20),
        ) {
            let root_val = kernel::structure::global_validity();
            let mut buf = super::BinImpBuffer::with_capacity(edges.len());
            let mut expected = kernel::structure::ImplicationTable::new();
            let mut seen = BTreeSet::new();
            for (u, v, sup) in edges {
                let s = Some(problem::constraint::Id::new(sup));
                buf.push(u, v, s);
                if u / 2 != v / 2 {
                    let e = kernel::structure::ImplicationEdge {
                        trigger: super::node_to_trail(u),
                        implied: super::node_to_trail(v),
                        support: s,
                        validity: root_val,
                    };
                    if seen.insert(edge_key(&e)) {
                        let _ = expected.insert(e);
                    }
                }
            }
            let mut extra = kernel::structure::ImplicationTable::new();
            let mut extra_seen = BTreeSet::new();
            for (i, (u, v, scalar)) in extra_edges.into_iter().enumerate() {
                if u / 2 == v / 2 {
                    continue;
                }
                let imp = if scalar {
                    kernel::trail::Literal::upper(problem::column::Id::new(v / 2 + 20), 3)
                } else {
                    super::node_to_trail(v)
                };
                let e = kernel::structure::ImplicationEdge {
                    trigger: super::node_to_trail(u),
                    implied: imp,
                    support: Some(problem::constraint::Id::new(1000 + u32::try_from(i).unwrap_or(0))),
                    validity: root_val,
                };
                if extra_seen.insert(edge_key(&e)) {
                    let _ = extra.insert(e);
                }
                if seen.insert(edge_key(&e)) {
                    let _ = expected.insert(e);
                }
            }
            let mut got = kernel::structure::ImplicationTable::new();
            buf.flush_with_extra(16, &extra, &mut got);
            prop_assert_eq!(got.edges(), expected.edges());
        }
    }
}
