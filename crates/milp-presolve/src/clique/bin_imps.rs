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
            for &edge in extra.edges() {
                let _ = out.insert(edge);
            }
            return;
        }

        let max_node = edges
            .iter()
            .map(|e| e.trigger.max(e.implied))
            .max()
            .unwrap_or(0) as usize;
        let node_bound = lit_count.max(max_node.saturating_add(1));
        let dense_limit = edges.len().saturating_mul(4).max(1_048_576);
        if node_bound > dense_limit || node_bound == usize::MAX {
            flush_sparse_fallback(edges, extra, out);
            return;
        }

        let mut offsets = vec![0_usize; node_bound.saturating_add(1)];
        for e in &edges {
            if let Some(count) = offsets.get_mut((e.trigger as usize).saturating_add(1)) {
                *count = count.saturating_add(1);
            }
        }
        let mut running = 0_usize;
        for slot in &mut offsets {
            running = running.saturating_add(*slot);
            *slot = running;
        }
        let mut cursor = offsets.clone();
        let mut flat: Vec<(u32, u32)> = vec![(0, 0); edges.len()];
        for (orig_idx, e) in edges.iter().enumerate() {
            let Ok(idx_u32) = u32::try_from(orig_idx) else {
                flush_sparse_fallback(edges, extra, out);
                return;
            };
            if let Some(pos) = cursor.get_mut(e.trigger as usize) {
                if let Some(dst) = flat.get_mut(*pos) {
                    *dst = (e.implied, idx_u32);
                }
                *pos = pos.saturating_add(1);
            }
        }
        drop(cursor);

        // Scatter preserves ascending `orig_idx` within each trigger bucket, so
        // the first time a target is seen inside a bucket is its first global occurrence.
        let mut keep = vec![false; edges.len()];
        let mut stamp = vec![0_u32; node_bound];
        let mut cur_stamp = 0_u32;
        for u in 0..node_bound {
            let (Some(&start), Some(&end)) = (offsets.get(u), offsets.get(u.saturating_add(1)))
            else {
                continue;
            };
            if start == end {
                continue;
            }
            cur_stamp = bump_stamp(&mut stamp, cur_stamp);
            if let Some(bucket) = flat.get(start..end) {
                for &(implied, orig_idx) in bucket {
                    if let Some(st) = stamp.get_mut(implied as usize)
                        && *st != cur_stamp
                    {
                        *st = cur_stamp;
                        if let Some(flag) = keep.get_mut(orig_idx as usize) {
                            *flag = true;
                        }
                    }
                }
            }
        }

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
        // Only the small `extra` table needs membership checks against `self`.
        // Group `extra` binary edges by trigger so each trigger bucket is stamped once.
        let mut extra_keep = vec![true; extra.edges().len()];
        let mut extra_by_trig: Vec<(u32, u32, usize)> = Vec::new();
        for (e_idx, edge) in extra.edges().iter().enumerate() {
            if let (Some(trig), Some(imp)) = (
                trail_to_binary_node(edge.trigger),
                trail_to_binary_node(edge.implied),
            ) && (trig as usize) < node_bound
                && (imp as usize) < node_bound
                && offsets.get(trig as usize) != offsets.get((trig as usize).saturating_add(1))
            {
                extra_by_trig.push((trig, imp, e_idx));
            }
        }
        extra_by_trig.sort_unstable();
        let mut pos = 0_usize;
        while let Some(&(trig, _, _)) = extra_by_trig.get(pos) {
            let group_start = pos;
            while extra_by_trig.get(pos).is_some_and(|&(t, _, _)| t == trig) {
                pos = pos.saturating_add(1);
            }
            cur_stamp = bump_stamp(&mut stamp, cur_stamp);
            let u = trig as usize;
            if let (Some(&start), Some(&end)) = (offsets.get(u), offsets.get(u.saturating_add(1)))
                && let Some(bucket) = flat.get(start..end)
            {
                for &(implied, _) in bucket {
                    if let Some(st) = stamp.get_mut(implied as usize) {
                        *st = cur_stamp;
                    }
                }
            }
            if let Some(group) = extra_by_trig.get(group_start..pos) {
                for &(_, imp, e_idx) in group {
                    if stamp.get(imp as usize).copied() == Some(cur_stamp)
                        && let Some(flag) = extra_keep.get_mut(e_idx)
                    {
                        *flag = false;
                    }
                }
            }
        }

        for (&edge, kept) in extra.edges().iter().zip(extra_keep) {
            if kept {
                let _ = out.insert(edge);
            }
        }
    }
}

fn bump_stamp(stamp: &mut [u32], cur: u32) -> u32 {
    if cur == u32::MAX {
        stamp.fill(0);
        1
    } else {
        cur.saturating_add(1)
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

fn node_to_trail(node: u32) -> kernel::trail::Literal {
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
