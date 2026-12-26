//! Budgeted re-separation of [`super::PoolEntryState::Dormant`] cuts with fair, resumable cursors.

use milp_core::problem::objective;
use milp_core::space::node as space_node;
use milp_core::{row_origin, util};
use milp_model::kernel::structure;

/// Reciprocal of the budget share held back for never-selected cuts on subtree probes.
const UNSELECTED_SHARE: u64 = 4;

/// Resume points of [`super::CutPool::probe_violated_budgeted`], one per dormant list.
///
/// Each names the next entry to probe rather than its list position, so evictions, slot moves, and
/// [`super::CutPool::sync_from`] neither skip entries nor restart the rotation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ProbeCursors {
    reusable: Option<row_origin::StampedPoolRef>,
    unselected: Option<row_origin::StampedPoolRef>,
    /// Budget granted to never-selected cuts and not yet spent, in `1 / UNSELECTED_SHARE` ops.
    unselected_credit: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DormantList {
    Reusable,
    Unselected,
}

/// One rotation over a dormant list, resumable while entries remain unvisited.
struct Walk {
    list: DormantList,
    pos: usize,
    unvisited: usize,
}

/// Point, scope, and hits shared by the walks of one probe.
struct Probe<'a> {
    point: &'a [f64],
    level: objective::LevelId,
    lineage: Option<&'a space_node::Lineage>,
    min_violation: f64,
    hits: Vec<(f64, row_origin::StampedPoolRef)>,
}

impl super::CutPool {
    /// Probes [`super::PoolEntryState::Dormant`] entries up to `max_dormant_scan_ops`, returning
    /// violated handles sorted by descending efficacy and the deterministic scan ops consumed.
    ///
    /// Without a `lineage` only previously activated or sticky entries are probed. On subtree nodes
    /// a quarter of the budget, accumulated across calls, goes to never-selected entries first, and
    /// either list may spend what the other leaves. Every call resumes where the last one stopped.
    pub fn probe_violated_budgeted(
        &mut self,
        point: &[f64],
        level: objective::LevelId,
        lineage: Option<&space_node::Lineage>,
        min_violation: f64,
        max_hits: usize,
        max_dormant_scan_ops: u64,
    ) -> (Vec<row_origin::StampedPoolRef>, u64) {
        let has_reusable = !self.residency.reusable_dormant_ids.is_empty();
        let has_unselected = lineage.is_some()
            && self.residency.dormant_ids.len() > self.residency.reusable_dormant_ids.len();
        if max_hits == 0 || !(has_reusable || has_unselected) {
            return (Vec::new(), 0);
        }
        let mut probe = Probe {
            point,
            level,
            lineage,
            min_violation,
            hits: Vec::new(),
        };
        let mut cursors = self.residency.probe_cursors;
        let mut reusable = self.start_walk(DormantList::Reusable, cursors.reusable);
        let mut ops = 0_u64;
        if has_unselected {
            let mut unselected = self.start_walk(DormantList::Unselected, cursors.unselected);
            if has_reusable {
                let credit = cursors
                    .unselected_credit
                    .saturating_add(max_dormant_scan_ops);
                let grant = (credit / UNSELECTED_SHARE).min(max_dormant_scan_ops);
                ops = self.walk(&mut unselected, grant, &mut probe);
                cursors.unselected_credit =
                    credit.saturating_sub(ops.saturating_mul(UNSELECTED_SHARE));
            }
            ops = ops.saturating_add(self.walk(
                &mut reusable,
                max_dormant_scan_ops.saturating_sub(ops),
                &mut probe,
            ));
            ops = ops.saturating_add(self.walk(
                &mut unselected,
                max_dormant_scan_ops.saturating_sub(ops),
                &mut probe,
            ));
            if unselected.unvisited == 0 {
                cursors.unselected_credit = 0;
            }
            cursors.unselected = self.resume_point(&unselected);
        } else {
            ops = self.walk(&mut reusable, max_dormant_scan_ops, &mut probe);
        }
        if has_reusable {
            cursors.reusable = self.resume_point(&reusable);
        }
        self.residency.probe_cursors = cursors;

        let mut hits = probe.hits;
        hits.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let refs = hits
            .into_iter()
            .take(max_hits)
            .map(|(_, stamped)| stamped)
            .collect();

        (refs, ops)
    }

    fn list_ids(&self, list: DormantList) -> &[u32] {
        match list {
            DormantList::Reusable => &self.residency.reusable_dormant_ids,
            DormantList::Unselected => &self.residency.dormant_ids,
        }
    }

    fn stamp_of(&self, slot_u32: u32) -> Option<row_origin::StampedPoolRef> {
        self.stamped(super::pool_row_ref(slot_u32))
    }

    /// Starts a rotation at `anchor`, or at the next larger reference once `anchor` left `list`.
    fn start_walk(&self, list: DormantList, anchor: Option<row_origin::StampedPoolRef>) -> Walk {
        let ids = self.list_ids(list);
        let pos = anchor.map_or(0, |anchor| {
            self.list_position(list, anchor).unwrap_or_else(|| {
                ids.iter()
                    .enumerate()
                    .filter_map(|(pos, &slot)| self.stamp_of(slot).map(|s| (s < anchor, s, pos)))
                    .min()
                    .map_or(0, |(_, _, pos)| pos)
            })
        });

        Walk {
            list,
            pos,
            unvisited: ids.len(),
        }
    }

    fn list_position(
        &self,
        list: DormantList,
        stamped: row_origin::StampedPoolRef,
    ) -> Option<usize> {
        let row_origin::RowRef::Pool(pool_ref) = stamped.row_ref else {
            return None;
        };
        let slot = self.slots.get(usize::try_from(pool_ref.get()).ok()?)?;
        let entry = slot.entry.as_ref()?;
        if entry.generation != stamped.generation || entry.state != super::PoolEntryState::Dormant {
            return None;
        }

        match list {
            DormantList::Reusable => slot.reusable_pos,
            DormantList::Unselected => Some(slot.index_pos),
        }
    }

    fn resume_point(&self, walk: &Walk) -> Option<row_origin::StampedPoolRef> {
        let &slot_u32 = self.list_ids(walk.list).get(walk.pos)?;
        self.stamp_of(slot_u32)
    }

    /// Advances `walk` until its list is exhausted or `ops_budget` is spent, collecting violated
    /// entries into `probe`. Returns the ops used.
    fn walk(&self, walk: &mut Walk, ops_budget: u64, probe: &mut Probe<'_>) -> u64 {
        let ids = self.list_ids(walk.list);
        let mut used_ops = 0_u64;
        while walk.unvisited > 0 && used_ops < ops_budget {
            let Some(&slot_u32) = ids.get(walk.pos) else {
                break;
            };
            walk.pos = walk.pos.saturating_add(1);
            if walk.pos >= ids.len() {
                walk.pos = 0;
            }
            walk.unvisited = walk.unvisited.saturating_sub(1);
            let Some(slot) = usize::try_from(slot_u32)
                .ok()
                .and_then(|idx| self.slots.get(idx))
            else {
                continue;
            };
            if walk.list == DormantList::Unselected && slot.reusable_pos.is_some() {
                continue;
            }
            let Some(entry) = slot.entry.as_ref() else {
                continue;
            };
            used_ops =
                used_ops.saturating_add(util::sat_u64(entry.cut.support()).div_ceil(4).max(1));
            if !structure::is_valid_at(entry.cut.validity(), probe.level, probe.lineage) {
                continue;
            }
            let viol = entry.cut.activity(probe.point) - (entry.cut.upper() as f64);
            if viol.is_finite() && viol >= probe.min_violation {
                let eff = entry.cut.efficacy(probe.point);
                if eff.is_finite() {
                    probe.hits.push((
                        eff,
                        row_origin::StampedPoolRef::new(entry.row_ref, entry.generation),
                    ));
                }
            }
        }

        used_ops
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use milp_core::problem::{column, constraint, objective};
    use milp_core::space::{node, validity};
    use milp_core::{domain, row_origin};
    use milp_model::kernel::{cut, cut_proof};

    use crate::pool;

    /// The cut `x0 <= upper`, violated at [`POINT`] and costing one op to probe.
    fn unit_cut(upper: i64) -> cut::Cut {
        let premise =
            cut_proof::RowPremise::problem(constraint::Id::new(0), domain::Side::Upper, 1, 1);
        let proof = cut_proof::CutProof::combined(
            validity::ValidityGuard::from_authorized(
                validity::Validity::below(node::NodeId::new(0, 0)),
                false,
            ),
            cut_proof::CombinedProof::new(
                vec![(premise, 1)],
                Vec::new(),
                1,
                cut_proof::RoundMode::Exact,
            ),
        );
        cut::Cut::new(
            cut::SeparatorSlot::Mir,
            vec![(column::Id::new(0), 1)],
            upper,
            proof,
        )
        .expect("cut")
    }

    const POINT: [f64; 1] = [1e6];

    /// A pool of `reusable` once-active and `unselected` never-selected dormant cuts.
    fn mixed_pool(reusable: i64, unselected: i64) -> pool::CutPool {
        let mut cuts = pool::CutPool::with_capacity(256);
        for i in 0..reusable {
            let stamped = cuts.insert(unit_cut(i)).expect("reusable");
            cuts.mark_active(stamped.row_ref);
            cuts.mark_dormant(stamped.row_ref);
        }
        for i in 0..unselected {
            let _ = cuts
                .insert_dormant(unit_cut(1_000 + i))
                .expect("unselected");
        }
        cuts
    }

    fn probe(cuts: &mut pool::CutPool, budget: u64) -> (Vec<row_origin::StampedPoolRef>, u64) {
        let lineage = node::Lineage::root(node::NodeId::new(0, 0));
        cuts.probe_violated_budgeted(
            &POINT,
            objective::LevelId::new(0),
            Some(&lineage),
            1e-4,
            usize::MAX,
            budget,
        )
    }

    #[test]
    fn small_budgets_reach_every_dormant_cut_in_both_lists() {
        for (reusable, unselected) in [(0, 9), (9, 0), (1, 30), (30, 1), (17, 17), (40, 3)] {
            for budget in [1_u64, 2, 3, 5, 16] {
                let mut cuts = mixed_pool(reusable, unselected);
                let mut seen = BTreeSet::new();
                // The unselected list gets a quarter of the ops, the reusable one the rest.
                let ops_needed = (4 * unselected).max(reusable * 4 / 3 + 1) + 4;
                let calls = u64::try_from(ops_needed).expect("ops").div_ceil(budget) + 1;
                for _ in 0..calls {
                    let (hits, ops) = probe(&mut cuts, budget);
                    assert!(ops <= budget);
                    seen.extend(hits);
                }
                assert_eq!(
                    seen.len(),
                    cuts.dormant_len(),
                    "reusable={reusable} unselected={unselected} budget={budget}"
                );
            }
        }
    }

    #[test]
    fn a_list_spends_what_the_other_leaves() {
        for (reusable, unselected) in [(2, 20), (20, 2), (0, 22), (22, 0)] {
            let mut cuts = mixed_pool(reusable, unselected);
            let (hits, ops) = probe(&mut cuts, 22);
            assert_eq!((hits.len(), ops), (22, 22), "{reusable}/{unselected}");
            let (_, ops) = probe(&mut cuts, 1_000);
            assert_eq!(ops, 22, "no entry is probed twice in one call");
        }
    }

    #[test]
    fn the_rotation_survives_evictions_and_syncs() {
        let shared = mixed_pool(8, 0);
        let order: Vec<_> = shared
            .dormant_iter()
            .map(|e| shared.stamped(e.row_ref()).expect("live"))
            .collect();
        let mut local = shared.clone();
        assert_eq!(probe(&mut local, 3).0.len(), 3);

        // The sync keeps the worker's place although `shared` was never probed.
        local.sync_from(&shared);
        assert_eq!(probe(&mut local, 1).0, order.get(3..4).expect("fourth"));

        // Evicting an already probed entry moves the last one into its position, not the cursor.
        assert!(
            local
                .remove(order.first().expect("first").row_ref)
                .is_some()
        );
        assert_eq!(probe(&mut local, 1).0, order.get(4..5).expect("fifth"));

        // With the next entry gone, the rotation resumes at the next larger reference.
        assert!(local.remove(order.get(5).expect("sixth").row_ref).is_some());
        assert_eq!(probe(&mut local, 1).0, order.get(6..7).expect("seventh"));
    }

    #[test]
    fn a_probe_without_lineage_leaves_unselected_cuts_alone() {
        let mut cuts = mixed_pool(3, 5);
        let level = objective::LevelId::new(0);
        let (_, ops) = cuts.probe_violated_budgeted(&POINT, level, None, 1e-4, 64, 64);
        assert_eq!(ops, 3, "one op per reusable cut");
        assert_eq!(cuts.residency.probe_cursors.unselected, None);
    }
}
