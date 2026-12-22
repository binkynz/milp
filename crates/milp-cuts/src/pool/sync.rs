//! Lifecycle transitions, generation-safe worker sync, and budgeted probing.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use milp_core::problem::objective;
use milp_core::space::node as space_node;
use milp_core::{domain, row_origin};
use milp_model::kernel::structure;

use crate::exact;

impl super::CutPool {
    /// Marks `row_ref` as freshly active inside a relaxation solve (`age = 0`, state `ActiveInLp`).
    pub fn mark_active(&mut self, row_ref: row_origin::RowRef) {
        if let row_origin::RowRef::Pool(pool_ref) = row_ref
            && let Ok(idx) = usize::try_from(pool_ref.get())
            && let Some(slot) = self.slots.get_mut(idx)
            && let Some(entry) = slot.entry.as_mut()
        {
            slot.acceptance = super::InsertAcceptanceMode::Accepted;
            entry.age = 0;
            entry.activations = entry.activations.saturating_add(1);
            if entry.state != super::PoolEntryState::ActiveInLp {
                self.set_slot_state(pool_ref.get(), super::PoolEntryState::ActiveInLp);
            }
        }
    }

    /// Marks `row_ref` as sticky so routine aging and capacity purges retain it across epochs.
    pub fn mark_sticky(&mut self, row_ref: row_origin::RowRef) {
        if let row_origin::RowRef::Pool(pool_ref) = row_ref
            && let Ok(idx) = usize::try_from(pool_ref.get())
            && let Some(slot) = self.slots.get_mut(idx)
            && let Some(entry) = slot.entry.as_mut()
        {
            entry.sticky = true;
            if entry.state == super::PoolEntryState::Dormant && slot.reusable_pos.is_none() {
                let rpos = self.residency.reusable_dormant_ids.len();
                self.residency.reusable_dormant_ids.push(pool_ref.get());
                slot.reusable_pos = Some(rpos);
            }
        }
    }

    /// Transitions `row_ref` from [`super::PoolEntryState::ActiveInLp`] back to [`super::PoolEntryState::Dormant`].
    pub fn mark_dormant(&mut self, row_ref: row_origin::RowRef) {
        if let row_origin::RowRef::Pool(pool_ref) = row_ref
            && let Ok(idx) = usize::try_from(pool_ref.get())
            && let Some(slot) = self.slots.get_mut(idx)
            && let Some(entry) = slot.entry.as_mut()
            && entry.state != super::PoolEntryState::Dormant
        {
            self.set_slot_state(pool_ref.get(), super::PoolEntryState::Dormant);
        }
    }

    /// Computes delta synchronization against `desired_shared` for a worker LP's `worker_cuts`,
    /// unconditionally forgetting every `net_removed` cut (active OR deactivated) and detecting any
    /// generation mismatch caused by eviction, slot reuse, or in-place cut replacement.
    pub fn sync_worker_delta(
        &self,
        worker_cuts: &mut Vec<super::WorkerCutRecord>,
        desired_shared: &[row_origin::StampedPoolRef],
    ) -> super::WorkerSyncDelta {
        let desired_sorted = desired_shared
            .windows(2)
            .all(|w| match (w.first(), w.get(1)) {
                (Some(a), Some(b)) => a.row_ref < b.row_ref,
                _ => true,
            });
        let mut delta = super::WorkerSyncDelta::default();
        let mut kept = Vec::with_capacity(worker_cuts.len().max(desired_shared.len()));
        if desired_sorted {
            let worker_sorted = worker_cuts.windows(2).all(|w| match (w.first(), w.get(1)) {
                (Some(a), Some(b)) => a.stamped.row_ref < b.stamped.row_ref,
                _ => true,
            });
            if worker_sorted {
                let mut di = 0_usize;
                for rec in worker_cuts.drain(..) {
                    while let Some(&target) = desired_shared.get(di) {
                        if target.row_ref < rec.stamped.row_ref {
                            delta.added.push(target);
                            di = di.saturating_add(1);
                        } else {
                            break;
                        }
                    }
                    match desired_shared.get(di) {
                        Some(&target) if target.row_ref == rec.stamped.row_ref => {
                            di = di.saturating_add(1);
                            if target.generation == rec.stamped.generation {
                                kept.push(rec);
                            } else {
                                delta.generation_mismatch_detected = true;
                                delta.forgotten.push(rec.stamped);
                                delta.added.push(target);
                            }
                        }
                        _ => delta.forgotten.push(rec.stamped),
                    }
                }
                if let Some(tail) = desired_shared.get(di..) {
                    delta.added.extend_from_slice(tail);
                }
            } else {
                let mut matched = vec![false; desired_shared.len()];
                for rec in worker_cuts.drain(..) {
                    match desired_shared.binary_search_by_key(&rec.stamped.row_ref, |s| s.row_ref) {
                        Ok(idx) => match desired_shared.get(idx) {
                            Some(&target) if target.generation == rec.stamped.generation => {
                                if let Some(flag) = matched.get_mut(idx) {
                                    *flag = true;
                                }
                                kept.push(rec);
                            }
                            _ => {
                                delta.generation_mismatch_detected = true;
                                delta.forgotten.push(rec.stamped);
                            }
                        },
                        Err(_) => delta.forgotten.push(rec.stamped),
                    }
                }
                for (flag, &target) in matched.into_iter().zip(desired_shared.iter()) {
                    if !flag {
                        delta.added.push(target);
                    }
                }
            }
            kept.extend(
                delta
                    .added
                    .iter()
                    .copied()
                    .map(super::WorkerCutRecord::active),
            );
            *worker_cuts = kept;
            return delta;
        }

        let desired_map: BTreeMap<row_origin::RowRef, u64> = desired_shared
            .iter()
            .map(|s| (s.row_ref, s.generation))
            .collect();
        let mut present_matching: BTreeSet<row_origin::StampedPoolRef> = BTreeSet::new();
        for rec in worker_cuts.drain(..) {
            match desired_map.get(&rec.stamped.row_ref) {
                Some(&expected_gen) if expected_gen == rec.stamped.generation => {
                    present_matching.insert(rec.stamped);
                    kept.push(rec);
                }
                Some(_) => {
                    delta.generation_mismatch_detected = true;
                    delta.forgotten.push(rec.stamped);
                }
                None => delta.forgotten.push(rec.stamped),
            }
        }
        for &target in desired_shared {
            if !present_matching.contains(&target) {
                delta.added.push(target);
                kept.push(super::WorkerCutRecord::active(target));
            }
        }
        *worker_cuts = kept;

        delta
    }

    /// Probes [`super::PoolEntryState::Dormant`] reusable entries using a deterministic rotating cursor up
    /// to `max_dormant_scan_ops`, returning violated handles sorted by descending efficacy and
    /// deterministic scan ops consumed.
    pub fn probe_violated_budgeted(
        &mut self,
        point: &[f64],
        level: objective::LevelId,
        lineage: Option<&space_node::Lineage>,
        min_violation: f64,
        max_hits: usize,
        max_dormant_scan_ops: u64,
    ) -> (Vec<row_origin::StampedPoolRef>, u64) {
        if max_hits == 0
            || (self.residency.reusable_dormant_ids.is_empty()
                && (lineage.is_none() || self.residency.dormant_ids.is_empty()))
        {
            return (Vec::new(), 0);
        }
        let mut scan_ops = 0_u64;
        let mut hits: Vec<(f64, row_origin::StampedPoolRef)> = Vec::new();
        // Always prioritize previously active / sticky dormant cuts first; on subtree nodes
        // (`lineage.is_some()`), spend any remaining probe budget across unselected dormant cuts.
        // Whenever `rem_ops > 0`, pass 1 exhausted `reusable_dormant_ids`, so checking
        // `slot.reusable_pos.is_some()` skips already-probed slots in O(1) without allocation.
        let mut probe_slice =
            |probe_ids: &[u32], cursor_in: usize, ops_budget: u64, skip_reusable: bool| {
                let len = probe_ids.len();
                if len == 0 || ops_budget == 0 {
                    return (cursor_in, 0_u64);
                }
                let mut cursor = cursor_in % len;
                let mut used_ops = 0_u64;
                let mut visited = 0_usize;
                while visited < len && used_ops < ops_budget {
                    let Some(&slot_u32) = probe_ids.get(cursor) else {
                        break;
                    };
                    cursor = (cursor.saturating_add(1)) % len;
                    visited = visited.saturating_add(1);
                    let Ok(idx) = usize::try_from(slot_u32) else {
                        continue;
                    };
                    let Some(slot) = self.slots.get(idx) else {
                        continue;
                    };
                    if skip_reusable && slot.reusable_pos.is_some() {
                        continue;
                    }
                    let Some(entry) = slot.entry.as_ref() else {
                        continue;
                    };
                    let ops = u64::try_from(entry.cut.support())
                        .unwrap_or(1)
                        .div_ceil(4)
                        .max(1);
                    used_ops = used_ops.saturating_add(ops);
                    if !structure::is_valid_at(entry.cut.validity(), level, lineage) {
                        continue;
                    }
                    let viol = entry.cut.activity(point) - (entry.cut.upper() as f64);
                    if viol.is_finite() && viol >= min_violation {
                        let eff = entry.cut.efficacy(point);
                        if eff.is_finite() {
                            hits.push((
                                eff,
                                row_origin::StampedPoolRef::new(entry.row_ref, entry.generation),
                            ));
                        }
                    }
                }
                (cursor, used_ops)
            };
        let (next_reusable_cursor, reusable_ops) = probe_slice(
            &self.residency.reusable_dormant_ids,
            self.residency.dormant_cursor,
            max_dormant_scan_ops,
            false,
        );
        scan_ops = scan_ops.saturating_add(reusable_ops);
        if lineage.is_some() {
            let rem_ops = max_dormant_scan_ops.saturating_sub(scan_ops);
            let (next_cursor, extra_ops) = probe_slice(
                &self.residency.dormant_ids,
                self.residency.dormant_cursor,
                rem_ops,
                true,
            );
            scan_ops = scan_ops.saturating_add(extra_ops);
            self.residency.dormant_cursor = next_cursor;
        } else {
            self.residency.dormant_cursor = next_reusable_cursor;
        }
        if hits.len() > 1 {
            hits.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        }
        let refs = hits
            .into_iter()
            .take(max_hits)
            .map(|(_, sref)| sref)
            .collect();

        (refs, scan_ops)
    }

    /// Reads violated exact cuts from the pool ordered deterministically, filtering by `scope`.
    #[must_use]
    pub fn collect_violated(
        &self,
        point: &[f64],
        level: objective::LevelId,
        lineage: Option<&space_node::Lineage>,
        min_violation: f64,
    ) -> Vec<(row_origin::StampedPoolRef, &super::PoolEntry)> {
        let mut hits: Vec<(row_origin::StampedPoolRef, &super::PoolEntry)> = Vec::new();
        for entry in self.iter() {
            if !structure::is_valid_at(entry.cut.validity(), level, lineage) {
                continue;
            }
            let viol = entry.cut.activity(point) - (entry.cut.upper() as f64);
            if viol.is_finite() && viol >= min_violation {
                hits.push((
                    row_origin::StampedPoolRef::new(entry.row_ref, entry.generation),
                    entry,
                ));
            }
        }
        hits.sort_unstable_by(|a, b| {
            b.1.cut
                .efficacy(point)
                .total_cmp(&a.1.cut.efficacy(point))
                .then_with(|| a.0.cmp(&b.0))
        });

        hits
    }

    /// Converts exact cut bounds for a given [`exact::BoundSides`] slice cleanly when validating pool rows.
    #[must_use]
    pub fn cut_exact_bounds(&self, row_ref: row_origin::RowRef) -> Option<exact::BoundSides> {
        let entry = self.entry(row_ref)?;
        let bounds = domain::Bounds::new(-domain::BOUND_LIMIT, entry.cut.upper()).ok()?;
        Some(exact::BoundSides::new(
            bounds,
            exact::SideAuthority::Steering,
            exact::SideAuthority::Exact,
        ))
    }

    /// Synchronizes `self` to match `shared` identically while reusing `self`'s allocated buffers
    /// and skipping `Arc` refcount updates when `(row_ref, generation)` and the underlying cut
    /// allocation already match.
    pub fn sync_from(&mut self, shared: &Self) {
        self.slots.truncate(shared.slots.len());
        for (dst, src) in self.slots.iter_mut().zip(shared.slots.iter()) {
            dst.generation = src.generation;
            dst.index_pos = src.index_pos;
            dst.reusable_pos = src.reusable_pos;
            dst.acceptance = src.acceptance;
            match (&mut dst.entry, &src.entry) {
                (Some(dst_entry), Some(src_entry))
                    if dst_entry.row_ref == src_entry.row_ref
                        && dst_entry.generation == src_entry.generation
                        && Arc::ptr_eq(&dst_entry.cut, &src_entry.cut) =>
                {
                    dst_entry.age = src_entry.age;
                    dst_entry.sticky = src_entry.sticky;
                    dst_entry.activations = src_entry.activations;
                    dst_entry.state = src_entry.state;
                }
                (dst_slot, src_slot) => {
                    *dst_slot = src_slot.clone();
                }
            }
        }
        if let Some(extra) = shared.slots.get(self.slots.len()..) {
            self.slots.reserve(extra.len());
            for src in extra {
                self.slots.push(src.clone());
            }
        }

        self.free_slots.clear();
        self.free_slots.extend_from_slice(&shared.free_slots);

        self.residency.active_ids.clear();
        self.residency
            .active_ids
            .extend_from_slice(&shared.residency.active_ids);
        self.residency.dormant_ids.clear();
        self.residency
            .dormant_ids
            .extend_from_slice(&shared.residency.dormant_ids);
        self.residency.reusable_dormant_ids.clear();
        self.residency
            .reusable_dormant_ids
            .extend_from_slice(&shared.residency.reusable_dormant_ids);
        self.residency.dormant_cursor = shared.residency.dormant_cursor;
        self.residency.active_nnz = shared.residency.active_nnz;
        self.residency.dormant_nnz = shared.residency.dormant_nnz;

        sync_digest_map(&mut self.digests.by_digest, &shared.digests.by_digest);
        sync_digest_map(
            &mut self.digests.active_by_digest,
            &shared.digests.active_by_digest,
        );

        self.meta.next_generation = shared.meta.next_generation;
        self.meta.capacity = shared.meta.capacity;
        self.meta.active_count = shared.meta.active_count;
        self.meta.accepted_by_slot = shared.meta.accepted_by_slot;
    }
}

fn sync_digest_map(dst: &mut BTreeMap<u64, Vec<u32>>, src: &BTreeMap<u64, Vec<u32>>) {
    if src.is_empty() {
        dst.clear();
        return;
    }
    dst.retain(|digest, _| src.contains_key(digest));
    for (&digest, src_bucket) in src {
        if let Some(dst_bucket) = dst.get_mut(&digest) {
            dst_bucket.clear();
            dst_bucket.extend_from_slice(src_bucket);
        } else {
            dst.insert(digest, src_bucket.clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::problem::{column, constraint, objective};
    use milp_core::space::{node, validity};
    use milp_core::{domain, row_origin};
    use milp_model::kernel::{cut, cut_proof};

    use crate::pool;

    fn make_cut(slot: cut::SeparatorSlot, terms: Vec<(column::Id, i64)>, upper: i64) -> cut::Cut {
        let proof = cut_proof::CutProof::combined(
            validity::Validity::below(node::NodeId::new(0, 0)),
            cut_proof::CombinedProof::new(
                vec![(
                    cut_proof::RowPremise::problem(
                        constraint::Id::new(0),
                        domain::Side::Upper,
                        1,
                        1,
                    ),
                    1,
                )],
                Vec::new(),
                1,
                cut_proof::RoundMode::Exact,
            ),
        );
        cut::Cut::new(slot, terms, upper, proof).expect("cut")
    }

    fn assert_pools_identical(actual: &pool::CutPool, expected: &pool::CutPool) {
        assert_eq!(actual.slots.len(), expected.slots.len());
        for (a, e) in actual.slots.iter().zip(expected.slots.iter()) {
            assert_eq!(a.generation, e.generation);
            assert_eq!(a.index_pos, e.index_pos);
            assert_eq!(a.reusable_pos, e.reusable_pos);
            assert_eq!(a.acceptance, e.acceptance);
            assert_eq!(a.entry.is_some(), e.entry.is_some());
            if let (Some(ae), Some(ee)) = (&a.entry, &e.entry) {
                assert_eq!(ae.row_ref, ee.row_ref);
                assert_eq!(ae.generation, ee.generation);
                assert_eq!(ae.age, ee.age);
                assert_eq!(ae.sticky, ee.sticky);
                assert_eq!(ae.activations, ee.activations);
                assert_eq!(ae.state, ee.state);
                assert_eq!(ae.cut.slot(), ee.cut.slot());
                assert_eq!(ae.cut.terms(), ee.cut.terms());
                assert_eq!(ae.cut.upper(), ee.cut.upper());
                assert_eq!(ae.cut.validity(), ee.cut.validity());
                assert_eq!(ae.cut.hash(), ee.cut.hash());
                assert!(Arc::ptr_eq(&ae.cut, &ee.cut));
            }
        }
        assert_eq!(actual.free_slots, expected.free_slots);
        assert_eq!(actual.residency.active_ids, expected.residency.active_ids);
        assert_eq!(actual.residency.dormant_ids, expected.residency.dormant_ids);
        assert_eq!(
            actual.residency.reusable_dormant_ids,
            expected.residency.reusable_dormant_ids
        );
        assert_eq!(
            actual.residency.dormant_cursor,
            expected.residency.dormant_cursor
        );
        assert_eq!(actual.residency.active_nnz, expected.residency.active_nnz);
        assert_eq!(actual.residency.dormant_nnz, expected.residency.dormant_nnz);
        assert_eq!(actual.digests.by_digest, expected.digests.by_digest);
        assert_eq!(
            actual.digests.active_by_digest,
            expected.digests.active_by_digest
        );
        assert_eq!(actual.meta.next_generation, expected.meta.next_generation);
        assert_eq!(actual.meta.capacity, expected.meta.capacity);
        assert_eq!(actual.meta.active_count, expected.meta.active_count);
        assert_eq!(actual.meta.accepted_by_slot, expected.meta.accepted_by_slot);
    }

    #[test]
    fn sync_from_mirrors_lifecycle_updates_and_reuses_arc_and_buffers() {
        let x0 = column::Id::new(0);
        let x1 = column::Id::new(1);
        let x2 = column::Id::new(2);

        let mut shared = pool::CutPool::with_capacity(16);
        let r_expire = shared
            .insert(make_cut(cut::SeparatorSlot::ZeroHalf, vec![(x1, 2)], 5))
            .expect("r_expire");
        // Pre-age r_expire once so age_and_purge(1, ..) purges it purely by age > max_age
        // while keeping newly inserted entries alive with age 0 -> 1.
        assert_eq!(shared.age_and_purge(1, |_| true), 0);
        let r0 = shared
            .insert(make_cut(cut::SeparatorSlot::Mir, vec![(x0, 1)], 1))
            .expect("r0");
        let r1 = shared
            .insert(make_cut(cut::SeparatorSlot::Flow, vec![(x1, 1)], 2))
            .expect("r1");
        let r2 = shared
            .insert_dormant(make_cut(cut::SeparatorSlot::Knapsack, vec![(x2, 1)], 3))
            .expect("r2");
        let r_deact = shared
            .insert(make_cut(cut::SeparatorSlot::Clique, vec![(x0, 1)], 4))
            .expect("r_deact");
        shared.mark_active(r0.row_ref);
        shared.mark_active(r_deact.row_ref);

        let mut local = shared.clone();
        assert_pools_identical(&local, &shared);
        let slots_cap = local.slots.capacity();
        let active_cap = local.residency.active_ids.capacity();
        let dormant_cap = local.residency.dormant_ids.capacity();

        // Fast-path mutations on entries that keep their (row_ref, generation) and Arc pointer:
        // - r1 (dormant, non-sticky): age 0 -> 1, then sticky false -> true.
        // - r_deact (ActiveInLp -> Dormant, non-sticky): age 0 -> 1 and state flips on fast path.
        // - r2 (dormant -> ActiveInLp): state and activations flip on fast path.
        // - r_expire (non-sticky): purged purely by aging (age 1 -> 2 > 1).
        let r1_local_arc = Arc::clone(&local.entry(r1.row_ref).expect("local r1").cut);
        let r1_shared_arc = Arc::clone(&shared.entry(r1.row_ref).expect("shared r1").cut);
        let r_deact_local_arc =
            Arc::clone(&local.entry(r_deact.row_ref).expect("local r_deact").cut);
        let r_deact_shared_arc =
            Arc::clone(&shared.entry(r_deact.row_ref).expect("shared r_deact").cut);
        assert!(Arc::ptr_eq(&r1_local_arc, &r1_shared_arc));
        assert!(Arc::ptr_eq(&r_deact_local_arc, &r_deact_shared_arc));

        let purged = shared.age_and_purge(1, |_| true);
        assert_eq!(purged, 1);
        assert!(shared.entry(r_expire.row_ref).is_none());
        // Mark r1 sticky AFTER cloning local so sticky flips false -> true on the fast path.
        shared.mark_sticky(r1.row_ref);
        // Fast-path ActiveInLp -> Dormant transition (same generation and Arc pointer).
        shared.mark_dormant(r_deact.row_ref);
        // Fast-path Dormant -> ActiveInLp transition (also increments activations).
        shared.mark_active(r2.row_ref);

        // Slow-path mutation: tighten r0 (new generation at same slot).
        let r0_up = shared
            .update_in_place(
                r0.row_ref,
                make_cut(cut::SeparatorSlot::Mir, vec![(x0, 1), (x1, 2)], 1),
            )
            .expect("r0_up");
        assert!(r0_up.generation > r0.generation);

        // Advance dormant_cursor to a non-zero position: reusable_dormant_ids holds both
        // r1 (sticky dormant) and r_deact (reusable dormant, activations >= 2).
        assert!(shared.reusable_dormant_len() >= 2);
        let _ = shared.probe_violated_budgeted(
            &[10.0, 10.0, 10.0],
            objective::LevelId::new(0),
            None,
            1e-4,
            4,
            1,
        );

        // Pre-sync assertions ensuring every fast-path field and dormant_cursor actually differ.
        let r1_l = local.entry(r1.row_ref).expect("local r1");
        let r1_s = shared.entry(r1.row_ref).expect("shared r1");
        assert_eq!(r1_l.generation, r1_s.generation);
        assert!(Arc::ptr_eq(&r1_l.cut, &r1_s.cut));
        assert_ne!(r1_l.age, r1_s.age);
        assert!(!r1_l.sticky && r1_s.sticky);

        let rd_l = local.entry(r_deact.row_ref).expect("local r_deact");
        let rd_s = shared.entry(r_deact.row_ref).expect("shared r_deact");
        assert_eq!(rd_l.generation, rd_s.generation);
        assert!(Arc::ptr_eq(&rd_l.cut, &rd_s.cut));
        assert_eq!(rd_l.state, pool::PoolEntryState::ActiveInLp);
        assert_eq!(rd_s.state, pool::PoolEntryState::Dormant);
        assert_ne!(rd_l.age, rd_s.age);

        assert_ne!(shared.residency.dormant_cursor, 0);
        assert_ne!(
            local.residency.dormant_cursor,
            shared.residency.dormant_cursor
        );

        // Note: Arc exposes no public refcount-mutation counter; this post-sync count confirms
        // no refcount leak while Arc::ptr_eq confirms allocation identity (not zero traffic).
        let refcount_before = Arc::strong_count(&r1_shared_arc);

        local.sync_from(&shared);
        assert_pools_identical(&local, &shared);
        assert_eq!(Arc::strong_count(&r1_shared_arc), refcount_before);
        assert!(local.slots.capacity() >= slots_cap);
        assert!(local.residency.active_ids.capacity() >= active_cap);
        assert!(local.residency.dormant_ids.capacity() >= dormant_cap);
        assert!(local.entry(r_expire.row_ref).is_none());
        assert_eq!(
            local.entry(r1.row_ref).expect("r1 after sync").state,
            pool::PoolEntryState::Dormant
        );
        assert!(local.entry(r1.row_ref).expect("r1 after sync").sticky);
        assert_eq!(
            local
                .entry(r_deact.row_ref)
                .expect("r_deact after sync")
                .state,
            pool::PoolEntryState::Dormant
        );

        // Reuse purged slot r_expire and grow slots vec with an additional cut.
        let r_reused_expire = shared
            .insert(make_cut(cut::SeparatorSlot::Cglp, vec![(x0, 2)], 6))
            .expect("r_reused_expire");
        assert_eq!(r_reused_expire.row_ref, r_expire.row_ref);
        assert!(r_reused_expire.generation > r_expire.generation);
        let prev_slots_len = shared.slots.len();
        let r_grow = shared
            .insert(make_cut(cut::SeparatorSlot::Knapsack, vec![(x1, 3)], 7))
            .expect("r_grow");
        shared.mark_active(r_grow.row_ref);
        assert!(shared.slots.len() > prev_slots_len);
        local.sync_from(&shared);
        assert_pools_identical(&local, &shared);

        // Evict r2 (Some -> None) and advance slot generation via reuse.
        assert!(shared.remove(r2.row_ref).is_some());
        local.sync_from(&shared);
        assert_pools_identical(&local, &shared);
        assert!(local.entry(r2.row_ref).is_none());

        let r2_reused = shared
            .insert(make_cut(cut::SeparatorSlot::Clique, vec![(x2, 3)], 8))
            .expect("r2_reused");
        assert_eq!(r2_reused.row_ref, r2.row_ref);
        assert!(r2_reused.generation > r2.generation);
        local.sync_from(&shared);
        assert_pools_identical(&local, &shared);
    }

    #[test]
    fn sync_from_handles_diverged_slot_collision_shrink_and_empty() {
        let x0 = column::Id::new(0);
        let x1 = column::Id::new(1);

        // Independent pools produce colliding (row_ref, generation) with distinct cuts.
        let mut local = pool::CutPool::with_capacity(8);
        let mut shared = pool::CutPool::with_capacity(4);
        let _ = local
            .insert(make_cut(cut::SeparatorSlot::Mir, vec![(x0, 1)], 1))
            .expect("l0");
        let _ = local
            .insert(make_cut(cut::SeparatorSlot::Flow, vec![(x1, 1)], 2))
            .expect("l1");
        let _ = local
            .insert(make_cut(cut::SeparatorSlot::Knapsack, vec![(x0, 2)], 3))
            .expect("l2");
        let s0 = shared
            .insert(make_cut(cut::SeparatorSlot::Clique, vec![(x1, 5)], 9))
            .expect("s0");
        assert_eq!(s0.generation, 1);

        let local_slots_ptr = local.slots.as_ptr();
        local.sync_from(&shared);
        assert_pools_identical(&local, &shared);
        assert_eq!(local.slots.as_ptr(), local_slots_ptr);
        assert_eq!(local.capacity(), 4);
        assert_eq!(local.len(), 1);
        assert_eq!(
            local.entry(s0.row_ref).expect("s0").cut().terms(),
            &[(x1, 5)]
        );

        // Syncing from an empty pool with a different capacity clears everything while preserving
        // the empty pool's metadata and local allocation.
        let empty = pool::CutPool::with_capacity(2);
        local.sync_from(&empty);
        assert_pools_identical(&local, &empty);
        assert_eq!(local.slots.as_ptr(), local_slots_ptr);
        assert_eq!(local.capacity(), 2);
        assert!(local.is_empty());

        // Growing from empty back to non-empty mirrors everything identically.
        local.sync_from(&shared);
        assert_pools_identical(&local, &shared);
        assert_eq!(local.capacity(), 4);
        assert_eq!(local.len(), 1);
    }

    #[test]
    fn pool_entry_clone_shares_arc_cut_allocation() {
        let mut pool = pool::CutPool::with_capacity(4);
        let r0 = pool
            .insert(make_cut(
                cut::SeparatorSlot::Mir,
                vec![(column::Id::new(0), 1), (column::Id::new(1), 2)],
                3,
            ))
            .expect("r0");
        let entry = pool.entry(r0.row_ref).expect("entry");
        let cloned = entry.clone();
        assert!(Arc::ptr_eq(&entry.cut, &cloned.cut));
        assert_eq!(Arc::strong_count(&entry.cut), 2);
    }

    #[test]
    fn sync_worker_delta_matches_across_sorted_unsorted_duplicates_and_inactive() {
        let pool = pool::CutPool::with_capacity(8);
        let sref = |slot, generation| {
            row_origin::StampedPoolRef::new(pool::pool_row_ref(slot), generation)
        };
        let active = pool::WorkerCutRecord::active;
        let inactive = pool::WorkerCutRecord::inactive;

        // Branch 1: sorted desired_shared and sorted worker_cuts.
        let desired_sorted = [sref(0, 2), sref(2, 5), sref(4, 1), sref(6, 3)];
        let mut wc_sorted = vec![
            active(sref(1, 9)),   // removed
            inactive(sref(2, 5)), // matching deactivated (must stay inactive)
            inactive(sref(4, 0)), // generation mismatch (forgotten + re-added active)
            active(sref(7, 4)),   // trailing removed
        ];
        let d1 = pool.sync_worker_delta(&mut wc_sorted, &desired_sorted);
        assert!(d1.generation_mismatch_detected);
        assert_eq!(d1.forgotten, vec![sref(1, 9), sref(4, 0), sref(7, 4)]);
        assert_eq!(d1.added, vec![sref(0, 2), sref(4, 1), sref(6, 3)]);
        assert_eq!(
            wc_sorted,
            vec![
                inactive(sref(2, 5)),
                active(sref(0, 2)),
                active(sref(4, 1)),
                active(sref(6, 3)),
            ]
        );

        // Branch 2: sorted desired_shared, unsorted worker_cuts with duplicate row_refs
        // (matching+matching, matching+mismatched, mismatched+mismatched) and deactivated record.
        let desired_b2 = [sref(0, 10), sref(2, 20), sref(5, 30), sref(8, 40)];
        let mut wc_unsorted = vec![
            inactive(sref(2, 20)), // match (inactive preserved)
            active(sref(9, 1)),    // removed
            active(sref(0, 9)),    // mismatch dup #1 for slot 0
            inactive(sref(0, 9)),  // mismatch dup #2 for slot 0 (no match -> slot 0 added)
            active(sref(5, 30)),   // match dup #1 for slot 5
            inactive(sref(5, 29)), // mismatch dup #2 for slot 5 (slot 5 already matched -> not added)
            inactive(sref(2, 20)), // match dup #2 for slot 2 (preserved)
        ];
        let d2 = pool.sync_worker_delta(&mut wc_unsorted, &desired_b2);
        assert!(d2.generation_mismatch_detected);
        assert_eq!(
            d2.forgotten,
            vec![sref(9, 1), sref(0, 9), sref(0, 9), sref(5, 29)]
        );
        assert_eq!(d2.added, vec![sref(0, 10), sref(8, 40)]);
        assert_eq!(
            wc_unsorted,
            vec![
                inactive(sref(2, 20)),
                active(sref(5, 30)),
                inactive(sref(2, 20)),
                active(sref(0, 10)),
                active(sref(8, 40)),
            ]
        );

        // Branch 3: unsorted desired_shared fallback (BTreeMap/BTreeSet path).
        let desired_unsorted = [sref(5, 2), sref(1, 7), sref(3, 4), sref(1, 7)];
        let mut wc_b3 = vec![
            inactive(sref(3, 4)), // matching deactivated (preserved)
            active(sref(5, 1)),   // mismatch
            active(sref(2, 8)),   // removed
            inactive(sref(1, 7)), // matching deactivated (preserved)
        ];
        let d3 = pool.sync_worker_delta(&mut wc_b3, &desired_unsorted);
        assert!(d3.generation_mismatch_detected);
        assert_eq!(d3.forgotten, vec![sref(5, 1), sref(2, 8)]);
        assert_eq!(d3.added, vec![sref(5, 2)]);
        assert_eq!(
            wc_b3,
            vec![
                inactive(sref(3, 4)),
                inactive(sref(1, 7)),
                active(sref(5, 2)),
            ]
        );
    }
}
