//! Aging, purging, lifecycle transitions, generation-safe worker sync, and budgeted probing.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::problem::objective;
use milp_core::space::node as space_node;
use milp_core::{domain, row_origin};
use milp_model::kernel::structure;

use crate::exact;

impl super::CutPool {
    /// Ages non-sticky cuts and purges entries whose age exceeds `max_age` or that fail
    /// `retain_extra`.
    pub fn age_and_purge<F>(&mut self, max_age: u32, mut retain_extra: F) -> usize
    where
        F: FnMut(&super::PoolEntry) -> bool,
    {
        let to_remove: Vec<row_origin::RowRef> = self
            .slots
            .iter_mut()
            .filter_map(|slot| {
                let entry = slot.entry.as_mut()?;
                if !entry.sticky {
                    entry.age = entry.age.saturating_add(1);
                }
                ((!entry.sticky && entry.age > max_age) || !retain_extra(entry))
                    .then_some(entry.row_ref)
            })
            .collect();
        self.remove_batch(to_remove)
    }

    /// Ages and purges only active and previously activated dormant entries in
    /// `O(active + reusable_dormant)` work, leaving unselected dormant entries subject to
    /// [`Self::purge_dormant_to_nnz_cap`].
    pub fn age_and_purge_reusable(&mut self, max_age: u32) -> usize {
        let mut to_remove = Vec::new();
        for slot_u32 in self
            .residency
            .active_ids
            .iter()
            .chain(self.residency.reusable_dormant_ids.iter())
            .copied()
        {
            let Ok(idx) = usize::try_from(slot_u32) else {
                continue;
            };
            if let Some(Some(entry)) = self.slots.get_mut(idx).map(|s| s.entry.as_mut()) {
                if !entry.sticky {
                    entry.age = entry.age.saturating_add(1);
                }
                if !entry.sticky && entry.age > max_age {
                    to_remove.push(entry.row_ref);
                }
            }
        }
        self.remove_batch(to_remove)
    }

    fn remove_batch(&mut self, to_remove: Vec<row_origin::RowRef>) -> usize {
        let mut removed = 0_usize;
        for row_ref in to_remove {
            if self.remove(row_ref).is_some() {
                removed = removed.saturating_add(1);
            }
        }

        removed
    }

    /// Drops up to `target` oldest non-sticky cuts deterministically when capacity is full,
    /// preferring [`super::PoolEntryState::Dormant`] entries before [`super::PoolEntryState::ActiveInLp`].
    pub fn purge_oldest(&mut self, target: usize) -> usize {
        let mut victims: Vec<(bool, u32, row_origin::RowRef)> = self
            .iter()
            .filter(|e| !e.sticky)
            .map(|e| {
                (
                    e.state == super::PoolEntryState::ActiveInLp,
                    u32::MAX.saturating_sub(e.age),
                    e.row_ref,
                )
            })
            .collect();
        victims.sort();
        let mut removed = 0_usize;
        for (_, _, rref) in victims.into_iter().take(target) {
            if self.remove(rref).is_some() {
                removed = removed.saturating_add(1);
            }
        }

        removed
    }

    /// Evicts lowest-efficacy and oldest non-sticky [`super::PoolEntryState::Dormant`] entries (excluding
    /// `protected`) until `self.total_nnz() <= nnz_cap`, returning deterministic scan ops spent.
    pub fn purge_dormant_to_nnz_cap(
        &mut self,
        nnz_cap: usize,
        point: Option<&[f64]>,
        protected: &BTreeSet<row_origin::RowRef>,
    ) -> u64 {
        if self.total_nnz() <= nnz_cap || self.residency.dormant_ids.is_empty() {
            return 0;
        }
        let scan_ops = u64::try_from(self.residency.dormant_ids.len()).unwrap_or(u64::MAX);
        let mut victims: Vec<(bool, f64, u32, row_origin::RowRef)> = self
            .dormant_iter()
            .filter(|e| !e.sticky && !protected.contains(&e.row_ref))
            .map(|e| {
                let eff = point.map_or(0.0, |pt| {
                    let v = e.cut.efficacy(pt);
                    if v.is_finite() { v } else { 0.0 }
                });
                (e.sticky, eff, u32::MAX.saturating_sub(e.age), e.row_ref)
            })
            .collect();
        victims.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.total_cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.3.cmp(&b.3))
        });
        for (_, _, _, rref) in victims {
            if self.total_nnz() <= nnz_cap {
                break;
            }
            let _ = self.remove(rref);
        }

        scan_ops
    }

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
        desired_shared: &[super::StampedRowRef],
    ) -> super::WorkerSyncDelta {
        let desired_map: BTreeMap<row_origin::RowRef, u64> = desired_shared
            .iter()
            .map(|s| (s.row_ref, s.generation))
            .collect();

        let mut delta = super::WorkerSyncDelta::default();
        let mut kept = Vec::with_capacity(worker_cuts.len());
        let mut present_matching: BTreeSet<super::StampedRowRef> = BTreeSet::new();

        for rec in worker_cuts.drain(..) {
            match desired_map.get(&rec.stamped.row_ref) {
                Some(&expected_gen) if expected_gen == rec.stamped.generation => {
                    present_matching.insert(rec.stamped);
                    kept.push(rec);
                }
                Some(_) => {
                    // Generation mismatch across active or deactivated slot: forget and re-add.
                    delta.generation_mismatch_detected = true;
                    delta.forgotten.push(rec.stamped);
                }
                None => {
                    // Net-removed from pool/target scope: forget unconditionally even if
                    // currently deactivated inside the worker LP.
                    delta.forgotten.push(rec.stamped);
                }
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
    ) -> (Vec<super::StampedRowRef>, u64) {
        if max_hits == 0 {
            return (Vec::new(), 0);
        }
        let mut scan_ops = 0_u64;
        let mut hits: Vec<(f64, super::StampedRowRef)> = Vec::new();
        let mut seen_slots: BTreeSet<u32> = BTreeSet::new();

        // Always prioritize previously active / sticky dormant cuts first; on subtree nodes
        // (`lineage.is_some()`), spend any remaining probe budget across unselected dormant cuts
        // so branching fixings can activate them without crowding out reusable cuts.
        let mut probe_slice = |probe_ids: &[u32],
                               cursor_in: usize,
                               ops_budget: u64,
                               seen: &mut BTreeSet<u32>|
         -> (usize, u64) {
            let len = probe_ids.len();
            if len == 0 || ops_budget == 0 {
                return (cursor_in, 0);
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
                if !seen.insert(slot_u32) {
                    continue;
                }
                let Ok(idx) = usize::try_from(slot_u32) else {
                    continue;
                };
                let Some(Some(entry)) = self.slots.get(idx).map(|s| s.entry.as_ref()) else {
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
                            super::StampedRowRef::new(entry.row_ref, entry.generation),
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
            &mut seen_slots,
        );
        scan_ops = scan_ops.saturating_add(reusable_ops);
        if lineage.is_some() {
            let rem_ops = max_dormant_scan_ops.saturating_sub(scan_ops);
            let (next_cursor, extra_ops) = probe_slice(
                &self.residency.dormant_ids,
                self.residency.dormant_cursor,
                rem_ops,
                &mut seen_slots,
            );
            scan_ops = scan_ops.saturating_add(extra_ops);
            self.residency.dormant_cursor = next_cursor;
        } else {
            self.residency.dormant_cursor = next_reusable_cursor;
        }

        hits.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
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
    ) -> Vec<(super::StampedRowRef, &super::PoolEntry)> {
        let mut hits: Vec<(super::StampedRowRef, &super::PoolEntry)> = Vec::new();
        for entry in self.iter() {
            if !structure::is_valid_at(entry.cut.validity(), level, lineage) {
                continue;
            }
            let viol = entry.cut.activity(point) - (entry.cut.upper() as f64);
            if viol.is_finite() && viol >= min_violation {
                hits.push((
                    super::StampedRowRef::new(entry.row_ref, entry.generation),
                    entry,
                ));
            }
        }
        hits.sort_by(|a, b| {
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
}
