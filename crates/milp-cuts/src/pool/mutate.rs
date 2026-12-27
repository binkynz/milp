//! Insertion, in-place tightening, eviction, and fast clear operations for [`super::CutPool`].

use std::collections::BTreeSet;
use std::sync::Arc;

use milp_core::row_origin;
use milp_core::util;
use milp_model::kernel::cut;

impl super::CutPool {
    /// Evicts all live entries while preserving configured pool capacity and slot generations.
    pub fn clear(&mut self) {
        if self.meta.active_count > 0 {
            for (slot_idx, slot) in self.slots.iter_mut().enumerate() {
                if slot.entry.take().is_some() {
                    slot.reusable_pos = None;
                    if let Ok(slot_u32) = u32::try_from(slot_idx) {
                        self.free_slots.push(slot_u32);
                    }
                }
            }
            self.residency.active_ids.clear();
            self.residency.dormant_ids.clear();
            self.residency.reusable_dormant_ids.clear();
            self.residency.active_nnz = 0;
            self.residency.dormant_nnz = 0;
            self.digests.by_digest.clear();
            self.digests.active_by_digest.clear();
            self.meta.active_count = 0;
        }
        self.residency.probe_cursors = super::probe::ProbeCursors::default();
    }

    /// Inserts `new_cut` into the pool, deduplicating identical cuts and bumping the slot
    /// generation counter. Returns `None` if pool capacity is exhausted after purging aged entries.
    pub fn insert(&mut self, new_cut: cut::Cut) -> Option<row_origin::StampedPoolRef> {
        self.insert_tracked(new_cut).map(super::Inserted::stamped)
    }

    /// Inserts `new_cut` as [`Self::insert`] does, but never evicts a slot in `protected`.
    ///
    /// Once no other dormant entry is left, this displaces the oldest unprotected
    /// [`super::PoolEntryState::ActiveInLp`] entry. Its LP row stays valid but its stamp goes stale.
    pub(crate) fn insert_protecting(
        &mut self,
        new_cut: cut::Cut,
        protected: &BTreeSet<row_origin::RowRef>,
    ) -> Option<row_origin::StampedPoolRef> {
        self.insert_with_mode(
            new_cut,
            super::InsertAcceptanceMode::Accepted,
            Some(protected),
        )
        .map(super::Inserted::stamped)
    }

    /// Inserts `new_cut` as [`Self::insert`] does, reporting whether it created an entry or
    /// refreshed the identical one already pooled.
    pub fn insert_tracked(&mut self, new_cut: cut::Cut) -> Option<super::Inserted> {
        self.insert_with_mode(new_cut, super::InsertAcceptanceMode::Accepted, None)
    }

    /// Inserts an unselected valid inequality as [`super::PoolEntryState::Dormant`] without
    /// incrementing accepted-family history counters.
    pub fn insert_dormant(&mut self, new_cut: cut::Cut) -> Option<row_origin::StampedPoolRef> {
        self.insert_with_mode(
            new_cut,
            super::InsertAcceptanceMode::UnselectedDormant,
            None,
        )
        .map(super::Inserted::stamped)
    }

    fn insert_with_mode(
        &mut self,
        new_cut: cut::Cut,
        mode: super::InsertAcceptanceMode,
        protected: Option<&BTreeSet<row_origin::RowRef>>,
    ) -> Option<super::Inserted> {
        let digest = new_cut.hash().digest;
        if let Some(bucket) = self.digests.by_digest.get(&digest) {
            let new_upper = new_cut.upper();
            let new_validity = new_cut.validity();
            let new_terms = new_cut.terms();
            for &slot_idx in bucket {
                let slot_usize = usize::try_from(slot_idx).unwrap_or(usize::MAX);
                if let Some(slot) = self.slots.get_mut(slot_usize)
                    && let Some(entry) = slot.entry.as_mut()
                    && entry.cut.upper() == new_upper
                    && entry.cut.validity() == new_validity
                    && entry.cut.terms() == new_terms
                {
                    let stamped = row_origin::StampedPoolRef::new(entry.row_ref, entry.generation);
                    entry.age = 0;
                    if mode == super::InsertAcceptanceMode::Accepted
                        && slot.acceptance == super::InsertAcceptanceMode::UnselectedDormant
                    {
                        slot.acceptance = super::InsertAcceptanceMode::Accepted;
                        let cut_slot_idx =
                            usize::try_from(new_cut.slot().bit()).unwrap_or(usize::MAX);
                        if let Some(cell) = self.meta.accepted_by_slot.get_mut(cut_slot_idx) {
                            *cell = cell.saturating_add(1);
                        }
                    }
                    return Some(super::Inserted::Existing(stamped));
                }
            }
        }

        if self.meta.active_count >= self.meta.capacity {
            let _ = self.purge_oldest_excluding(1, protected);
            if self.meta.active_count >= self.meta.capacity {
                return None;
            }
        }

        let slot_gen = self.bump_generation();
        let slot_u32 = if let Some(reused) = self.free_slots.pop() {
            reused
        } else {
            let next = u32::try_from(self.slots.len()).ok()?;
            self.slots.push(super::PoolSlot {
                entry: None,
                generation: slot_gen,
                index_pos: 0,
                reusable_pos: None,
                acceptance: mode,
            });
            next
        };
        let slot_usize = usize::try_from(slot_u32).ok()?;
        let row_ref = super::pool_row_ref(slot_u32);
        let cut_nnz = new_cut.support();
        if mode == super::InsertAcceptanceMode::Accepted {
            let cut_slot_idx = usize::try_from(new_cut.slot().bit()).unwrap_or(usize::MAX);
            if let Some(cell) = self.meta.accepted_by_slot.get_mut(cut_slot_idx) {
                *cell = cell.saturating_add(1);
            }
        }
        let dormant_pos = self.residency.dormant_ids.len();
        self.residency.dormant_ids.push(slot_u32);
        {
            let slot_ref = self.slots.get_mut(slot_usize)?;
            slot_ref.generation = slot_gen;
            slot_ref.index_pos = dormant_pos;
            slot_ref.reusable_pos = None;
            slot_ref.acceptance = mode;
            slot_ref.entry = Some(super::PoolEntry {
                cut: Arc::new(new_cut),
                row_ref,
                generation: slot_gen,
                age: 0,
                sticky: false,
                activations: 1,
                state: super::PoolEntryState::Dormant,
            });
        }
        self.digests
            .by_digest
            .entry(digest)
            .or_default()
            .push(slot_u32);
        self.meta.active_count = self.meta.active_count.saturating_add(1);
        self.residency.dormant_nnz = self.residency.dormant_nnz.saturating_add(cut_nnz);

        Some(super::Inserted::New(row_origin::StampedPoolRef::new(
            row_ref, slot_gen,
        )))
    }

    /// Replaces or tightens an existing pool slot in place, bumping its monotonic generation so
    /// cached worker copies detect the updated inequality cleanly while preserving active/dormant
    /// index membership.
    pub fn update_in_place(
        &mut self,
        row_ref: row_origin::RowRef,
        updated: cut::Cut,
    ) -> Option<row_origin::StampedPoolRef> {
        let row_origin::RowRef::Pool(pool_ref) = row_ref else {
            return None;
        };
        let slot_u32 = pool_ref.get();
        let slot_usize = usize::try_from(slot_u32).ok()?;
        let new_gen = self.bump_generation();
        let new_digest = updated.hash().digest;
        let new_nnz = updated.support();
        let old_digest;
        let old_nnz;
        let state;
        {
            let slot = self.slots.get_mut(slot_usize)?;
            let entry = slot.entry.as_mut()?;
            old_digest = entry.cut.hash().digest;
            old_nnz = entry.cut.support();
            state = entry.state;
            entry.cut = Arc::new(updated);
            entry.generation = new_gen;
            entry.age = 0;
            slot.generation = new_gen;
        }
        match state {
            super::PoolEntryState::ActiveInLp => {
                self.residency.active_nnz = self
                    .residency
                    .active_nnz
                    .saturating_sub(old_nnz)
                    .saturating_add(new_nnz);
            }
            super::PoolEntryState::Dormant => {
                self.residency.dormant_nnz = self
                    .residency
                    .dormant_nnz
                    .saturating_sub(old_nnz)
                    .saturating_add(new_nnz);
            }
        }
        super::index::digest_map_remove(&mut self.digests.by_digest, old_digest, slot_u32);
        self.digests
            .by_digest
            .entry(new_digest)
            .or_default()
            .push(slot_u32);
        if state == super::PoolEntryState::ActiveInLp {
            super::index::digest_map_remove(
                &mut self.digests.active_by_digest,
                old_digest,
                slot_u32,
            );
            self.digests
                .active_by_digest
                .entry(new_digest)
                .or_default()
                .push(slot_u32);
        }

        Some(row_origin::StampedPoolRef::new(row_ref, new_gen))
    }

    /// Evicts `row_ref` from the pool, leaving its slot generation intact for later reuse detection.
    pub fn remove(&mut self, row_ref: row_origin::RowRef) -> Option<cut::Cut> {
        let row_origin::RowRef::Pool(pool_ref) = row_ref else {
            return None;
        };
        let slot_u32 = pool_ref.get();
        let slot_usize = usize::try_from(slot_u32).ok()?;
        let (entry, index_pos, reusable_pos) = {
            let slot = self.slots.get_mut(slot_usize)?;
            let entry = slot.entry.take()?;
            let rpos = slot.reusable_pos.take();
            (entry, slot.index_pos, rpos)
        };
        self.detach_index(entry.state, index_pos);
        if let Some(rpos) = reusable_pos {
            self.detach_reusable_dormant(rpos);
        }
        let nnz = entry.cut.support();
        match entry.state {
            super::PoolEntryState::ActiveInLp => {
                self.residency.active_nnz = self.residency.active_nnz.saturating_sub(nnz);
            }
            super::PoolEntryState::Dormant => {
                self.residency.dormant_nnz = self.residency.dormant_nnz.saturating_sub(nnz);
            }
        }
        let digest = entry.cut.hash().digest;
        super::index::digest_map_remove(&mut self.digests.by_digest, digest, slot_u32);
        if entry.state == super::PoolEntryState::ActiveInLp {
            super::index::digest_map_remove(&mut self.digests.active_by_digest, digest, slot_u32);
        }
        self.free_slots.push(slot_u32);
        self.meta.active_count = self.meta.active_count.saturating_sub(1);

        Some(Arc::unwrap_or_clone(entry.cut))
    }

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
        self.purge_oldest_excluding(target, None)
    }

    fn purge_oldest_excluding(
        &mut self,
        target: usize,
        protected: Option<&BTreeSet<row_origin::RowRef>>,
    ) -> usize {
        if target == 0 {
            return 0;
        }
        let is_evictable = |e: &super::PoolEntry| {
            !e.sticky && protected.is_none_or(|set| !set.contains(&e.row_ref))
        };
        if target == 1 {
            let victim = self
                .iter()
                .filter(|e| is_evictable(e))
                .map(|e| {
                    (
                        e.state == super::PoolEntryState::ActiveInLp,
                        u32::MAX.saturating_sub(e.age),
                        e.row_ref,
                    )
                })
                .min()
                .map(|(_, _, rref)| rref);
            return usize::from(victim.is_some_and(|rref| self.remove(rref).is_some()));
        }
        let mut victims: Vec<(bool, u32, row_origin::RowRef)> = self
            .iter()
            .filter(|e| is_evictable(e))
            .map(|e| {
                (
                    e.state == super::PoolEntryState::ActiveInLp,
                    u32::MAX.saturating_sub(e.age),
                    e.row_ref,
                )
            })
            .collect();
        victims.sort_unstable();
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
        let scan_ops = util::sat_u64(self.residency.dormant_ids.len());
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
        victims.sort_unstable_by(|a, b| {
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
}
