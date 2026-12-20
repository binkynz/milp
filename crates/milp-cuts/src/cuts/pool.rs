//! Global valid-inequality storage, aging, generation-stamped LP delta synchronization, and purge.
//!
//! Assigns a monotonically increasing generation identifier to every slot insertion or tightening so
//! worker LP delta and full synchronization detect slot reuse and evicted inequalities cleanly
//! without aliasing active or deactivated rows.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::problem::objective;
use milp_core::space::node as space_node;
use milp_core::{domain, row_origin};
use milp_model::kernel::{cut, cut_proof, structure};

use crate::cuts::{exact, settings};

/// Stamped [`row_origin::RowRef`] pairing a pool or local slot handle with its monotonic
/// generation counter.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StampedRowRef {
    /// Logical pool or local row reference.
    pub row_ref: row_origin::RowRef,
    /// Monotonic generation stamped when this entry was inserted or modified.
    pub generation: u64,
}

impl StampedRowRef {
    /// Pairs `row_ref` with its pool `generation`.
    #[must_use]
    pub const fn new(row_ref: row_origin::RowRef, generation: u64) -> Self {
        Self {
            row_ref,
            generation,
        }
    }
}

/// Residency state of a [`PoolEntry`] relative to the active LP relaxation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PoolEntryState {
    /// Currently loaded or marked active inside an LP relaxation.
    ActiveInLp,
    /// Retained in the pool for bounded re-separation without occupying an active LP row.
    #[default]
    Dormant,
}

/// Pooled valid inequality paired with activity statistics, aging state, and monotonic generation.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct PoolEntry {
    /// Underlying exact cut with proof witness and VIPR metadata.
    pub cut: cut::Cut,
    /// Pool slot reference identifying this entry while occupied.
    pub row_ref: row_origin::RowRef,
    /// Monotonic generation ID detecting reuse or in-place replacement.
    pub generation: u64,
    /// Consecutive LP separation passes without active usage.
    pub age: u32,
    /// Sticky flag retaining high-value inequalities across routine aging purges.
    pub sticky: bool,
    /// Total number of times this cut entered an LP relaxation.
    pub activations: u32,
    /// Residency state separating active LP cuts from dormant pool entries.
    pub state: PoolEntryState,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum InsertAcceptanceMode {
    Accepted,
    UnselectedDormant,
}

#[derive(Clone, Debug)]
struct PoolSlot {
    entry: Option<PoolEntry>,
    generation: u64,
    index_pos: usize,
    reusable_pos: Option<usize>,
    acceptance: InsertAcceptanceMode,
}

/// Worker LP cut tracking record holding generation and activation state.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkerCutRecord {
    /// Generation-stamped pool reference active or deactivated inside the worker LP.
    pub stamped: StampedRowRef,
    /// Whether this cut row is currently deactivated (`true`) rather than active in the LP.
    pub deactivated: bool,
}

impl WorkerCutRecord {
    /// Creates an active [`WorkerCutRecord`].
    #[must_use]
    pub const fn active(stamped: StampedRowRef) -> Self {
        Self {
            stamped,
            deactivated: false,
        }
    }

    /// Creates a deactivated [`WorkerCutRecord`].
    #[must_use]
    pub const fn inactive(stamped: StampedRowRef) -> Self {
        Self {
            stamped,
            deactivated: true,
        }
    }
}

/// Delta computed between a worker's LP cut list and the global pool state.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WorkerSyncDelta {
    /// Cuts to forget unconditionally (removed or generation-mismatched across both active and
    /// deactivated rows).
    pub forgotten: Vec<StampedRowRef>,
    /// Cuts missing or needing re-insertion at the current generation.
    pub added: Vec<StampedRowRef>,
    /// True if a generation mismatch occurred against previously deactivated or active rows.
    pub generation_mismatch_detected: bool,
}

/// Deterministic cut storage pool supporting bounded capacity, hash deduplication, aging, and
/// generation-safe synchronization.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct CutPool {
    slots: Vec<PoolSlot>,
    free_slots: Vec<u32>,
    active_ids: Vec<u32>,
    dormant_ids: Vec<u32>,
    reusable_dormant_ids: Vec<u32>,
    dormant_cursor: usize,
    by_digest: BTreeMap<u64, Vec<u32>>,
    active_by_digest: BTreeMap<u64, Vec<u32>>,
    next_generation: u64,
    capacity: usize,
    active_count: usize,
    active_nnz: usize,
    dormant_nnz: usize,
    accepted_by_slot: [u64; cut::SeparatorSlot::ALL.len()],
}

impl CutPool {
    /// Creates a new [`CutPool`] bounded by `capacity`.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            slots: Vec::new(),
            free_slots: Vec::new(),
            active_ids: Vec::new(),
            dormant_ids: Vec::new(),
            reusable_dormant_ids: Vec::new(),
            dormant_cursor: 0,
            by_digest: BTreeMap::new(),
            active_by_digest: BTreeMap::new(),
            next_generation: 1,
            capacity: capacity.max(1),
            active_count: 0,
            active_nnz: 0,
            dormant_nnz: 0,
            accepted_by_slot: [0; cut::SeparatorSlot::ALL.len()],
        }
    }

    /// Creates a new [`CutPool`] configured from [`settings::CutSettings`].
    #[must_use]
    pub fn from_settings(cfg: &settings::CutSettings) -> Self {
        Self::with_capacity(cfg.policy.pool_capacity.get().try_into().unwrap_or(4_096))
    }

    /// Returns the number of live stored inequalities.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.active_count
    }

    /// Returns the configured maximum slot capacity of this pool.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns the number of entries currently marked [`PoolEntryState::ActiveInLp`].
    #[must_use]
    pub const fn active_len(&self) -> usize {
        self.active_ids.len()
    }

    /// Returns the number of entries currently marked [`PoolEntryState::Dormant`].
    #[must_use]
    pub const fn dormant_len(&self) -> usize {
        self.dormant_ids.len()
    }

    /// Returns the number of previously activated or sticky [`PoolEntryState::Dormant`] entries.
    #[must_use]
    pub const fn reusable_dormant_len(&self) -> usize {
        self.reusable_dormant_ids.len()
    }

    /// Returns total nonzero coefficients across [`PoolEntryState::ActiveInLp`] entries.
    #[must_use]
    pub const fn active_nnz(&self) -> usize {
        self.active_nnz
    }

    /// Returns total nonzero coefficients across [`PoolEntryState::Dormant`] entries.
    #[must_use]
    pub const fn dormant_nnz(&self) -> usize {
        self.dormant_nnz
    }

    /// Returns total nonzero coefficients across all live pool entries.
    #[must_use]
    pub const fn total_nnz(&self) -> usize {
        self.active_nnz.saturating_add(self.dormant_nnz)
    }

    /// Returns `true` when the pool contains no inequalities.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.active_count == 0
    }

    /// Returns the next monotonic generation identifier that will be issued.
    #[must_use]
    pub const fn current_generation(&self) -> u64 {
        self.next_generation
    }

    /// Returns cumulative counts of unique cuts accepted into the pool per separator slot.
    #[must_use]
    pub const fn accepted_by_slot(&self) -> &[u64; cut::SeparatorSlot::ALL.len()] {
        &self.accepted_by_slot
    }

    /// Returns cumulative count of unique cuts accepted into the pool across all families.
    #[must_use]
    pub fn total_accepted(&self) -> u64 {
        self.accepted_by_slot.iter().copied().sum()
    }

    /// Inserts `new_cut` into the pool, deduplicating identical cuts and bumping the slot
    /// generation counter. Returns `None` if pool capacity is exhausted after purging aged entries.
    pub fn insert(&mut self, new_cut: cut::Cut) -> Option<StampedRowRef> {
        self.insert_with_mode(new_cut, InsertAcceptanceMode::Accepted)
    }

    /// Inserts an unselected valid inequality as [`PoolEntryState::Dormant`] without incrementing
    /// accepted-family history counters.
    pub fn insert_dormant(&mut self, new_cut: cut::Cut) -> Option<StampedRowRef> {
        self.insert_with_mode(new_cut, InsertAcceptanceMode::UnselectedDormant)
    }

    fn insert_with_mode(
        &mut self,
        new_cut: cut::Cut,
        mode: InsertAcceptanceMode,
    ) -> Option<StampedRowRef> {
        let digest = new_cut.hash().digest;
        if let Some(bucket) = self.by_digest.get(&digest) {
            for &slot_idx in bucket {
                let slot_usize = usize::try_from(slot_idx).unwrap_or(usize::MAX);
                if let Some(slot) = self.slots.get_mut(slot_usize)
                    && let Some(entry) = &slot.entry
                    && entry.cut.terms() == new_cut.terms()
                    && entry.cut.upper() == new_cut.upper()
                    && entry.cut.validity() == new_cut.validity()
                {
                    let stamped = StampedRowRef::new(entry.row_ref, entry.generation);
                    if mode == InsertAcceptanceMode::Accepted
                        && slot.acceptance == InsertAcceptanceMode::UnselectedDormant
                    {
                        slot.acceptance = InsertAcceptanceMode::Accepted;
                        let cut_slot_idx =
                            usize::try_from(new_cut.slot().bit()).unwrap_or(usize::MAX);
                        if let Some(cell) = self.accepted_by_slot.get_mut(cut_slot_idx) {
                            *cell = cell.saturating_add(1);
                        }
                    }
                    return Some(stamped);
                }
            }
        }

        if self.active_count >= self.capacity {
            let _ = self.purge_oldest(1);
            if self.active_count >= self.capacity {
                return None;
            }
        }

        let slot_gen = self.bump_generation();
        let slot_u32 = if let Some(reused) = self.free_slots.pop() {
            reused
        } else {
            let next = u32::try_from(self.slots.len()).ok()?;
            self.slots.push(PoolSlot {
                entry: None,
                generation: slot_gen,
                index_pos: 0,
                reusable_pos: None,
                acceptance: mode,
            });
            next
        };
        let slot_usize = usize::try_from(slot_u32).ok()?;
        let row_ref = exact::pool_row_ref(slot_u32);
        let cut_nnz = new_cut.support();
        if mode == InsertAcceptanceMode::Accepted {
            let cut_slot_idx = usize::try_from(new_cut.slot().bit()).unwrap_or(usize::MAX);
            if let Some(cell) = self.accepted_by_slot.get_mut(cut_slot_idx) {
                *cell = cell.saturating_add(1);
            }
        }
        let dormant_pos = self.dormant_ids.len();
        self.dormant_ids.push(slot_u32);
        {
            let slot_ref = self.slots.get_mut(slot_usize)?;
            slot_ref.generation = slot_gen;
            slot_ref.index_pos = dormant_pos;
            slot_ref.reusable_pos = None;
            slot_ref.acceptance = mode;
            slot_ref.entry = Some(PoolEntry {
                cut: new_cut,
                row_ref,
                generation: slot_gen,
                age: 0,
                sticky: false,
                activations: 1,
                state: PoolEntryState::Dormant,
            });
        }
        self.by_digest.entry(digest).or_default().push(slot_u32);
        self.active_count = self.active_count.saturating_add(1);
        self.dormant_nnz = self.dormant_nnz.saturating_add(cut_nnz);

        Some(StampedRowRef::new(row_ref, slot_gen))
    }

    /// Replaces or tightens an existing pool slot in place, bumping its monotonic generation so
    /// cached worker copies detect the updated inequality cleanly while preserving active/dormant
    /// index membership.
    pub fn update_in_place(
        &mut self,
        row_ref: row_origin::RowRef,
        updated: cut::Cut,
    ) -> Option<StampedRowRef> {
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
            entry.cut = updated;
            entry.generation = new_gen;
            entry.age = 0;
            slot.generation = new_gen;
        }
        match state {
            PoolEntryState::ActiveInLp => {
                self.active_nnz = self
                    .active_nnz
                    .saturating_sub(old_nnz)
                    .saturating_add(new_nnz);
            }
            PoolEntryState::Dormant => {
                self.dormant_nnz = self
                    .dormant_nnz
                    .saturating_sub(old_nnz)
                    .saturating_add(new_nnz);
            }
        }
        digest_map_remove(&mut self.by_digest, old_digest, slot_u32);
        self.by_digest.entry(new_digest).or_default().push(slot_u32);
        if state == PoolEntryState::ActiveInLp {
            digest_map_remove(&mut self.active_by_digest, old_digest, slot_u32);
            self.active_by_digest
                .entry(new_digest)
                .or_default()
                .push(slot_u32);
        }

        Some(StampedRowRef::new(row_ref, new_gen))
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
            PoolEntryState::ActiveInLp => {
                self.active_nnz = self.active_nnz.saturating_sub(nnz);
            }
            PoolEntryState::Dormant => {
                self.dormant_nnz = self.dormant_nnz.saturating_sub(nnz);
            }
        }
        let digest = entry.cut.hash().digest;
        digest_map_remove(&mut self.by_digest, digest, slot_u32);
        if entry.state == PoolEntryState::ActiveInLp {
            digest_map_remove(&mut self.active_by_digest, digest, slot_u32);
        }
        self.free_slots.push(slot_u32);
        self.active_count = self.active_count.saturating_sub(1);

        Some(entry.cut)
    }

    /// Returns the stored [`PoolEntry`] for `row_ref`, if still live.
    #[must_use]
    pub fn entry(&self, row_ref: row_origin::RowRef) -> Option<&PoolEntry> {
        let row_origin::RowRef::Pool(pool_ref) = row_ref else {
            return None;
        };
        let idx = usize::try_from(pool_ref.get()).ok()?;
        self.slots.get(idx).and_then(|s| s.entry.as_ref())
    }

    /// Returns the stored [`cut_proof::CutProof`] for `row_ref`, if still live in the pool.
    #[must_use]
    pub fn proof(&self, row_ref: row_origin::RowRef) -> Option<&cut_proof::CutProof> {
        self.entry(row_ref).map(|e| e.cut.proof())
    }

    /// Returns the live [`StampedRowRef`] for `row_ref`, if present.
    #[must_use]
    pub fn stamped(&self, row_ref: row_origin::RowRef) -> Option<StampedRowRef> {
        self.entry(row_ref)
            .map(|e| StampedRowRef::new(e.row_ref, e.generation))
    }

    /// Iterates all live entries in canonical pool-slot order.
    pub fn iter(&self) -> impl Iterator<Item = &PoolEntry> + '_ {
        self.slots.iter().filter_map(|s| s.entry.as_ref())
    }

    /// Iterates live entries currently marked [`PoolEntryState::ActiveInLp`].
    pub fn active_iter(&self) -> impl Iterator<Item = &PoolEntry> + '_ {
        self.active_ids.iter().filter_map(|&slot_u32| {
            let idx = usize::try_from(slot_u32).ok()?;
            self.slots.get(idx).and_then(|s| s.entry.as_ref())
        })
    }

    /// Iterates live entries currently marked [`PoolEntryState::Dormant`].
    pub fn dormant_iter(&self) -> impl Iterator<Item = &PoolEntry> + '_ {
        self.dormant_ids.iter().filter_map(|&slot_u32| {
            let idx = usize::try_from(slot_u32).ok()?;
            self.slots.get(idx).and_then(|s| s.entry.as_ref())
        })
    }

    /// Iterates live entries matching `digest` in `O(bucket_len)` without scanning the full pool.
    pub fn entries_with_digest(&self, digest: u64) -> impl Iterator<Item = &PoolEntry> + '_ {
        self.by_digest
            .get(&digest)
            .into_iter()
            .flat_map(|bucket| bucket.iter())
            .filter_map(|&slot_u32| {
                let idx = usize::try_from(slot_u32).ok()?;
                self.slots.get(idx).and_then(|s| s.entry.as_ref())
            })
    }

    /// Iterates live [`PoolEntryState::ActiveInLp`] entries matching `digest` in
    /// `O(active_bucket_len)` without visiting dormant pool entries.
    pub fn active_entries_with_digest(&self, digest: u64) -> impl Iterator<Item = &PoolEntry> + '_ {
        self.active_by_digest
            .get(&digest)
            .into_iter()
            .flat_map(|bucket| bucket.iter())
            .filter_map(|&slot_u32| {
                let idx = usize::try_from(slot_u32).ok()?;
                self.slots.get(idx).and_then(|s| s.entry.as_ref())
            })
    }

    /// Collects live [`StampedRowRef`] handles currently valid at `(level, lineage)`,
    /// excluding unselected dormant cuts that have never entered an LP relaxation.
    #[must_use]
    pub fn valid_stamped_refs(
        &self,
        level: objective::LevelId,
        lineage: Option<&space_node::Lineage>,
    ) -> Vec<StampedRowRef> {
        self.slots
            .iter()
            .filter(|slot| slot.acceptance == InsertAcceptanceMode::Accepted)
            .filter_map(|slot| slot.entry.as_ref())
            .filter(|e| structure::is_valid_at(e.cut.validity(), level, lineage))
            .map(|e| StampedRowRef::new(e.row_ref, e.generation))
            .collect()
    }

    /// Ages non-sticky cuts and purges entries whose age exceeds `max_age` or that fail `pred`.
    pub fn age_and_purge<F>(&mut self, max_age: u32, mut retain_extra: F) -> usize
    where
        F: FnMut(&PoolEntry) -> bool,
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
            .active_ids
            .iter()
            .chain(self.reusable_dormant_ids.iter())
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
    /// preferring [`PoolEntryState::Dormant`] entries before [`PoolEntryState::ActiveInLp`].
    pub fn purge_oldest(&mut self, target: usize) -> usize {
        let mut victims: Vec<(bool, bool, u32, row_origin::RowRef)> = self
            .iter()
            .map(|e| {
                (
                    e.state == PoolEntryState::ActiveInLp,
                    e.sticky,
                    u32::MAX.saturating_sub(e.age),
                    e.row_ref,
                )
            })
            .collect();
        victims.sort();
        let mut removed = 0_usize;
        for (_, _, _, rref) in victims.into_iter().take(target) {
            if self.remove(rref).is_some() {
                removed = removed.saturating_add(1);
            }
        }

        removed
    }

    /// Evicts lowest-efficacy and oldest non-sticky [`PoolEntryState::Dormant`] entries (excluding
    /// `protected`) until `self.total_nnz() <= nnz_cap`, returning deterministic scan ops spent.
    pub fn purge_dormant_to_nnz_cap(
        &mut self,
        nnz_cap: usize,
        point: Option<&[f64]>,
        protected: &BTreeSet<row_origin::RowRef>,
    ) -> u64 {
        if self.total_nnz() <= nnz_cap || self.dormant_ids.is_empty() {
            return 0;
        }
        let scan_ops = u64::try_from(self.dormant_ids.len()).unwrap_or(u64::MAX);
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
            slot.acceptance = InsertAcceptanceMode::Accepted;
            entry.age = 0;
            entry.activations = entry.activations.saturating_add(1);
            if entry.state != PoolEntryState::ActiveInLp {
                self.set_slot_state(pool_ref.get(), PoolEntryState::ActiveInLp);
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
            if entry.state == PoolEntryState::Dormant && slot.reusable_pos.is_none() {
                let rpos = self.reusable_dormant_ids.len();
                self.reusable_dormant_ids.push(pool_ref.get());
                slot.reusable_pos = Some(rpos);
            }
        }
    }

    /// Transitions `row_ref` from [`PoolEntryState::ActiveInLp`] back to [`PoolEntryState::Dormant`].
    pub fn mark_dormant(&mut self, row_ref: row_origin::RowRef) {
        if let row_origin::RowRef::Pool(pool_ref) = row_ref
            && let Ok(idx) = usize::try_from(pool_ref.get())
            && let Some(slot) = self.slots.get_mut(idx)
            && let Some(entry) = slot.entry.as_mut()
            && entry.state != PoolEntryState::Dormant
        {
            self.set_slot_state(pool_ref.get(), PoolEntryState::Dormant);
        }
    }

    /// Computes delta synchronization against `desired_shared` for a worker LP's `worker_cuts`,
    /// unconditionally forgetting every `net_removed` cut (active OR deactivated) and detecting any
    /// generation mismatch caused by eviction, slot reuse, or in-place cut replacement.
    pub fn sync_worker_delta(
        &self,
        worker_cuts: &mut Vec<WorkerCutRecord>,
        desired_shared: &[StampedRowRef],
    ) -> WorkerSyncDelta {
        let desired_map: BTreeMap<row_origin::RowRef, u64> = desired_shared
            .iter()
            .map(|s| (s.row_ref, s.generation))
            .collect();

        let mut delta = WorkerSyncDelta::default();
        let mut kept = Vec::with_capacity(worker_cuts.len());
        let mut present_matching: BTreeSet<StampedRowRef> = BTreeSet::new();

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
                kept.push(WorkerCutRecord::active(target));
            }
        }

        *worker_cuts = kept;

        delta
    }

    /// Performs full synchronization against `desired_shared`, checking BOTH [`row_origin::RowRef`]
    /// membership AND generation equality for every retained record.
    pub fn sync_worker_full(
        &self,
        worker_cuts: &mut Vec<WorkerCutRecord>,
        desired_shared: &[StampedRowRef],
    ) -> WorkerSyncDelta {
        self.sync_worker_delta(worker_cuts, desired_shared)
    }

    /// Probes [`PoolEntryState::Dormant`] reusable entries using a deterministic rotating cursor up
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
    ) -> (Vec<StampedRowRef>, u64) {
        if max_hits == 0 {
            return (Vec::new(), 0);
        }
        let mut scan_ops = 0_u64;
        let mut hits: Vec<(f64, StampedRowRef)> = Vec::new();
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
                        hits.push((eff, StampedRowRef::new(entry.row_ref, entry.generation)));
                    }
                }
            }
            (cursor, used_ops)
        };

        let (next_reusable_cursor, reusable_ops) = probe_slice(
            &self.reusable_dormant_ids,
            self.dormant_cursor,
            max_dormant_scan_ops,
            &mut seen_slots,
        );
        scan_ops = scan_ops.saturating_add(reusable_ops);
        if lineage.is_some() {
            let rem_ops = max_dormant_scan_ops.saturating_sub(scan_ops);
            let (next_cursor, extra_ops) = probe_slice(
                &self.dormant_ids,
                self.dormant_cursor,
                rem_ops,
                &mut seen_slots,
            );
            scan_ops = scan_ops.saturating_add(extra_ops);
            self.dormant_cursor = next_cursor;
        } else {
            self.dormant_cursor = next_reusable_cursor;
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
    ) -> Vec<(StampedRowRef, &PoolEntry)> {
        let mut hits: Vec<(StampedRowRef, &PoolEntry)> = Vec::new();
        for entry in self.iter() {
            if !structure::is_valid_at(entry.cut.validity(), level, lineage) {
                continue;
            }
            let viol = entry.cut.activity(point) - (entry.cut.upper() as f64);
            if viol.is_finite() && viol >= min_violation {
                hits.push((StampedRowRef::new(entry.row_ref, entry.generation), entry));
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

    fn detach_index(&mut self, state: PoolEntryState, index_pos: usize) {
        let vec = match state {
            PoolEntryState::ActiveInLp => &mut self.active_ids,
            PoolEntryState::Dormant => &mut self.dormant_ids,
        };
        if index_pos >= vec.len() {
            return;
        }
        let _removed = vec.swap_remove(index_pos);
        if let Some(&moved_slot) = vec.get(index_pos)
            && let Ok(moved_usize) = usize::try_from(moved_slot)
            && let Some(slot) = self.slots.get_mut(moved_usize)
        {
            slot.index_pos = index_pos;
        }
    }

    fn detach_reusable_dormant(&mut self, reusable_pos: usize) {
        if reusable_pos >= self.reusable_dormant_ids.len() {
            return;
        }
        let _removed = self.reusable_dormant_ids.swap_remove(reusable_pos);
        if let Some(&moved_slot) = self.reusable_dormant_ids.get(reusable_pos)
            && let Ok(moved_usize) = usize::try_from(moved_slot)
            && let Some(slot) = self.slots.get_mut(moved_usize)
        {
            slot.reusable_pos = Some(reusable_pos);
        }
        if self.reusable_dormant_ids.is_empty() {
            self.dormant_cursor = 0;
        } else {
            self.dormant_cursor %= self.reusable_dormant_ids.len();
        }
    }

    fn set_slot_state(&mut self, slot_u32: u32, target: PoolEntryState) {
        let Ok(slot_usize) = usize::try_from(slot_u32) else {
            return;
        };
        let Some((old_state, old_pos, old_rpos, nnz, digest, is_reusable)) =
            self.slots.get(slot_usize).and_then(|s| {
                s.entry.as_ref().map(|e| {
                    (
                        e.state,
                        s.index_pos,
                        s.reusable_pos,
                        e.cut.support(),
                        e.cut.hash().digest,
                        e.sticky || e.activations >= 2,
                    )
                })
            })
        else {
            return;
        };
        if old_state == target {
            return;
        }
        self.detach_index(old_state, old_pos);
        if let Some(rpos) = old_rpos {
            self.detach_reusable_dormant(rpos);
        }
        match old_state {
            PoolEntryState::ActiveInLp => {
                self.active_nnz = self.active_nnz.saturating_sub(nnz);
                digest_map_remove(&mut self.active_by_digest, digest, slot_u32);
            }
            PoolEntryState::Dormant => {
                self.dormant_nnz = self.dormant_nnz.saturating_sub(nnz);
            }
        }
        let (new_pos, new_rpos) = match target {
            PoolEntryState::ActiveInLp => {
                let pos = self.active_ids.len();
                self.active_ids.push(slot_u32);
                self.active_nnz = self.active_nnz.saturating_add(nnz);
                self.active_by_digest
                    .entry(digest)
                    .or_default()
                    .push(slot_u32);
                (pos, None)
            }
            PoolEntryState::Dormant => {
                let pos = self.dormant_ids.len();
                self.dormant_ids.push(slot_u32);
                self.dormant_nnz = self.dormant_nnz.saturating_add(nnz);
                let rpos = if is_reusable {
                    let rp = self.reusable_dormant_ids.len();
                    self.reusable_dormant_ids.push(slot_u32);
                    Some(rp)
                } else {
                    None
                };
                (pos, rpos)
            }
        };
        if let Some(slot) = self.slots.get_mut(slot_usize) {
            slot.index_pos = new_pos;
            slot.reusable_pos = new_rpos;
            if let Some(entry) = slot.entry.as_mut() {
                entry.state = target;
            }
        }
    }

    fn bump_generation(&mut self) -> u64 {
        let g = self.next_generation;
        self.next_generation = self.next_generation.saturating_add(1).max(1);
        g
    }
}

fn digest_map_remove(map: &mut BTreeMap<u64, Vec<u32>>, digest: u64, slot_u32: u32) {
    if let Some(bucket) = map.get_mut(&digest) {
        bucket.retain(|&s| s != slot_u32);
        if bucket.is_empty() {
            map.remove(&digest);
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::problem::{column, constraint};
    use milp_core::space::{node, validity};
    use milp_model::kernel::{cut, cut_proof};

    use crate::cuts::pool;

    fn dummy_cut(slot: cut::SeparatorSlot, col: column::Id, upper: i64) -> cut::Cut {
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
        cut::Cut::new(slot, vec![(col, 1)], upper, proof).expect("cut")
    }

    #[test]
    fn accepted_by_slot_tracks_unique_insertions_without_counting_duplicates() {
        let mut cut_pool = pool::CutPool::with_capacity(8);
        let x0 = column::Id::new(0);
        let x1 = column::Id::new(1);

        let first = dummy_cut(cut::SeparatorSlot::Mir, x0, 1);
        let dup = dummy_cut(cut::SeparatorSlot::Mir, x0, 1);
        let flow = dummy_cut(cut::SeparatorSlot::Flow, x1, 2);

        assert!(cut_pool.insert(first).is_some());
        assert!(cut_pool.insert(dup).is_some());
        assert!(cut_pool.insert(flow).is_some());

        let counts = cut_pool.accepted_by_slot();
        assert_eq!(
            counts
                .get(usize::try_from(cut::SeparatorSlot::Mir.bit()).unwrap_or(0))
                .copied(),
            Some(1)
        );
        assert_eq!(
            counts
                .get(usize::try_from(cut::SeparatorSlot::Flow.bit()).unwrap_or(0))
                .copied(),
            Some(1)
        );
        assert_eq!(cut_pool.total_accepted(), 2);
    }

    #[test]
    fn active_and_dormant_indices_stay_consistent_across_lifecycle_transitions() {
        use std::collections::BTreeSet;

        use milp_core::problem::objective;

        let mut cut_pool = pool::CutPool::with_capacity(16);
        let x0 = column::Id::new(0);
        let x1 = column::Id::new(1);

        let r0 = cut_pool
            .insert(dummy_cut(cut::SeparatorSlot::Mir, x0, 1))
            .expect("r0");
        let r1 = cut_pool
            .insert(dummy_cut(cut::SeparatorSlot::Flow, x1, 2))
            .expect("r1");
        let _r2 = cut_pool
            .insert(dummy_cut(cut::SeparatorSlot::Knapsack, x0, 3))
            .expect("r2");
        assert_eq!(cut_pool.len(), 3);
        assert_eq!(cut_pool.active_len(), 0);
        assert_eq!(cut_pool.dormant_len(), 3);
        assert_eq!(cut_pool.active_nnz(), 0);
        assert_eq!(cut_pool.dormant_nnz(), 3);

        cut_pool.mark_active(r0.row_ref);
        cut_pool.mark_active(r1.row_ref);
        assert_eq!(cut_pool.active_len(), 2);
        assert_eq!(cut_pool.dormant_len(), 1);
        assert_eq!(cut_pool.active_nnz(), 2);
        assert_eq!(cut_pool.dormant_nnz(), 1);
        assert_eq!(cut_pool.active_iter().count(), 2);
        assert_eq!(cut_pool.dormant_iter().count(), 1);

        // update_in_place preserves state and updates NNZ + digest cleanly.
        let wider = {
            let proof = cut_proof::CutProof::combined(
                validity::Validity::below(node::NodeId::new(0, 0)),
                cut_proof::CombinedProof::new(
                    Vec::new(),
                    Vec::new(),
                    1,
                    cut_proof::RoundMode::Exact,
                ),
            );
            cut::Cut::new(cut::SeparatorSlot::Flow, vec![(x0, 1), (x1, 2)], 2, proof).expect("w")
        };
        let r1_up = cut_pool.update_in_place(r1.row_ref, wider).expect("up");
        assert!(r1_up.generation > r1.generation);
        assert_eq!(cut_pool.active_len(), 2);
        assert_eq!(cut_pool.active_nnz(), 3);
        assert_eq!(cut_pool.dormant_nnz(), 1);

        cut_pool.mark_dormant(r0.row_ref);
        assert_eq!(cut_pool.active_len(), 1);
        assert_eq!(cut_pool.dormant_len(), 2);
        assert_eq!(cut_pool.active_nnz(), 2);
        assert_eq!(cut_pool.dormant_nnz(), 2);

        // Bounded probe advances rotating cursor across dormant cuts.
        let point = [10.0_f64, 10.0_f64];
        let lin = node::Lineage::root(node::NodeId::new(0, 0));
        let (hits1, ops1) = cut_pool.probe_violated_budgeted(
            &point,
            objective::LevelId::new(0),
            Some(&lin),
            1e-4,
            8,
            1,
        );
        assert!(!hits1.is_empty());
        assert!(ops1 >= 1);

        assert!(cut_pool.remove(r1.row_ref).is_some());
        assert_eq!(cut_pool.active_len(), 0);
        assert_eq!(cut_pool.dormant_len(), 2);
        assert_eq!(cut_pool.total_nnz(), 2);

        let purged_ops = cut_pool.purge_dormant_to_nnz_cap(1, Some(&point), &BTreeSet::new());
        assert!(purged_ops >= 2);
        assert_eq!(cut_pool.total_nnz(), 1);
        assert_eq!(cut_pool.len(), 1);

        // Unselected dormant entries stay excluded from worker sync and accepted-family history
        // until promoted by `insert` or `mark_active`.
        let accepted_before = cut_pool.total_accepted();
        let synced_before = cut_pool
            .valid_stamped_refs(objective::LevelId::new(0), Some(&lin))
            .len();
        let unsel_cut = dummy_cut(cut::SeparatorSlot::Cglp, x1, 5);
        let unsel_ref = cut_pool.insert_dormant(unsel_cut.clone()).expect("unsel");
        assert_eq!(cut_pool.total_accepted(), accepted_before);
        assert_eq!(
            cut_pool
                .valid_stamped_refs(objective::LevelId::new(0), Some(&lin))
                .len(),
            synced_before
        );
        // Unselected dormant entries are skipped by root probes (`None`) but discovered by
        // lineage-scoped subtree probes (`Some(&lin)`).
        let (root_hits_unsel, _) =
            cut_pool.probe_violated_budgeted(&point, objective::LevelId::new(0), None, 1e-4, 8, 64);
        assert!(!root_hits_unsel.contains(&unsel_ref));
        let (tree_hits_unsel, _) = cut_pool.probe_violated_budgeted(
            &point,
            objective::LevelId::new(0),
            Some(&lin),
            1e-4,
            8,
            64,
        );
        assert!(tree_hits_unsel.contains(&unsel_ref));
        let promoted = cut_pool.insert(unsel_cut).expect("promote");
        assert_eq!(promoted, unsel_ref);
        assert_eq!(cut_pool.total_accepted(), accepted_before.saturating_add(1));
        assert_eq!(
            cut_pool
                .valid_stamped_refs(objective::LevelId::new(0), Some(&lin))
                .len(),
            synced_before.saturating_add(1)
        );
    }
}
