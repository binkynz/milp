//! Global valid-inequality storage, aging, generation-stamped LP delta synchronization, and purge.
//!
//! Assigns a monotonically increasing generation identifier to every slot insertion or tightening so
//! worker LP delta and full synchronization detect slot reuse and evicted inequalities cleanly
//! without aliasing active or deactivated rows.

use std::collections::BTreeMap;
use std::sync::Arc;

use milp_core::problem::objective;
use milp_core::row_origin;
use milp_core::space::node as space_node;
use milp_model::kernel::{cut, cut_proof, structure};

pub mod obj;
pub mod select;

use crate::settings;

mod index;
mod sync;

/// Converts a pool slot index into its canonical [`row_origin::RowRef`].
#[must_use]
pub const fn pool_row_ref(slot: u32) -> row_origin::RowRef {
    row_origin::RowRef::Pool(row_origin::PoolRef::new(slot))
}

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
    cut: Arc<cut::Cut>,
    row_ref: row_origin::RowRef,
    generation: u64,
    age: u32,
    sticky: bool,
    activations: u32,
    state: PoolEntryState,
}

impl PoolEntry {
    /// Returns the underlying exact cut with proof witness metadata.
    #[must_use]
    pub fn cut(&self) -> &cut::Cut {
        &self.cut
    }

    /// Returns the pool slot reference identifying this entry while occupied.
    #[must_use]
    pub const fn row_ref(&self) -> row_origin::RowRef {
        self.row_ref
    }

    /// Returns the monotonic generation ID detecting reuse or in-place replacement.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Returns the number of consecutive LP separation passes without active usage.
    #[must_use]
    pub const fn age(&self) -> u32 {
        self.age
    }

    /// Returns `true` when this entry is sticky across routine aging and capacity purges.
    #[must_use]
    pub const fn is_sticky(&self) -> bool {
        self.sticky
    }

    /// Returns the total number of times this cut entered an LP relaxation.
    #[must_use]
    pub const fn activations(&self) -> u32 {
        self.activations
    }

    /// Returns the residency state separating active LP cuts from dormant pool entries.
    #[must_use]
    pub const fn state(&self) -> PoolEntryState {
        self.state
    }

    /// Returns `true` when this entry is sticky or has been activated at least twice.
    #[must_use]
    pub const fn is_reusable(&self) -> bool {
        self.sticky || self.activations >= 2
    }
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

#[derive(Clone, Debug, Default)]
struct ResidencyIndex {
    active_ids: Vec<u32>,
    dormant_ids: Vec<u32>,
    reusable_dormant_ids: Vec<u32>,
    dormant_cursor: usize,
    active_nnz: usize,
    dormant_nnz: usize,
}

#[derive(Clone, Debug, Default)]
struct DigestIndex {
    by_digest: BTreeMap<u64, Vec<u32>>,
    active_by_digest: BTreeMap<u64, Vec<u32>>,
}

#[derive(Clone, Debug)]
struct PoolMeta {
    next_generation: u64,
    capacity: usize,
    active_count: usize,
    accepted_by_slot: [u64; cut::SeparatorSlot::ALL.len()],
}

/// Deterministic cut storage pool supporting bounded capacity, hash deduplication, aging, and
/// generation-safe synchronization.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct CutPool {
    slots: Vec<PoolSlot>,
    free_slots: Vec<u32>,
    residency: ResidencyIndex,
    digests: DigestIndex,
    meta: PoolMeta,
}

impl CutPool {
    /// Creates a new [`CutPool`] bounded by `capacity`.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            slots: Vec::new(),
            free_slots: Vec::new(),
            residency: ResidencyIndex::default(),
            digests: DigestIndex::default(),
            meta: PoolMeta {
                next_generation: 1,
                capacity: capacity.max(1),
                active_count: 0,
                accepted_by_slot: [0; cut::SeparatorSlot::ALL.len()],
            },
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
        self.meta.active_count
    }

    /// Returns the configured maximum slot capacity of this pool.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.meta.capacity
    }

    /// Returns the number of entries currently marked [`PoolEntryState::ActiveInLp`].
    #[must_use]
    pub const fn active_len(&self) -> usize {
        self.residency.active_ids.len()
    }

    /// Returns the number of entries currently marked [`PoolEntryState::Dormant`].
    #[must_use]
    pub const fn dormant_len(&self) -> usize {
        self.residency.dormant_ids.len()
    }

    /// Returns the number of previously activated or sticky [`PoolEntryState::Dormant`] entries.
    #[must_use]
    pub const fn reusable_dormant_len(&self) -> usize {
        self.residency.reusable_dormant_ids.len()
    }

    /// Returns total nonzero coefficients across [`PoolEntryState::ActiveInLp`] entries.
    #[must_use]
    pub const fn active_nnz(&self) -> usize {
        self.residency.active_nnz
    }

    /// Returns total nonzero coefficients across [`PoolEntryState::Dormant`] entries.
    #[must_use]
    pub const fn dormant_nnz(&self) -> usize {
        self.residency.dormant_nnz
    }

    /// Returns total nonzero coefficients across all live pool entries.
    #[must_use]
    pub const fn total_nnz(&self) -> usize {
        self.residency
            .active_nnz
            .saturating_add(self.residency.dormant_nnz)
    }

    /// Returns `true` when the pool contains no inequalities.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.meta.active_count == 0
    }

    /// Evicts all live entries while preserving configured pool capacity and slot generations.
    pub fn clear(&mut self) {
        if self.meta.active_count == 0 {
            self.residency.dormant_cursor = 0;
            return;
        }
        let live_refs: Vec<row_origin::RowRef> = self.iter().map(|entry| entry.row_ref).collect();
        for rref in live_refs {
            let _ = self.remove(rref);
        }
        self.residency.dormant_cursor = 0;
    }

    /// Returns the next monotonic generation identifier that will be issued.
    #[must_use]
    pub const fn current_generation(&self) -> u64 {
        self.meta.next_generation
    }

    /// Returns cumulative counts of unique cuts accepted into the pool per separator slot.
    #[must_use]
    pub const fn accepted_by_slot(&self) -> &[u64; cut::SeparatorSlot::ALL.len()] {
        &self.meta.accepted_by_slot
    }

    /// Returns cumulative count of unique cuts accepted into the pool across all families.
    #[must_use]
    pub fn total_accepted(&self) -> u64 {
        self.meta.accepted_by_slot.iter().copied().sum()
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
        if let Some(bucket) = self.digests.by_digest.get(&digest) {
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
                        if let Some(cell) = self.meta.accepted_by_slot.get_mut(cut_slot_idx) {
                            *cell = cell.saturating_add(1);
                        }
                    }
                    return Some(stamped);
                }
            }
        }

        if self.meta.active_count >= self.meta.capacity {
            let _ = self.purge_oldest(1);
            if self.meta.active_count >= self.meta.capacity {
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
        let row_ref = pool_row_ref(slot_u32);
        let cut_nnz = new_cut.support();
        if mode == InsertAcceptanceMode::Accepted {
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
            slot_ref.entry = Some(PoolEntry {
                cut: Arc::new(new_cut),
                row_ref,
                generation: slot_gen,
                age: 0,
                sticky: false,
                activations: 1,
                state: PoolEntryState::Dormant,
            });
        }
        self.digests
            .by_digest
            .entry(digest)
            .or_default()
            .push(slot_u32);
        self.meta.active_count = self.meta.active_count.saturating_add(1);
        self.residency.dormant_nnz = self.residency.dormant_nnz.saturating_add(cut_nnz);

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
            entry.cut = Arc::new(updated);
            entry.generation = new_gen;
            entry.age = 0;
            slot.generation = new_gen;
        }
        match state {
            PoolEntryState::ActiveInLp => {
                self.residency.active_nnz = self
                    .residency
                    .active_nnz
                    .saturating_sub(old_nnz)
                    .saturating_add(new_nnz);
            }
            PoolEntryState::Dormant => {
                self.residency.dormant_nnz = self
                    .residency
                    .dormant_nnz
                    .saturating_sub(old_nnz)
                    .saturating_add(new_nnz);
            }
        }
        index::digest_map_remove(&mut self.digests.by_digest, old_digest, slot_u32);
        self.digests
            .by_digest
            .entry(new_digest)
            .or_default()
            .push(slot_u32);
        if state == PoolEntryState::ActiveInLp {
            index::digest_map_remove(&mut self.digests.active_by_digest, old_digest, slot_u32);
            self.digests
                .active_by_digest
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
                self.residency.active_nnz = self.residency.active_nnz.saturating_sub(nnz);
            }
            PoolEntryState::Dormant => {
                self.residency.dormant_nnz = self.residency.dormant_nnz.saturating_sub(nnz);
            }
        }
        let digest = entry.cut.hash().digest;
        index::digest_map_remove(&mut self.digests.by_digest, digest, slot_u32);
        if entry.state == PoolEntryState::ActiveInLp {
            index::digest_map_remove(&mut self.digests.active_by_digest, digest, slot_u32);
        }
        self.free_slots.push(slot_u32);
        self.meta.active_count = self.meta.active_count.saturating_sub(1);

        Some(Arc::unwrap_or_clone(entry.cut))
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
        self.residency.active_ids.iter().filter_map(|&slot_u32| {
            let idx = usize::try_from(slot_u32).ok()?;
            self.slots.get(idx).and_then(|s| s.entry.as_ref())
        })
    }

    /// Iterates live entries currently marked [`PoolEntryState::Dormant`].
    pub fn dormant_iter(&self) -> impl Iterator<Item = &PoolEntry> + '_ {
        self.residency.dormant_ids.iter().filter_map(|&slot_u32| {
            let idx = usize::try_from(slot_u32).ok()?;
            self.slots.get(idx).and_then(|s| s.entry.as_ref())
        })
    }

    /// Iterates live entries matching `digest` in `O(bucket_len)` without scanning the full pool.
    pub fn entries_with_digest(&self, digest: u64) -> impl Iterator<Item = &PoolEntry> + '_ {
        self.digests
            .by_digest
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
        self.digests
            .active_by_digest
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
    fn bump_generation(&mut self) -> u64 {
        let g = self.meta.next_generation;
        self.meta.next_generation = self.meta.next_generation.saturating_add(1).max(1);
        g
    }
}

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::problem::{column, constraint};
    use milp_core::space::{node, validity};
    use milp_model::kernel::{cut, cut_proof};

    use crate::pool;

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
