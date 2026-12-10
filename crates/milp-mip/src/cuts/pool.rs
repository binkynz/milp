//! Global valid-inequality storage, aging, generation-stamped LP delta synchronization, and purge.
//!
//! Assigns a monotonically increasing generation identifier to every slot insertion or tightening so
//! worker LP delta and full synchronization detect slot reuse and evicted inequalities cleanly
//! without aliasing active or deactivated rows.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::problem::objective;
use milp_core::space::node as space_node;
use milp_core::{domain, row_origin};

use crate::cuts::{cut, exact, settings};
use crate::kernel::structure;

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
}

#[derive(Clone, Debug)]
struct PoolSlot {
    entry: Option<PoolEntry>,
    generation: u64,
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
    by_digest: BTreeMap<u64, Vec<u32>>,
    next_generation: u64,
    capacity: usize,
    active_count: usize,
    accepted_by_slot: [u64; cut::SeparatorSlot::ALL.len()],
}

impl CutPool {
    /// Creates a new [`CutPool`] bounded by `capacity`.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            slots: Vec::new(),
            free_slots: Vec::new(),
            by_digest: BTreeMap::new(),
            next_generation: 1,
            capacity: capacity.max(1),
            active_count: 0,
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
    /// generation counter. Returns `None` if an identical active cut already exists or pool capacity
    /// is exhausted after purging aged entries.
    pub fn insert(&mut self, new_cut: cut::Cut) -> Option<StampedRowRef> {
        let digest = new_cut.hash().digest;
        if let Some(bucket) = self.by_digest.get(&digest) {
            for &slot_idx in bucket {
                if let Some(slot) = self
                    .slots
                    .get(usize::try_from(slot_idx).unwrap_or(usize::MAX))
                    && let Some(entry) = &slot.entry
                    && entry.cut.terms() == new_cut.terms()
                    && entry.cut.upper() == new_cut.upper()
                    && entry.cut.validity() == new_cut.validity()
                {
                    return Some(StampedRowRef::new(entry.row_ref, entry.generation));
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
            });
            next
        };
        let slot_usize = usize::try_from(slot_u32).ok()?;
        let row_ref = exact::pool_row_ref(slot_u32);
        let cut_slot_idx = usize::try_from(new_cut.slot().bit()).unwrap_or(usize::MAX);
        if let Some(cell) = self.accepted_by_slot.get_mut(cut_slot_idx) {
            *cell = cell.saturating_add(1);
        }
        {
            let slot_ref = self.slots.get_mut(slot_usize)?;
            slot_ref.generation = slot_gen;
            slot_ref.entry = Some(PoolEntry {
                cut: new_cut,
                row_ref,
                generation: slot_gen,
                age: 0,
                sticky: false,
                activations: 1,
            });
        }
        self.by_digest.entry(digest).or_default().push(slot_u32);
        self.active_count = self.active_count.saturating_add(1);

        Some(StampedRowRef::new(row_ref, slot_gen))
    }

    /// Replaces or tightens an existing pool slot in place, bumping its monotonic generation so
    /// cached worker copies detect the updated inequality cleanly.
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
        let old_digest;
        {
            let slot = self.slots.get_mut(slot_usize)?;
            let entry = slot.entry.as_mut()?;
            old_digest = entry.cut.hash().digest;
            entry.cut = updated;
            entry.generation = new_gen;
            entry.age = 0;
            slot.generation = new_gen;
        }
        if let Some(bucket) = self.by_digest.get_mut(&old_digest) {
            bucket.retain(|&s| s != slot_u32);
        }
        if let Some(entry) = self.entry(row_ref) {
            self.by_digest
                .entry(entry.cut.hash().digest)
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
        let slot = self.slots.get_mut(slot_usize)?;
        let entry = slot.entry.take()?;
        let digest = entry.cut.hash().digest;
        if let Some(bucket) = self.by_digest.get_mut(&digest) {
            bucket.retain(|&s| s != slot_u32);
            if bucket.is_empty() {
                self.by_digest.remove(&digest);
            }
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

    /// Returns the stored [`cut::CutProof`] for `row_ref`, if still live in the pool.
    #[must_use]
    pub fn proof(&self, row_ref: row_origin::RowRef) -> Option<&cut::CutProof> {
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

    /// Collects all live [`StampedRowRef`] handles currently valid at `(level, lineage)`.
    #[must_use]
    pub fn valid_stamped_refs(
        &self,
        level: objective::LevelId,
        lineage: Option<&space_node::Lineage>,
    ) -> Vec<StampedRowRef> {
        self.iter()
            .filter(|e| structure::is_valid_at(e.cut.validity(), level, lineage))
            .map(|e| StampedRowRef::new(e.row_ref, e.generation))
            .collect()
    }

    /// Ages non-sticky cuts and purges entries whose age exceeds `max_age` or that fail `pred`.
    pub fn age_and_purge<F>(&mut self, max_age: u32, mut retain_extra: F) -> usize
    where
        F: FnMut(&PoolEntry) -> bool,
    {
        let mut to_remove = Vec::new();
        for slot in &mut self.slots {
            if let Some(entry) = &mut slot.entry {
                if !entry.sticky {
                    entry.age = entry.age.saturating_add(1);
                }
                if (!entry.sticky && entry.age > max_age) || !retain_extra(entry) {
                    to_remove.push(entry.row_ref);
                }
            }
        }
        let mut removed = 0_usize;
        for row_ref in to_remove {
            if self.remove(row_ref).is_some() {
                removed = removed.saturating_add(1);
            }
        }

        removed
    }

    /// Drops up to `target` oldest non-sticky cuts deterministically when capacity is full.
    pub fn purge_oldest(&mut self, target: usize) -> usize {
        let mut victims: Vec<(bool, u32, row_origin::RowRef)> = self
            .iter()
            .map(|e| (e.sticky, u32::MAX.saturating_sub(e.age), e.row_ref))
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

    /// Marks `row_ref` as freshly active inside a relaxation solve (`age = 0`).
    pub fn mark_active(&mut self, row_ref: row_origin::RowRef) {
        if let row_origin::RowRef::Pool(pool_ref) = row_ref
            && let Ok(idx) = usize::try_from(pool_ref.get())
            && let Some(Some(entry)) = self.slots.get_mut(idx).map(|s| s.entry.as_mut())
        {
            entry.age = 0;
            entry.activations = entry.activations.saturating_add(1);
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

    fn bump_generation(&mut self) -> u64 {
        let g = self.next_generation;
        self.next_generation = self.next_generation.saturating_add(1).max(1);
        g
    }
}

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::problem::{column, constraint};
    use milp_core::space::{node, validity};

    use crate::cuts::{cut, pool};

    fn dummy_cut(slot: cut::SeparatorSlot, col: column::Id, upper: i64) -> cut::Cut {
        let proof = cut::CutProof::combined(
            validity::Validity::below(node::NodeId::new(0, 0)),
            cut::CombinedProof::new(
                vec![(
                    cut::RowPremise::problem(constraint::Id::new(0), domain::Side::Upper, 1, 1),
                    1,
                )],
                Vec::new(),
                1,
                cut::RoundMode::Exact,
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
}
