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
mod mutate;
mod probe;
mod sync;

/// Converts a pool slot index into its canonical [`row_origin::RowRef`].
#[must_use]
pub const fn pool_row_ref(slot: u32) -> row_origin::RowRef {
    row_origin::RowRef::Pool(row_origin::PoolRef::new(slot))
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

/// Outcome of [`CutPool::insert_tracked`], telling a new entry from an already pooled one.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Inserted {
    /// The cut was not pooled and now occupies its own entry.
    New(row_origin::StampedPoolRef),
    /// An identical cut was already pooled; its age is reset.
    Existing(row_origin::StampedPoolRef),
}

impl Inserted {
    /// Returns the live reference of the pooled cut.
    #[must_use]
    pub const fn stamped(self) -> row_origin::StampedPoolRef {
        match self {
            Self::New(stamped) | Self::Existing(stamped) => stamped,
        }
    }
}

/// Worker LP cut tracking record holding generation and activation state.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkerCutRecord {
    /// Generation-stamped pool reference active or deactivated inside the worker LP.
    pub stamped: row_origin::StampedPoolRef,
    /// Whether this cut row is currently deactivated (`true`) rather than active in the LP.
    pub deactivated: bool,
}

impl WorkerCutRecord {
    /// Creates an active [`WorkerCutRecord`].
    #[must_use]
    pub const fn active(stamped: row_origin::StampedPoolRef) -> Self {
        Self {
            stamped,
            deactivated: false,
        }
    }

    /// Creates a deactivated [`WorkerCutRecord`].
    #[must_use]
    pub const fn inactive(stamped: row_origin::StampedPoolRef) -> Self {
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
    pub forgotten: Vec<row_origin::StampedPoolRef>,
    /// Cuts missing or needing re-insertion at the current generation.
    pub added: Vec<row_origin::StampedPoolRef>,
    /// True if a generation mismatch occurred against previously deactivated or active rows.
    pub generation_mismatch_detected: bool,
}

#[derive(Clone, Debug, Default)]
struct ResidencyIndex {
    active_ids: Vec<u32>,
    dormant_ids: Vec<u32>,
    reusable_dormant_ids: Vec<u32>,
    probe_cursors: probe::ProbeCursors,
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

    /// Returns the live [`row_origin::StampedPoolRef`] for `row_ref`, if present.
    #[must_use]
    pub fn stamped(&self, row_ref: row_origin::RowRef) -> Option<row_origin::StampedPoolRef> {
        self.entry(row_ref)
            .map(|e| row_origin::StampedPoolRef::new(e.row_ref, e.generation))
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

    /// Collects live [`row_origin::StampedPoolRef`] handles currently valid at `(level, lineage)`,
    /// excluding unselected dormant cuts that have never entered an LP relaxation.
    #[must_use]
    pub fn valid_stamped_refs(
        &self,
        level: objective::LevelId,
        lineage: Option<&space_node::Lineage>,
    ) -> Vec<row_origin::StampedPoolRef> {
        let mut out = Vec::new();
        self.valid_stamped_refs_into(level, lineage, &mut out);
        out
    }

    /// Fills `out` with [`Self::valid_stamped_refs`], replacing its contents.
    pub fn valid_stamped_refs_into(
        &self,
        level: objective::LevelId,
        lineage: Option<&space_node::Lineage>,
        out: &mut Vec<row_origin::StampedPoolRef>,
    ) {
        out.clear();
        out.extend(
            self.slots
                .iter()
                .filter(|slot| slot.acceptance == InsertAcceptanceMode::Accepted)
                .filter_map(|slot| slot.entry.as_ref())
                .filter(|e| structure::is_valid_at(e.cut.validity(), level, lineage))
                .map(|e| row_origin::StampedPoolRef::new(e.row_ref, e.generation)),
        );
    }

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
            validity::ValidityGuard::from_authorized(
                validity::Validity::below(node::NodeId::new(0, 0)),
                false,
            ),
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
    fn a_duplicate_refreshes_only_the_entry_it_matches() {
        let x0 = column::Id::new(0);
        let make = |upper| dummy_cut(cut::SeparatorSlot::Mir, x0, upper);
        let mut cut_pool = pool::CutPool::with_capacity(8);
        let first = cut_pool.insert_tracked(make(1)).expect("first");
        let other = cut_pool.insert_tracked(make(2)).expect("other");
        assert!(matches!(first, pool::Inserted::New(_)));
        assert_eq!(cut_pool.age_and_purge(100, |_| true), 0);
        let age_of = |cut_pool: &pool::CutPool, inserted: pool::Inserted| {
            let row_ref = inserted.stamped().row_ref;
            cut_pool.entry(row_ref).map(pool::PoolEntry::age)
        };
        assert_eq!(age_of(&cut_pool, first), Some(1));

        let again = cut_pool.insert_tracked(make(1)).expect("again");
        assert_eq!(again, pool::Inserted::Existing(first.stamped()));
        assert_eq!(cut_pool.len(), 2);
        assert_eq!(age_of(&cut_pool, first), Some(0));
        assert_eq!(age_of(&cut_pool, other), Some(1));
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
                validity::ValidityGuard::from_authorized(
                    validity::Validity::below(node::NodeId::new(0, 0)),
                    false,
                ),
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

    #[test]
    fn clear_resets_all_indices_preserves_generations_and_exact_free_slot_order() {
        use milp_core::problem::objective;

        let mut cut_pool = pool::CutPool::with_capacity(8);
        // Clearing an already-empty pool is a no-op and resets the probe cursors.
        cut_pool.clear();
        assert!(cut_pool.is_empty());
        assert_eq!(cut_pool.total_nnz(), 0);
        assert_eq!(cut_pool.current_generation(), 1);

        let x0 = column::Id::new(0);
        let x1 = column::Id::new(1);
        let x2 = column::Id::new(2);
        let r0 = cut_pool
            .insert(dummy_cut(cut::SeparatorSlot::Mir, x0, 1))
            .expect("r0");
        let r1 = cut_pool
            .insert(dummy_cut(cut::SeparatorSlot::Flow, x1, 2))
            .expect("r1");
        let r2 = cut_pool
            .insert(dummy_cut(cut::SeparatorSlot::Knapsack, x2, 3))
            .expect("r2");
        let r3 = cut_pool
            .insert(dummy_cut(cut::SeparatorSlot::Clique, x0, 4))
            .expect("r3");
        // Make r0 active, r1 reusable-dormant (activated then marked dormant), r2 removed (in
        // free_slots before clear), and r3 plain dormant.
        cut_pool.mark_active(r0.row_ref);
        cut_pool.mark_active(r1.row_ref);
        cut_pool.mark_dormant(r1.row_ref);
        cut_pool.mark_sticky(r1.row_ref);
        let r1_digest = cut_pool.entry(r1.row_ref).expect("r1").cut().hash().digest;
        let r0_digest = cut_pool.entry(r0.row_ref).expect("r0").cut().hash().digest;
        assert!(cut_pool.remove(r2.row_ref).is_some());
        let _ = cut_pool.probe_violated_budgeted(
            &[10.0, 10.0, 10.0],
            objective::LevelId::new(0),
            None,
            1e-4,
            4,
            1,
        );
        let gen_before_clear = cut_pool.current_generation();
        assert_eq!(cut_pool.len(), 3);
        assert_eq!(cut_pool.active_len(), 1);
        assert_eq!(cut_pool.dormant_len(), 2);
        assert_eq!(cut_pool.reusable_dormant_len(), 1);
        assert_eq!(cut_pool.total_nnz(), 3);

        // Snapshot expected LIFO free_slots order: pre-existing [slot 2] + cleared live slots in
        // ascending order [slot 0, slot 1, slot 3], popped LIFO => [3, 1, 0, 2].
        cut_pool.clear();
        assert!(cut_pool.is_empty());
        assert_eq!(cut_pool.len(), 0);
        assert_eq!(cut_pool.active_len(), 0);
        assert_eq!(cut_pool.dormant_len(), 0);
        assert_eq!(cut_pool.reusable_dormant_len(), 0);
        assert_eq!(cut_pool.active_nnz(), 0);
        assert_eq!(cut_pool.dormant_nnz(), 0);
        assert_eq!(cut_pool.total_nnz(), 0);
        assert_eq!(
            cut_pool.residency.probe_cursors,
            super::probe::ProbeCursors::default()
        );
        assert!(cut_pool.digests.by_digest.is_empty());
        assert!(cut_pool.digests.active_by_digest.is_empty());
        assert_eq!(cut_pool.entries_with_digest(r0_digest).count(), 0);
        assert_eq!(cut_pool.entries_with_digest(r1_digest).count(), 0);
        assert_eq!(cut_pool.active_entries_with_digest(r0_digest).count(), 0);
        assert_eq!(cut_pool.current_generation(), gen_before_clear);
        assert_eq!(cut_pool.capacity(), 8);
        assert!(cut_pool.entry(r0.row_ref).is_none());
        assert!(cut_pool.entry(r1.row_ref).is_none());
        assert!(cut_pool.entry(r3.row_ref).is_none());
        assert_eq!(cut_pool.slots.len(), 4);
        assert!(cut_pool.slots.iter().all(|s| s.reusable_pos.is_none()));

        let reused_order: Vec<_> = [
            dummy_cut(cut::SeparatorSlot::Mir, x0, 10),
            dummy_cut(cut::SeparatorSlot::Mir, x0, 11),
            dummy_cut(cut::SeparatorSlot::Mir, x0, 12),
            dummy_cut(cut::SeparatorSlot::Mir, x0, 13),
        ]
        .into_iter()
        .map(|c| cut_pool.insert(c).expect("reused insert"))
        .collect();
        let expected_refs = [r3.row_ref, r1.row_ref, r0.row_ref, r2.row_ref];
        let actual_refs: Vec<_> = reused_order.iter().map(|s| s.row_ref).collect();
        assert_eq!(actual_refs, expected_refs);
        assert!(
            reused_order
                .iter()
                .all(|s| s.generation >= gen_before_clear)
        );
    }

    #[test]
    fn purge_oldest_handles_zero_single_and_multi_with_sticky_dormant_and_tie_breaking() {
        let x0 = column::Id::new(0);
        let x1 = column::Id::new(1);
        let x2 = column::Id::new(2);

        let build_pool = || {
            let mut p = pool::CutPool::with_capacity(8);
            // Slot 0: sticky dormant aged twice (must never be evicted).
            let s0 = p
                .insert(dummy_cut(cut::SeparatorSlot::Mir, x0, 1))
                .expect("s0");
            p.mark_sticky(s0.row_ref);
            // Slot 1: active aged twice (dormant must be evicted before active).
            let s1 = p
                .insert(dummy_cut(cut::SeparatorSlot::Flow, x1, 2))
                .expect("s1");
            p.mark_active(s1.row_ref);
            assert_eq!(p.age_and_purge(100, |_| true), 0);
            // Slot 2: dormant aged once (ties with slot 3; lower RowRef evicted first).
            let s2 = p
                .insert(dummy_cut(cut::SeparatorSlot::Knapsack, x2, 3))
                .expect("s2");
            // Slot 3: dormant aged once (ties with slot 2; higher RowRef).
            let s3 = p
                .insert(dummy_cut(cut::SeparatorSlot::Clique, x0, 4))
                .expect("s3");
            assert_eq!(p.age_and_purge(100, |_| true), 0);
            // Slot 4: fresh dormant age 0.
            let s4 = p
                .insert(dummy_cut(cut::SeparatorSlot::ZeroHalf, x1, 5))
                .expect("s4");
            (p, [s0, s1, s2, s3, s4])
        };

        // target == 0 removes nothing.
        let (mut p0, _) = build_pool();
        assert_eq!(p0.purge_oldest(0), 0);
        assert_eq!(p0.len(), 5);

        // target == 1 fast path must match target == 2's first victim across sticky exclusion,
        // dormant-before-active, age ordering, and RowRef tie-breaking.
        let (mut p1, [s0, s1, s2, s3, s4]) = build_pool();
        assert_eq!(p1.purge_oldest(1), 1);
        assert!(p1.entry(s2.row_ref).is_none(), "oldest lowest-slot dormant");
        assert!(p1.entry(s0.row_ref).is_some(), "sticky kept");
        assert!(p1.entry(s1.row_ref).is_some(), "active kept over dormant");
        assert!(p1.entry(s3.row_ref).is_some(), "higher RowRef tie kept");
        assert!(p1.entry(s4.row_ref).is_some(), "younger dormant kept");

        // Next target == 1 evicts s3, then s4, then active s1, never sticky s0.
        assert_eq!(p1.purge_oldest(1), 1);
        assert!(p1.entry(s3.row_ref).is_none());
        assert_eq!(p1.purge_oldest(1), 1);
        assert!(p1.entry(s4.row_ref).is_none());
        assert_eq!(p1.purge_oldest(1), 1);
        assert!(p1.entry(s1.row_ref).is_none());
        assert_eq!(p1.purge_oldest(1), 0);
        assert!(p1.entry(s0.row_ref).is_some());

        // Multi-target purge follows exact same order.
        let (mut p2, [m0, m1, m2, m3, m4]) = build_pool();
        assert_eq!(p2.purge_oldest(2), 2);
        assert!(p2.entry(m2.row_ref).is_none());
        assert!(p2.entry(m3.row_ref).is_none());
        assert!(p2.entry(m0.row_ref).is_some());
        assert!(p2.entry(m1.row_ref).is_some());
        assert!(p2.entry(m4.row_ref).is_some());
    }

    #[test]
    fn insert_protecting_respects_protected_sticky_and_displaces_unprotected_active() {
        use std::collections::BTreeSet;

        let x0 = column::Id::new(0);
        let x1 = column::Id::new(1);
        let x2 = column::Id::new(2);

        // (a) Every slot protected: returns None cleanly without mutating pool state.
        let mut full_prot = pool::CutPool::with_capacity(3);
        let a0 = full_prot
            .insert(dummy_cut(cut::SeparatorSlot::Mir, x0, 1))
            .expect("a0");
        let a1 = full_prot
            .insert(dummy_cut(cut::SeparatorSlot::Flow, x1, 2))
            .expect("a1");
        let a2 = full_prot
            .insert(dummy_cut(cut::SeparatorSlot::Knapsack, x2, 3))
            .expect("a2");
        let all_prot: BTreeSet<_> = [a0.row_ref, a1.row_ref, a2.row_ref].into_iter().collect();
        let gen_before = full_prot.current_generation();
        let accepted_before = full_prot.total_accepted();
        assert_eq!(
            full_prot.insert_protecting(dummy_cut(cut::SeparatorSlot::Clique, x0, 4), &all_prot),
            None
        );
        assert_eq!(full_prot.len(), 3);
        assert_eq!(full_prot.current_generation(), gen_before);
        assert_eq!(full_prot.total_accepted(), accepted_before);
        for sref in [a0, a1, a2] {
            let entry = full_prot.entry(sref.row_ref).expect("protected slot live");
            assert_eq!(entry.generation(), sref.generation);
            assert_eq!(entry.age(), 0);
            assert_eq!(entry.state(), pool::PoolEntryState::Dormant);
        }

        // (b) Mix of sticky, protected dormant, unprotected dormant, and unprotected active slots.
        let mut p = pool::CutPool::with_capacity(4);
        let s0 = p
            .insert(dummy_cut(cut::SeparatorSlot::Mir, x0, 1))
            .expect("s0");
        p.mark_sticky(s0.row_ref);
        let s1 = p
            .insert(dummy_cut(cut::SeparatorSlot::Flow, x1, 2))
            .expect("s1");
        let s3 = p
            .insert(dummy_cut(cut::SeparatorSlot::Clique, x0, 4))
            .expect("s3");
        p.mark_active(s3.row_ref);
        assert_eq!(p.age_and_purge(100, |_| true), 0);
        let s2 = p
            .insert(dummy_cut(cut::SeparatorSlot::Knapsack, x2, 3))
            .expect("s2");

        let mut protected = BTreeSet::from([s1.row_ref]);
        let new_a = p
            .insert_protecting(dummy_cut(cut::SeparatorSlot::ZeroHalf, x1, 5), &protected)
            .expect("evicts unprotected dormant s2");
        assert_eq!(new_a.row_ref, s2.row_ref);
        assert!(new_a.generation > s2.generation);
        assert_eq!(
            p.entry(s0.row_ref).map(|e| e.generation()),
            Some(s0.generation)
        );
        assert_eq!(
            p.entry(s1.row_ref).map(|e| e.generation()),
            Some(s1.generation)
        );
        assert_eq!(
            p.entry(s3.row_ref).map(|e| e.generation()),
            Some(s3.generation)
        );
        assert_eq!(
            p.entry(s3.row_ref).map(|e| e.state()),
            Some(pool::PoolEntryState::ActiveInLp)
        );

        // (c) With all dormant non-sticky entries protected, capacity pressure displaces the
        // unprotected ActiveInLp slot even though it is active.
        protected.insert(new_a.row_ref);
        let new_b = p
            .insert_protecting(dummy_cut(cut::SeparatorSlot::Mir, x2, 6), &protected)
            .expect("displaces unprotected active s3");
        assert_eq!(new_b.row_ref, s3.row_ref);
        assert!(new_b.generation > s3.generation);
        assert_eq!(
            p.entry(s0.row_ref).map(|e| e.generation()),
            Some(s0.generation)
        );
        assert_eq!(
            p.entry(s1.row_ref).map(|e| e.generation()),
            Some(s1.generation)
        );
        assert_eq!(
            p.entry(new_a.row_ref).map(|e| e.generation()),
            Some(new_a.generation)
        );

        // Once only sticky s0 remains unprotected, insert_protecting returns None without mutation.
        protected.insert(new_b.row_ref);
        let gen_after = p.current_generation();
        let accepted_after = p.total_accepted();
        assert_eq!(
            p.insert_protecting(dummy_cut(cut::SeparatorSlot::Flow, x0, 7), &protected),
            None
        );
        assert_eq!(p.len(), 4);
        assert_eq!(p.current_generation(), gen_after);
        assert_eq!(p.total_accepted(), accepted_after);
        assert_eq!(
            p.entry(s0.row_ref).map(|e| e.generation()),
            Some(s0.generation)
        );
    }
}
