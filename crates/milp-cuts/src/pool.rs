//! Persistent cutting-plane pool with `Validity`-scoped filtering, orthogonality selection,
//! deterministic aging/eviction, and eviction-safe proof archiving.
//!
//! # References
//!
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.
//! - F. Wesselmann, U. H. Suhl (2012). Implementing cutting plane management and selection
//!   techniques. Technical report, University of Paderborn. Optimization Online 2012/12/3714.

pub(crate) mod purge;
pub(crate) mod selection;
mod storage;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use milp_core::model::{level as model_level, problem};
use milp_core::row_origin;
use milp_core::space::{node as space_node, validity};
use milp_lp::node::{self as lp_node, view as lp_view};

use crate::{cut, settings};

/// Policy controlling whether [`CutPool`] retains [`cut::CutProof`] values after record eviction.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ProofRetention {
    /// Move evicted cut proofs into the archive so certified proofs remain resolvable after
    /// capacity eviction or level drops.
    #[default]
    ArchiveOnEvict,
    /// Retain proofs only inside live pool and local records, freeing evicted proofs immediately.
    LiveOnly,
}

/// Lifecycle state of a pooled cutting plane inside [`CutPool`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CutLife {
    /// Selected and active inside the node LP relaxation.
    ActiveInLp,
    /// Active in the LP but strictly dominated by a tighter parallel cut.
    Dominated,
    /// Permanently retained active cut (never deactivated by aging).
    Sticky,
    /// Refused by the LP engine when appending.
    Refused,
    /// Deactivated from the LP and parked in the pool for potential re-offering.
    Pooled,
    /// Retired from re-offering after exceeding pool-age or purge bounds.
    Retired,
    /// Evicted from active/pooled cut storage (derivation proof remains archived).
    Evicted,
}

impl CutLife {
    /// Returns `true` if this cut currently resides as an active row in the LP.
    #[must_use]
    pub const fn is_active_in_lp(self) -> bool {
        matches!(self, Self::ActiveInLp | Self::Dominated | Self::Sticky)
    }

    /// Returns `true` if this cut is eligible for re-offering when violated.
    #[must_use]
    pub const fn is_pooled_or_parked(self) -> bool {
        matches!(self, Self::Pooled)
    }
}

/// Whether an appended cut may be aged out of the LP or must remain sticky.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum StickyMode {
    /// Cut may be deactivated when slack or dominated.
    #[default]
    Freeable,
    /// Cut remains permanently active while valid.
    Sticky,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScanStatus {
    Violated,
    Satisfied,
}

/// One live record stored inside [`CutPool`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PoolRecord {
    cut: cut::Cut,
    divisor: i64,
    dir_hash: u64,
    life: CutLife,
    lp_age: settings::Age,
    pool_age: settings::Age,
    round_added: u64,
}

impl PoolRecord {
    /// Returns the stored validated [`cut::Cut`].
    #[must_use]
    pub const fn cut(&self) -> &cut::Cut {
        &self.cut
    }

    /// Returns the current [`CutLife`] state.
    #[must_use]
    pub const fn life(&self) -> CutLife {
        self.life
    }

    /// Returns the consecutive-basic LP age counter.
    #[must_use]
    pub const fn lp_age(&self) -> settings::Age {
        self.lp_age
    }

    /// Returns the pool scan age counter.
    #[must_use]
    pub const fn pool_age(&self) -> settings::Age {
        self.pool_age
    }

    /// Returns the round index when this cut entered the pool.
    #[must_use]
    pub const fn round_added(&self) -> u64 {
        self.round_added
    }

    pub(crate) fn set_life(&mut self, life: CutLife) {
        self.life = life;
    }

    pub(crate) fn set_lp_age(&mut self, age: settings::Age) {
        self.lp_age = age;
    }

    pub(crate) fn set_pool_age(&mut self, age: settings::Age) {
        self.pool_age = age;
    }

    pub(crate) fn replace_tightened(
        &mut self,
        cut: cut::Cut,
        divisor: i64,
        dir_hash: u64,
        life: CutLife,
        round_added: u64,
    ) {
        self.cut = cut;
        self.divisor = divisor;
        self.dir_hash = dir_hash;
        self.life = life;
        self.lp_age = settings::Age::default();
        self.pool_age = settings::Age::default();
        self.round_added = round_added;
    }
}

/// Cumulative counters tracked by [`CutPool`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PoolCounts {
    /// Total fresh cuts committed to the global pool or local store.
    pub committed: u64,
    /// Total cuts accepted by the LP engine.
    pub appended: u64,
    /// Total cuts refused by the LP engine.
    pub refused: u64,
    /// Total candidate cuts dropped as duplicates or dominated.
    pub deduplicated: u64,
    /// Total candidate cuts filtered by orthogonality / parallelism.
    pub filtered_parallel: u64,
    /// Total parked/pooled cuts re-offered to the LP.
    pub reoffered: u64,
    /// Total cuts deactivated due to LP aging or dominance.
    pub parked: u64,
    /// Total cuts evicted from active/pooled storage (proofs preserved).
    pub evicted: u64,
}

impl PoolCounts {
    /// Creates zeroed [`PoolCounts`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            committed: 0,
            appended: 0,
            refused: 0,
            deduplicated: 0,
            filtered_parallel: 0,
            reoffered: 0,
            parked: 0,
            evicted: 0,
        }
    }
}

/// Lifecycle state recorded for one inherited base slot inside a worker [`CutPool`] overlay.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BaseSlotOverride {
    /// Inherited coordinator pool slot index.
    pub slot: row_origin::PoolRef,
    /// Updated lifecycle state observed in the worker overlay.
    pub life: CutLife,
    /// LP age counter recorded in the worker overlay.
    pub lp_age: settings::Age,
    /// Pool age counter recorded in the worker overlay.
    pub pool_age: settings::Age,
    /// Whether the worker evicted this slot from overlay live storage.
    pub evicted: bool,
}

/// Canonical sorted delta of inherited base slot lifecycle transitions from a worker [`CutPool`]
/// overlay.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct PoolDelta {
    /// Inherited slot overrides ordered strictly by canonical [`row_origin::PoolRef`].
    pub overrides: Vec<BaseSlotOverride>,
}

impl PoolDelta {
    /// Creates an empty [`PoolDelta`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            overrides: Vec::new(),
        }
    }

    /// Returns `true` when no inherited base slots were modified.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.overrides.is_empty()
    }
}

/// Summary returned by [`CutPool::merge_overlay_deltas`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct OverlayMergeOutcome {
    /// `true` when at least one pool slot crossed between LP-active and inactive/evicted state.
    pub active_set_changed: bool,
    /// `true` when any pool slot metadata (ages, lifecycle, or eviction) changed on the coordinator.
    pub metadata_changed: bool,
}

/// Immutable problem, LP point, and validity scope inputs for [`SelectionRequest`].
#[non_exhaustive]
pub struct SelectionTarget<'a> {
    /// Immutable MIP problem definition.
    pub problem: &'a problem::MipProblem,
    /// Active exact/steering column bound sides.
    pub bound_sides: &'a [lp_view::BoundSides],
    /// Current lexicographic objective level.
    pub level: model_level::Id,
    /// Current search-tree lineage (`None` at root).
    pub lineage: Option<&'a space_node::Lineage>,
    /// Current LP relaxation primal point in problem column order.
    pub point: &'a [f64],
}

/// Optional scheduler overrides governing cut selection efficacy, cap, and parallelism.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SelectionOverrides {
    /// Optional scheduler density override for minimum efficacy.
    pub min_efficacy: Option<f64>,
    /// Optional scheduler density override for round selection cap.
    pub round_cap: Option<usize>,
    /// Scheduler multiplicative scaling on parallelism threshold.
    pub max_cosine_scale: f64,
}

impl Default for SelectionOverrides {
    fn default() -> Self {
        Self {
            min_efficacy: None,
            round_cap: None,
            max_cosine_scale: 1.0,
        }
    }
}

/// Request inputs for [`CutPool::select_and_commit`].
#[non_exhaustive]
pub struct SelectionRequest<'a> {
    /// Immutable problem and LP relaxation point target.
    pub target: SelectionTarget<'a>,
    /// Candidate cuts generated during separation.
    pub candidates: Vec<cut::Cut>,
    /// Cut selection and purging configuration.
    pub config: settings::CutSettings,
    /// Dynamic scheduler threshold and parallelism overrides.
    pub overrides: SelectionOverrides,
    /// Current cutting-plane round index.
    pub round_index: u64,
}

impl<'a> SelectionRequest<'a> {
    /// Creates a [`SelectionRequest`] with standard settings and default scheduler overrides.
    #[must_use]
    pub fn new(
        problem: &'a problem::MipProblem,
        bound_sides: &'a [lp_view::BoundSides],
        level: model_level::Id,
        lineage: Option<&'a space_node::Lineage>,
        point: &'a [f64],
        candidates: Vec<cut::Cut>,
    ) -> Self {
        Self {
            target: SelectionTarget {
                problem,
                bound_sides,
                level,
                lineage,
                point,
            },
            candidates,
            config: settings::CutSettings::standard(),
            overrides: SelectionOverrides::default(),
            round_index: 0,
        }
    }

    /// Overrides the cut selection and purging configuration.
    #[must_use]
    pub const fn with_config(mut self, config: settings::CutSettings) -> Self {
        self.config = config;
        self
    }

    /// Sets the current cutting-plane round index.
    #[must_use]
    pub const fn with_round_index(mut self, round_index: u64) -> Self {
        self.round_index = round_index;
        self
    }
}

/// Outcome returned by [`CutPool::select_and_commit`].
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PoolSelection {
    /// Newly committed and re-offered cuts ready to append to [`lp_node::NodeLp`].
    pub selected: Vec<(row_origin::RowRef, cut::Cut)>,
    /// Subset of `selected` originating from previously parked/pooled cuts.
    pub reoffered: Vec<row_origin::PoolRef>,
    /// Pooled cuts retired and evicted after exceeding pool age limits.
    pub retired: Vec<row_origin::PoolRef>,
    /// Number of candidates filtered by duplicate/dominance checks.
    pub filtered_duplicate: u64,
    /// Number of candidates filtered by orthogonality checks.
    pub filtered_parallel: u64,
    /// Pooled slots tightened in place by [`CutPool::select_and_commit`].
    pub(crate) tightened: BTreeSet<row_origin::PoolRef>,
}

/// Subtree-local cut store keyed by [`row_origin::LocalRef`].
#[derive(Clone, Debug, Default)]
pub struct LocalCutStore {
    base_offset: u32,
    entries: Vec<storage::LocalEntry>,
    by_direction: BTreeMap<u64, Vec<row_origin::LocalRef>>,
}

impl LocalCutStore {
    /// Creates an empty [`LocalCutStore`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn forked(base_offset: u32) -> Self {
        Self {
            base_offset,
            entries: Vec::new(),
            by_direction: BTreeMap::new(),
        }
    }

    /// Returns the number of stored local cut records (including any forked base entries).
    #[must_use]
    pub fn len(&self) -> usize {
        usize::try_from(self.base_offset)
            .unwrap_or(0)
            .saturating_add(self.entries.len())
    }

    /// Returns `true` if no local cuts are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.base_offset == 0 && self.entries.is_empty()
    }

    /// Returns the stored [`cut::Cut`] for `lref`, if present in this store.
    #[must_use]
    pub fn get(&self, lref: row_origin::LocalRef) -> Option<&cut::Cut> {
        let rel = lref
            .slot()
            .checked_sub(usize::try_from(self.base_offset).unwrap_or(usize::MAX))?;

        self.entries.get(rel).map(|e| &e.cut)
    }

    /// Returns all non-refused local cuts valid at `(level, lineage)` in canonical order.
    #[must_use]
    pub fn usable(
        &self,
        level: model_level::Id,
        lineage: &space_node::Lineage,
    ) -> Vec<(row_origin::LocalRef, validity::Validity, &cut::Cut)> {
        (self.base_offset..)
            .zip(&self.entries)
            .filter(|(_, entry)| entry.status == storage::LocalEntryStatus::Active)
            .filter_map(|(slot, entry)| {
                let best_validity = entry
                    .regions
                    .iter()
                    .filter_map(|(node_id, proof)| {
                        let depth = lineage.depth(*node_id)?;
                        proof
                            .validity()
                            .reach()
                            .holds_at(level)
                            .then_some((depth, proof.validity()))
                    })
                    .max_by_key(|(depth, _)| *depth)
                    .map(|(_, val)| val)?;
                Some((row_origin::LocalRef::new(slot), best_validity, &entry.cut))
            })
            .collect()
    }
}

/// Persistent cross-node cutting-plane pool with `Validity`-scoped filtering and eviction-safe
/// derivation proof archiving.
#[derive(Clone, Debug, Default)]
pub struct CutPool {
    base: Option<Arc<CutPool>>,
    base_next_slot: u32,
    base_overrides: BTreeMap<u32, storage::BaseSlotState>,
    records: BTreeMap<u32, PoolRecord>,
    next_slot: u32,
    direction_index: BTreeMap<u64, Vec<row_origin::PoolRef>>,
    local: LocalCutStore,
    archived_proofs: BTreeMap<row_origin::RowRef, cut::CutProof>,
    proof_retention: ProofRetention,
    counts: PoolCounts,
    live_records: usize,
    evicted_records: usize,
    scratch: Vec<f64>,
}

impl CutPool {
    /// Creates an empty [`CutPool`] with [`ProofRetention::ArchiveOnEvict`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Configures [`ProofRetention`] on this [`CutPool`].
    #[must_use]
    pub const fn with_proof_retention(mut self, retention: ProofRetention) -> Self {
        self.proof_retention = retention;
        self
    }

    /// Updates [`ProofRetention`] in place, dropping archived evicted proofs when switching to
    /// [`ProofRetention::LiveOnly`].
    pub fn set_proof_retention(&mut self, retention: ProofRetention) {
        self.proof_retention = retention;
        if retention == ProofRetention::LiveOnly {
            self.archived_proofs.clear();
        }
    }

    /// Creates a lightweight copy-on-write worker overlay sharing `base` via `Arc` without
    /// cloning live records, indices, or proofs.
    #[must_use]
    pub fn fork_overlay(base: Arc<Self>) -> Self {
        if base.base.is_some() {
            return (*base).clone();
        }
        let base_next_slot = base.next_slot;
        let base_local_len = u32::try_from(base.local.len()).unwrap_or(u32::MAX);
        let proof_retention = base.proof_retention;
        let counts = base.counts;
        let live_records = base.live_records;
        let evicted_records = base.evicted_records;

        Self {
            base: Some(base),
            base_next_slot,
            base_overrides: BTreeMap::new(),
            records: BTreeMap::new(),
            next_slot: base_next_slot,
            direction_index: BTreeMap::new(),
            local: LocalCutStore::forked(base_local_len),
            archived_proofs: BTreeMap::new(),
            proof_retention,
            counts,
            live_records,
            evicted_records,
            scratch: Vec::new(),
        }
    }

    /// Returns global `RowRef::Pool` references inherited from `base` whose overlay lifecycle
    /// became inactive (`Pooled`, `Retired`, `Refused`, or `Evicted`).
    #[must_use]
    pub fn parked_base_refs(&self) -> Vec<row_origin::RowRef> {
        self.base_overrides
            .iter()
            .filter(|&(_, ov)| ov.evicted || !ov.life.is_active_in_lp())
            .map(|(&slot, _)| row_origin::RowRef::Pool(row_origin::PoolRef::new(slot)))
            .collect()
    }

    /// Returns `true` when `pref` belongs to the immutable coordinator base snapshot rather than
    /// slots newly minted inside this pool overlay.
    #[must_use]
    pub const fn is_inherited_slot(&self, pref: row_origin::PoolRef) -> bool {
        pref.get() < self.base_next_slot
    }

    /// Exports canonical per-slot lifecycle transitions performed on inherited base slots inside
    /// this overlay.
    #[must_use]
    pub fn overlay_delta(&self) -> PoolDelta {
        let overrides = self
            .base_overrides
            .iter()
            .map(|(&slot, ov)| BaseSlotOverride {
                slot: row_origin::PoolRef::new(slot),
                life: ov.life,
                lp_age: ov.lp_age,
                pool_age: ov.pool_age,
                evicted: ov.evicted,
            })
            .collect();

        PoolDelta { overrides }
    }

    /// Deterministically reconciles worker [`PoolDelta`] batches into this coordinator [`CutPool`].
    pub fn merge_overlay_deltas(&mut self, deltas: &[PoolDelta]) -> OverlayMergeOutcome {
        let mut merged: BTreeMap<u32, (CutLife, settings::Age, settings::Age, BaseSlotOverride)> =
            BTreeMap::new();

        for delta in deltas {
            for &cand in &delta.overrides {
                let slot = cand.slot.get();
                if let Some((pre_life, _, _, existing)) = merged.get_mut(&slot) {
                    if prefer_overlay_override(*pre_life, existing, &cand) {
                        *existing = cand;
                    }
                    continue;
                }
                let Some(meta) = self.slot_meta(cand.slot) else {
                    continue;
                };
                if meta.life == CutLife::Sticky {
                    continue;
                }
                merged.insert(slot, (meta.life, meta.lp_age, meta.pool_age, cand));
            }
        }

        let mut outcome = OverlayMergeOutcome::default();
        for (slot, (pre_life, pre_lp_age, pre_pool_age, ov)) in merged {
            let pref = row_origin::PoolRef::new(slot);
            if ov.evicted {
                if self.evict_record(pref) {
                    outcome.metadata_changed = true;
                    if pre_life.is_active_in_lp() {
                        outcome.active_set_changed = true;
                    }
                }
                continue;
            }
            if ov.life == pre_life && ov.lp_age == pre_lp_age && ov.pool_age == pre_pool_age {
                continue;
            }
            self.set_slot_state(pref, ov.life, ov.lp_age, ov.pool_age);
            outcome.metadata_changed = true;
            let was_active = pre_life.is_active_in_lp();
            let now_active = ov.life.is_active_in_lp();
            if was_active != now_active {
                outcome.active_set_changed = true;
                if was_active {
                    self.counts.parked = self.counts.parked.saturating_add(1);
                } else {
                    self.counts.reoffered = self.counts.reoffered.saturating_add(1);
                }
            }
        }

        outcome
    }

    /// Selects efficacious, distinct, orthogonal cuts valid at `(req.level, req.lineage)`,
    /// combines them with violated re-offered pool cuts, commits accepted records, and enforces
    /// pool capacity.
    pub fn select_and_commit(&mut self, req: SelectionRequest<'_>) -> PoolSelection {
        let valid_candidates: Vec<cut::Cut> = req
            .candidates
            .into_iter()
            .filter(|c| purge::is_scope_valid(c.validity(), req.target.level, req.target.lineage))
            .collect();
        let min_eff = req
            .overrides
            .min_efficacy
            .unwrap_or_else(|| req.config.selection.min_efficacy.approximate());
        let purge::ReofferScan {
            rows: reoffered_rows,
            scanned,
        } = purge::scan_reoffered(
            self,
            req.target.level,
            req.target.lineage,
            req.target.point,
            min_eff,
            req.config.purge,
        );

        let sel_ctx = selection::SelectionContext {
            problem: req.target.problem,
            bound_sides: req.target.bound_sides,
            level: req.target.level,
            point: req.target.point,
            config: req.config.selection,
            overrides: req.overrides,
        };
        let mut scratch = std::mem::take(&mut self.scratch);
        let out = selection::select_candidates(
            self,
            valid_candidates,
            reoffered_rows,
            scanned,
            &sel_ctx,
            &mut scratch,
        );
        self.scratch = scratch;

        let retired = purge::settle_scanned(self, &out.reoffered, &out.scanned, req.config.purge);
        self.counts.deduplicated = self
            .counts
            .deduplicated
            .saturating_add(out.filtered_duplicate);
        self.counts.filtered_parallel = self
            .counts
            .filtered_parallel
            .saturating_add(out.filtered_parallel);

        let mut selected = Vec::with_capacity(out.fresh.len().saturating_add(out.reoffered.len()));
        let mut tightened = BTreeSet::new();
        let mut reoffered_keep: BTreeSet<row_origin::PoolRef> =
            out.reoffered.iter().copied().collect();
        for cut in out.fresh {
            if let Some((rref, tightened_in_place)) =
                self.commit_or_tighten_selected(cut.clone(), req.target.lineage, req.round_index)
            {
                if tightened_in_place && let Some(pref) = rref.pool() {
                    reoffered_keep.remove(&pref);
                    tightened.insert(pref);
                }
                selected.push((rref, cut));
            }
        }
        let mut reoffered = Vec::with_capacity(reoffered_keep.len());
        for pref in out.reoffered {
            if !reoffered_keep.contains(&pref) {
                continue;
            }
            if let Some(cut_clone) = self.reactivate_pooled(pref) {
                self.counts.reoffered = self.counts.reoffered.saturating_add(1);
                reoffered.push(pref);
                selected.push((row_origin::RowRef::Pool(pref), cut_clone));
            }
        }

        let evicted = purge::enforce_capacity(self, req.config.selection.pool_capacity.as_usize());
        let _ = evicted;

        PoolSelection {
            selected,
            reoffered,
            retired,
            filtered_duplicate: out.filtered_duplicate,
            filtered_parallel: out.filtered_parallel,
            tightened,
        }
    }

    /// Commits a single validated [`cut::Cut`] directly into the global pool or local store,
    /// returning its assigned [`row_origin::RowRef`].
    pub fn commit_cut(
        &mut self,
        cut: cut::Cut,
        lineage: Option<&space_node::Lineage>,
        round_added: u64,
    ) -> Option<row_origin::RowRef> {
        if cut.validity().region() != validity::Region::Global {
            let lref = self.local.insert_local(cut, lineage)?;
            self.counts.committed = self.counts.committed.saturating_add(1);
            return Some(row_origin::RowRef::Local(lref));
        }

        let slot = self.next_slot;
        self.next_slot = self.next_slot.checked_add(1)?;
        let pref = row_origin::PoolRef::new(slot);
        let (dir_hash, divisor) = storage::normalized_hash_and_divisor(cut.terms());
        let rref = row_origin::RowRef::Pool(pref);

        self.check_and_mark_dominated(pref, dir_hash, divisor, &cut);
        self.direction_index.entry(dir_hash).or_default().push(pref);
        self.records.insert(
            slot,
            PoolRecord {
                cut,
                divisor,
                dir_hash,
                life: CutLife::ActiveInLp,
                lp_age: settings::Age::default(),
                pool_age: settings::Age::default(),
                round_added,
            },
        );
        self.live_records = self.live_records.saturating_add(1);
        self.counts.committed = self.counts.committed.saturating_add(1);

        Some(rref)
    }

    /// Commits a single validated [`cut::Cut`] into the global pool or local store, deduplicating
    /// exact global cuts against existing live pool records.
    ///
    /// When `cut` has [`validity::Region::Global`] and matches a live [`PoolRecord`] in
    /// the normalized direction index whose [`validity::Reach`] covers `cut.validity().reach()`,
    /// any parked [`CutLife::Pooled`] record is reactivated to [`CutLife::ActiveInLp`] with reset
    /// LP age and its existing [`row_origin::RowRef`] is returned without inserting a duplicate
    /// record.
    pub fn commit_cut_dedup(
        &mut self,
        cut: cut::Cut,
        lineage: Option<&space_node::Lineage>,
        round_added: u64,
    ) -> Option<row_origin::RowRef> {
        if cut.validity().region() == validity::Region::Global {
            let (dir_hash, divisor) = storage::normalized_hash_and_divisor(cut.terms());
            if let Some(existing_pref) = self.find_equivalent_covering(&cut, dir_hash, divisor)
                && let Some(meta) = self.slot_meta(existing_pref)
            {
                if meta.life == CutLife::Pooled {
                    let _ = self.reactivate_pooled(existing_pref);
                }
                self.counts.deduplicated = self.counts.deduplicated.saturating_add(1);
                return Some(row_origin::RowRef::Pool(existing_pref));
            }
        }

        self.commit_cut(cut, lineage, round_added)
    }

    /// Records the LP engine's response when appending `row_ref`.
    pub fn settle_append(
        &mut self,
        row_ref: row_origin::RowRef,
        outcome: lp_node::CutAppended,
        sticky: StickyMode,
    ) {
        match outcome {
            lp_node::CutAppended::Applied(_) => {
                self.counts.appended = self.counts.appended.saturating_add(1);
                if let row_origin::RowRef::Pool(pref) = row_ref
                    && sticky == StickyMode::Sticky
                    && let Some(meta) = self.slot_meta(pref)
                {
                    let (lp_age, pool_age) = (meta.lp_age, meta.pool_age);
                    self.set_slot_state(pref, CutLife::Sticky, lp_age, pool_age);
                }
            }
            lp_node::CutAppended::Refused | _ => {
                self.counts.refused = self.counts.refused.saturating_add(1);
                match row_ref {
                    row_origin::RowRef::Pool(pref) => {
                        if let Some(meta) = self.slot_meta(pref) {
                            let (lp_age, pool_age) = (meta.lp_age, meta.pool_age);
                            self.set_slot_state(pref, CutLife::Refused, lp_age, pool_age);
                        }
                    }
                    row_origin::RowRef::Local(lref) => {
                        self.local.mark_refused(lref);
                    }
                    row_origin::RowRef::Conflict(_) | _ => {}
                }
            }
        }
    }

    /// Ages active pool cuts against `lp`'s current basis and deactivates slack/dominated rows.
    pub fn age_and_deactivate(
        &mut self,
        lp: &mut lp_node::NodeLp,
        fresh: &[row_origin::PoolRef],
        config: settings::PurgeConfig,
    ) -> Result<Vec<row_origin::RowRef>, cut::CutError> {
        let to_park = purge::collect_aged_basic(self, lp, fresh, config);
        if to_park.is_empty() {
            return Ok(Vec::new());
        }
        let row_refs: Vec<row_origin::RowRef> = to_park
            .iter()
            .map(|&p| row_origin::RowRef::Pool(p))
            .collect();
        lp.deactivate_cuts(&row_refs)?;
        purge::mark_deactivated(self, &to_park, config);
        self.counts.parked = self
            .counts
            .parked
            .saturating_add(u64::try_from(to_park.len()).unwrap_or(0));

        Ok(row_refs)
    }

    /// Evicts pool record `pref` from active/pooled cut storage while preserving its [`cut::CutProof`]
    /// metadata in the proof archive.
    pub fn evict(&mut self, pref: row_origin::PoolRef) -> bool {
        self.evict_record(pref)
    }

    /// Drops every global pool record whose [`validity::Reach`] no longer holds at `level`,
    /// preserving proof metadata in the archive.
    pub fn drop_level(&mut self, level: model_level::Id) -> Vec<row_origin::PoolRef> {
        purge::drop_for_level(self, level)
    }

    /// Returns all live pool and local cuts whose [`validity::Validity`] holds at `(level, lineage)`.
    #[must_use]
    pub fn cuts_valid_at(
        &self,
        level: model_level::Id,
        lineage: Option<&space_node::Lineage>,
    ) -> Vec<(row_origin::RowRef, &cut::Cut)> {
        self.collect_valid_cuts(level, lineage, false)
    }

    /// Returns only pool cuts currently active in the relaxation (`ActiveInLp`, `Dominated`, or
    /// `Sticky`) whose [`validity::Validity`] holds at `(level, lineage)`, excluding parked `Pooled`
    /// cuts, together with usable local node cuts along `lineage`.
    #[must_use]
    pub fn active_cuts_valid_at(
        &self,
        level: model_level::Id,
        lineage: Option<&space_node::Lineage>,
    ) -> Vec<(row_origin::RowRef, &cut::Cut)> {
        self.collect_valid_cuts(level, lineage, true)
    }

    fn collect_valid_cuts(
        &self,
        level: model_level::Id,
        lineage: Option<&space_node::Lineage>,
        active_only: bool,
    ) -> Vec<(row_origin::RowRef, &cut::Cut)> {
        let mut out = Vec::new();
        for (pref, meta) in self.live_records_iter() {
            let life_ok = if active_only {
                matches!(
                    meta.life,
                    CutLife::ActiveInLp | CutLife::Dominated | CutLife::Sticky
                )
            } else {
                meta.life != CutLife::Refused
                    && meta.life != CutLife::Retired
                    && meta.life != CutLife::Evicted
            };
            if life_ok && purge::is_scope_valid(meta.cut.validity(), level, lineage) {
                out.push((row_origin::RowRef::Pool(pref), meta.cut));
            }
        }
        if let Some(lin) = lineage {
            if let Some(ref base) = self.base {
                for (lref, _, cut) in base.local.usable(level, lin) {
                    out.push((row_origin::RowRef::Local(lref), cut));
                }
            }
            for (lref, _, cut) in self.local.usable(level, lin) {
                out.push((row_origin::RowRef::Local(lref), cut));
            }
        }

        out
    }

    /// Returns the live [`PoolRecord`] for `pref`, or `None` if evicted or out of bounds.
    #[must_use]
    pub fn get(&self, pref: row_origin::PoolRef) -> Option<&PoolRecord> {
        if pref.get() < self.base_next_slot {
            if self
                .base_overrides
                .get(&pref.get())
                .is_some_and(|ov| ov.evicted)
            {
                return None;
            }
            return self.base.as_ref()?.records.get(&pref.get());
        }

        self.records.get(&pref.get())
    }

    /// Returns the stored local cut for `lref`, if any.
    #[must_use]
    pub fn local_cut(&self, lref: row_origin::LocalRef) -> Option<&cut::Cut> {
        if lref.slot() < usize::try_from(self.local.base_offset).unwrap_or(0) {
            return self.base.as_ref()?.local.get(lref);
        }

        self.local.get(lref)
    }

    /// Returns the archived [`cut::CutProof`] derivation metadata for `row_ref`, remaining
    /// available even after the cut itself has been evicted from the pool when
    /// [`ProofRetention::ArchiveOnEvict`] is active.
    #[must_use]
    pub fn proof(&self, row_ref: row_origin::RowRef) -> Option<&cut::CutProof> {
        match row_ref {
            row_origin::RowRef::Pool(pref) => self
                .get(pref)
                .map(|rec| rec.cut().proof())
                .or_else(|| self.archived_proofs.get(&row_ref))
                .or_else(|| self.base.as_ref()?.archived_proofs.get(&row_ref)),
            row_origin::RowRef::Local(lref) => self.local_cut(lref).map(cut::Cut::proof),
            row_origin::RowRef::Conflict(_) | _ => self.archived_proofs.get(&row_ref),
        }
    }

    /// Returns a reference to the subtree-local cut store.
    #[must_use]
    pub const fn local_store(&self) -> &LocalCutStore {
        &self.local
    }

    /// Returns cumulative pool counters.
    #[must_use]
    pub const fn counts(&self) -> &PoolCounts {
        &self.counts
    }

    /// Returns the count of currently live (non-evicted) pool records.
    #[must_use]
    pub const fn live_count(&self) -> usize {
        self.live_records
    }

    /// Returns the count of evicted pool records whose proof metadata remains archived.
    #[must_use]
    pub const fn evicted_count(&self) -> usize {
        self.evicted_records
    }

    /// Returns the total number of stored cut proofs (both live and archived evicted).
    #[must_use]
    pub fn proof_count(&self) -> usize {
        let base_archived = self.base.as_ref().map_or(0, |b| b.archived_proofs.len());

        self.live_records
            .saturating_add(self.local.len())
            .saturating_add(self.archived_proofs.len())
            .saturating_add(base_archived)
    }
}

fn overlay_transition_rank(pre_life: CutLife, ov: &BaseSlotOverride) -> u8 {
    if pre_life.is_active_in_lp() {
        if ov.evicted {
            return 4;
        }
        return match ov.life {
            CutLife::Retired | CutLife::Evicted => 3,
            CutLife::Refused => 2,
            CutLife::Pooled => 1,
            CutLife::ActiveInLp | CutLife::Dominated | CutLife::Sticky => 0,
        };
    }

    if pre_life.is_pooled_or_parked() {
        if !ov.evicted && ov.life.is_active_in_lp() {
            return 4;
        }
        if ov.evicted {
            return 3;
        }
        return match ov.life {
            CutLife::Retired | CutLife::Evicted => 2,
            CutLife::Pooled => 1,
            CutLife::Refused => 0,
            CutLife::ActiveInLp | CutLife::Dominated | CutLife::Sticky => 4,
        };
    }

    u8::from(ov.evicted)
}

fn prefer_overlay_override(
    pre_life: CutLife,
    existing: &BaseSlotOverride,
    incoming: &BaseSlotOverride,
) -> bool {
    let rank_in = overlay_transition_rank(pre_life, incoming);
    let rank_ex = overlay_transition_rank(pre_life, existing);
    if rank_in != rank_ex {
        return rank_in > rank_ex;
    }

    if pre_life.is_active_in_lp() && !incoming.evicted && incoming.life.is_active_in_lp() {
        return incoming.lp_age.get() > existing.lp_age.get();
    }
    if pre_life.is_pooled_or_parked() && !incoming.evicted && incoming.life == CutLife::Pooled {
        return incoming.pool_age.get() > existing.pool_age.get();
    }

    false
}

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::model::{builder, column, level, row};
    use milp_core::row_origin;
    use milp_core::space::{node as space_node, validity};
    use milp_lp::node::view as lp_view;

    use crate::{cut, pool, settings};

    #[test]
    fn commit_cut_dedup_reuses_exact_global_cut_and_reactivates_pooled() {
        let mut pb = builder::Builder::new();
        let x = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let y = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let obj0 = pb.objective(vec![(x, 1)]).unwrap();
        let obj1 = pb.objective(vec![(y, 1)]).unwrap();
        let l0 = pb
            .level(level::Level::new(
                obj0,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Earlier,
            ))
            .unwrap();
        let _l1 = pb
            .level(level::Level::new(
                obj1,
                1,
                None,
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let problem = pb.build();

        let global_cut = cut::Cut::new(
            vec![(x, 1), (y, 1)],
            1,
            cut::SeparatorSlot::Knapsack,
            cut::CutProof::combined(
                problem.validity(),
                cut::CombinedProof::new(Vec::new(), Vec::new(), 1, cut::RoundMode::Exact),
            ),
        )
        .unwrap();
        let level0_cut = cut::Cut::new(
            vec![(x, 1), (y, 1)],
            1,
            cut::SeparatorSlot::Knapsack,
            cut::CutProof::combined(
                level::View::new(l0, level::Position::Earlier).at_cutoff(),
                cut::CombinedProof::new(Vec::new(), Vec::new(), 1, cut::RoundMode::Exact),
            ),
        )
        .unwrap();

        let mut cut_pool = pool::CutPool::new();
        let first_ref = cut_pool
            .commit_cut_dedup(global_cut.clone(), None, 0)
            .unwrap();
        let pref = first_ref.pool().unwrap();
        assert_eq!(cut_pool.live_count(), 1);

        // Exact global duplicate is deduplicated without allocating a second pool record.
        let dup_ref = cut_pool
            .commit_cut_dedup(global_cut.clone(), None, 1)
            .unwrap();
        assert_eq!(dup_ref, first_ref);
        assert_eq!(cut_pool.live_count(), 1);
        assert_eq!(cut_pool.counts().deduplicated, 1);

        // Narrower-reach exact cut covered by AllLevels also reuses the live record.
        let covered_ref = cut_pool.commit_cut_dedup(level0_cut, None, 1).unwrap();
        assert_eq!(covered_ref, first_ref);
        assert_eq!(cut_pool.live_count(), 1);
        assert_eq!(cut_pool.counts().deduplicated, 2);

        // A parked Pooled record is reactivated to ActiveInLp with reset lp_age.
        let rec = cut_pool.record_mut(pref).unwrap();
        rec.set_life(pool::CutLife::Pooled);
        rec.set_lp_age(settings::Age::new(5));
        let reactivated_ref = cut_pool.commit_cut_dedup(global_cut, None, 2).unwrap();
        assert_eq!(reactivated_ref, row_origin::RowRef::Pool(pref));
        assert_eq!(cut_pool.live_count(), 1);
        let updated = cut_pool.get(pref).unwrap();
        assert_eq!(updated.life(), pool::CutLife::ActiveInLp);
        assert_eq!(updated.lp_age(), settings::Age::default());
    }

    #[test]
    fn overlay_delta_merges_parking_and_reoffer_deterministically() {
        use std::sync::Arc;

        let mut pb = builder::Builder::new();
        let x = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let y = pb.add_column(column::Column::binary().unwrap()).unwrap();
        let obj0 = pb.objective(vec![(x, 1)]).unwrap();
        let l0 = pb
            .level(level::Level::new(
                obj0,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let problem = pb.build();

        let cut = cut::Cut::new(
            vec![(x, 1), (y, 1)],
            1,
            cut::SeparatorSlot::Knapsack,
            cut::CutProof::combined(
                problem.validity(),
                cut::CombinedProof::new(Vec::new(), Vec::new(), 1, cut::RoundMode::Exact),
            ),
        )
        .unwrap();

        let mut coordinator = pool::CutPool::new();
        let rref = coordinator.commit_cut_dedup(cut, None, 0).unwrap();
        let pref = rref.pool().unwrap();
        assert!(!coordinator.is_inherited_slot(pref));

        // Worker 0 ages the cut, Worker 1 parks it -> Pooled wins deterministically.
        let base_arc = Arc::new(coordinator.clone());
        let mut ov0 = pool::CutPool::fork_overlay(Arc::clone(&base_arc));
        let mut ov1 = pool::CutPool::fork_overlay(base_arc);
        assert!(ov0.is_inherited_slot(pref));
        ov0.set_slot_state(
            pref,
            pool::CutLife::ActiveInLp,
            settings::Age::new(2),
            settings::Age::default(),
        );
        ov1.set_slot_state(
            pref,
            pool::CutLife::Pooled,
            settings::Age::default(),
            settings::Age::new(0),
        );
        assert_eq!(ov1.parked_base_refs(), vec![rref]);

        let merge_park =
            coordinator.merge_overlay_deltas(&[ov0.overlay_delta(), ov1.overlay_delta()]);
        assert!(merge_park.active_set_changed);
        assert!(merge_park.metadata_changed);
        assert!(coordinator.active_cuts_valid_at(l0, None).is_empty());
        assert_eq!(coordinator.get(pref).unwrap().life(), pool::CutLife::Pooled);
        assert_eq!(coordinator.counts().parked, 1);

        // Next epoch: Worker 0 only ages pool_age, Worker 1 re-offers Pooled -> ActiveInLp wins.
        let parked_arc = Arc::new(coordinator.clone());
        let mut ov2 = pool::CutPool::fork_overlay(Arc::clone(&parked_arc));
        let mut ov3 = pool::CutPool::fork_overlay(parked_arc);
        ov2.set_slot_state(
            pref,
            pool::CutLife::Pooled,
            settings::Age::default(),
            settings::Age::new(3),
        );
        assert!(ov3.reactivate_pooled(pref).is_some());

        let merge_reoffer =
            coordinator.merge_overlay_deltas(&[ov2.overlay_delta(), ov3.overlay_delta()]);
        assert!(merge_reoffer.active_set_changed);
        assert!(merge_reoffer.metadata_changed);
        assert_eq!(coordinator.active_cuts_valid_at(l0, None).len(), 1);
        assert_eq!(
            coordinator.get(pref).unwrap().life(),
            pool::CutLife::ActiveInLp
        );
        assert_eq!(coordinator.counts().reoffered, 1);
    }

    #[test]
    fn select_and_commit_routes_global_vs_local_and_tightens_rhs_in_place() {
        let mut pb = builder::Builder::new();
        let x = pb
            .add_column(column::Column::bounded(0, 4, column::Integrality::Integer).unwrap())
            .unwrap();
        let y = pb
            .add_column(column::Column::bounded(0, 4, column::Integrality::Integer).unwrap())
            .unwrap();
        let r0 = pb
            .add_row(row::Row::at_most(
                vec![(x, 1), (y, 1)],
                3,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
        let obj = pb.objective(vec![(x, -1), (y, -1)]).unwrap();
        let l0 = pb
            .level(level::Level::new(
                obj,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let prob = pb.build();

        let node_id = space_node::NodeId::new(0, 3);
        let lin = space_node::Lineage::root(node_id);
        let node_scope = validity::Validity::below(node_id);
        let bound_sides = vec![
            lp_view::BoundSides::new(
                domain::Bounds::new(0, 4).unwrap(),
                lp_view::SideAuthority::Exact,
                lp_view::SideAuthority::Exact,
            );
            2
        ];
        let point = [1.5_f64, 1.5_f64];

        // 1. A global cut enters CutPool and a Below(node_id) cut enters LocalCutStore.
        let global_cut = cut::Cut::new(
            vec![(x, 2), (y, 2)],
            4,
            cut::SeparatorSlot::Mir,
            cut::CutProof::combined(
                prob.validity(),
                cut::CombinedProof::new(
                    vec![(cut::RowPremise::problem(r0, domain::Side::Upper, 1, 3), 1)],
                    vec![(cut::ColumnPremise::new(x, domain::Side::Lower, 0), 1)],
                    1,
                    cut::RoundMode::IntegerRounded,
                ),
            ),
        )
        .unwrap();
        let local_bound_cut = cut::Cut::new(
            vec![(x, 1)],
            1,
            cut::SeparatorSlot::Implied,
            cut::CutProof::combined(
                node_scope,
                cut::CombinedProof::new(
                    vec![(cut::RowPremise::problem(r0, domain::Side::Upper, 1, 3), 1)],
                    vec![(cut::ColumnPremise::new(x, domain::Side::Upper, 1), 1)],
                    1,
                    cut::RoundMode::Exact,
                ),
            ),
        )
        .unwrap();

        let mut cut_pool = pool::CutPool::new();
        let req1 = pool::SelectionRequest::new(
            &prob,
            &bound_sides,
            l0,
            Some(&lin),
            &point,
            vec![global_cut, local_bound_cut],
        );
        let sel1 = cut_pool.select_and_commit(req1);
        assert_eq!(sel1.selected.len(), 2);
        let global_ref = sel1
            .selected
            .iter()
            .find(|(_, c)| c.terms().len() == 2)
            .map(|(r, c)| (*r, c.validity()))
            .expect("expected global 2-term cut");
        assert_eq!(global_ref.1.region(), validity::Region::Global);
        let pref = global_ref
            .0
            .pool()
            .expect("global cut must enter global pool");
        let local_ref = sel1
            .selected
            .iter()
            .find(|(_, c)| c.terms().len() == 1)
            .map(|(r, c)| (*r, c.validity()))
            .expect("expected retained 1-term local cut");
        assert_eq!(local_ref.1, node_scope);
        assert!(matches!(local_ref.0, row_origin::RowRef::Local(_)));
        assert_eq!(cut_pool.live_count(), 1);

        // 2. Offering same normalized direction `(1, 1)` with strictly tighter RHS `1` updates `pref` in-place!
        let tighter_cut = cut::Cut::new(
            vec![(x, 1), (y, 1)],
            1,
            cut::SeparatorSlot::Mir,
            cut::CutProof::combined(
                prob.validity(),
                cut::CombinedProof::new(
                    vec![(cut::RowPremise::problem(r0, domain::Side::Upper, 1, 3), 1)],
                    Vec::new(),
                    1,
                    cut::RoundMode::IntegerRounded,
                ),
            ),
        )
        .unwrap();
        let point_after_lp = [1.0_f64, 1.0_f64];
        let req2 = pool::SelectionRequest::new(
            &prob,
            &bound_sides,
            l0,
            Some(&lin),
            &point_after_lp,
            vec![tighter_cut],
        );
        let sel2 = cut_pool.select_and_commit(req2);
        assert_eq!(sel2.selected.len(), 1);
        assert_eq!(
            sel2.selected.first().unwrap().0,
            row_origin::RowRef::Pool(pref)
        );
        assert_eq!(cut_pool.live_count(), 1);
        assert_eq!(cut_pool.get(pref).unwrap().cut().upper(), 1);
    }

    #[test]
    fn selection_bitmask_and_dense_scratch_handle_modulo64_collisions_and_pretrim() {
        let mut pb = builder::Builder::new();
        let mut cols = Vec::with_capacity(66);
        for _ in 0..66 {
            cols.push(pb.add_column(column::Column::binary().unwrap()).unwrap());
        }
        let obj = pb.objective(vec![(*cols.first().unwrap(), -1)]).unwrap();
        let l0 = pb
            .level(level::Level::new(
                obj,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let prob = pb.build();

        let bound_sides = vec![
            lp_view::BoundSides::new(
                domain::Bounds::new(0, 1).unwrap(),
                lp_view::SideAuthority::Exact,
                lp_view::SideAuthority::Exact,
            );
            66
        ];
        let point = vec![0.8_f64; 66];
        let proof = cut::CutProof::combined(
            prob.validity(),
            cut::CombinedProof::new(Vec::new(), Vec::new(), 1, cut::RoundMode::Exact),
        );
        // Col 0 and Col 64 collide mod 64 (`0 & 63 == 64 & 63 == 0`) yet are orthogonal (cosine = 0)!
        let c0 = *cols.first().unwrap();
        let c64 = *cols.get(64).unwrap();
        let c1 = *cols.get(1).unwrap();
        let cut_a =
            cut::Cut::new(vec![(c0, 2)], 1, cut::SeparatorSlot::Mir, proof.clone()).unwrap();
        let cut_b =
            cut::Cut::new(vec![(c64, 2)], 1, cut::SeparatorSlot::Mir, proof.clone()).unwrap();
        let cut_c = cut::Cut::new(vec![(c1, 2)], 1, cut::SeparatorSlot::Mir, proof).unwrap();

        let mut cut_pool = pool::CutPool::new();
        let mut cfg = settings::CutSettings::standard();
        cfg.selection.round_cap = settings::Count::new(8);
        let req = pool::SelectionRequest::new(
            &prob,
            &bound_sides,
            l0,
            None,
            &point,
            vec![cut_a, cut_b, cut_c],
        )
        .with_config(cfg);
        let sel = cut_pool.select_and_commit(req);
        assert_eq!(sel.selected.len(), 3);
    }
}
