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

use std::cmp::Ordering;
use std::collections::BTreeMap;

use milp_core::model::{column as model_col, level as model_level, problem};
use milp_core::row_origin;
use milp_core::space::{node as space_node, validity};
use milp_exact::integer;
use milp_lp::node::{self as lp_node, view as lp_view};

use crate::{cut, settings};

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

/// Canonical primitive normal `(terms / gcd, upper, gcd)` used for exact dominance comparison.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct DirectionKey {
    nonzeros: usize,
    direction: Vec<(model_col::Id, i64)>,
}

impl DirectionKey {
    fn of(terms: &[(model_col::Id, i64)]) -> (Self, i64) {
        let gcd_u64 = terms.iter().fold(0_u64, |acc, &(_, v)| {
            integer::gcd_u64(acc, v.unsigned_abs())
        });
        let divisor = i64::try_from(gcd_u64).ok().filter(|&d| d > 0).unwrap_or(1);
        let direction: Vec<(model_col::Id, i64)> =
            terms.iter().map(|&(col, v)| (col, v / divisor)).collect();

        (
            Self {
                nonzeros: direction.len(),
                direction,
            },
            divisor,
        )
    }
}

/// Exact `(terms, upper)` deduplication key for [`CutPool`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ExactKey {
    terms: Vec<(model_col::Id, i64)>,
    upper: i64,
}

impl ExactKey {
    fn of_cut(cut: &cut::Cut) -> Self {
        Self {
            terms: cut.terms().to_vec(),
            upper: cut.upper(),
        }
    }
}

/// One live record stored inside [`CutPool`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PoolRecord {
    cut: cut::Cut,
    divisor: i64,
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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LocalEntryStatus {
    Active,
    Refused,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct LocalEntry {
    cut: cut::Cut,
    divisor: i64,
    regions: Vec<(space_node::NodeId, cut::CutProof)>,
    status: LocalEntryStatus,
}

/// Subtree-local cut store keyed by [`row_origin::LocalRef`].
#[derive(Clone, Debug, Default)]
pub struct LocalCutStore {
    entries: Vec<LocalEntry>,
    by_direction: BTreeMap<DirectionKey, Vec<row_origin::LocalRef>>,
}

impl LocalCutStore {
    /// Creates an empty [`LocalCutStore`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of stored local cut records.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no local cuts are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the stored [`cut::Cut`] for `lref`, if present.
    #[must_use]
    pub fn get(&self, lref: row_origin::LocalRef) -> Option<&cut::Cut> {
        self.entries.get(lref.slot()).map(|e| &e.cut)
    }

    /// Returns all non-refused local cuts valid at `(level, lineage)` in canonical order.
    #[must_use]
    pub fn usable(
        &self,
        level: model_level::Id,
        lineage: &space_node::Lineage,
    ) -> Vec<(row_origin::LocalRef, validity::Validity, &cut::Cut)> {
        (0_u32..)
            .zip(&self.entries)
            .filter(|(_, entry)| entry.status == LocalEntryStatus::Active)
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

    fn insert_local(
        &mut self,
        cut: cut::Cut,
        lineage: Option<&space_node::Lineage>,
    ) -> Option<row_origin::LocalRef> {
        let node_id = match cut.validity().region() {
            validity::Region::Below(n) => n,
            validity::Region::Global => return None,
        };
        if let Some(lin) = lineage
            && !lin.holds(node_id)
        {
            return None;
        }
        let (key, divisor) = DirectionKey::of(cut.terms());
        let existing = self.by_direction.get(&key).map_or(&[][..], Vec::as_slice);
        for &lref in existing {
            if let Some(entry) = self.entries.get_mut(lref.slot()) {
                if entry.status == LocalEntryStatus::Refused {
                    continue;
                }
                let lhs = i128::from(cut.upper()).checked_mul(i128::from(entry.divisor));
                let rhs = i128::from(entry.cut.upper()).checked_mul(i128::from(divisor));
                if let (Some(lhs), Some(rhs)) = (lhs, rhs)
                    && lhs == rhs
                    && entry.cut.terms() == cut.terms()
                {
                    entry.regions.push((node_id, cut.proof().clone()));
                    return Some(lref);
                }
            }
        }

        let slot = u32::try_from(self.entries.len()).ok()?;
        let lref = row_origin::LocalRef::new(slot);
        let proof = cut.proof().clone();
        self.entries.push(LocalEntry {
            cut,
            divisor,
            regions: vec![(node_id, proof)],
            status: LocalEntryStatus::Active,
        });
        self.by_direction.entry(key).or_default().push(lref);

        Some(lref)
    }

    fn mark_refused(&mut self, lref: row_origin::LocalRef) {
        if let Some(entry) = self.entries.get_mut(lref.slot()) {
            entry.status = LocalEntryStatus::Refused;
        }
    }
}

/// Persistent cross-node cutting-plane pool with `Validity`-scoped filtering and eviction-safe
/// derivation proof archiving.
#[derive(Clone, Debug, Default)]
pub struct CutPool {
    records: Vec<Option<PoolRecord>>,
    exact_index: BTreeMap<ExactKey, row_origin::PoolRef>,
    direction_index: BTreeMap<DirectionKey, Vec<row_origin::PoolRef>>,
    local: LocalCutStore,
    proofs: BTreeMap<row_origin::RowRef, cut::CutProof>,
    counts: PoolCounts,
    live_records: usize,
    evicted_records: usize,
}

impl CutPool {
    /// Creates an empty [`CutPool`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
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
        let (reoffered_rows, scanned) = purge::scan_reoffered(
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
            point: req.target.point,
            config: req.config.selection,
            overrides: req.overrides,
        };
        let out =
            selection::select_candidates(self, valid_candidates, reoffered_rows, scanned, &sel_ctx);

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
        for cut in out.fresh {
            if let Some(rref) = self.commit_cut(cut.clone(), req.target.lineage, req.round_index) {
                selected.push((rref, cut));
            }
        }
        let mut reoffered = Vec::with_capacity(out.reoffered.len());
        for pref in out.reoffered {
            if let Some(rec) = self.record_mut(pref) {
                rec.set_life(CutLife::ActiveInLp);
                rec.set_lp_age(settings::Age::default());
                rec.set_pool_age(settings::Age::default());
                let cut_clone = rec.cut().clone();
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
        let proof = cut.proof().clone();
        if cut.validity().region() != validity::Region::Global {
            let lref = self.local.insert_local(cut, lineage)?;
            let rref = row_origin::RowRef::Local(lref);
            self.proofs.entry(rref).or_insert(proof);
            self.counts.committed = self.counts.committed.saturating_add(1);
            return Some(rref);
        }

        let slot = u32::try_from(self.records.len()).ok()?;
        let pref = row_origin::PoolRef::new(slot);
        let (dir_key, divisor) = DirectionKey::of(cut.terms());
        let exact_key = ExactKey::of_cut(&cut);
        let rref = row_origin::RowRef::Pool(pref);

        self.check_and_mark_dominated(pref, &dir_key, divisor, &cut);
        self.exact_index.insert(exact_key, pref);
        self.direction_index.entry(dir_key).or_default().push(pref);
        self.proofs.insert(rref, proof);
        self.records.push(Some(PoolRecord {
            cut,
            divisor,
            life: CutLife::ActiveInLp,
            lp_age: settings::Age::default(),
            pool_age: settings::Age::default(),
            round_added,
        }));
        self.live_records = self.live_records.saturating_add(1);
        self.counts.committed = self.counts.committed.saturating_add(1);

        Some(rref)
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
                    && let Some(rec) = self.record_mut(pref)
                    && sticky == StickyMode::Sticky
                {
                    rec.set_life(CutLife::Sticky);
                }
            }
            lp_node::CutAppended::Refused | _ => {
                self.counts.refused = self.counts.refused.saturating_add(1);
                match row_ref {
                    row_origin::RowRef::Pool(pref) => {
                        if let Some(rec) = self.record_mut(pref) {
                            rec.set_life(CutLife::Refused);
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
        let mut out = Vec::new();
        for (slot, entry) in self.records_iter() {
            let Some(rec) = entry else {
                continue;
            };
            if rec.life() != CutLife::Refused
                && rec.life() != CutLife::Retired
                && rec.life() != CutLife::Evicted
                && purge::is_scope_valid(rec.cut().validity(), level, lineage)
            {
                out.push((
                    row_origin::RowRef::Pool(row_origin::PoolRef::new(slot)),
                    rec.cut(),
                ));
            }
        }
        if let Some(lin) = lineage {
            for (lref, _, cut) in self.local.usable(level, lin) {
                out.push((row_origin::RowRef::Local(lref), cut));
            }
        }

        out
    }

    /// Returns the live [`PoolRecord`] for `pref`, or `None` if evicted or out of bounds.
    #[must_use]
    pub fn get(&self, pref: row_origin::PoolRef) -> Option<&PoolRecord> {
        self.records.get(pref.slot())?.as_ref()
    }

    /// Returns the stored local cut for `lref`, if any.
    #[must_use]
    pub fn local_cut(&self, lref: row_origin::LocalRef) -> Option<&cut::Cut> {
        self.local.get(lref)
    }

    /// Returns the archived [`cut::CutProof`] derivation metadata for `row_ref`, remaining
    /// available even after the cut itself has been evicted from the pool.
    #[must_use]
    pub fn proof(&self, row_ref: row_origin::RowRef) -> Option<&cut::CutProof> {
        self.proofs.get(&row_ref)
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

    /// Returns the total number of archived cut proofs (both live and evicted).
    #[must_use]
    pub fn proof_count(&self) -> usize {
        self.proofs.len()
    }

    pub(crate) fn is_fresh_candidate(&self, cut: &cut::Cut) -> bool {
        let exact = ExactKey::of_cut(cut);
        if let Some(&pref) = self.exact_index.get(&exact)
            && let Some(rec) = self.get(pref)
            && rec.life().is_active_in_lp()
            && rec.cut().validity().reach().covers(cut.validity().reach())
        {
            return false;
        }
        let (dir_key, divisor) = DirectionKey::of(cut.terms());
        let Some(refs) = self.direction_index.get(&dir_key) else {
            return true;
        };
        for &pref in refs {
            let Some(rec) = self.get(pref) else {
                continue;
            };
            if !rec.life().is_active_in_lp()
                || !rec.cut().validity().reach().covers(cut.validity().reach())
            {
                continue;
            }
            let lhs = i128::from(cut.upper()).checked_mul(i128::from(rec.divisor));
            let rhs = i128::from(rec.cut.upper()).checked_mul(i128::from(divisor));
            if let (Some(lhs), Some(rhs)) = (lhs, rhs) {
                if lhs >= rhs {
                    return false;
                }
            } else {
                return false;
            }
        }

        true
    }

    pub(crate) fn active_cuts_for_parallel_check(&self, point: &[f64]) -> Vec<(&cut::Cut, f64)> {
        self.records
            .iter()
            .rev()
            .filter_map(|entry| entry.as_ref())
            .filter(|rec| rec.life() == CutLife::ActiveInLp || rec.life() == CutLife::Sticky)
            .take(512)
            .map(|rec| (rec.cut(), rec.cut().efficacy(point)))
            .collect()
    }

    pub(crate) fn records_iter(&self) -> impl Iterator<Item = (u32, &Option<PoolRecord>)> + '_ {
        (0_u32..).zip(self.records.iter())
    }

    pub(crate) fn records_iter_mut(
        &mut self,
    ) -> impl Iterator<Item = (u32, &mut Option<PoolRecord>)> + '_ {
        (0_u32..).zip(self.records.iter_mut())
    }

    pub(crate) fn record_mut(&mut self, pref: row_origin::PoolRef) -> Option<&mut PoolRecord> {
        self.records.get_mut(pref.slot())?.as_mut()
    }

    pub(crate) fn evict_record(&mut self, pref: row_origin::PoolRef) -> bool {
        let Some(slot) = self.records.get_mut(pref.slot()) else {
            return false;
        };
        let Some(rec) = slot.take() else {
            return false;
        };
        let exact_key = ExactKey::of_cut(&rec.cut);
        if self.exact_index.get(&exact_key).copied() == Some(pref) {
            self.exact_index.remove(&exact_key);
        }
        let (dir_key, _) = DirectionKey::of(rec.cut.terms());
        let mut remove_dir = false;
        if let Some(list) = self.direction_index.get_mut(&dir_key) {
            list.retain(|&p| p != pref);
            remove_dir = list.is_empty();
        }
        if remove_dir {
            self.direction_index.remove(&dir_key);
        }
        self.live_records = self.live_records.saturating_sub(1);
        self.evicted_records = self.evicted_records.saturating_add(1);
        self.counts.evicted = self.counts.evicted.saturating_add(1);

        true
    }

    fn check_and_mark_dominated(
        &mut self,
        new_pref: row_origin::PoolRef,
        dir_key: &DirectionKey,
        new_divisor: i64,
        new_cut: &cut::Cut,
    ) {
        let Some(existing) = self.direction_index.get(dir_key).cloned() else {
            return;
        };
        let new_reach = new_cut.validity().reach();
        for old_pref in existing {
            if old_pref == new_pref {
                continue;
            }
            if let Some(old_rec) = self.record_mut(old_pref)
                && old_rec.life() == CutLife::ActiveInLp
                && new_reach.covers(old_rec.cut().validity().reach())
            {
                let lhs = i128::from(new_cut.upper()).checked_mul(i128::from(old_rec.divisor));
                let rhs = i128::from(old_rec.cut().upper()).checked_mul(i128::from(new_divisor));
                if let (Some(lhs), Some(rhs)) = (lhs, rhs)
                    && lhs.cmp(&rhs) == Ordering::Less
                {
                    old_rec.set_life(CutLife::Dominated);
                }
            }
        }
    }
}
