//! Exact dual-proof conflict extraction, 1-UIP trail resolution, flat CSR conflict clause
//! database, separate lower/upper watched-literal propagation, and objective-cutoff domain
//! tightening.
//!
//! All learned rows and clauses carry explicit [`milp_core::space::validity::Validity`] scopes
//! so cutoff-dependent or subtree-local deductions never leak across incompatible search-tree
//! regions or lexicographic objective levels.
//!
//! # References
//!
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.
//! - Joao P. Marques-Silva, Karem A. Sakallah (1999). GRASP: A search algorithm for
//!   propositional satisfiability. IEEE Transactions on Computers 48(5):506-521.
//! - Matthew W. Moskewicz, Conor F. Madigan, Ying Zhao, Lintao Zhang, Sharad Malik (2001).
//!   Chaff: Engineering an efficient SAT solver. In Proceedings of DAC 2001, ACM, pp. 530-535.
//! - Niklas Eén, Niklas Sörensson (2003). An extensible SAT-solver. In SAT 2003, Lecture Notes
//!   in Computer Science 2919, Springer, pp. 502-518.

use std::collections::{BTreeSet, VecDeque};

use milp_core::domain;
use milp_core::model::{column, level};
use milp_core::space::{node as space_node, validity};
use milp_lp::structure;

use crate::node::trail;

/// Default maximum stored non-unit and unit conflict clauses (`4_096`).
pub const DEFAULT_MAX_CLAUSES: usize = 4_096;
/// Default maximum literal width of a learned conflict clause (`64`).
pub const DEFAULT_MAX_WIDTH: usize = 64;
/// Initial activity assigned to newly learned conflict clauses (`1_024`).
pub const INITIAL_ACTIVITY: u64 = 1_024;
/// Activity bump added when a watched clause propagates or conflicts (`256`).
pub const WATCH_BUMP: u64 = 256;
/// Activity bump added when a clause participates in 1-UIP resolution (`1_024`).
pub const RESOLVED_BUMP: u64 = 1_024;
/// Number of learned insertions between global clause activity halvings (`64`).
pub const DECAY_PERIOD: u64 = 64;
/// Maximum resolution backward steps in 1-UIP analysis (`256`).
pub const MAX_RESOLUTION_STEPS: usize = 256;
/// Maximum recursive clause minimization checks (`64`).
pub const MAX_MINIMIZE_STEPS: usize = 64;

const TOMBSTONE_COMPACT_MIN_HEADERS: usize = 16;
const TOMBSTONE_COMPACT_MIN_LITS: usize = 256;

/// Unit conflict clause stored in [`ConflictClauseStore`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnitClause {
    /// Unique clause identifier.
    pub id: trail::ClauseId,
    /// Single enforced literal.
    pub lit: trail::Literal,
    /// Level-reach and search-region validity scope.
    pub validity: validity::Validity,
}

impl UnitClause {
    /// Creates a [`UnitClause`].
    #[must_use]
    pub const fn new(
        id: trail::ClauseId,
        lit: trail::Literal,
        validity: validity::Validity,
    ) -> Self {
        Self { id, lit, validity }
    }
}

/// Borrowed view of a learned conflict clause stored in [`ConflictClauseStore`]'s flat CSR arena.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConflictClause<'a> {
    /// Unique clause identifier.
    pub id: trail::ClauseId,
    /// Normalized disjunction of bound literals borrowed directly from the CSR literal arena.
    pub literals: &'a [trail::Literal],
    /// Literal Block Distance (distinct decision levels in clause, `>= 1`).
    pub lbd: u16,
    /// VSIDS-style clause activity score.
    pub activity: u64,
    /// Insertion sequence age.
    pub age: u64,
    /// Level-reach and search-region validity scope.
    pub validity: validity::Validity,
}

/// Result of propagating [`ConflictClauseStore`] over a [`trail::DomainTrail`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ClausePropagationOutcome {
    /// Fixpoint reached without contradiction.
    Holds {
        /// Number of bound tightenings applied.
        tightened: usize,
        /// Number of watched-literal inspections performed.
        steps: u64,
    },
    /// A clause became empty (contradiction) during propagation.
    Conflict {
        /// Conflicting clause identifier.
        clause: trail::ClauseId,
        /// Watched-literal steps taken prior to conflict.
        steps: u64,
    },
}

#[derive(Clone, Copy, Debug)]
struct ClauseLimits {
    max_clauses: usize,
    max_width: usize,
}

#[derive(Clone, Copy, Debug, Default)]
struct ClauseCounters {
    next_id: u32,
    next_age: u64,
    learned_since_decay: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ClauseState {
    Live,
    Tombstone,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ClauseHeader {
    id: trail::ClauseId,
    offset: u32,
    len: u16,
    watch0: u16,
    watch1: u16,
    lbd: u16,
    state: ClauseState,
    activity: u64,
    age: u64,
    validity: validity::Validity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WatchEntry {
    slot: u32,
    blocker: trail::Literal,
}

#[derive(Clone, Debug, Default)]
struct ColumnWatches {
    lower: Vec<WatchEntry>,
    upper: Vec<WatchEntry>,
}

impl ColumnWatches {
    fn side(&self, side: domain::Side) -> &[WatchEntry] {
        match side {
            domain::Side::Lower => &self.lower,
            domain::Side::Upper => &self.upper,
        }
    }

    fn side_mut(&mut self, side: domain::Side) -> &mut Vec<WatchEntry> {
        match side {
            domain::Side::Lower => &mut self.lower,
            domain::Side::Upper => &mut self.upper,
        }
    }
}

#[derive(Clone, Debug, Default)]
struct ClauseStorage {
    units: Vec<UnitClause>,
    lits: Vec<trail::Literal>,
    headers: Vec<ClauseHeader>,
    watches: Vec<ColumnWatches>,
    dedup: Vec<(u64, trail::ClauseId)>,
    live_clauses: usize,
    tombstones: usize,
    dead_lits: usize,
    queued_mask: Vec<u8>,
}

/// Persistent deterministic conflict-clause store backed by a flat CSR literal arena, separate
/// per-column lower/upper watch lists with in-place advancement, and LBD/activity eviction.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct ConflictClauseStore {
    limits: ClauseLimits,
    counters: ClauseCounters,
    storage: ClauseStorage,
}

impl Default for ConflictClauseStore {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_CLAUSES, DEFAULT_MAX_WIDTH)
    }
}

impl ConflictClauseStore {
    /// Creates a conflict clause database bounded by `max_clauses` and `max_width`.
    #[must_use]
    pub fn new(max_clauses: usize, max_width: usize) -> Self {
        Self {
            limits: ClauseLimits {
                max_clauses,
                max_width,
            },
            counters: ClauseCounters::default(),
            storage: ClauseStorage::default(),
        }
    }

    /// Returns the number of stored unit clauses.
    #[must_use]
    pub fn unit_count(&self) -> usize {
        self.storage.units.len()
    }

    /// Returns the number of live non-unit clauses.
    #[must_use]
    pub fn clause_count(&self) -> usize {
        self.storage.live_clauses
    }

    /// Returns a reference to stored unit clauses.
    #[must_use]
    pub fn units(&self) -> &[UnitClause] {
        &self.storage.units
    }

    /// Looks up a live non-unit clause by [`trail::ClauseId`] without cloning.
    #[must_use]
    pub fn get(&self, id: trail::ClauseId) -> Option<ConflictClause<'_>> {
        let slot = self.slot_of_id(id)?;
        let hdr = self.storage.headers.get(slot)?;
        let literals = self.header_lits(hdr);

        Some(ConflictClause {
            id: hdr.id,
            literals,
            lbd: hdr.lbd,
            activity: hdr.activity,
            age: hdr.age,
            validity: hdr.validity,
        })
    }

    /// Inserts a normalized clause with `lbd` and `validity_scope`, deduplicating and pruning the
    /// database when capacity is reached.
    pub fn insert_with_lbd(
        &mut self,
        literals: Vec<trail::Literal>,
        lbd: u16,
        validity_scope: validity::Validity,
        live_clauses: &BTreeSet<trail::ClauseId>,
    ) -> Option<trail::ClauseId> {
        if self.limits.max_clauses == 0 {
            return None;
        }
        let norm = trail::normalize_disjunction(literals)?;
        if norm.is_empty()
            || norm.len() > self.limits.max_width
            || norm.len() > usize::from(u16::MAX)
        {
            return None;
        }

        if let Some(existing_id) = self.find_dedup(&norm) {
            if let Some(slot) = self.slot_of_id(existing_id)
                && let Some(hdr) = self.storage.headers.get_mut(slot)
            {
                hdr.activity = hdr.activity.saturating_add(RESOLVED_BUMP);
                hdr.lbd = hdr.lbd.min(lbd.max(1));
                if validity_scope.region() == validity::Region::Global
                    && validity_scope.reach().covers(hdr.validity.reach())
                {
                    hdr.validity = validity_scope;
                }
            }
            return Some(existing_id);
        }

        if norm.len() == 1 {
            if self.storage.units.len() >= self.limits.max_clauses {
                return None;
            }
            let lit = norm.first().copied()?;
            let id = self.alloc_id();
            self.insert_dedup(&norm, id);
            self.storage
                .units
                .push(UnitClause::new(id, lit, validity_scope));
            return Some(id);
        }

        if self.storage.live_clauses >= self.limits.max_clauses {
            self.prune_to_half(live_clauses);
        }
        if self.storage.live_clauses >= self.limits.max_clauses {
            return None;
        }

        if u32::try_from(self.storage.lits.len().saturating_add(norm.len())).is_err()
            || u32::try_from(self.storage.headers.len()).is_err()
        {
            self.compact();
        }
        let offset = u32::try_from(self.storage.lits.len()).ok()?;
        let len = u16::try_from(norm.len()).ok()?;
        let slot = u32::try_from(self.storage.headers.len()).ok()?;
        let lit0 = norm.first().copied()?;
        let lit1 = norm.get(1).copied()?;

        let id = self.alloc_id();
        let age = self.counters.next_age;
        self.counters.next_age = self.counters.next_age.saturating_add(1);

        self.storage.lits.extend_from_slice(&norm);
        self.storage.headers.push(ClauseHeader {
            id,
            offset,
            len,
            watch0: 0,
            watch1: 1,
            lbd: lbd.max(1),
            state: ClauseState::Live,
            activity: INITIAL_ACTIVITY,
            age,
            validity: validity_scope,
        });
        self.storage.live_clauses = self.storage.live_clauses.saturating_add(1);
        self.insert_dedup(&norm, id);
        self.add_watch(
            lit0,
            WatchEntry {
                slot,
                blocker: lit1,
            },
        );
        self.add_watch(
            lit1,
            WatchEntry {
                slot,
                blocker: lit0,
            },
        );

        self.counters.learned_since_decay = self.counters.learned_since_decay.saturating_add(1);
        if self.counters.learned_since_decay >= DECAY_PERIOD {
            self.counters.learned_since_decay = 0;
            self.decay_activities();
        }

        Some(id)
    }

    /// Returns `true` when neither unit nor live multi-literal clauses are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.storage.units.is_empty() && self.storage.live_clauses == 0
    }

    /// Removes clauses whose validity no longer holds at `level` (for level transitions).
    pub fn drop_level(&mut self, level: level::Id) {
        self.retain_valid_with(|v| v.reach().holds_at(level));
    }

    /// Removes clauses and units whose [`validity::Validity`] fails `pred`, keeping `dedup`
    /// synchronized and compacting the CSR arena when the deleted ratio exceeds threshold.
    pub fn retain_valid_with<F>(&mut self, mut pred: F)
    where
        F: FnMut(validity::Validity) -> bool,
    {
        let old_units = std::mem::take(&mut self.storage.units);
        let mut kept_units = Vec::with_capacity(old_units.len());
        for unit in old_units {
            if pred(unit.validity) {
                kept_units.push(unit);
            } else {
                self.remove_dedup(&[unit.lit], unit.id);
            }
        }
        self.storage.units = kept_units;

        for slot in 0..self.storage.headers.len() {
            let drop_this = self
                .storage
                .headers
                .get(slot)
                .is_some_and(|h| h.state == ClauseState::Live && !pred(h.validity));
            if drop_this {
                self.mark_tombstone(slot);
            }
        }
        self.maybe_compact();
    }

    /// Runs 2-watched-literal fixpoint propagation over `trail` for clauses valid at
    /// `(level, lineage)` up to `sweep_cap` literal inspections.
    pub fn propagate(
        &mut self,
        trail: &mut trail::DomainTrail,
        level: level::Id,
        lineage: Option<&space_node::Lineage>,
        depth: u32,
        sweep_cap: u64,
    ) -> ClausePropagationOutcome {
        if sweep_cap == 0 {
            return ClausePropagationOutcome::Holds {
                tightened: 0,
                steps: 0,
            };
        }

        let mut steps = 0_u64;
        let mut tightened = 0_usize;

        for &unit in &self.storage.units {
            let (id, lit, val) = (unit.id, unit.lit, unit.validity);
            if steps >= sweep_cap {
                return ClausePropagationOutcome::Holds { tightened, steps };
            }
            if !structure::is_valid_at(val, level, lineage) {
                continue;
            }
            steps = steps.saturating_add(1);
            let (Some(bounds), Some(origin)) = (trail.bounds(lit.column), trail.origin(lit.column))
            else {
                continue;
            };
            match lit.evaluate(bounds, origin) {
                trail::LiteralState::Satisfied => {}
                trail::LiteralState::Falsified => {
                    return ClausePropagationOutcome::Conflict { clause: id, steps };
                }
                trail::LiteralState::Open => {
                    let unit_depth = if val.region() == validity::Region::Global {
                        0
                    } else {
                        depth
                    };
                    match trail.tighten(
                        lit.column,
                        lit.side,
                        lit.value,
                        unit_depth,
                        trail::TrailReason::Clause { id },
                        val,
                    ) {
                        trail::TightenOutcome::Empty => {
                            return ClausePropagationOutcome::Conflict { clause: id, steps };
                        }
                        trail::TightenOutcome::Tightened => {
                            tightened = tightened.saturating_add(1);
                        }
                        trail::TightenOutcome::Unchanged => {}
                    }
                }
            }
        }

        if self.storage.live_clauses == 0 || trail.entries().is_empty() {
            return ClausePropagationOutcome::Holds { tightened, steps };
        }

        let num_watched_cols = self.storage.watches.len();
        if self.storage.queued_mask.len() < num_watched_cols {
            self.storage.queued_mask.resize(num_watched_cols, 0);
        }
        let mut queue: VecDeque<(column::Id, domain::Side)> = VecDeque::new();
        for entry in trail.entries() {
            enqueue_bound(
                entry.column,
                entry.side,
                &self.storage.watches,
                &mut self.storage.queued_mask,
                &mut queue,
            );
        }
        // Skip watched-clause scans when no watched opposite side was tightened.
        if queue.is_empty() {
            return ClausePropagationOutcome::Holds { tightened, steps };
        }

        let outcome = loop {
            let Some((col, tightened_side)) = queue.pop_front() else {
                break ClausePropagationOutcome::Holds { tightened, steps };
            };
            clear_queued_bit(col, tightened_side, &mut self.storage.queued_mask);
            let watch_side = tightened_side.other();
            let Some(mut watches) = take_column_watches(&mut self.storage.watches, col, watch_side)
            else {
                continue;
            };
            let total = watches.len();
            let mut write_idx = 0_usize;
            let mut resume_from = total;
            let mut early_return: Option<ClausePropagationOutcome> = None;

            for read_idx in 0..total {
                if steps >= sweep_cap {
                    resume_from = read_idx;
                    early_return = Some(ClausePropagationOutcome::Holds { tightened, steps });
                    break;
                }
                let Some(mut entry) = watches.get(read_idx).copied() else {
                    continue;
                };
                let slot_idx = entry.slot as usize;
                let Some(hdr) = self.storage.headers.get(slot_idx).copied() else {
                    continue;
                };
                if hdr.state == ClauseState::Tombstone {
                    continue;
                }
                if !structure::is_valid_at(hdr.validity, level, lineage) {
                    write_watch(&mut watches, &mut write_idx, entry);
                    continue;
                }

                steps = steps.saturating_add(1);
                if evaluate_lit(trail, entry.blocker) == trail::LiteralState::Satisfied {
                    write_watch(&mut watches, &mut write_idx, entry);
                    continue;
                }

                let start = hdr.offset as usize;
                let len = usize::from(hdr.len);
                let Some(slice) = self.storage.lits.get(start..start.saturating_add(len)) else {
                    continue;
                };
                if slice.len() < 2 {
                    continue;
                }
                let w0 = usize::from(hdr.watch0).min(len - 1);
                let mut w1 = usize::from(hdr.watch1).min(len - 1);
                if w0 == w1 {
                    w1 = (w0 + 1) % len;
                }
                let Some(lit0) = slice.get(w0).copied() else {
                    continue;
                };
                let Some(lit1) = slice.get(w1).copied() else {
                    continue;
                };

                let (false_is_w0, false_idx, false_lit, other_idx, other_lit) =
                    if lit0.column == col && lit0.side == watch_side {
                        (true, w0, lit0, w1, lit1)
                    } else if lit1.column == col && lit1.side == watch_side {
                        (false, w1, lit1, w0, lit0)
                    } else {
                        continue;
                    };

                steps = steps.saturating_add(1);
                let s_other = evaluate_lit(trail, other_lit);
                if s_other == trail::LiteralState::Satisfied {
                    entry.blocker = other_lit;
                    write_watch(&mut watches, &mut write_idx, entry);
                    continue;
                }

                steps = steps.saturating_add(1);
                let s_false = evaluate_lit(trail, false_lit);
                if s_false != trail::LiteralState::Falsified {
                    write_watch(&mut watches, &mut write_idx, entry);
                    continue;
                }

                let mut replacement: Option<(usize, trail::Literal, trail::LiteralState)> = None;
                for offset in 1..len {
                    let cand_idx = (false_idx + offset) % len;
                    if cand_idx == other_idx {
                        continue;
                    }
                    steps = steps.saturating_add(1);
                    if let Some(cand) = slice.get(cand_idx).copied() {
                        let cand_state = evaluate_lit(trail, cand);
                        if cand_state != trail::LiteralState::Falsified {
                            replacement = Some((cand_idx, cand, cand_state));
                            break;
                        }
                    }
                }

                if let Some((new_idx, new_lit, new_state)) = replacement {
                    if let Some(slot_hdr) = self.storage.headers.get_mut(slot_idx)
                        && let Ok(new_u16) = u16::try_from(new_idx)
                    {
                        if false_is_w0 {
                            slot_hdr.watch0 = new_u16;
                        } else {
                            slot_hdr.watch1 = new_u16;
                        }
                    }
                    self.add_watch(
                        new_lit,
                        WatchEntry {
                            slot: entry.slot,
                            blocker: other_lit,
                        },
                    );
                    if s_other == trail::LiteralState::Falsified
                        && new_state == trail::LiteralState::Open
                    {
                        let other_col_slot = other_lit.column.slot();
                        if other_col_slot >= self.storage.queued_mask.len() {
                            self.storage
                                .queued_mask
                                .resize(other_col_slot.saturating_add(1), 0);
                        }
                        enqueue_bound(
                            other_lit.column,
                            other_lit.side.other(),
                            &self.storage.watches,
                            &mut self.storage.queued_mask,
                            &mut queue,
                        );
                    }
                    continue;
                }

                write_watch(&mut watches, &mut write_idx, entry);
                if let Some(slot_hdr) = self.storage.headers.get_mut(slot_idx) {
                    slot_hdr.activity = slot_hdr.activity.saturating_add(WATCH_BUMP);
                }

                match s_other {
                    trail::LiteralState::Falsified => {
                        resume_from = read_idx + 1;
                        early_return = Some(ClausePropagationOutcome::Conflict {
                            clause: hdr.id,
                            steps,
                        });
                        break;
                    }
                    trail::LiteralState::Open => {
                        let asserting_depth = if hdr.validity.region() == validity::Region::Global {
                            clause_asserting_depth(slice, other_idx, trail).min(depth)
                        } else {
                            depth
                        };
                        match trail.tighten(
                            other_lit.column,
                            other_lit.side,
                            other_lit.value,
                            asserting_depth,
                            trail::TrailReason::Clause { id: hdr.id },
                            hdr.validity,
                        ) {
                            trail::TightenOutcome::Empty => {
                                resume_from = read_idx + 1;
                                early_return = Some(ClausePropagationOutcome::Conflict {
                                    clause: hdr.id,
                                    steps,
                                });
                                break;
                            }
                            trail::TightenOutcome::Tightened => {
                                tightened = tightened.saturating_add(1);
                                let col_slot = other_lit.column.slot();
                                if col_slot >= self.storage.queued_mask.len() {
                                    self.storage
                                        .queued_mask
                                        .resize(col_slot.saturating_add(1), 0);
                                }
                                enqueue_bound(
                                    other_lit.column,
                                    other_lit.side,
                                    &self.storage.watches,
                                    &mut self.storage.queued_mask,
                                    &mut queue,
                                );
                            }
                            trail::TightenOutcome::Unchanged => {}
                        }
                    }
                    trail::LiteralState::Satisfied => {}
                }
            }

            finish_taken_watches(
                &mut self.storage.watches,
                col,
                watch_side,
                watches,
                write_idx,
                resume_from,
            );
            if let Some(res) = early_return {
                break res;
            }
        };

        for (q_col, q_side) in queue {
            clear_queued_bit(q_col, q_side, &mut self.storage.queued_mask);
        }

        outcome
    }

    pub(crate) fn clause_conflict_depth(
        &self,
        id: trail::ClauseId,
        trail: &trail::DomainTrail,
        fallback_depth: u32,
    ) -> u32 {
        if let Some(clause) = self.get(id) {
            if clause.validity.region() != validity::Region::Global {
                return fallback_depth;
            }
            let mut max_d = 0_u32;
            for &lit in clause.literals {
                if let Some(neg) = lit.negated() {
                    let d = trail.premise_depth(neg.column, neg.side, neg.value);
                    if d > max_d {
                        max_d = d;
                    }
                }
            }
            return max_d.min(fallback_depth);
        }
        if let Some(unit) = self.unit_of_id(id) {
            if unit.validity.region() != validity::Region::Global {
                return fallback_depth;
            }
            return unit
                .lit
                .negated()
                .map_or(0, |neg| {
                    trail.premise_depth(neg.column, neg.side, neg.value)
                })
                .min(fallback_depth);
        }

        fallback_depth
    }

    #[cfg(test)]
    pub(crate) fn arena_stats(&self) -> (usize, usize, usize) {
        (
            self.storage.headers.len(),
            self.storage.tombstones,
            self.storage.lits.len(),
        )
    }

    fn alloc_id(&mut self) -> trail::ClauseId {
        let id = trail::ClauseId::new(self.counters.next_id);
        self.counters.next_id = self.counters.next_id.saturating_add(1);
        id
    }

    fn slot_of_id(&self, id: trail::ClauseId) -> Option<usize> {
        let idx = self
            .storage
            .headers
            .binary_search_by_key(&id, |h| h.id)
            .ok()?;
        let hdr = self.storage.headers.get(idx)?;

        (hdr.state == ClauseState::Live).then_some(idx)
    }

    fn unit_of_id(&self, id: trail::ClauseId) -> Option<&UnitClause> {
        let idx = self
            .storage
            .units
            .binary_search_by_key(&id, |u| u.id)
            .ok()?;

        self.storage.units.get(idx)
    }

    fn header_lits(&self, hdr: &ClauseHeader) -> &[trail::Literal] {
        let start = hdr.offset as usize;
        let end = start.saturating_add(usize::from(hdr.len));

        self.storage.lits.get(start..end).unwrap_or(&[])
    }

    fn find_dedup(&self, norm: &[trail::Literal]) -> Option<trail::ClauseId> {
        let h = hash_literals(norm);
        let start = self.storage.dedup.partition_point(|&(k, _)| k < h);
        for &(k, id) in self.storage.dedup.get(start..).unwrap_or(&[]) {
            if k != h {
                break;
            }
            if norm.len() == 1 {
                if let Some(u) = self.unit_of_id(id)
                    && norm.first() == Some(&u.lit)
                {
                    return Some(id);
                }
            } else if let Some(slot) = self.slot_of_id(id)
                && let Some(hdr) = self.storage.headers.get(slot)
                && self.header_lits(hdr) == norm
            {
                return Some(id);
            }
        }

        None
    }

    fn insert_dedup(&mut self, norm: &[trail::Literal], id: trail::ClauseId) {
        let key = (hash_literals(norm), id);
        let pos = self.storage.dedup.partition_point(|&entry| entry < key);
        if self.storage.dedup.get(pos) != Some(&key) {
            self.storage.dedup.insert(pos, key);
        }
    }

    fn remove_dedup(&mut self, lits: &[trail::Literal], id: trail::ClauseId) {
        let key = (hash_literals(lits), id);
        if let Ok(pos) = self.storage.dedup.binary_search(&key) {
            self.storage.dedup.remove(pos);
        }
    }

    fn add_watch(&mut self, lit: trail::Literal, entry: WatchEntry) {
        let col_slot = lit.column.slot();
        if col_slot >= self.storage.watches.len() {
            self.storage
                .watches
                .resize_with(col_slot.saturating_add(1), ColumnWatches::default);
        }
        if let Some(cw) = self.storage.watches.get_mut(col_slot) {
            cw.side_mut(lit.side).push(entry);
        }
    }

    fn mark_tombstone(&mut self, slot: usize) {
        let Some(hdr) = self.storage.headers.get_mut(slot) else {
            return;
        };
        if hdr.state == ClauseState::Tombstone {
            return;
        }
        hdr.state = ClauseState::Tombstone;
        let id = hdr.id;
        let start = hdr.offset as usize;
        let len = usize::from(hdr.len);
        let end = start.saturating_add(len);
        let hash_opt = self.storage.lits.get(start..end).map(hash_literals);
        self.storage.live_clauses = self.storage.live_clauses.saturating_sub(1);
        self.storage.tombstones = self.storage.tombstones.saturating_add(1);
        self.storage.dead_lits = self.storage.dead_lits.saturating_add(len);
        if let Some(h) = hash_opt {
            let key = (h, id);
            if let Ok(pos) = self.storage.dedup.binary_search(&key) {
                self.storage.dedup.remove(pos);
            }
        }
    }

    fn maybe_compact(&mut self) {
        if self.storage.tombstones == 0 {
            return;
        }
        if self.storage.live_clauses == 0 {
            self.compact();
            return;
        }
        let total_headers = self.storage.headers.len();
        let header_ratio_exceeded = total_headers >= TOMBSTONE_COMPACT_MIN_HEADERS
            && self.storage.tombstones.saturating_mul(2) >= total_headers;
        let lit_ratio_exceeded = self.storage.lits.len() >= TOMBSTONE_COMPACT_MIN_LITS
            && self.storage.dead_lits.saturating_mul(2) >= self.storage.lits.len();
        if header_ratio_exceeded || lit_ratio_exceeded {
            self.compact();
        }
    }

    fn compact(&mut self) {
        for cw in &mut self.storage.watches {
            cw.lower.clear();
            cw.upper.clear();
        }
        if self.storage.live_clauses == 0 {
            self.storage.headers.clear();
            self.storage.lits.clear();
            self.storage.tombstones = 0;
            self.storage.dead_lits = 0;
            return;
        }

        let old_lits = std::mem::take(&mut self.storage.lits);
        let old_headers = std::mem::take(&mut self.storage.headers);
        let mut new_lits =
            Vec::with_capacity(old_lits.len().saturating_sub(self.storage.dead_lits));
        let mut new_headers = Vec::with_capacity(self.storage.live_clauses);

        for mut hdr in old_headers {
            if hdr.state == ClauseState::Tombstone {
                continue;
            }
            let start = hdr.offset as usize;
            let len = usize::from(hdr.len);
            let Some(slice) = old_lits.get(start..start.saturating_add(len)) else {
                continue;
            };
            if slice.len() < 2 {
                continue;
            }
            let Ok(new_offset) = u32::try_from(new_lits.len()) else {
                continue;
            };
            let w0 = usize::from(hdr.watch0).min(slice.len().saturating_sub(1));
            let mut w1 = usize::from(hdr.watch1).min(slice.len().saturating_sub(1));
            if w0 == w1 {
                w1 = (w0 + 1) % slice.len();
            }
            let Some(lit0) = slice.get(w0).copied() else {
                continue;
            };
            let Some(lit1) = slice.get(w1).copied() else {
                continue;
            };
            let Ok(new_slot) = u32::try_from(new_headers.len()) else {
                continue;
            };
            new_lits.extend_from_slice(slice);
            hdr.offset = new_offset;
            hdr.watch0 = u16::try_from(w0).unwrap_or(0);
            hdr.watch1 = u16::try_from(w1).unwrap_or(1);
            new_headers.push(hdr);
            self.add_watch(
                lit0,
                WatchEntry {
                    slot: new_slot,
                    blocker: lit1,
                },
            );
            self.add_watch(
                lit1,
                WatchEntry {
                    slot: new_slot,
                    blocker: lit0,
                },
            );
        }

        self.storage.lits = new_lits;
        self.storage.live_clauses = new_headers.len();
        self.storage.headers = new_headers;
        self.storage.tombstones = 0;
        self.storage.dead_lits = 0;
    }

    fn decay_activities(&mut self) {
        for hdr in &mut self.storage.headers {
            if hdr.state == ClauseState::Live {
                hdr.activity >>= 1;
            }
        }
    }

    fn prune_to_half(&mut self, live_clauses: &BTreeSet<trail::ClauseId>) {
        let target = (self.limits.max_clauses / 2).min(self.limits.max_clauses.saturating_sub(1));
        let pin_cap = self.limits.max_clauses / 2;

        let mut pinned_live = 0_usize;
        let mut pinned: Vec<(usize, ClauseHeader)> = Vec::new();
        let mut removable: Vec<(usize, ClauseHeader)> = Vec::new();

        for (slot, &hdr) in self.storage.headers.iter().enumerate() {
            if hdr.state == ClauseState::Tombstone {
                continue;
            }
            let is_pinned = hdr.len <= 3 || hdr.lbd <= 2;
            if live_clauses.contains(&hdr.id) {
                if is_pinned {
                    pinned_live = pinned_live.saturating_add(1);
                }
                continue;
            }
            if is_pinned {
                pinned.push((slot, hdr));
            } else {
                removable.push((slot, hdr));
            }
        }

        removable.sort_by(|(_, a), (_, b)| {
            b.lbd
                .cmp(&a.lbd)
                .then_with(|| a.activity.cmp(&b.activity))
                .then_with(|| a.age.cmp(&b.age))
                .then_with(|| a.id.cmp(&b.id))
        });

        let mut evict_slots = Vec::new();
        let mut remaining = self.storage.live_clauses;
        for (slot, _) in removable {
            if remaining <= target {
                break;
            }
            evict_slots.push(slot);
            remaining = remaining.saturating_sub(1);
        }

        if remaining > target {
            pinned.sort_by(|(_, a), (_, b)| {
                a.lbd
                    .cmp(&b.lbd)
                    .then_with(|| a.len.cmp(&b.len))
                    .then_with(|| b.activity.cmp(&a.activity))
                    .then_with(|| b.age.cmp(&a.age))
                    .then_with(|| a.id.cmp(&b.id))
            });
            let keep_pinned = pin_cap.saturating_sub(pinned_live);
            for (slot, _) in pinned.into_iter().skip(keep_pinned).rev() {
                if remaining <= target {
                    break;
                }
                evict_slots.push(slot);
                remaining = remaining.saturating_sub(1);
            }
        }

        for slot in evict_slots {
            self.mark_tombstone(slot);
        }
        self.maybe_compact();
    }
}

fn hash_literals(lits: &[trail::Literal]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for lit in lits {
        let side_tag = match lit.side {
            domain::Side::Lower => 1_u64,
            domain::Side::Upper => 2_u64,
        };
        h ^= u64::from(lit.column.get());
        h = h.wrapping_mul(0x0100_0000_01b3);
        h ^= side_tag;
        h = h.wrapping_mul(0x0100_0000_01b3);
        h ^= lit.value.cast_unsigned();
        h = h.wrapping_mul(0x0100_0000_01b3);
    }

    h
}

#[inline]
fn evaluate_lit(trail: &trail::DomainTrail, lit: trail::Literal) -> trail::LiteralState {
    trail
        .bounds(lit.column)
        .zip(trail.origin(lit.column))
        .map_or(trail::LiteralState::Open, |(b, orig)| lit.evaluate(b, orig))
}

#[inline]
const fn side_bit(side: domain::Side) -> u8 {
    match side {
        domain::Side::Lower => 1,
        domain::Side::Upper => 2,
    }
}

#[inline]
fn enqueue_bound(
    col: column::Id,
    tightened_side: domain::Side,
    watches: &[ColumnWatches],
    queued_mask: &mut [u8],
    queue: &mut VecDeque<(column::Id, domain::Side)>,
) {
    let slot = col.slot();
    let Some(cw) = watches.get(slot) else {
        return;
    };
    if cw.side(tightened_side.other()).is_empty() {
        return;
    }
    let bit = side_bit(tightened_side);
    if let Some(mask) = queued_mask.get_mut(slot)
        && (*mask & bit) == 0
    {
        *mask |= bit;
        queue.push_back((col, tightened_side));
    }
}

#[inline]
fn clear_queued_bit(col: column::Id, tightened_side: domain::Side, queued_mask: &mut [u8]) {
    if let Some(mask) = queued_mask.get_mut(col.slot()) {
        *mask &= !side_bit(tightened_side);
    }
}

#[inline]
fn take_column_watches(
    watches: &mut [ColumnWatches],
    col: column::Id,
    side: domain::Side,
) -> Option<Vec<WatchEntry>> {
    let cw = watches.get_mut(col.slot())?;
    let list = cw.side_mut(side);
    if list.is_empty() {
        None
    } else {
        Some(std::mem::take(list))
    }
}

#[inline]
fn write_watch(watches: &mut [WatchEntry], write_idx: &mut usize, entry: WatchEntry) {
    if let Some(dst) = watches.get_mut(*write_idx) {
        *dst = entry;
    }
    *write_idx = write_idx.saturating_add(1);
}

fn finish_taken_watches(
    watches_table: &mut [ColumnWatches],
    col: column::Id,
    side: domain::Side,
    mut watches: Vec<WatchEntry>,
    mut write_idx: usize,
    resume_from: usize,
) {
    let total = watches.len();
    for idx in resume_from..total {
        if let Some(item) = watches.get(idx).copied()
            && let Some(dst) = watches.get_mut(write_idx)
        {
            *dst = item;
            write_idx = write_idx.saturating_add(1);
        }
    }
    watches.truncate(write_idx);
    if let Some(cw) = watches_table.get_mut(col.slot()) {
        let dst = cw.side_mut(side);
        if dst.is_empty() {
            *dst = watches;
        } else {
            watches.append(dst);
            *dst = watches;
        }
    }
}

fn clause_asserting_depth(
    literals: &[trail::Literal],
    unit_idx: usize,
    trail: &trail::DomainTrail,
) -> u32 {
    let mut max_d = 0_u32;
    for (idx, &lit) in literals.iter().enumerate() {
        if idx == unit_idx {
            continue;
        }
        if let Some(neg) = lit.negated() {
            let d = trail.premise_depth(neg.column, neg.side, neg.value);
            if d > max_d {
                max_d = d;
            }
        }
    }

    max_d
}
