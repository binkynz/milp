//! Exact dual-proof conflict extraction, 1-UIP trail resolution, conflict clause database,
//! watched-literal propagation, and objective-cutoff domain tightening.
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

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use milp_core::model::{column, level};
use milp_core::space::{node as space_node, validity};
use milp_lp::structure;

use crate::node::{explain, trail};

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

/// Learned conflict clause stored in [`ConflictClauseStore`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConflictClause {
    /// Unique clause identifier.
    pub id: trail::ClauseId,
    /// Normalized disjunction of bound literals.
    pub literals: Vec<trail::Literal>,
    /// trail::Literal Block Distance (distinct decision levels in clause, `>= 1`).
    pub lbd: u16,
    /// VSIDS-style clause activity score.
    pub activity: u64,
    /// Insertion sequence age.
    pub age: u64,
    /// Level-reach and search-region validity scope.
    pub validity: validity::Validity,
    watch0: usize,
    watch1: usize,
}

impl ConflictClause {
    /// Creates a [`ConflictClause`] with watched indices initialized to `(0, 1)`.
    #[must_use]
    pub fn new(
        id: trail::ClauseId,
        literals: Vec<trail::Literal>,
        lbd: u16,
        activity: u64,
        age: u64,
        validity: validity::Validity,
    ) -> Self {
        Self {
            id,
            literals,
            lbd,
            activity,
            age,
            validity,
            watch0: 0,
            watch1: 1,
        }
    }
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

#[derive(Clone, Debug, Default)]
struct ClauseStorage {
    units: Vec<UnitClause>,
    clauses: BTreeMap<trail::ClauseId, ConflictClause>,
    watches: BTreeMap<column::Id, Vec<trail::ClauseId>>,
    dedup: BTreeMap<Vec<trail::Literal>, trail::ClauseId>,
}

/// Persistent deterministic conflict-clause store with 2-watched-literal propagation and
/// LBD/activity eviction.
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

    /// Returns the number of stored non-unit clauses.
    #[must_use]
    pub fn clause_count(&self) -> usize {
        self.storage.clauses.len()
    }

    /// Returns a reference to stored unit clauses.
    #[must_use]
    pub fn units(&self) -> &[UnitClause] {
        &self.storage.units
    }

    /// Looks up a non-unit clause by [`trail::ClauseId`].
    #[must_use]
    pub fn get(&self, id: trail::ClauseId) -> Option<&ConflictClause> {
        self.storage.clauses.get(&id)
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
        if norm.is_empty() || norm.len() > self.limits.max_width {
            return None;
        }

        if let Some(&existing_id) = self.storage.dedup.get(&norm) {
            if let Some(clause) = self.storage.clauses.get_mut(&existing_id) {
                clause.activity = clause.activity.saturating_add(RESOLVED_BUMP);
                clause.lbd = clause.lbd.min(lbd.max(1));
                if validity_scope.region() == validity::Region::Global
                    && validity_scope.reach().covers(clause.validity.reach())
                {
                    clause.validity = validity_scope;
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
            self.storage.dedup.insert(norm, id);
            self.storage
                .units
                .push(UnitClause::new(id, lit, validity_scope));
            return Some(id);
        }

        if self.storage.clauses.len() >= self.limits.max_clauses {
            self.prune_to_half(live_clauses);
        }
        if self.storage.clauses.len() >= self.limits.max_clauses {
            return None;
        }

        let id = self.alloc_id();
        let age = self.counters.next_age;
        self.counters.next_age = self.counters.next_age.saturating_add(1);
        let c0 = norm.first().map(|l| l.column)?;
        let c1 = norm.get(1).map(|l| l.column)?;

        let clause = ConflictClause {
            id,
            literals: norm.clone(),
            lbd: lbd.max(1),
            activity: INITIAL_ACTIVITY,
            age,
            validity: validity_scope,
            watch0: 0,
            watch1: 1,
        };
        self.storage.dedup.insert(norm, id);
        self.storage.clauses.insert(id, clause);
        self.add_watch(c0, id);
        if c1 != c0 {
            self.add_watch(c1, id);
        }

        self.counters.learned_since_decay = self.counters.learned_since_decay.saturating_add(1);
        if self.counters.learned_since_decay >= DECAY_PERIOD {
            self.counters.learned_since_decay = 0;
            self.decay_activities();
        }

        Some(id)
    }

    /// Returns `true` when neither unit nor learned multi-literal clauses are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.storage.units.is_empty() && self.storage.clauses.is_empty()
    }

    /// Removes clauses whose validity no longer holds at `level` (for level transitions).
    pub fn drop_level(&mut self, level: level::Id) {
        self.retain_valid_with(|v| v.reach().holds_at(level));
    }

    /// Removes clauses and units whose [`validity::Validity`] fails `pred`, keeping `dedup`
    /// synchronized for both non-unit clauses and unit clauses.
    pub fn retain_valid_with<F>(&mut self, mut pred: F)
    where
        F: FnMut(validity::Validity) -> bool,
    {
        let mut kept_units = Vec::with_capacity(self.storage.units.len());
        for unit in self.storage.units.drain(..) {
            if pred(unit.validity) {
                kept_units.push(unit);
            } else {
                self.storage.dedup.remove(&[unit.lit][..]);
            }
        }
        self.storage.units = kept_units;

        let drop_ids: Vec<trail::ClauseId> = self
            .storage
            .clauses
            .iter()
            .filter(|(_, c)| !pred(c.validity))
            .map(|(&id, _)| id)
            .collect();
        for id in drop_ids {
            self.remove_clause(id);
        }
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
        let mut queue: VecDeque<column::Id> = VecDeque::new();
        let mut in_queue: BTreeSet<column::Id> = BTreeSet::new();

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
                            if in_queue.insert(lit.column) {
                                queue.push_back(lit.column);
                            }
                        }
                        trail::TightenOutcome::Unchanged => {}
                    }
                }
            }
        }

        if self.storage.clauses.is_empty() {
            return ClausePropagationOutcome::Holds { tightened, steps };
        }

        for entry in trail.entries() {
            if in_queue.insert(entry.column) {
                queue.push_back(entry.column);
            }
        }
        // Skip watched-clause scans when trail is empty and no unit clause tightened a bound.
        if queue.is_empty() {
            return ClausePropagationOutcome::Holds { tightened, steps };
        }

        while let Some(col) = queue.pop_front() {
            in_queue.remove(&col);
            let watch_ids = self.storage.watches.get(&col).cloned().unwrap_or_default();
            let mut requeue_self = false;

            for cid in watch_ids {
                if steps >= sweep_cap {
                    return ClausePropagationOutcome::Holds { tightened, steps };
                }
                let Some(clause) = self.storage.clauses.get(&cid).cloned() else {
                    continue;
                };
                if !structure::is_valid_at(clause.validity, level, lineage) {
                    continue;
                }

                let len = clause.literals.len();
                let w0 = clause.watch0.min(len.saturating_sub(1));
                let mut w1 = clause.watch1.min(len.saturating_sub(1));
                if w0 == w1 && len >= 2 {
                    w1 = (w0 + 1) % len;
                }

                let Some(lit0) = clause.literals.get(w0).copied() else {
                    continue;
                };
                let Some(lit1) = clause.literals.get(w1).copied() else {
                    continue;
                };

                steps = steps.saturating_add(2);
                let s0 = trail
                    .bounds(lit0.column)
                    .zip(trail.origin(lit0.column))
                    .map_or(trail::LiteralState::Open, |(b, orig)| {
                        lit0.evaluate(b, orig)
                    });
                let s1 = trail
                    .bounds(lit1.column)
                    .zip(trail.origin(lit1.column))
                    .map_or(trail::LiteralState::Open, |(b, orig)| {
                        lit1.evaluate(b, orig)
                    });
                if s0 == trail::LiteralState::Satisfied || s1 == trail::LiteralState::Satisfied {
                    continue;
                }

                let mut new_w0 = w0;
                let mut new_w1 = w1;
                let mut new_s0 = s0;
                let mut new_s1 = s1;

                if new_s0 == trail::LiteralState::Falsified {
                    for idx in 0..len {
                        if idx == new_w0 || idx == new_w1 {
                            continue;
                        }
                        steps = steps.saturating_add(1);
                        if let Some(cand) = clause.literals.get(idx).copied()
                            && let (Some(b), Some(orig)) =
                                (trail.bounds(cand.column), trail.origin(cand.column))
                        {
                            let st = cand.evaluate(b, orig);
                            if st != trail::LiteralState::Falsified {
                                new_w0 = idx;
                                new_s0 = st;
                                break;
                            }
                        }
                    }
                }
                if new_s0 != trail::LiteralState::Satisfied
                    && new_s1 == trail::LiteralState::Falsified
                {
                    for idx in 0..len {
                        if idx == new_w0 || idx == new_w1 {
                            continue;
                        }
                        steps = steps.saturating_add(1);
                        if let Some(cand) = clause.literals.get(idx).copied()
                            && let (Some(b), Some(orig)) =
                                (trail.bounds(cand.column), trail.origin(cand.column))
                        {
                            let st = cand.evaluate(b, orig);
                            if st != trail::LiteralState::Falsified {
                                new_w1 = idx;
                                new_s1 = st;
                                break;
                            }
                        }
                    }
                }

                if new_w0 != w0 || new_w1 != w1 {
                    let old_c0 = lit0.column;
                    let old_c1 = lit1.column;
                    let new_c0 = clause.literals.get(new_w0).map_or(old_c0, |l| l.column);
                    let new_c1 = clause.literals.get(new_w1).map_or(old_c1, |l| l.column);
                    if let Some(slot) = self.storage.clauses.get_mut(&cid) {
                        slot.watch0 = new_w0;
                        slot.watch1 = new_w1;
                    }
                    if old_c0 != new_c0 && old_c0 != new_c1 {
                        self.remove_watch(old_c0, cid);
                    }
                    if old_c1 != new_c0 && old_c1 != new_c1 {
                        self.remove_watch(old_c1, cid);
                    }
                    if new_c0 != old_c0 && new_c0 != old_c1 {
                        self.add_watch(new_c0, cid);
                    }
                    if new_c1 != new_c0 && new_c1 != old_c0 && new_c1 != old_c1 {
                        self.add_watch(new_c1, cid);
                    }
                }

                if new_s0 == trail::LiteralState::Satisfied
                    || new_s1 == trail::LiteralState::Satisfied
                {
                    continue;
                }

                match (new_s0, new_s1) {
                    (trail::LiteralState::Falsified, trail::LiteralState::Falsified) => {
                        if let Some(slot) = self.storage.clauses.get_mut(&cid) {
                            slot.activity = slot.activity.saturating_add(WATCH_BUMP);
                        }
                        return ClausePropagationOutcome::Conflict { clause: cid, steps };
                    }
                    (trail::LiteralState::Open, trail::LiteralState::Falsified)
                    | (trail::LiteralState::Falsified, trail::LiteralState::Open) => {
                        if let Some(slot) = self.storage.clauses.get_mut(&cid) {
                            slot.activity = slot.activity.saturating_add(WATCH_BUMP);
                        }
                        let unit_idx = if new_s0 == trail::LiteralState::Open {
                            new_w0
                        } else {
                            new_w1
                        };
                        let Some(unit_lit) = clause.literals.get(unit_idx).copied() else {
                            continue;
                        };
                        let asserting_depth =
                            if clause.validity.region() == validity::Region::Global {
                                clause_asserting_depth(&clause.literals, unit_idx, trail.entries())
                                    .min(depth)
                            } else {
                                depth
                            };
                        match trail.tighten(
                            unit_lit.column,
                            unit_lit.side,
                            unit_lit.value,
                            asserting_depth,
                            trail::TrailReason::Clause { id: cid },
                            clause.validity,
                        ) {
                            trail::TightenOutcome::Empty => {
                                return ClausePropagationOutcome::Conflict { clause: cid, steps };
                            }
                            trail::TightenOutcome::Tightened => {
                                tightened = tightened.saturating_add(1);
                                if unit_lit.column == col {
                                    requeue_self = true;
                                } else if in_queue.insert(unit_lit.column) {
                                    queue.push_back(unit_lit.column);
                                }
                            }
                            trail::TightenOutcome::Unchanged => {}
                        }
                    }
                    _ => {}
                }
            }

            if requeue_self && in_queue.insert(col) {
                queue.push_back(col);
            }
        }

        ClausePropagationOutcome::Holds { tightened, steps }
    }

    pub(crate) fn clause_conflict_depth(
        &self,
        id: trail::ClauseId,
        trail: &trail::DomainTrail,
        fallback_depth: u32,
    ) -> u32 {
        let entries = trail.entries();
        if let Some(clause) = self.storage.clauses.get(&id) {
            if clause.validity.region() != validity::Region::Global {
                return fallback_depth;
            }
            let mut max_d = 0_u32;
            for &lit in &clause.literals {
                if let Some(neg) = lit.negated() {
                    let d = explain::premise_depth(neg.column, neg.side, neg.value, entries);
                    if d > max_d {
                        max_d = d;
                    }
                }
            }
            return max_d.min(fallback_depth);
        }
        if let Some(unit) = self.storage.units.iter().find(|u| u.id == id) {
            if unit.validity.region() != validity::Region::Global {
                return fallback_depth;
            }
            return unit
                .lit
                .negated()
                .map_or(0, |neg| {
                    explain::premise_depth(neg.column, neg.side, neg.value, entries)
                })
                .min(fallback_depth);
        }

        fallback_depth
    }

    fn alloc_id(&mut self) -> trail::ClauseId {
        let id = trail::ClauseId::new(self.counters.next_id);
        self.counters.next_id = self.counters.next_id.saturating_add(1);
        id
    }

    fn add_watch(&mut self, col: column::Id, id: trail::ClauseId) {
        let list = self.storage.watches.entry(col).or_default();
        if !list.contains(&id) {
            list.push(id);
        }
    }

    fn remove_watch(&mut self, col: column::Id, id: trail::ClauseId) {
        if let Some(list) = self.storage.watches.get_mut(&col) {
            list.retain(|&c| c != id);
        }
    }

    fn remove_clause(&mut self, id: trail::ClauseId) {
        if let Some(clause) = self.storage.clauses.remove(&id) {
            self.storage.dedup.remove(&clause.literals);
            if let Some(l0) = clause.literals.get(clause.watch0) {
                self.remove_watch(l0.column, id);
            }
            if let Some(l1) = clause.literals.get(clause.watch1) {
                self.remove_watch(l1.column, id);
            }
        }
    }

    fn decay_activities(&mut self) {
        for clause in self.storage.clauses.values_mut() {
            clause.activity >>= 1;
        }
    }

    fn prune_to_half(&mut self, live_clauses: &BTreeSet<trail::ClauseId>) {
        let target = (self.limits.max_clauses / 2).min(self.limits.max_clauses.saturating_sub(1));
        let pin_cap = self.limits.max_clauses / 2;

        let mut pinned_live = 0_usize;
        let mut pinned: Vec<&ConflictClause> = Vec::new();
        let mut removable: Vec<&ConflictClause> = Vec::new();

        for clause in self.storage.clauses.values() {
            let is_pinned = clause.literals.len() <= 3 || clause.lbd <= 2;
            if live_clauses.contains(&clause.id) {
                if is_pinned {
                    pinned_live = pinned_live.saturating_add(1);
                }
                continue;
            }
            if is_pinned {
                pinned.push(clause);
            } else {
                removable.push(clause);
            }
        }

        removable.sort_by(|a, b| {
            b.lbd
                .cmp(&a.lbd)
                .then_with(|| a.activity.cmp(&b.activity))
                .then_with(|| a.age.cmp(&b.age))
                .then_with(|| a.id.cmp(&b.id))
        });

        let mut evict_ids = Vec::new();
        let mut remaining = self.storage.clauses.len();
        for clause in removable {
            if remaining <= target {
                break;
            }
            evict_ids.push(clause.id);
            remaining = remaining.saturating_sub(1);
        }

        if remaining > target {
            pinned.sort_by(|a, b| {
                a.lbd
                    .cmp(&b.lbd)
                    .then_with(|| a.literals.len().cmp(&b.literals.len()))
                    .then_with(|| b.activity.cmp(&a.activity))
                    .then_with(|| b.age.cmp(&a.age))
                    .then_with(|| a.id.cmp(&b.id))
            });
            let keep_pinned = pin_cap.saturating_sub(pinned_live);
            for clause in pinned.into_iter().skip(keep_pinned).rev() {
                if remaining <= target {
                    break;
                }
                evict_ids.push(clause.id);
                remaining = remaining.saturating_sub(1);
            }
        }

        for id in evict_ids {
            self.remove_clause(id);
        }
    }
}

fn clause_asserting_depth(
    literals: &[trail::Literal],
    unit_idx: usize,
    entries: &[trail::TrailEntry],
) -> u32 {
    let mut max_d = 0_u32;
    for (idx, &lit) in literals.iter().enumerate() {
        if idx == unit_idx {
            continue;
        }
        if let Some(neg) = lit.negated() {
            let d = explain::premise_depth(neg.column, neg.side, neg.value, entries);
            if d > max_d {
                max_d = d;
            }
        }
    }

    max_d
}
