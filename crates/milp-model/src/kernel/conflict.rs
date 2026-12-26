//! Learned conflict clause store with 2-watched literal propagation, 1-UIP
//! resolution helper, and scope-safe global unit promotion.
//!
//! Includes unit-clause indexing so deduplicated unit literals promote cleanly
//! to [`validity::Region::Global`] and expired subtree-local units are evicted
//! before declining new global units. Unit clauses stay sorted by their
//! monotonically allocated [`trail::ClauseId`], so id lookups binary-search.
//!
//! The 1-UIP resolver keeps the falsification depth of every resolvent literal
//! alongside the resolvent and refreshes it only when a resolution step changes
//! the resolvent, so the per-entry current-level count, asserting-literal choice
//! and literal block distance all read cached depths.
//!
//! Marques-Silva, J. P. & Sakallah, K. A. (1999). GRASP: A search algorithm for
//! propositional satisfiability. IEEE Transactions on Computers.

use std::collections::BTreeMap;

use milp_core::clock;
use milp_core::invariant;
use milp_core::problem::objective;
use milp_core::space::{node as space_node, validity};
use milp_core::util;

use crate::kernel::{conflict_watch, trail};
use crate::policy;

mod resolve;

pub use self::resolve::LearnedClause;

/// Stored single-literal learned clause with explicit [`validity::Validity`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnitClause {
    /// Dense clause identifier.
    pub id: trail::ClauseId,
    /// Unit literal forced whenever `validity` holds.
    pub literal: trail::Literal,
    /// Level and subtree validity scope.
    pub validity: validity::Validity,
    /// Learned LBD score.
    pub lbd: u16,
    /// Insertion or refresh timestamp in deterministic sub-ticks.
    pub age: u64,
}

/// Outcome of conflict-store watched-literal propagation on [`trail::Trail`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConflictPropOutcome {
    /// Propagation completed without contradiction.
    Consistent {
        /// Number of bound literals applied to the trail.
        applied: usize,
    },
    /// A learned clause became falsified under current trail bounds.
    Conflict {
        /// Conflicting clause identifier.
        clause_id: trail::ClauseId,
        /// Clause literals ordered canonically for 1-UIP analysis.
        literals: Vec<trail::Literal>,
    },
    /// Propagation yielded cleanly upon reaching deterministic work budget.
    BudgetExpired {
        /// Number of bound literals applied prior to yielding.
        applied: usize,
    },
    /// Internal trail or propagation invariant failure.
    Invariant(invariant::Error),
}

/// Incremental trail-synced propagation cursor held by [`ConflictStore`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct PropagateSync {
    valid: bool,
    units_synced: bool,
    trail_len: usize,
    trail_serial: Option<trail::Serial>,
    level: Option<objective::LevelId>,
    lineage: Option<space_node::Lineage>,
}

impl PropagateSync {
    fn invalidate(&mut self) {
        self.valid = false;
        self.units_synced = false;
        self.trail_len = 0;
        self.trail_serial = None;
        self.level = None;
        self.lineage = None;
    }

    fn record(
        &mut self,
        trail_len: usize,
        trail: &trail::Trail,
        level: objective::LevelId,
        lineage: Option<&space_node::Lineage>,
        store_has_local: bool,
    ) {
        self.valid = true;
        self.units_synced = true;
        self.trail_len = trail_len;
        self.trail_serial = trail_len.checked_sub(1).and_then(|i| trail.serial_at(i));
        self.level = Some(level);
        self.lineage = if store_has_local {
            lineage.cloned()
        } else {
            None
        };
    }
}

/// Flat CSR literal-arena and indexed unit store for learned conflict clauses.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct ConflictStore {
    max_clauses: usize,
    max_width: usize,
    next_clause_id: u32,
    units: Vec<UnitClause>,
    local_units: usize,
    unit_index: BTreeMap<trail::Literal, usize>,
    arena: conflict_watch::WatchArena,
    sync: PropagateSync,
}

impl ConflictStore {
    /// Builds a [`ConflictStore`] governed by [`policy::KernelPolicy`].
    #[must_use]
    pub fn from_policy(kernel: &policy::KernelPolicy) -> Self {
        Self::with_limits(
            kernel.max_clauses.as_usize(),
            kernel.max_clause_width.as_usize(),
        )
    }

    /// Builds a [`ConflictStore`] with explicit clause and literal width bounds.
    #[must_use]
    pub fn with_limits(max_clauses: usize, max_width: usize) -> Self {
        Self {
            max_clauses: max_clauses.max(1),
            max_width: max_width.max(2),
            next_clause_id: 0,
            units: Vec::new(),
            local_units: 0,
            unit_index: BTreeMap::new(),
            arena: conflict_watch::WatchArena::new(),
            sync: PropagateSync::default(),
        }
    }

    /// Returns the configured maximum number of stored clauses.
    #[must_use]
    pub const fn max_clauses(&self) -> usize {
        self.max_clauses
    }

    /// Returns the configured maximum width for newly learned non-unit clauses.
    #[must_use]
    pub const fn max_width(&self) -> usize {
        self.max_width
    }

    /// Clears all stored unit and multi-literal clauses while preserving configured limits and
    /// monotonic clause identifiers.
    pub fn clear(&mut self) {
        self.units.clear();
        self.local_units = 0;
        self.unit_index.clear();
        self.arena.clear();
        self.sync.invalidate();
    }

    /// Number of stored unit clauses.
    #[must_use]
    pub fn unit_count(&self) -> usize {
        self.units.len()
    }

    /// Number of stored unit clauses scoped to [`validity::Region::Below`].
    #[must_use]
    pub const fn local_unit_count(&self) -> usize {
        self.local_units
    }

    /// Active stored unit clauses slice.
    #[must_use]
    pub fn units(&self) -> &[UnitClause] {
        &self.units
    }

    /// Number of live multi-literal watched clauses.
    #[must_use]
    pub const fn live_multi_count(&self) -> usize {
        self.arena.live_count()
    }

    /// Number of live multi-literal clauses scoped to [`validity::Region::Below`].
    #[must_use]
    pub const fn local_multi_count(&self) -> usize {
        self.arena.local_count()
    }

    /// Returns `true` when any subtree-local [`validity::Region::Below`] unit or multi-literal
    /// clause is currently stored.
    #[must_use]
    pub const fn has_local_clauses(&self) -> bool {
        self.local_units > 0 || self.arena.local_count() > 0
    }

    /// Returns stored literals for `id`, searching both `units` and multi-literal clauses,
    /// or `None` when `id` is not present.
    fn clause_slice(&self, id: trail::ClauseId) -> Option<&[trail::Literal]> {
        if let Some(u) = self.unit_by_id(id) {
            return Some(std::slice::from_ref(&u.literal));
        }

        self.arena.clause_slice(id)
    }

    /// Returns stored validity scope for `id`, if present.
    #[must_use]
    pub fn clause_validity(&self, id: trail::ClauseId) -> Option<validity::Validity> {
        if let Some(u) = self.unit_by_id(id) {
            return Some(u.validity);
        }

        self.arena.clause_validity(id)
    }

    /// Unit clause with identifier `id`; `units` is ordered by strictly increasing id
    /// because ids are allocated monotonically and removals preserve order.
    fn unit_by_id(&self, id: trail::ClauseId) -> Option<&UnitClause> {
        let idx = self.units.binary_search_by_key(&id, |u| u.id).ok()?;
        self.units.get(idx)
    }

    /// Inserts a normalized conflict clause, performing:
    /// - Unit deduplication via its unit-clause index and promotion of
    ///   matching units to [`validity::Region::Global`] when applicable.
    /// - Eviction of expired local subtree units when the unit store reaches
    ///   `max_clauses`, preserving active/global units.
    ///
    /// Returns `None` for a symmetry-tainted clause that is not restricted to a node: it may cut
    /// off symmetric solutions elsewhere in the tree.
    pub fn insert_with_lbd(
        &mut self,
        literals: &[trail::Literal],
        guard: validity::ValidityGuard,
        lbd: u16,
        level: objective::LevelId,
        current_lineage: Option<&space_node::Lineage>,
        clock: &mut clock::DetClock,
    ) -> Option<trail::ClauseId> {
        let validity = guard.validity();
        if guard.is_sym_tainted() && validity.region() == validity::Region::Global {
            return None;
        }
        let norm = trail::normalize_disjunction(literals);
        if norm.is_empty() {
            return None;
        }
        clock.record(clock::CounterFamily::Propagation, util::sat_u64(norm.len()));
        let age = clock.spent_sub_ticks();
        let scope = conflict_watch::EvalScope {
            level,
            lineage: current_lineage,
        };

        let had_local = self.has_local_clauses();
        if norm.len() == 1 {
            let lit = *norm.first()?;
            if let Some(&existing_idx) = self.unit_index.get(&lit)
                && let Some(existing) = self.units.get_mut(existing_idx)
            {
                let old_validity = existing.validity;
                let was_local = matches!(existing.validity.region(), validity::Region::Below(_));
                existing.lbd = existing.lbd.min(lbd);
                existing.age = age;
                existing.validity = conflict_watch::promote_validity(existing.validity, validity);
                let is_local = matches!(existing.validity.region(), validity::Region::Below(_));
                if was_local && !is_local {
                    self.local_units = self.local_units.saturating_sub(1);
                } else if !was_local && is_local {
                    self.local_units = self.local_units.saturating_add(1);
                }
                let existing_id = existing.id;
                let validity_changed = existing.validity != old_validity;
                if validity_changed {
                    self.sync.units_synced = false;
                    if !had_local && self.has_local_clauses() {
                        self.sync.invalidate();
                    }
                }
                return Some(existing_id);
            }

            if self.units.len() >= self.max_clauses {
                self.evict_expired_or_local_units(scope, validity.region());
                if self.units.len() >= self.max_clauses {
                    return None;
                }
            }

            let id = self.allocate_id()?;
            let slot = self.units.len();
            self.units.push(UnitClause {
                id,
                literal: lit,
                validity,
                lbd,
                age,
            });
            if matches!(validity.region(), validity::Region::Below(_)) {
                self.local_units = self.local_units.saturating_add(1);
            }
            self.unit_index.insert(lit, slot);
            self.sync.units_synced = false;
            if !had_local && self.has_local_clauses() {
                self.sync.invalidate();
            }
            return Some(id);
        }

        if norm.len() > self.max_width {
            return None;
        }

        if let Some(existing_id) = self.arena.bump_duplicate(&norm, lbd, age, validity) {
            if !had_local && self.has_local_clauses() {
                self.sync.invalidate();
            }
            return Some(existing_id);
        }

        if self.arena.live_count() >= self.max_clauses {
            self.arena.prune_for_capacity(self.max_clauses);
        }
        if self.arena.live_count() >= self.max_clauses {
            return None;
        }

        let id = self.allocate_id()?;
        self.arena.push_clause(&norm, id, lbd, age, validity)?;
        if !had_local && self.has_local_clauses() {
            self.sync.invalidate();
        }

        Some(id)
    }

    /// Drops clauses invalid at `level` and optional `lineage`, compacting storage.
    pub fn retain_for_level(
        &mut self,
        level: objective::LevelId,
        lineage: Option<&space_node::Lineage>,
    ) {
        let scope = conflict_watch::EvalScope { level, lineage };
        self.retain_valid(|v| conflict_watch::is_clause_valid(v, scope));
    }

    /// Retains only clauses whose [`validity::Validity`] satisfies `keep`, compacting storage.
    pub fn retain_valid(&mut self, mut keep: impl FnMut(validity::Validity) -> bool) {
        self.retain_units(&mut keep);
        self.arena.retain_where(keep);
        self.sync.invalidate();
    }

    fn retain_units(&mut self, mut keep: impl FnMut(validity::Validity) -> bool) {
        let before = self.units.len();
        self.units.retain(|u| keep(u.validity));
        if self.units.len() != before {
            self.rebuild_unit_index();
        }
    }

    /// Immediately drops any subtree-local clauses scoped `Below(node_id)` when `node_id` closes.
    ///
    /// Returns in `O(1)` when no subtree-local clauses are stored.
    pub fn prune_closed_node(&mut self, node_id: space_node::NodeId) {
        if !self.has_local_clauses() {
            return;
        }
        if self.local_units > 0 {
            self.retain_units(|v| v.region() != validity::Region::Below(node_id));
        }
        self.arena.prune_closed_node(node_id);
        self.sync.invalidate();
    }

    /// Drops subtree-local `Below(_)` clauses invalid on every lineage in `lineages` (or at
    /// `level`) while returning in `O(1)` when no subtree-local clauses exist and leaving valid
    /// `Global` clauses intact.
    pub fn retain_for_open_lineages(
        &mut self,
        level: objective::LevelId,
        lineages: &[&space_node::Lineage],
    ) {
        if !self.has_local_clauses() {
            return;
        }
        if self.local_units > 0 {
            self.retain_units(|v| {
                conflict_watch::is_clause_valid_for_any_lineage(v, level, lineages)
            });
        }
        self.arena.retain_for_open_lineages(level, lineages);
        self.sync.invalidate();
    }

    /// Propagates valid unit and 2-watched clauses over `trail` while charging `clock`.
    ///
    /// Tracks the last fully processed trail prefix and scope so repeated calls on an
    /// extending trail at the same `(level, lineage)` skip already-applied units and resume
    /// watched-literal scanning from the previous cursor.
    pub fn propagate(
        &mut self,
        trail: &mut trail::Trail,
        level: objective::LevelId,
        lineage: Option<&space_node::Lineage>,
        clock: &mut clock::DetClock,
    ) -> ConflictPropOutcome {
        let mut applied = 0_usize;
        let scope = conflict_watch::EvalScope { level, lineage };
        let has_local = self.has_local_clauses();
        let scope_matches = self.sync.valid
            && self.sync.level == Some(level)
            && (!has_local || self.sync.lineage.as_ref() == lineage);
        let trail_matches = scope_matches
            && trail.len() >= self.sync.trail_len
            && self
                .sync
                .trail_len
                .checked_sub(1)
                .is_none_or(|idx| trail.serial_at(idx) == self.sync.trail_serial);

        let (run_units, mut cursor) = if trail_matches {
            (!self.sync.units_synced, self.sync.trail_len)
        } else {
            self.sync.invalidate();
            (true, 0_usize)
        };

        // Pass 1: apply active unit clauses valid at (level, lineage).
        if run_units {
            for unit in &self.units {
                if clock.is_frame_expired() {
                    self.sync.invalidate();
                    return ConflictPropOutcome::BudgetExpired { applied };
                }
                clock.record(clock::CounterFamily::Propagation, 1);
                if !conflict_watch::is_clause_valid(unit.validity, scope) {
                    continue;
                }
                match trail.propagate(unit.literal, trail::TrailReason::Clause { id: unit.id }) {
                    Ok(trail::TightenOutcome::Tightened) => applied = applied.saturating_add(1),
                    Ok(trail::TightenOutcome::Unchanged) => {}
                    Ok(trail::TightenOutcome::Conflict) => {
                        self.sync.invalidate();
                        return ConflictPropOutcome::Conflict {
                            clause_id: unit.id,
                            literals: vec![unit.literal],
                        };
                    }
                    Err(_err) => {
                        self.sync.invalidate();
                        return ConflictPropOutcome::Invariant(invariant::Error::new(
                            &"conflict::propagate::unit",
                        ));
                    }
                }
            }
        }

        // Pass 2a: sync newly inserted or compacted clauses against current trail/model boxes.
        if let Some(stop) = self
            .arena
            .sync_pending_watches(trail, scope, &mut applied, clock)
        {
            self.sync.invalidate();
            return map_stop(stop, applied);
        }

        // Pass 2b: event-driven 2-watched literal propagation over active trail tightenings.
        while cursor < trail.len() {
            if clock.is_frame_expired() {
                self.sync.record(cursor, trail, level, lineage, has_local);
                return ConflictPropOutcome::BudgetExpired { applied };
            }
            let Some(&entry) = trail.entries().get(cursor) else {
                break;
            };
            cursor = cursor.saturating_add(1);
            let trigger = conflict_watch::WatchTrigger {
                col_slot: entry.column.slot(),
                lit_side: entry.side.other(),
            };
            if let Some(stop) =
                self.arena
                    .process_watch_list(trigger, trail, scope, &mut applied, clock)
            {
                self.sync.invalidate();
                return map_stop(stop, applied);
            }
        }

        self.sync.record(cursor, trail, level, lineage, has_local);

        ConflictPropOutcome::Consistent { applied }
    }

    fn evict_expired_or_local_units(
        &mut self,
        scope: conflict_watch::EvalScope<'_>,
        incoming_region: validity::Region,
    ) {
        self.units.retain(|u| {
            u.validity.region() == validity::Region::Global
                || conflict_watch::is_clause_valid(u.validity, scope)
        });
        if self.units.len() >= self.max_clauses && incoming_region == validity::Region::Global {
            // If every local unit is live at current lineage, evict the oldest/highest-LBD
            // local unit so a permanent Global unit is never sacrificed for a local unit.
            let candidate = self
                .units
                .iter()
                .enumerate()
                .filter(|(_, u)| u.validity.region() != validity::Region::Global)
                .max_by(|(_, a), (_, b)| {
                    a.lbd
                        .cmp(&b.lbd)
                        .then_with(|| b.age.cmp(&a.age))
                        .then_with(|| b.id.cmp(&a.id))
                })
                .map(|(idx, _)| idx);
            if let Some(idx) = candidate {
                let _ = self.units.remove(idx);
            }
        }
        self.rebuild_unit_index();
    }

    fn rebuild_unit_index(&mut self) {
        self.unit_index.clear();
        let mut local_units = 0_usize;
        for (idx, u) in self.units.iter().enumerate() {
            self.unit_index.insert(u.literal, idx);
            if matches!(u.validity.region(), validity::Region::Below(_)) {
                local_units = local_units.saturating_add(1);
            }
        }
        self.local_units = local_units;
    }

    fn allocate_id(&mut self) -> Option<trail::ClauseId> {
        let id = trail::ClauseId::new(self.next_clause_id);
        self.next_clause_id = self.next_clause_id.checked_add(1)?;

        Some(id)
    }
}

fn map_stop(stop: conflict_watch::PropagateStop, applied: usize) -> ConflictPropOutcome {
    match stop {
        conflict_watch::PropagateStop::Conflict {
            clause_id,
            literals,
        } => ConflictPropOutcome::Conflict {
            clause_id,
            literals,
        },
        conflict_watch::PropagateStop::BudgetExpired => {
            ConflictPropOutcome::BudgetExpired { applied }
        }
        conflict_watch::PropagateStop::Invariant(err) => ConflictPropOutcome::Invariant(err),
    }
}

#[cfg(test)]
mod tests;
