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
use milp_core::domain;
use milp_core::problem::{column, objective};
use milp_core::space::{node as space_node, validity};

use crate::kernel::{conflict_watch, model, trail};
use crate::policy;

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
}

/// Learned clause returned by 1-UIP conflict resolution.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LearnedClause {
    /// Normalized disjunction (first entry is highest-level; 1-UIP when unique at current depth).
    pub literals: Vec<trail::Literal>,
    /// Pivot literal (asserting 1-UIP only when `backtrack_level` is below current depth).
    pub asserting: trail::Literal,
    /// Backtrack level (below current depth only when a unique current-level literal remained).
    pub backtrack_level: u32,
    /// Literal block distance across trail decision levels.
    pub lbd: u16,
    /// Clause identifiers resolved from [`trail::TrailReason::Clause`] premises during 1-UIP.
    pub resolved_clauses: Vec<trail::ClauseId>,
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

    fn clause_slice(&self, id: trail::ClauseId) -> Option<&[trail::Literal]> {
        if let Some(u) = self.unit_by_id(id) {
            return Some(std::slice::from_ref(&u.literal));
        }

        self.arena.clause_slice(id)
    }

    /// Returns stored literals for `id`, searching both `units` and multi-literal clauses.
    #[must_use]
    pub fn clause_literals(&self, id: trail::ClauseId) -> Vec<trail::Literal> {
        self.clause_slice(id).unwrap_or(&[]).to_vec()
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
    pub fn insert_with_lbd(
        &mut self,
        literals: &[trail::Literal],
        validity: validity::Validity,
        lbd: u16,
        level: objective::LevelId,
        current_lineage: Option<&space_node::Lineage>,
        clock: &mut clock::DetClock,
    ) -> Option<trail::ClauseId> {
        let norm = trail::normalize_disjunction(literals);
        if norm.is_empty() {
            return None;
        }
        clock.record(
            clock::CounterFamily::Propagation,
            u64::try_from(norm.len()).unwrap_or(u64::MAX),
        );
        let age = clock.spent_sub_ticks();
        let scope = conflict_watch::EvalScope {
            level,
            lineage: current_lineage,
        };

        if norm.len() == 1 {
            let lit = *norm.first()?;
            if let Some(&existing_idx) = self.unit_index.get(&lit)
                && let Some(existing) = self.units.get_mut(existing_idx)
            {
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
                return Some(existing.id);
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
            return Some(id);
        }

        if norm.len() > self.max_width {
            return None;
        }

        if let Some(existing_id) = self.arena.bump_duplicate(&norm, lbd, age, validity) {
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
    }

    /// Drops subtree-local `Below(_)` clauses invalid on `lineage` (or at `level`) without
    /// scanning storage when no subtree-local clauses exist and without dropping valid `Global`
    /// clauses.
    pub fn retain_for_open_lineage(
        &mut self,
        level: objective::LevelId,
        lineage: Option<&space_node::Lineage>,
    ) {
        self.retain_for_open_lineages(level, lineage.as_slice());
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
    }

    /// Propagates valid unit and 2-watched clauses over `trail` while charging `clock`.
    pub fn propagate(
        &mut self,
        trail: &mut trail::Trail,
        level: objective::LevelId,
        lineage: Option<&space_node::Lineage>,
        clock: &mut clock::DetClock,
    ) -> ConflictPropOutcome {
        let mut applied = 0_usize;
        let scope = conflict_watch::EvalScope { level, lineage };

        // Pass 1: apply active unit clauses valid at (level, lineage).
        for unit in &self.units {
            if clock.is_frame_expired() {
                return ConflictPropOutcome::BudgetExpired { applied };
            }
            clock.record(clock::CounterFamily::Propagation, 1);
            if !conflict_watch::is_clause_valid(unit.validity, scope) {
                continue;
            }
            match trail.propagate(unit.literal, trail::TrailReason::Clause { id: unit.id }) {
                Ok(trail::TightenOutcome::Tightened) => applied = applied.saturating_add(1),
                Ok(trail::TightenOutcome::Unchanged) => {}
                Ok(trail::TightenOutcome::Conflict) | Err(_) => {
                    return ConflictPropOutcome::Conflict {
                        clause_id: unit.id,
                        literals: vec![unit.literal],
                    };
                }
            }
        }

        // Pass 2a: sync newly inserted or compacted clauses against current trail/model boxes.
        if let Some(stop) = self
            .arena
            .sync_pending_watches(trail, scope, &mut applied, clock)
        {
            return map_stop(stop, applied);
        }

        // Pass 2b: event-driven 2-watched literal propagation over active trail tightenings.
        let mut cursor = 0_usize;
        while cursor < trail.len() {
            if clock.is_frame_expired() {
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
                return map_stop(stop, applied);
            }
        }

        ConflictPropOutcome::Consistent { applied }
    }

    /// 1-UIP conflict resolution helper operating over the active trail and
    /// caller-supplied extra premise lookup `extra_reason(column, side, reason)`.
    ///
    /// Resolves literals falsified at the current decision level backward along
    /// [`trail::Trail::entries`] until a single asserting literal remains at the
    /// current decision depth (or resolves down cleanly at depth 0).
    ///
    /// `work_ops` is incremented by the number of elements the resolution touched: input
    /// conflict literals normalized, trail entries visited, literals merged per resolution
    /// step, and resolvent literals whose falsification depth was recomputed. The caller
    /// charges this count to its clock whether or not a clause is returned.
    pub fn resolve_1uip<F>(
        &self,
        conflict_literals: &[trail::Literal],
        km: &model::Model,
        trail: &trail::Trail,
        mut extra_reason: F,
        work_ops: &mut u64,
    ) -> Option<LearnedClause>
    where
        F: FnMut(column::Id, domain::Side, i64, trail::TrailReason) -> Option<Vec<trail::Literal>>,
    {
        let current_depth = trail.depth();
        *work_ops = work_ops.saturating_add(len_u64(conflict_literals.len()));
        let mut resolvent = trail::normalize_disjunction(conflict_literals);
        if resolvent.is_empty() || resolvent.len() > self.max_width {
            return None;
        }
        if current_depth == 0 {
            let first = *resolvent.first()?;
            return Some(LearnedClause {
                literals: resolvent,
                asserting: first,
                backtrack_level: 0,
                lbd: 1,
                resolved_clauses: Vec::new(),
            });
        }

        let mut depths = Vec::with_capacity(resolvent.len());
        fill_falsified_depths(&resolvent, trail, &mut depths);
        *work_ops = work_ops.saturating_add(len_u64(resolvent.len()));
        let mut current_level_count = count_at_depth(&depths, current_depth);
        let mut seen_resolvents: Vec<trail::Literal> = Vec::new();
        let mut resolved_clauses: Vec<trail::ClauseId> = Vec::new();
        let mut combined: Vec<trail::Literal> = Vec::new();
        let mut next_resolvent: Vec<trail::Literal> = Vec::new();
        for entry in trail.entries().iter().rev() {
            if entry.depth < current_depth || current_level_count <= 1 {
                break;
            }
            *work_ops = work_ops.saturating_add(1);

            let derived_lit = trail::Literal::new(entry.column, entry.side, entry.applied);
            if derived_lit.negated_integer(km.columns()).is_none() {
                continue;
            }
            let target_side = entry.side.other();
            let pos =
                resolvent.partition_point(|l| (l.column, l.side) < (entry.column, target_side));
            let Some(&matched_lit) = resolvent.get(pos) else {
                continue;
            };
            if matched_lit.column != entry.column || matched_lit.side != target_side {
                continue;
            }
            // Only resolve at the exact trail step that first falsified `matched_lit`.
            let falsified_at_entry = match target_side {
                domain::Side::Upper => {
                    entry.applied > matched_lit.value
                        && entry
                            .previous
                            .finite()
                            .is_none_or(|prev| prev <= matched_lit.value)
                }
                domain::Side::Lower => {
                    entry.applied < matched_lit.value
                        && entry
                            .previous
                            .finite()
                            .is_none_or(|prev| prev >= matched_lit.value)
                }
            };
            if !falsified_at_entry {
                continue;
            }
            match seen_resolvents.binary_search(&matched_lit) {
                Ok(_) => continue,
                Err(insert_pos) => seen_resolvents.insert(insert_pos, matched_lit),
            }

            let (used_clause_id, antecedent) = match entry.reason {
                trail::TrailReason::Clause { id } => match self.clause_slice(id) {
                    Some(clause) if !clause.is_empty() => {
                        (Some(id), Some(Premise::Borrowed(clause)))
                    }
                    _ => (
                        None,
                        extra_reason(entry.column, entry.side, entry.applied, entry.reason)
                            .map(Premise::Owned),
                    ),
                },
                other => (
                    None,
                    extra_reason(entry.column, entry.side, entry.applied, other)
                        .map(Premise::Owned),
                ),
            };
            let Some(premise) = antecedent else {
                continue;
            };

            combined.clear();
            for &lit in &resolvent {
                if lit != matched_lit {
                    combined.push(lit);
                }
            }
            for &lit in premise.as_slice() {
                if lit != derived_lit {
                    combined.push(lit);
                }
            }
            *work_ops = work_ops.saturating_add(len_u64(combined.len()));
            trail::normalize_disjunction_into(&combined, &mut next_resolvent);
            if !next_resolvent.is_empty() && next_resolvent.len() <= self.max_width {
                if let Some(cid) = used_clause_id {
                    resolved_clauses.push(cid);
                }
                std::mem::swap(&mut resolvent, &mut next_resolvent);
                fill_falsified_depths(&resolvent, trail, &mut depths);
                *work_ops = work_ops.saturating_add(len_u64(resolvent.len()));
                current_level_count = count_at_depth(&depths, current_depth);
            }
        }

        let asserting_pos = depths.iter().position(|&d| d == current_depth).unwrap_or(0);
        if asserting_pos > 0 && asserting_pos < resolvent.len() {
            resolvent.swap(0, asserting_pos);
            depths.swap(0, asserting_pos);
        }
        let asserting = *resolvent.first()?;

        let max_other_depth = depths
            .get(1..)
            .unwrap_or(&[])
            .iter()
            .copied()
            .max()
            .unwrap_or(0);
        depths.retain(|&d| d > 0);
        depths.sort_unstable();
        depths.dedup();
        let lbd = u16::try_from(depths.len().max(1)).unwrap_or(u16::MAX);

        Some(LearnedClause {
            literals: resolvent,
            asserting,
            backtrack_level: max_other_depth,
            lbd,
            resolved_clauses,
        })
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
    }
}

fn literal_falsified_depth(lit: trail::Literal, trail: &trail::Trail) -> u32 {
    let Some(cbox) = trail.box_of(lit.column) else {
        return 0;
    };
    if !lit.falsified_by(cbox) {
        return 0;
    }

    trail.falsified_depth(lit)
}

enum Premise<'a> {
    Borrowed(&'a [trail::Literal]),
    Owned(Vec<trail::Literal>),
}

impl Premise<'_> {
    fn as_slice(&self) -> &[trail::Literal] {
        match self {
            Self::Borrowed(slice) => slice,
            Self::Owned(vec) => vec,
        }
    }
}

fn fill_falsified_depths(resolvent: &[trail::Literal], trail: &trail::Trail, out: &mut Vec<u32>) {
    out.clear();
    out.extend(resolvent.iter().map(|&l| literal_falsified_depth(l, trail)));
}

fn len_u64(len: usize) -> u64 {
    u64::try_from(len).unwrap_or(u64::MAX)
}

fn count_at_depth(depths: &[u32], depth: u32) -> usize {
    depths.iter().filter(|&&d| d == depth).count()
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::problem::{builder, column, objective};
    use milp_core::space::{node as space_node, validity};

    use crate::kernel::{conflict, model, structure, trail};

    #[test]
    fn duplicate_unit_clause_promotes_local_to_global_and_evicts_expired_locals() {
        let mut store = conflict::ConflictStore::with_limits(2, 16);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let level0 = objective::LevelId::new(0);
        let global = structure::global_validity();
        let node_a = space_node::NodeId::new(0, 1);
        let node_b = space_node::NodeId::new(0, 2);
        let node_c = space_node::NodeId::new(0, 3);
        let lin_a = space_node::Lineage::root(node_a);
        let lin_c = space_node::Lineage::root(node_c);

        let x0 = column::Id::new(0);
        let x1 = column::Id::new(1);
        let x2 = column::Id::new(2);

        // Insert local unit x0 >= 1 below node_a, then deduplicate under Global: must upgrade.
        let id0 = store
            .insert_with_lbd(
                &[trail::Literal::lower(x0, 1)],
                validity::Validity::below(node_a),
                2,
                level0,
                Some(&lin_a),
                &mut clk,
            )
            .unwrap();
        let id0_dup = store
            .insert_with_lbd(
                &[trail::Literal::lower(x0, 1)],
                global,
                1,
                level0,
                Some(&lin_a),
                &mut clk,
            )
            .unwrap();
        assert_eq!(id0, id0_dup);
        assert_eq!(store.units().first().unwrap().validity, global);

        // Fill capacity (max_clauses = 2) with local unit at node_b.
        assert!(
            store
                .insert_with_lbd(
                    &[trail::Literal::upper(x1, 0)],
                    validity::Validity::below(node_b),
                    1,
                    level0,
                    Some(&lin_a),
                    &mut clk,
                )
                .is_some()
        );
        assert_eq!(store.unit_count(), 2);

        // Under disjoint lineage lin_c, inserting a new Global unit evicts the expired local unit!
        let id2 = store
            .insert_with_lbd(
                &[trail::Literal::lower(x2, 1)],
                global,
                1,
                level0,
                Some(&lin_c),
                &mut clk,
            )
            .unwrap();
        assert_eq!(store.unit_count(), 2);
        assert!(
            store
                .units()
                .iter()
                .any(|u| u.id == id2 && u.validity == global)
        );
        assert!(
            store
                .units()
                .iter()
                .any(|u| u.id == id0 && u.validity == global)
        );
    }

    #[test]
    fn unit_lookup_by_id_matches_linear_scan_after_interleaved_inserts_and_evictions() {
        for width in 1_usize..=3 {
            let mut store = conflict::ConflictStore::with_limits(64, 16);
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let level0 = objective::LevelId::new(0);
            let global = structure::global_validity();
            let keep_node = space_node::NodeId::new(0, 1);
            let drop_node = space_node::NodeId::new(0, 2);
            let keep_lineage = space_node::Lineage::root(keep_node);
            let mut issued = Vec::new();
            for raw in 0_u32..12 {
                let col = column::Id::new(raw);
                let scope = if raw % 3 == 0 {
                    validity::Validity::below(drop_node)
                } else {
                    global
                };
                if let Some(id) = store.insert_with_lbd(
                    &[trail::Literal::lower(col, 1)],
                    scope,
                    1,
                    level0,
                    None,
                    &mut clk,
                ) {
                    issued.push(id);
                }
                let wide: Vec<trail::Literal> = (0..=width)
                    .map(|k| {
                        let offset = u32::try_from(k).unwrap();
                        trail::Literal::upper(column::Id::new(raw + 20 + offset), 0)
                    })
                    .collect();
                if let Some(id) = store.insert_with_lbd(&wide, global, 2, level0, None, &mut clk) {
                    issued.push(id);
                }
            }
            store.retain_for_level(level0, Some(&keep_lineage));
            assert!(
                store
                    .units()
                    .windows(2)
                    .all(|w| w.first().map(|u| u.id) < w.last().map(|u| u.id))
            );
            for &id in &issued {
                let linear = store.units().iter().find(|u| u.id == id);
                match linear {
                    Some(unit) => {
                        assert_eq!(store.clause_literals(id), vec![unit.literal]);
                        assert_eq!(store.clause_validity(id), Some(unit.validity));
                    }
                    None => assert!(store.clause_literals(id).len() != 1),
                }
            }
        }
    }

    #[test]
    fn resolve_1uip_contracts_implication_chain_into_single_asserting_literal() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        let x3 = mb.add_binary().unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();

        let store = conflict::ConflictStore::with_limits(64, 16);
        let mut tr = trail::Trail::from_model(&km);

        // Decision level 1: x0 == 1. Decision level 2: x1 == 1 => x2 == 1 and x3 == 1.
        let _ = tr.push_decision(trail::Literal::lower(x0, 1)).unwrap();
        let _ = tr.push_decision(trail::Literal::lower(x1, 1)).unwrap();
        let _ = tr
            .propagate(
                trail::Literal::lower(x2, 1),
                trail::TrailReason::Implication { trigger: x1 },
            )
            .unwrap();
        let _ = tr
            .propagate(
                trail::Literal::lower(x3, 1),
                trail::TrailReason::Implication { trigger: x1 },
            )
            .unwrap();

        // Conflict at level 2: (!x0) OR (!x2) OR (!x3) — two level-2 literals resolve to 1-UIP (!x1).
        let conflict_lits = vec![
            trail::Literal::upper(x0, 0),
            trail::Literal::upper(x2, 0),
            trail::Literal::upper(x3, 0),
        ];
        let mut work_ops = 0_u64;
        let learned = store
            .resolve_1uip(
                &conflict_lits,
                &km,
                &tr,
                |col, _side, _applied, _reason| {
                    if col == x3 {
                        Some(vec![
                            trail::Literal::upper(x1, 0),
                            trail::Literal::lower(x3, 1),
                        ])
                    } else if col == x2 {
                        Some(vec![
                            trail::Literal::upper(x1, 0),
                            trail::Literal::lower(x2, 1),
                        ])
                    } else {
                        None
                    }
                },
                &mut work_ops,
            )
            .unwrap();

        // Three input literals, at least one visited trail entry and one merge are counted.
        assert!(work_ops > 3, "resolution work count {work_ops}");
        assert_eq!(learned.asserting, trail::Literal::upper(x1, 0));
        assert_eq!(learned.backtrack_level, 1);
        assert_eq!(learned.lbd, 2);
    }

    #[test]
    fn two_watched_literals_relocates_cascades_and_detects_conflict() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        let x3 = mb.add_binary().unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();

        let mut store = conflict::ConflictStore::with_limits(64, 16);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let level0 = objective::LevelId::new(0);
        let global = structure::global_validity();

        // C1: (x0 >= 1 OR x1 >= 1 OR x2 >= 1); C2: (x2 <= 0 OR x3 >= 1).
        store
            .insert_with_lbd(
                &[
                    trail::Literal::lower(x0, 1),
                    trail::Literal::lower(x1, 1),
                    trail::Literal::lower(x2, 1),
                ],
                global,
                2,
                level0,
                None,
                &mut clk,
            )
            .unwrap();
        store
            .insert_with_lbd(
                &[trail::Literal::upper(x2, 0), trail::Literal::lower(x3, 1)],
                global,
                2,
                level0,
                None,
                &mut clk,
            )
            .unwrap();

        let mut tr = trail::Trail::from_model(&km);
        let mark_root = tr.mark();
        let _ = tr.push_decision(trail::Literal::upper(x0, 0)).unwrap();
        let out1 = store.propagate(&mut tr, level0, None, &mut clk);
        assert_eq!(
            out1,
            conflict::ConflictPropOutcome::Consistent { applied: 0 }
        );
        assert_eq!(tr.box_of(x2).unwrap().fixed_value(), None);

        // Falsify second literal -> swaps watch past x2, forces x2 == 1 -> cascades C2 to x3 == 1.
        let _ = tr.push_decision(trail::Literal::upper(x1, 0)).unwrap();
        let out2 = store.propagate(&mut tr, level0, None, &mut clk);
        assert_eq!(
            out2,
            conflict::ConflictPropOutcome::Consistent { applied: 2 }
        );
        assert_eq!(tr.box_of(x2).unwrap().fixed_value(), Some(1));
        assert_eq!(tr.box_of(x3).unwrap().fixed_value(), Some(1));

        // Rollback and falsify all literals of C1 -> must detect conflict despite moved watches.
        tr.rollback_to(mark_root);
        let _ = tr.push_decision(trail::Literal::upper(x0, 0)).unwrap();
        let _ = tr.push_decision(trail::Literal::upper(x1, 0)).unwrap();
        let _ = tr.push_decision(trail::Literal::upper(x2, 0)).unwrap();
        let out3 = store.propagate(&mut tr, level0, None, &mut clk);
        assert!(matches!(
            out3,
            conflict::ConflictPropOutcome::Conflict { .. }
        ));
    }

    #[test]
    fn resolve_1uip_resolves_widened_general_integer_literal_at_exact_falsifying_step() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_integer(0, 10).unwrap();
        let x1 = mb.add_integer(0, 10).unwrap();
        let x2 = mb.add_integer(0, 10).unwrap();
        let x3 = mb.add_binary().unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();

        let store = conflict::ConflictStore::with_limits(64, 16);
        let mut tr = trail::Trail::from_model(&km);

        // Depth 1: x0 >= 1.
        let _ = tr.push_decision(trail::Literal::lower(x0, 1)).unwrap();
        // Depth 2: x1 >= 4 implies x2 >= 5 and x3 >= 1, and x2 is further tightened to >= 7.
        let _ = tr.push_decision(trail::Literal::lower(x1, 4)).unwrap();
        let _ = tr
            .propagate(
                trail::Literal::lower(x2, 5),
                trail::TrailReason::Implication { trigger: x1 },
            )
            .unwrap();
        let _ = tr
            .propagate(
                trail::Literal::lower(x2, 7),
                trail::TrailReason::Implication { trigger: x0 },
            )
            .unwrap();
        let _ = tr
            .propagate(
                trail::Literal::lower(x3, 1),
                trail::TrailReason::Implication { trigger: x1 },
            )
            .unwrap();

        // Conflict contains widened general-integer literal (x2 <= 2), first falsified by x2 >= 5.
        let conflict_lits = vec![
            trail::Literal::upper(x0, 0),
            trail::Literal::upper(x2, 2),
            trail::Literal::upper(x3, 0),
        ];
        let mut seen_x2_applied = Vec::new();
        let mut work_ops = 0_u64;
        let learned = store
            .resolve_1uip(
                &conflict_lits,
                &km,
                &tr,
                |col, _side, applied, reason| {
                    if col == x2 {
                        seen_x2_applied.push(applied);
                    }
                    match reason {
                        trail::TrailReason::Implication { trigger } if trigger == x1 => Some(vec![
                            trail::Literal::upper(x1, 3),
                            trail::Literal::lower(col, applied),
                        ]),
                        _ => None,
                    }
                },
                &mut work_ops,
            )
            .expect("1-UIP learned clause");

        assert_eq!(seen_x2_applied, vec![5]);
        assert_eq!(
            learned.literals,
            vec![trail::Literal::upper(x1, 3), trail::Literal::upper(x0, 0)]
        );
        assert_eq!(learned.asserting, trail::Literal::upper(x1, 3));
        assert_eq!(learned.backtrack_level, 1);
        assert!(learned.resolved_clauses.is_empty());
    }

    #[test]
    fn resolve_1uip_resolves_widened_upper_bound_and_records_resolved_clause_ids() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_integer(0, 10).unwrap();
        let x1 = mb.add_integer(0, 10).unwrap();
        let x2 = mb.add_integer(0, 10).unwrap();
        let x3 = mb.add_binary().unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();

        let mut store = conflict::ConflictStore::with_limits(64, 16);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let node_id = space_node::NodeId::new(0, 2);
        let lineage = space_node::Lineage::root(space_node::NodeId::new(0, 0)).child(node_id);
        let cid = store
            .insert_with_lbd(
                &[trail::Literal::upper(x1, 3), trail::Literal::upper(x2, 5)],
                validity::Validity::below(node_id),
                2,
                objective::LevelId::new(0),
                Some(&lineage),
                &mut clk,
            )
            .unwrap();

        let mut tr = trail::Trail::from_model(&km);
        let _ = tr.push_decision(trail::Literal::lower(x0, 1)).unwrap();
        let _ = tr.push_decision(trail::Literal::lower(x1, 4)).unwrap();
        let _ = tr
            .propagate(
                trail::Literal::upper(x2, 5),
                trail::TrailReason::Clause { id: cid },
            )
            .unwrap();
        let _ = tr
            .propagate(
                trail::Literal::upper(x2, 3),
                trail::TrailReason::Implication { trigger: x0 },
            )
            .unwrap();
        let _ = tr
            .propagate(
                trail::Literal::lower(x3, 1),
                trail::TrailReason::Implication { trigger: x1 },
            )
            .unwrap();

        // Conflict contains widened Side::Lower literal `x2 >= 7`, first falsified by `x2 <= 5`.
        let conflict_lits = vec![
            trail::Literal::upper(x0, 0),
            trail::Literal::lower(x2, 7),
            trail::Literal::upper(x3, 0),
        ];
        let mut work_ops = 0_u64;
        let learned = store
            .resolve_1uip(
                &conflict_lits,
                &km,
                &tr,
                |col, _side, applied, reason| match reason {
                    trail::TrailReason::Implication { trigger } if trigger == x1 => Some(vec![
                        trail::Literal::upper(x1, 3),
                        trail::Literal::lower(col, applied),
                    ]),
                    _ => None,
                },
                &mut work_ops,
            )
            .expect("1-UIP learned clause");
        assert_eq!(learned.resolved_clauses, vec![cid]);
        assert_eq!(
            learned.literals,
            vec![trail::Literal::upper(x1, 3), trail::Literal::upper(x0, 0)]
        );
    }

    #[test]
    fn resolve_1uip_computes_exact_lbd_and_clause_slice_parity_across_depths() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        let x3 = mb.add_binary().unwrap();
        let x4 = mb.add_binary().unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();

        let mut store = conflict::ConflictStore::with_limits(64, 16);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let level0 = objective::LevelId::new(0);
        let global = structure::global_validity();
        let unit_id = store
            .insert_with_lbd(
                &[trail::Literal::upper(x0, 0)],
                global,
                1,
                level0,
                None,
                &mut clk,
            )
            .unwrap();
        let multi_id = store
            .insert_with_lbd(
                &[
                    trail::Literal::upper(x1, 0),
                    trail::Literal::upper(x2, 0),
                    trail::Literal::lower(x3, 1),
                ],
                global,
                2,
                level0,
                None,
                &mut clk,
            )
            .unwrap();
        let missing_id = trail::ClauseId::new(999);
        assert_eq!(
            store.clause_literals(unit_id),
            vec![trail::Literal::upper(x0, 0)]
        );
        assert_eq!(
            store.clause_literals(multi_id),
            vec![
                trail::Literal::upper(x1, 0),
                trail::Literal::upper(x2, 0),
                trail::Literal::lower(x3, 1),
            ]
        );
        assert!(store.clause_literals(missing_id).is_empty());

        let mut tr = trail::Trail::from_model(&km);
        let _ = tr.push_decision(trail::Literal::lower(x1, 1)).unwrap(); // depth 1
        let _ = tr.push_decision(trail::Literal::lower(x2, 1)).unwrap(); // depth 2
        let _ = tr
            .propagate(
                trail::Literal::lower(x3, 1),
                trail::TrailReason::Clause { id: multi_id },
            )
            .unwrap(); // depth 2
        let _ = tr
            .propagate(
                trail::Literal::lower(x4, 1),
                trail::TrailReason::Implication { trigger: x3 },
            )
            .unwrap(); // depth 2

        let conflict_lits = vec![
            trail::Literal::upper(x1, 0),
            trail::Literal::upper(x3, 0),
            trail::Literal::upper(x4, 0),
            trail::Literal::upper(x4, 0),
        ];
        let mut work_ops = 0_u64;
        let learned = store
            .resolve_1uip(
                &conflict_lits,
                &km,
                &tr,
                |col, _side, applied, reason| match reason {
                    trail::TrailReason::Implication { trigger } if trigger == x3 && col == x4 => {
                        Some(vec![
                            trail::Literal::upper(x2, 0),
                            trail::Literal::lower(x4, applied),
                        ])
                    }
                    _ => None,
                },
                &mut work_ops,
            )
            .expect("1-UIP learned clause");
        assert_eq!(learned.asserting, trail::Literal::upper(x2, 0));
        assert_eq!(learned.backtrack_level, 1);
        assert_eq!(learned.lbd, 2);
        assert_eq!(learned.resolved_clauses, vec![multi_id]);
        assert_eq!(
            learned.literals,
            vec![trail::Literal::upper(x2, 0), trail::Literal::upper(x1, 0)]
        );
        assert_eq!(work_ops, 21);
    }

    #[test]
    fn global_only_pruning_fast_path_and_promotion_keep_counters_exact_and_propagate() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        let x3 = mb.add_binary().unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();

        let mut store = conflict::ConflictStore::with_limits(16, 16);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let level0 = objective::LevelId::new(0);
        let global = structure::global_validity();
        let node_a = space_node::NodeId::new(0, 1);
        let node_b = space_node::NodeId::new(0, 2);
        let lin_a = space_node::Lineage::root(node_a);

        // Global unit + Global multi-literal clause -> zero Below counters.
        let _ = store
            .insert_with_lbd(
                &[trail::Literal::lower(x0, 1)],
                global,
                1,
                level0,
                None,
                &mut clk,
            )
            .unwrap();
        let _ = store
            .insert_with_lbd(
                &[trail::Literal::upper(x1, 0), trail::Literal::lower(x2, 1)],
                global,
                2,
                level0,
                None,
                &mut clk,
            )
            .unwrap();
        assert_eq!(store.local_unit_count(), 0);
        assert_eq!(store.local_multi_count(), 0);
        assert!(!store.has_local_clauses());

        // Fast-path pruning with zero local clauses leaves Global clauses intact.
        store.prune_closed_node(node_a);
        store.retain_for_open_lineage(level0, None);
        assert_eq!(store.unit_count(), 1);
        assert_eq!(store.live_multi_count(), 1);

        // Local unit + local multi-literal clause increment counters, then promotion to Global clears them.
        let _ = store
            .insert_with_lbd(
                &[trail::Literal::lower(x3, 1)],
                validity::Validity::below(node_a),
                1,
                level0,
                Some(&lin_a),
                &mut clk,
            )
            .unwrap();
        let _ = store
            .insert_with_lbd(
                &[trail::Literal::upper(x0, 0), trail::Literal::lower(x3, 1)],
                validity::Validity::below(node_a),
                2,
                level0,
                Some(&lin_a),
                &mut clk,
            )
            .unwrap();
        assert_eq!(store.local_unit_count(), 1);
        assert_eq!(store.local_multi_count(), 1);
        assert!(store.has_local_clauses());

        let _ = store
            .insert_with_lbd(
                &[trail::Literal::lower(x3, 1)],
                global,
                1,
                level0,
                Some(&lin_a),
                &mut clk,
            )
            .unwrap();
        let _ = store
            .insert_with_lbd(
                &[trail::Literal::upper(x0, 0), trail::Literal::lower(x3, 1)],
                global,
                2,
                level0,
                Some(&lin_a),
                &mut clk,
            )
            .unwrap();
        assert_eq!(store.local_unit_count(), 0);
        assert_eq!(store.local_multi_count(), 0);
        assert!(!store.has_local_clauses());

        // Pruning under disjoint/empty lineage must not disturb Global propagation.
        store.prune_closed_node(node_b);
        store.retain_for_open_lineage(level0, None);
        let mut tr = trail::Trail::from_model(&km);
        let _ = tr.push_decision(trail::Literal::lower(x1, 1)).unwrap();
        let out = store.propagate(&mut tr, level0, None, &mut clk);
        assert_eq!(
            out,
            conflict::ConflictPropOutcome::Consistent { applied: 3 }
        );
        assert_eq!(tr.box_of(x0).unwrap().lower.finite(), Some(1));
        assert_eq!(tr.box_of(x2).unwrap().lower.finite(), Some(1));
        assert_eq!(tr.box_of(x3).unwrap().lower.finite(), Some(1));
    }

    #[test]
    fn prune_closed_node_and_open_lineage_drop_dead_below_clauses_and_keep_global_propagation() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        let x3 = mb.add_binary().unwrap();
        let x4 = mb.add_binary().unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();

        let mut store = conflict::ConflictStore::with_limits(32, 16);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let level0 = objective::LevelId::new(0);
        let global = structure::global_validity();
        let root = space_node::NodeId::new(0, 1);
        let left = space_node::NodeId::new(0, 2);
        let right = space_node::NodeId::new(0, 3);
        let lin_root = space_node::Lineage::root(root);
        let lin_left = lin_root.child(left);
        let lin_right = lin_root.child(right);

        let g_unit = store
            .insert_with_lbd(
                &[trail::Literal::lower(x0, 1)],
                global,
                1,
                level0,
                None,
                &mut clk,
            )
            .unwrap();
        let g_multi = store
            .insert_with_lbd(
                &[trail::Literal::upper(x1, 0), trail::Literal::lower(x2, 1)],
                global,
                2,
                level0,
                None,
                &mut clk,
            )
            .unwrap();
        let r_unit = store
            .insert_with_lbd(
                &[trail::Literal::lower(x3, 1)],
                validity::Validity::below(root),
                1,
                level0,
                Some(&lin_root),
                &mut clk,
            )
            .unwrap();
        let l_unit = store
            .insert_with_lbd(
                &[trail::Literal::upper(x4, 0)],
                validity::Validity::below(left),
                1,
                level0,
                Some(&lin_left),
                &mut clk,
            )
            .unwrap();
        let l_multi = store
            .insert_with_lbd(
                &[trail::Literal::upper(x0, 0), trail::Literal::upper(x3, 0)],
                validity::Validity::below(left),
                2,
                level0,
                Some(&lin_left),
                &mut clk,
            )
            .unwrap();
        let ri_multi = store
            .insert_with_lbd(
                &[trail::Literal::lower(x1, 1), trail::Literal::upper(x4, 0)],
                validity::Validity::below(right),
                2,
                level0,
                Some(&lin_right),
                &mut clk,
            )
            .unwrap();
        assert_eq!(store.local_unit_count(), 2);
        assert_eq!(store.local_multi_count(), 2);

        // Immediately prune closed `left`: drops `l_unit` & `l_multi`, preserves `root`, `right`, and Global.
        store.prune_closed_node(left);
        assert_eq!(store.local_unit_count(), 1);
        assert_eq!(store.local_multi_count(), 1);
        assert!(store.clause_validity(l_unit).is_none());
        assert!(store.clause_validity(l_multi).is_none());
        assert_eq!(
            store.clause_validity(r_unit),
            Some(validity::Validity::below(root))
        );
        assert_eq!(
            store.clause_validity(ri_multi),
            Some(validity::Validity::below(right))
        );

        // Retain for `lin_left` (without `right`): drops `ri_multi`, keeps `r_unit` (ancestor) and Global.
        store.retain_for_open_lineage(level0, Some(&lin_left));
        assert_eq!(store.local_unit_count(), 1);
        assert_eq!(store.local_multi_count(), 0);
        assert!(store.clause_validity(ri_multi).is_none());
        assert!(store.clause_validity(r_unit).is_some());
        assert_eq!(store.clause_validity(g_unit), Some(global));
        assert_eq!(store.clause_validity(g_multi), Some(global));

        // Retain for empty open lineage: drops remaining `r_unit` while Global remains intact and propagates.
        store.retain_for_open_lineages(level0, &[]);
        assert_eq!(store.local_unit_count(), 0);
        assert_eq!(store.local_multi_count(), 0);
        assert!(!store.has_local_clauses());
        assert!(store.clause_validity(r_unit).is_none());

        let mut tr = trail::Trail::from_model(&km);
        let _ = tr.push_decision(trail::Literal::lower(x1, 1)).unwrap();
        let out = store.propagate(&mut tr, level0, None, &mut clk);
        assert_eq!(
            out,
            conflict::ConflictPropOutcome::Consistent { applied: 2 }
        );
        assert_eq!(tr.box_of(x0).unwrap().lower.finite(), Some(1));
        assert_eq!(tr.box_of(x2).unwrap().lower.finite(), Some(1));
    }

    #[test]
    fn capacity_prune_evicts_below_multi_clauses_before_global() {
        let mut store = conflict::ConflictStore::with_limits(4, 16);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let level0 = objective::LevelId::new(0);
        let global = structure::global_validity();
        let node_a = space_node::NodeId::new(0, 1);
        let lin_a = space_node::Lineage::root(node_a);

        // 2 Global clauses with high LBD (worse raw LBD than the local clauses).
        let mut global_ids = Vec::new();
        for i in 0_u32..2 {
            let c0 = column::Id::new(i * 2);
            let c1 = column::Id::new(i * 2 + 1);
            let id = store
                .insert_with_lbd(
                    &[trail::Literal::upper(c0, 0), trail::Literal::upper(c1, 0)],
                    global,
                    8,
                    level0,
                    None,
                    &mut clk,
                )
                .unwrap();
            global_ids.push(id);
        }

        // 2 Below(node_a) clauses with low LBD = 1.
        let mut local_ids = Vec::new();
        for i in 2_u32..4 {
            let c0 = column::Id::new(i * 2);
            let c1 = column::Id::new(i * 2 + 1);
            let id = store
                .insert_with_lbd(
                    &[trail::Literal::upper(c0, 0), trail::Literal::upper(c1, 0)],
                    validity::Validity::below(node_a),
                    1,
                    level0,
                    Some(&lin_a),
                    &mut clk,
                )
                .unwrap();
            local_ids.push(id);
        }
        assert_eq!(store.live_multi_count(), 4);
        assert_eq!(store.local_multi_count(), 2);

        // Inserting a 5th Global clause hits max_clauses=4 -> target=2, so both Below clauses
        // must be evicted before either Global clause!
        let g3 = store
            .insert_with_lbd(
                &[
                    trail::Literal::upper(column::Id::new(10), 0),
                    trail::Literal::upper(column::Id::new(11), 0),
                ],
                global,
                5,
                level0,
                None,
                &mut clk,
            )
            .unwrap();
        assert_eq!(store.live_multi_count(), 3);
        assert_eq!(store.local_multi_count(), 0);
        for gid in global_ids {
            assert!(store.clause_validity(gid).is_some());
        }
        assert!(store.clause_validity(g3).is_some());
        for lid in local_ids {
            assert!(store.clause_validity(lid).is_none());
        }
    }
}
