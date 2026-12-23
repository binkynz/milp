//! Multi-literal CSR clause arena and 2-watched literal propagation mechanics.

use milp_core::clock;
use milp_core::domain;
use milp_core::invariant;
use milp_core::problem::objective;
use milp_core::space::{node as space_node, validity};
use milp_core::util;

use crate::kernel::trail;

mod watch_ops;

const TOMBSTONE_COMPACT_MIN_HEADERS: usize = 64;
const TOMBSTONE_COMPACT_MIN_LITS: usize = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ClauseState {
    Live,
    Tombstone,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ClauseHeader {
    pub(super) id: trail::ClauseId,
    offset: u32,
    len: u16,
    watch0: u16,
    watch1: u16,
    lbd: u16,
    activity: u32,
    age: u64,
    validity: validity::Validity,
    state: ClauseState,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct WatchEntry {
    slot: u32,
    blocker: trail::Literal,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct ColumnWatches {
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

#[derive(Clone, Copy)]
pub(super) struct EvalScope<'a> {
    pub(super) level: objective::LevelId,
    pub(super) lineage: Option<&'a space_node::Lineage>,
}

#[derive(Clone, Copy)]
pub(super) struct WatchTrigger {
    pub(super) col_slot: usize,
    pub(super) lit_side: domain::Side,
}

pub(super) enum PropagateStop {
    Conflict {
        clause_id: trail::ClauseId,
        literals: Vec<trail::Literal>,
    },
    BudgetExpired,
    Invariant(invariant::Error),
}

pub(super) enum ClauseStep {
    Resolved,
    Unit {
        clause_id: trail::ClauseId,
        forced: trail::Literal,
        slice_start: usize,
        slice_end: usize,
    },
    Conflict {
        clause_id: trail::ClauseId,
        slice_start: usize,
        slice_end: usize,
    },
}

/// Multi-literal CSR literal arena with incremental 2-watched literal lists.
#[derive(Clone, Debug, Default)]
pub(super) struct WatchArena {
    lits: Vec<trail::Literal>,
    headers: Vec<ClauseHeader>,
    dedup: Vec<(u64, trail::ClauseId)>,
    watches: Vec<ColumnWatches>,
    pending_sync: Vec<u32>,
    live_clauses: usize,
    local_clauses: usize,
    tombstones: usize,
    dead_lits: usize,
}

impl WatchArena {
    pub(super) const fn new() -> Self {
        Self {
            lits: Vec::new(),
            headers: Vec::new(),
            dedup: Vec::new(),
            watches: Vec::new(),
            pending_sync: Vec::new(),
            live_clauses: 0,
            local_clauses: 0,
            tombstones: 0,
            dead_lits: 0,
        }
    }

    pub(super) const fn live_count(&self) -> usize {
        self.live_clauses
    }

    pub(super) const fn local_count(&self) -> usize {
        self.local_clauses
    }

    pub(super) fn clause_slice(&self, id: trail::ClauseId) -> Option<&[trail::Literal]> {
        let slot = self.slot_of_id(id)?;
        let hdr = self.headers.get(slot)?;
        if hdr.state == ClauseState::Tombstone {
            return None;
        }
        let start = usize::try_from(hdr.offset).unwrap_or(usize::MAX);
        let end = start.saturating_add(usize::from(hdr.len));

        self.lits.get(start..end)
    }

    pub(super) fn clause_validity(&self, id: trail::ClauseId) -> Option<validity::Validity> {
        let slot = self.slot_of_id(id)?;
        let hdr = self.headers.get(slot)?;
        if hdr.state == ClauseState::Tombstone {
            return None;
        }

        Some(hdr.validity)
    }

    pub(super) fn bump_duplicate(
        &mut self,
        norm: &[trail::Literal],
        lbd: u16,
        age: u64,
        validity: validity::Validity,
    ) -> Option<trail::ClauseId> {
        let existing_id = self.find_duplicate(norm)?;
        if let Some(slot) = self.slot_of_id(existing_id)
            && let Some(hdr) = self.headers.get_mut(slot)
        {
            let old_validity = hdr.validity;
            let was_local = matches!(hdr.validity.region(), validity::Region::Below(_));
            hdr.lbd = hdr.lbd.min(lbd);
            hdr.activity = hdr.activity.saturating_add(1);
            hdr.age = age;
            hdr.validity = promote_validity(hdr.validity, validity);
            let is_local = matches!(hdr.validity.region(), validity::Region::Below(_));
            if was_local && !is_local {
                self.local_clauses = self.local_clauses.saturating_sub(1);
            } else if !was_local && is_local {
                self.local_clauses = self.local_clauses.saturating_add(1);
            }
            if hdr.validity != old_validity
                && let Ok(slot_u32) = u32::try_from(slot)
            {
                self.pending_sync.push(slot_u32);
            }
        }

        Some(existing_id)
    }

    pub(super) fn push_clause(
        &mut self,
        norm: &[trail::Literal],
        id: trail::ClauseId,
        lbd: u16,
        age: u64,
        validity: validity::Validity,
    ) -> Option<()> {
        let offset = u32::try_from(self.lits.len()).ok()?;
        let len = u16::try_from(norm.len()).ok()?;
        let slot = u32::try_from(self.headers.len()).ok()?;
        let w0 = *norm.first()?;
        let w1 = *norm.get(1)?;

        self.lits.extend_from_slice(norm);
        self.headers.push(ClauseHeader {
            id,
            offset,
            len,
            watch0: 0,
            watch1: 1,
            lbd,
            activity: 1,
            age,
            validity,
            state: ClauseState::Live,
        });
        self.live_clauses = self.live_clauses.saturating_add(1);
        if matches!(validity.region(), validity::Region::Below(_)) {
            self.local_clauses = self.local_clauses.saturating_add(1);
        }
        self.insert_dedup(norm, id);
        self.add_watch(w0, WatchEntry { slot, blocker: w1 });
        self.add_watch(w1, WatchEntry { slot, blocker: w0 });
        self.pending_sync.push(slot);

        Some(())
    }

    pub(super) fn prune_closed_node(&mut self, node_id: space_node::NodeId) {
        if self.local_clauses == 0 {
            return;
        }
        self.retain_where(|v| v.region() != validity::Region::Below(node_id));
    }

    pub(super) fn retain_for_open_lineages(
        &mut self,
        level: objective::LevelId,
        lineages: &[&space_node::Lineage],
    ) {
        if self.local_clauses == 0 {
            return;
        }
        self.retain_where(|v| is_clause_valid_for_any_lineage(v, level, lineages));
    }

    pub(super) fn clear(&mut self) {
        self.lits.clear();
        self.headers.clear();
        self.dedup.clear();
        self.watches.clear();
        self.pending_sync.clear();
        self.live_clauses = 0;
        self.local_clauses = 0;
        self.tombstones = 0;
        self.dead_lits = 0;
    }

    pub(super) fn retain_where(&mut self, mut keep_fn: impl FnMut(validity::Validity) -> bool) {
        let len = self.headers.len();
        for slot in 0..len {
            let keep = self
                .headers
                .get(slot)
                .is_none_or(|h| h.state == ClauseState::Tombstone || keep_fn(h.validity));
            if !keep {
                self.mark_tombstone(slot);
            }
        }
        self.maybe_compact();
    }

    pub(super) fn prune_for_capacity(&mut self, max_clauses: usize) {
        for hdr in &mut self.headers {
            if hdr.state == ClauseState::Live {
                hdr.activity >>= 1;
            }
        }
        let target = (max_clauses / 2).min(max_clauses.saturating_sub(1));
        let mut removable: Vec<(usize, ClauseHeader)> = self
            .headers
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, h)| h.state == ClauseState::Live)
            .collect();
        removable.sort_by(|(_, a), (_, b)| {
            let a_global = a.validity.region() == validity::Region::Global;
            let b_global = b.validity.region() == validity::Region::Global;
            a_global
                .cmp(&b_global)
                .then_with(|| b.lbd.cmp(&a.lbd))
                .then_with(|| a.activity.cmp(&b.activity))
                .then_with(|| a.age.cmp(&b.age))
                .then_with(|| a.id.cmp(&b.id))
        });

        let mut remaining = self.live_clauses;
        for (slot, _) in removable {
            if remaining <= target {
                break;
            }
            self.mark_tombstone(slot);
            remaining = remaining.saturating_sub(1);
        }
        self.maybe_compact();
    }

    pub(super) fn sync_pending_watches(
        &mut self,
        trail: &mut trail::Trail,
        scope: EvalScope<'_>,
        applied: &mut usize,
        clock: &mut clock::DetClock,
    ) -> Option<PropagateStop> {
        let pending = std::mem::take(&mut self.pending_sync);
        let mut remaining = Vec::new();
        for idx in 0..pending.len() {
            let Some(&slot_u32) = pending.get(idx) else {
                continue;
            };
            if clock.is_frame_expired() {
                remaining.extend_from_slice(pending.get(idx..).unwrap_or(&[]));
                self.pending_sync = remaining;
                return Some(PropagateStop::BudgetExpired);
            }
            let slot = usize::try_from(slot_u32).unwrap_or(usize::MAX);
            let Some(hdr) = self.headers.get(slot).copied() else {
                continue;
            };
            if hdr.state == ClauseState::Tombstone {
                continue;
            }
            if !is_clause_valid(hdr.validity, scope) {
                remaining.push(slot_u32);
                continue;
            }
            let step = match self.step_clause_watches(slot, trail.boxes(), None, clock) {
                Ok(step) => step,
                Err(err) => {
                    remaining.extend_from_slice(pending.get(idx..).unwrap_or(&[]));
                    self.pending_sync = remaining;
                    return Some(PropagateStop::Invariant(err));
                }
            };
            if let Some(stop) = self.apply_clause_step(step, trail, applied) {
                remaining.extend_from_slice(pending.get(idx..).unwrap_or(&[]));
                self.pending_sync = remaining;
                return Some(stop);
            }
        }
        self.pending_sync = remaining;

        None
    }

    pub(super) fn process_watch_list(
        &mut self,
        trigger: WatchTrigger,
        trail: &mut trail::Trail,
        scope: EvalScope<'_>,
        applied: &mut usize,
        clock: &mut clock::DetClock,
    ) -> Option<PropagateStop> {
        let mut w_idx = 0_usize;
        while let Some(w_entry) = self
            .watches
            .get(trigger.col_slot)
            .and_then(|cw| cw.side(trigger.lit_side).get(w_idx))
            .copied()
        {
            if clock.is_frame_expired() {
                return Some(PropagateStop::BudgetExpired);
            }
            let slot = usize::try_from(w_entry.slot).unwrap_or(usize::MAX);
            let live_valid = self.headers.get(slot).copied().and_then(|h| {
                if h.state == ClauseState::Tombstone {
                    None
                } else {
                    Some(is_clause_valid(h.validity, scope))
                }
            });
            let Some(is_valid) = live_valid else {
                if let Some(cw) = self.watches.get_mut(trigger.col_slot) {
                    cw.side_mut(trigger.lit_side).swap_remove(w_idx);
                }
                continue;
            };
            if !is_valid {
                w_idx = w_idx.saturating_add(1);
                continue;
            }
            if trail
                .box_of(w_entry.blocker.column)
                .is_some_and(|b| w_entry.blocker.holds_in(b))
            {
                clock.record(clock::CounterFamily::Propagation, 1);
                w_idx = w_idx.saturating_add(1);
                continue;
            }
            let step = match self.step_clause_watches(
                slot,
                trail.boxes(),
                Some((trigger, w_idx)),
                clock,
            ) {
                Ok(step) => step,
                Err(err) => return Some(PropagateStop::Invariant(err)),
            };
            if let Some(stop) = self.apply_clause_step(step, trail, applied) {
                return Some(stop);
            }
            let kept_same = self
                .watches
                .get(trigger.col_slot)
                .and_then(|cw| cw.side(trigger.lit_side).get(w_idx))
                .is_some_and(|cur| cur.slot == w_entry.slot);
            if kept_same {
                w_idx = w_idx.saturating_add(1);
            }
        }

        None
    }
}

pub(super) fn promote_validity(
    cur: validity::Validity,
    incoming: validity::Validity,
) -> validity::Validity {
    match (cur.region(), incoming.region()) {
        (validity::Region::Below(_), validity::Region::Global) => incoming,
        (validity::Region::Global, validity::Region::Below(_)) => cur,
        _ => cur.join(incoming).unwrap_or(cur),
    }
}

pub(super) fn is_clause_valid(v: validity::Validity, scope: EvalScope<'_>) -> bool {
    is_clause_valid_for_any_lineage(v, scope.level, scope.lineage.as_slice())
}

pub(super) fn is_clause_valid_for_any_lineage(
    v: validity::Validity,
    level: objective::LevelId,
    lineages: &[&space_node::Lineage],
) -> bool {
    if !v.reach().holds_at(level) {
        return false;
    }

    match v.region() {
        validity::Region::Global => true,
        validity::Region::Below(node) => lineages.iter().any(|lin| lin.holds(node)),
    }
}

pub(super) fn hash_literals(lits: &[trail::Literal]) -> u64 {
    let mut h = util::fnv1a_64(&[]);
    for lit in lits {
        let side_tag = 1_u8 + u8::from(matches!(lit.side, domain::Side::Upper));
        h = util::fnv1a_64_update(h, &lit.column.get().to_le_bytes());
        h = util::fnv1a_64_update(h, &[side_tag]);
        h = util::fnv1a_64_update(h, &lit.value.to_le_bytes());
    }

    h
}
