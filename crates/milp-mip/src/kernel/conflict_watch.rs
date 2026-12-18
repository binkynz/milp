//! Multi-literal CSR clause arena and 2-watched literal propagation mechanics.

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::objective;
use milp_core::space::{node as space_node, validity};

use crate::kernel::trail;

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
struct WatchEntry {
    slot: u32,
    blocker: trail::Literal,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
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
}

enum ClauseStep {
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

    pub(super) fn retain_valid(&mut self, scope: EvalScope<'_>) {
        self.retain_where(|v| is_clause_valid(v, scope));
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

    fn retain_where(&mut self, mut keep_fn: impl FnMut(validity::Validity) -> bool) {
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
            let step = self.step_clause_watches(slot, trail.boxes(), clock);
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
            let step = self.step_clause_watches(slot, trail.boxes(), clock);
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

    fn apply_clause_step(
        &self,
        step: ClauseStep,
        trail: &mut trail::Trail,
        applied: &mut usize,
    ) -> Option<PropagateStop> {
        match step {
            ClauseStep::Resolved => None,
            ClauseStep::Unit {
                clause_id,
                forced,
                slice_start,
                slice_end,
            } => match trail.propagate(forced, trail::TrailReason::Clause { id: clause_id }) {
                Ok(trail::TightenOutcome::Tightened) => {
                    *applied = applied.saturating_add(1);
                    None
                }
                Ok(trail::TightenOutcome::Unchanged) => None,
                Ok(trail::TightenOutcome::Conflict) | Err(_) => Some(PropagateStop::Conflict {
                    clause_id,
                    literals: self
                        .lits
                        .get(slice_start..slice_end)
                        .unwrap_or(&[])
                        .to_vec(),
                }),
            },
            ClauseStep::Conflict {
                clause_id,
                slice_start,
                slice_end,
            } => Some(PropagateStop::Conflict {
                clause_id,
                literals: self
                    .lits
                    .get(slice_start..slice_end)
                    .unwrap_or(&[])
                    .to_vec(),
            }),
        }
    }

    fn step_clause_watches(
        &mut self,
        slot: usize,
        boxes: &[trail::ColBox],
        clock: &mut clock::DetClock,
    ) -> ClauseStep {
        let Some(hdr) = self.headers.get(slot).copied() else {
            return ClauseStep::Resolved;
        };
        if hdr.state != ClauseState::Live {
            return ClauseStep::Resolved;
        }
        let start = usize::try_from(hdr.offset).unwrap_or(usize::MAX);
        let end = start.saturating_add(usize::from(hdr.len));
        let Some(slice) = self.lits.get(start..end) else {
            return ClauseStep::Resolved;
        };
        let mut w0 = usize::from(hdr.watch0);
        let w1 = usize::from(hdr.watch1);
        let (Some(&(mut lit0)), Some(&(mut lit1))) = (slice.get(w0), slice.get(w1)) else {
            return ClauseStep::Resolved;
        };
        let is_sat = |lit: trail::Literal| {
            boxes
                .get(lit.column.slot())
                .is_some_and(|&b| lit.holds_in(b))
        };
        let is_fal = |lit: trail::Literal| {
            boxes
                .get(lit.column.slot())
                .is_some_and(|&b| lit.falsified_by(b))
        };
        if is_sat(lit0) || is_sat(lit1) {
            return ClauseStep::Resolved;
        }
        let f0 = is_fal(lit0);
        let f1 = is_fal(lit1);
        if !f0 && !f1 {
            return ClauseStep::Resolved;
        }
        clock.record(
            clock::CounterFamily::Propagation,
            u64::try_from(slice.len()).unwrap_or(u64::MAX),
        );

        let resolve_other = |other: trail::Literal| {
            if is_sat(other) {
                ClauseStep::Resolved
            } else if is_fal(other) {
                ClauseStep::Conflict {
                    clause_id: hdr.id,
                    slice_start: start,
                    slice_end: end,
                }
            } else {
                ClauseStep::Unit {
                    clause_id: hdr.id,
                    forced: other,
                    slice_start: start,
                    slice_end: end,
                }
            }
        };

        let mut swap0: Option<(trail::Literal, trail::Literal, usize)> = None;
        let mut swap1: Option<(trail::Literal, trail::Literal, usize)> = None;
        let mut outcome: Option<ClauseStep> = None;

        if f0 {
            if let Some(k0) = (0..slice.len())
                .find(|&k| k != w0 && k != w1 && slice.get(k).is_some_and(|&c| !is_fal(c)))
                && let Some(&cand0) = slice.get(k0)
            {
                swap0 = Some((lit0, cand0, k0));
                w0 = k0;
                lit0 = cand0;
            } else {
                outcome = Some(resolve_other(lit1));
            }
        }
        if outcome.is_none() && f1 {
            if let Some(k1) = (0..slice.len())
                .find(|&k| k != w0 && k != w1 && slice.get(k).is_some_and(|&c| !is_fal(c)))
                && let Some(&cand1) = slice.get(k1)
            {
                swap1 = Some((lit1, cand1, k1));
                lit1 = cand1;
            } else {
                outcome = Some(resolve_other(lit0));
            }
        }

        let slot_u32 = u32::try_from(slot).unwrap_or(u32::MAX);
        if let Some((old0, new0, new_w0)) = swap0 {
            if let Some(h_mut) = self.headers.get_mut(slot) {
                h_mut.watch0 = u16::try_from(new_w0).unwrap_or(0);
            }
            self.remove_watch(old0, slot_u32);
            self.add_watch(
                new0,
                WatchEntry {
                    slot: slot_u32,
                    blocker: lit1,
                },
            );
        }
        if let Some((old1, new1, new_w1)) = swap1 {
            if let Some(h_mut) = self.headers.get_mut(slot) {
                h_mut.watch1 = u16::try_from(new_w1).unwrap_or(1);
            }
            self.remove_watch(old1, slot_u32);
            self.add_watch(
                new1,
                WatchEntry {
                    slot: slot_u32,
                    blocker: lit0,
                },
            );
        }

        outcome.unwrap_or(ClauseStep::Resolved)
    }

    fn slot_of_id(&self, id: trail::ClauseId) -> Option<usize> {
        self.headers
            .binary_search_by_key(&id, |hdr| hdr.id)
            .ok()
            .filter(|&slot| {
                self.headers
                    .get(slot)
                    .is_some_and(|h| h.state == ClauseState::Live)
            })
    }

    fn find_duplicate(&self, norm: &[trail::Literal]) -> Option<trail::ClauseId> {
        let h = hash_literals(norm);
        let start = self.dedup.partition_point(|&(hash, _)| hash < h);
        for &(eh, id) in self.dedup.get(start..).unwrap_or(&[]) {
            if eh != h {
                break;
            }
            if let Some(slot) = self.slot_of_id(id)
                && let Some(hdr) = self.headers.get(slot)
            {
                let off = usize::try_from(hdr.offset).unwrap_or(usize::MAX);
                let end = off.saturating_add(usize::from(hdr.len));
                if self.lits.get(off..end) == Some(norm) {
                    return Some(id);
                }
            }
        }

        None
    }

    fn insert_dedup(&mut self, norm: &[trail::Literal], id: trail::ClauseId) {
        let key = (hash_literals(norm), id);
        let pos = self.dedup.partition_point(|&entry| entry < key);
        if self.dedup.get(pos) != Some(&key) {
            self.dedup.insert(pos, key);
        }
    }

    fn add_watch(&mut self, lit: trail::Literal, entry: WatchEntry) {
        let col_slot = lit.column.slot();
        if col_slot >= self.watches.len() {
            self.watches
                .resize_with(col_slot.saturating_add(1), ColumnWatches::default);
        }
        if let Some(cw) = self.watches.get_mut(col_slot) {
            cw.side_mut(lit.side).push(entry);
        }
    }

    fn remove_watch(&mut self, lit: trail::Literal, slot: u32) {
        let Some(cw) = self.watches.get_mut(lit.column.slot()) else {
            return;
        };
        let list = cw.side_mut(lit.side);
        if let Some(pos) = list.iter().position(|e| e.slot == slot) {
            list.swap_remove(pos);
        }
    }

    fn mark_tombstone(&mut self, slot: usize) {
        let Some(hdr) = self.headers.get_mut(slot) else {
            return;
        };
        if hdr.state == ClauseState::Tombstone {
            return;
        }
        hdr.state = ClauseState::Tombstone;
        let is_local = matches!(hdr.validity.region(), validity::Region::Below(_));
        let id = hdr.id;
        let start = usize::try_from(hdr.offset).unwrap_or(usize::MAX);
        let len = usize::from(hdr.len);
        let end = start.saturating_add(len);
        let hash_opt = self.lits.get(start..end).map(hash_literals);
        self.live_clauses = self.live_clauses.saturating_sub(1);
        if is_local {
            self.local_clauses = self.local_clauses.saturating_sub(1);
        }
        self.tombstones = self.tombstones.saturating_add(1);
        self.dead_lits = self.dead_lits.saturating_add(len);
        if let Some(h) = hash_opt {
            let key = (h, id);
            if let Ok(pos) = self.dedup.binary_search(&key) {
                self.dedup.remove(pos);
            }
        }
    }

    fn maybe_compact(&mut self) {
        if self.tombstones == 0 {
            return;
        }
        if self.live_clauses == 0 {
            self.compact();
            return;
        }
        let total = self.headers.len();
        if (total >= TOMBSTONE_COMPACT_MIN_HEADERS && self.tombstones.saturating_mul(2) >= total)
            || (self.lits.len() >= TOMBSTONE_COMPACT_MIN_LITS
                && self.dead_lits.saturating_mul(2) >= self.lits.len())
        {
            self.compact();
        }
    }

    fn compact(&mut self) {
        for cw in &mut self.watches {
            cw.side_mut(domain::Side::Lower).clear();
            cw.side_mut(domain::Side::Upper).clear();
        }
        self.pending_sync.clear();
        if self.live_clauses == 0 {
            self.headers.clear();
            self.lits.clear();
            self.local_clauses = 0;
            self.tombstones = 0;
            self.dead_lits = 0;
            return;
        }
        let old_lits = std::mem::take(&mut self.lits);
        let old_headers = std::mem::take(&mut self.headers);
        let mut new_lits = Vec::with_capacity(old_lits.len().saturating_sub(self.dead_lits));
        let mut new_headers = Vec::with_capacity(self.live_clauses);
        let mut new_local = 0_usize;

        for mut hdr in old_headers {
            if hdr.state == ClauseState::Tombstone {
                continue;
            }
            let start = usize::try_from(hdr.offset).unwrap_or(usize::MAX);
            let end = start.saturating_add(usize::from(hdr.len));
            let Some(slice) = old_lits.get(start..end) else {
                continue;
            };
            if slice.len() < 2 {
                continue;
            }
            let Ok(new_offset) = u32::try_from(new_lits.len()) else {
                continue;
            };
            let Ok(new_slot) = u32::try_from(new_headers.len()) else {
                continue;
            };
            let Some(&lit0) = slice.first() else {
                continue;
            };
            let Some(&lit1) = slice.get(1) else {
                continue;
            };
            new_lits.extend_from_slice(slice);
            hdr.offset = new_offset;
            hdr.watch0 = 0;
            hdr.watch1 = 1;
            if matches!(hdr.validity.region(), validity::Region::Below(_)) {
                new_local = new_local.saturating_add(1);
            }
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
            self.pending_sync.push(new_slot);
        }

        self.lits = new_lits;
        self.live_clauses = new_headers.len();
        self.local_clauses = new_local;
        self.headers = new_headers;
        self.tombstones = 0;
        self.dead_lits = 0;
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
    if !v.reach().holds_at(scope.level) {
        return false;
    }

    match v.region() {
        validity::Region::Global => true,
        validity::Region::Below(node) => scope.lineage.is_some_and(|lin| lin.holds(node)),
    }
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
