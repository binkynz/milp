//! Watch-list stepping, deduplication, tombstoning, and compaction for [`super::WatchArena`].

use milp_core::clock;
use milp_core::domain;
use milp_core::invariant;
use milp_core::space::validity;
use milp_core::util;

use crate::kernel::trail;

#[derive(Clone, Copy, PartialEq, Eq)]
enum LitState {
    True,
    False,
    Open,
}

impl LitState {
    #[inline]
    fn of(lit: trail::Literal, boxes: &[trail::ColBox]) -> Self {
        match boxes.get(lit.column.slot()) {
            Some(&cbox) if lit.holds_in(cbox) => Self::True,
            Some(&cbox) if lit.falsified_by(cbox) => Self::False,
            _ => Self::Open,
        }
    }
}

/// Where the two watches of one clause must go once at least one of them is falsified.
struct WatchScan {
    /// Watched literals after the moves.
    watched: [trail::Literal; 2],
    /// Replaced literal and new position of each watch that moved.
    moves: [Option<(trail::Literal, usize)>; 2],
    /// The other watched literal and its state when a falsified watch found no replacement.
    stuck_on: Option<(trail::Literal, LitState)>,
}

impl WatchScan {
    /// Returns `None` when a watch is satisfied or neither is falsified.
    #[inline]
    fn run(
        clause: &[trail::Literal],
        [mut w0, w1]: [usize; 2],
        boxes: &[trail::ColBox],
    ) -> Option<Self> {
        let (&lit0, &lit1) = (clause.get(w0)?, clause.get(w1)?);
        let s0 = LitState::of(lit0, boxes);
        if s0 == LitState::True {
            return None;
        }
        let s1 = LitState::of(lit1, boxes);
        if s1 == LitState::True || (s0 == LitState::Open && s1 == LitState::Open) {
            return None;
        }
        let replacement = |w0: usize, w1: usize| {
            clause
                .iter()
                .copied()
                .enumerate()
                .find(|&(k, lit)| k != w0 && k != w1 && !is_falsified(lit, boxes))
        };
        let mut scan = Self {
            watched: [lit0, lit1],
            moves: [None, None],
            stuck_on: None,
        };
        if s0 == LitState::False {
            match replacement(w0, w1) {
                Some((pos, lit)) => {
                    scan.moves[0] = Some((lit0, pos));
                    scan.watched[0] = lit;
                    w0 = pos;
                }
                None => scan.stuck_on = Some((lit1, s1)),
            }
        }
        if scan.stuck_on.is_none() && s1 == LitState::False {
            match replacement(w0, w1) {
                Some((pos, lit)) => {
                    scan.moves[1] = Some((lit1, pos));
                    scan.watched[1] = lit;
                }
                None => {
                    let other = scan.watched[0];
                    scan.stuck_on = Some((other, LitState::of(other, boxes)));
                }
            }
        }
        Some(scan)
    }
}

#[inline]
fn is_falsified(lit: trail::Literal, boxes: &[trail::ColBox]) -> bool {
    boxes
        .get(lit.column.slot())
        .is_some_and(|&cbox| lit.falsified_by(cbox))
}

fn narrow_watch(
    moved: Option<(trail::Literal, usize)>,
    site: &'static &'static str,
) -> Result<Option<(trail::Literal, u16)>, invariant::Error> {
    let Some((old, pos)) = moved else {
        return Ok(None);
    };
    match u16::try_from(pos) {
        Ok(pos) => Ok(Some((old, pos))),
        Err(_) => Err(invariant::Error::new(site)),
    }
}

impl super::WatchArena {
    pub(super) fn apply_clause_step(
        &self,
        step: super::ClauseStep,
        trail: &mut trail::Trail,
        applied: &mut usize,
    ) -> Option<super::PropagateStop> {
        match step {
            super::ClauseStep::Resolved => None,
            super::ClauseStep::Unit {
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
                Ok(trail::TightenOutcome::Conflict) => Some(super::PropagateStop::Conflict {
                    clause_id,
                    literals: self
                        .lits
                        .get(slice_start..slice_end)
                        .unwrap_or(&[])
                        .to_vec(),
                }),
                Err(_err) => Some(super::PropagateStop::Invariant(invariant::Error::new(
                    &"conflict_watch::apply_clause_step",
                ))),
            },
            super::ClauseStep::Conflict {
                clause_id,
                slice_start,
                slice_end,
            } => Some(super::PropagateStop::Conflict {
                clause_id,
                literals: self
                    .lits
                    .get(slice_start..slice_end)
                    .unwrap_or(&[])
                    .to_vec(),
            }),
        }
    }

    pub(super) fn step_clause_watches(
        &mut self,
        slot: usize,
        boxes: &[trail::ColBox],
        active: Option<(super::WatchTrigger, usize)>,
        clock: &mut clock::DetClock,
    ) -> Result<super::ClauseStep, invariant::Error> {
        let Some(hdr) = self.headers.get(slot).copied() else {
            return Ok(super::ClauseStep::Resolved);
        };
        if hdr.state != super::ClauseState::Live {
            return Ok(super::ClauseStep::Resolved);
        }
        let start = usize::try_from(hdr.offset).unwrap_or(usize::MAX);
        let end = start.saturating_add(usize::from(hdr.len));
        let Some(slice) = self.lits.get(start..end) else {
            return Ok(super::ClauseStep::Resolved);
        };
        let watched = [usize::from(hdr.watch0), usize::from(hdr.watch1)];
        let Some(scan) = WatchScan::run(slice, watched, boxes) else {
            return Ok(super::ClauseStep::Resolved);
        };
        clock.record(
            clock::CounterFamily::Propagation,
            util::sat_u64(slice.len()),
        );

        let slot_u32 = u32::try_from(slot)
            .map_err(|_| invariant::Error::new(&"conflict_watch::step_clause_watches::slot"))?;
        let [lit0, lit1] = scan.watched;
        let new_w0 = narrow_watch(
            scan.moves[0],
            &"conflict_watch::step_clause_watches::watch0",
        )?;
        let new_w1 = narrow_watch(
            scan.moves[1],
            &"conflict_watch::step_clause_watches::watch1",
        )?;
        if let Some((old, w0)) = new_w0 {
            if let Some(hdr) = self.headers.get_mut(slot) {
                hdr.watch0 = w0;
            }
            self.move_watch(slot_u32, old, lit0, lit1, active);
        }
        if let Some((old, w1)) = new_w1 {
            if let Some(hdr) = self.headers.get_mut(slot) {
                hdr.watch1 = w1;
            }
            self.move_watch(slot_u32, old, lit1, lit0, active);
        }

        Ok(match scan.stuck_on {
            None => super::ClauseStep::Resolved,
            Some((_, LitState::True)) => super::ClauseStep::Resolved,
            Some((_, LitState::False)) => super::ClauseStep::Conflict {
                clause_id: hdr.id,
                slice_start: start,
                slice_end: end,
            },
            Some((forced, LitState::Open)) => super::ClauseStep::Unit {
                clause_id: hdr.id,
                forced,
                slice_start: start,
                slice_end: end,
            },
        })
    }

    fn move_watch(
        &mut self,
        slot: u32,
        from: trail::Literal,
        to: trail::Literal,
        blocker: trail::Literal,
        active: Option<(super::WatchTrigger, usize)>,
    ) {
        self.remove_watch_in_place(from, slot, active);
        self.add_watch(to, super::WatchEntry { slot, blocker });
    }

    pub(super) fn slot_of_id(&self, id: trail::ClauseId) -> Option<usize> {
        self.headers
            .binary_search_by_key(&id, |hdr| hdr.id)
            .ok()
            .filter(|&slot| {
                self.headers
                    .get(slot)
                    .is_some_and(|h| h.state == super::ClauseState::Live)
            })
    }

    pub(super) fn find_duplicate(&self, norm: &[trail::Literal]) -> Option<trail::ClauseId> {
        let h = super::hash_literals(norm);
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

    pub(super) fn insert_dedup(&mut self, norm: &[trail::Literal], id: trail::ClauseId) {
        let key = (super::hash_literals(norm), id);
        let pos = self.dedup.partition_point(|&entry| entry < key);
        if self.dedup.get(pos) != Some(&key) {
            self.dedup.insert(pos, key);
        }
    }

    pub(super) fn add_watch(&mut self, lit: trail::Literal, entry: super::WatchEntry) {
        let col_slot = lit.column.slot();
        if col_slot >= self.watches.len() {
            self.watches
                .resize_with(col_slot.saturating_add(1), super::ColumnWatches::default);
        }
        if let Some(cw) = self.watches.get_mut(col_slot) {
            cw.side_mut(lit.side).push(entry);
        }
    }

    fn remove_watch_in_place(
        &mut self,
        lit: trail::Literal,
        slot: u32,
        active: Option<(super::WatchTrigger, usize)>,
    ) {
        let Some(cw) = self.watches.get_mut(lit.column.slot()) else {
            return;
        };
        let list = cw.side_mut(lit.side);
        if let Some((trigger, w_idx)) = active
            && trigger.col_slot == lit.column.slot()
            && trigger.lit_side == lit.side
            && list.get(w_idx).is_some_and(|e| e.slot == slot)
        {
            list.swap_remove(w_idx);
            return;
        }
        if let Some(pos) = list.iter().position(|e| e.slot == slot) {
            list.swap_remove(pos);
        }
    }

    pub(super) fn mark_tombstone(&mut self, slot: usize) {
        let Some(hdr) = self.headers.get_mut(slot) else {
            return;
        };
        if hdr.state == super::ClauseState::Tombstone {
            return;
        }
        hdr.state = super::ClauseState::Tombstone;
        let is_local = matches!(hdr.validity.region(), validity::Region::Below(_));
        let id = hdr.id;
        let start = usize::try_from(hdr.offset).unwrap_or(usize::MAX);
        let len = usize::from(hdr.len);
        let end = start.saturating_add(len);
        let hash_opt = self.lits.get(start..end).map(super::hash_literals);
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

    pub(super) fn maybe_compact(&mut self) {
        if self.tombstones == 0 {
            return;
        }
        if self.live_clauses == 0 {
            self.compact();
            return;
        }
        let total = self.headers.len();
        if (total >= super::TOMBSTONE_COMPACT_MIN_HEADERS
            && self.tombstones.saturating_mul(2) >= total)
            || (self.lits.len() >= super::TOMBSTONE_COMPACT_MIN_LITS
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
        let mut new_headers: Vec<super::ClauseHeader> = Vec::with_capacity(self.live_clauses);
        let mut new_local = 0_usize;

        for mut hdr in old_headers {
            if hdr.state == super::ClauseState::Tombstone {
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
                super::WatchEntry {
                    slot: new_slot,
                    blocker: lit1,
                },
            );
            self.add_watch(
                lit1,
                super::WatchEntry {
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
