//! Watch-list stepping, deduplication, tombstoning, and compaction for [`super::WatchArena`].

use milp_core::clock;
use milp_core::domain;
use milp_core::invariant;
use milp_core::space::validity;
use milp_core::util;

use crate::kernel::trail;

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
        let mut w0 = usize::from(hdr.watch0);
        let w1 = usize::from(hdr.watch1);
        let (Some(&(mut lit0)), Some(&(mut lit1))) = (slice.get(w0), slice.get(w1)) else {
            return Ok(super::ClauseStep::Resolved);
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
            return Ok(super::ClauseStep::Resolved);
        }
        let f0 = is_fal(lit0);
        let f1 = is_fal(lit1);
        if !f0 && !f1 {
            return Ok(super::ClauseStep::Resolved);
        }
        clock.record(
            clock::CounterFamily::Propagation,
            util::sat_u64(slice.len()),
        );

        let resolve_other = |other: trail::Literal| {
            if is_sat(other) {
                super::ClauseStep::Resolved
            } else if is_fal(other) {
                super::ClauseStep::Conflict {
                    clause_id: hdr.id,
                    slice_start: start,
                    slice_end: end,
                }
            } else {
                super::ClauseStep::Unit {
                    clause_id: hdr.id,
                    forced: other,
                    slice_start: start,
                    slice_end: end,
                }
            }
        };

        let mut swap0: Option<(trail::Literal, trail::Literal, usize)> = None;
        let mut swap1: Option<(trail::Literal, trail::Literal, usize)> = None;
        let mut outcome: Option<super::ClauseStep> = None;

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

        let slot_u32 = u32::try_from(slot)
            .map_err(|_| invariant::Error::new(&"conflict_watch::step_clause_watches::slot"))?;
        let new_w0_u16 = match swap0 {
            Some((_, _, new_w0)) => Some(u16::try_from(new_w0).map_err(|_| {
                invariant::Error::new(&"conflict_watch::step_clause_watches::watch0")
            })?),
            None => None,
        };
        let new_w1_u16 = match swap1 {
            Some((_, _, new_w1)) => Some(u16::try_from(new_w1).map_err(|_| {
                invariant::Error::new(&"conflict_watch::step_clause_watches::watch1")
            })?),
            None => None,
        };
        if let (Some((old0, new0, _)), Some(w0_u16)) = (swap0, new_w0_u16) {
            if let Some(h_mut) = self.headers.get_mut(slot) {
                h_mut.watch0 = w0_u16;
            }
            self.remove_watch_in_place(old0, slot_u32, active);
            self.add_watch(
                new0,
                super::WatchEntry {
                    slot: slot_u32,
                    blocker: lit1,
                },
            );
        }
        if let (Some((old1, new1, _)), Some(w1_u16)) = (swap1, new_w1_u16) {
            if let Some(h_mut) = self.headers.get_mut(slot) {
                h_mut.watch1 = w1_u16;
            }
            self.remove_watch_in_place(old1, slot_u32, active);
            self.add_watch(
                new1,
                super::WatchEntry {
                    slot: slot_u32,
                    blocker: lit0,
                },
            );
        }

        Ok(outcome.unwrap_or(super::ClauseStep::Resolved))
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
