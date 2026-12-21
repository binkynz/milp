//! Slot-index bookkeeping for [`super::CutPool`] active, dormant, and reusable-dormant lists.

use std::collections::BTreeMap;

impl super::CutPool {
    pub(super) fn detach_index(&mut self, state: super::PoolEntryState, index_pos: usize) {
        let vec = match state {
            super::PoolEntryState::ActiveInLp => &mut self.residency.active_ids,
            super::PoolEntryState::Dormant => &mut self.residency.dormant_ids,
        };
        swap_remove_tracked(vec, &mut self.slots, index_pos, |slot, pos| {
            slot.index_pos = pos;
        });
    }

    pub(super) fn detach_reusable_dormant(&mut self, reusable_pos: usize) {
        swap_remove_tracked(
            &mut self.residency.reusable_dormant_ids,
            &mut self.slots,
            reusable_pos,
            |slot, pos| slot.reusable_pos = Some(pos),
        );
        self.residency.dormant_cursor = if self.residency.reusable_dormant_ids.is_empty() {
            0
        } else {
            self.residency.dormant_cursor % self.residency.reusable_dormant_ids.len()
        };
    }

    pub(super) fn set_slot_state(&mut self, slot_u32: u32, target: super::PoolEntryState) {
        let Ok(slot_usize) = usize::try_from(slot_u32) else {
            return;
        };
        let Some((old_state, old_pos, old_rpos, nnz, digest, is_reusable)) =
            self.slots.get(slot_usize).and_then(|s| {
                s.entry.as_ref().map(|e| {
                    (
                        e.state,
                        s.index_pos,
                        s.reusable_pos,
                        e.cut.support(),
                        e.cut.hash().digest,
                        e.is_reusable(),
                    )
                })
            })
        else {
            return;
        };
        if old_state == target {
            return;
        }
        self.detach_index(old_state, old_pos);
        if let Some(rpos) = old_rpos {
            self.detach_reusable_dormant(rpos);
        }
        match old_state {
            super::PoolEntryState::ActiveInLp => {
                self.residency.active_nnz = self.residency.active_nnz.saturating_sub(nnz);
                digest_map_remove(&mut self.digests.active_by_digest, digest, slot_u32);
            }
            super::PoolEntryState::Dormant => {
                self.residency.dormant_nnz = self.residency.dormant_nnz.saturating_sub(nnz);
            }
        }
        let (new_pos, new_rpos) = match target {
            super::PoolEntryState::ActiveInLp => {
                let pos = self.residency.active_ids.len();
                self.residency.active_ids.push(slot_u32);
                self.residency.active_nnz = self.residency.active_nnz.saturating_add(nnz);
                self.digests
                    .active_by_digest
                    .entry(digest)
                    .or_default()
                    .push(slot_u32);
                (pos, None)
            }
            super::PoolEntryState::Dormant => {
                let pos = self.residency.dormant_ids.len();
                self.residency.dormant_ids.push(slot_u32);
                self.residency.dormant_nnz = self.residency.dormant_nnz.saturating_add(nnz);
                let rpos = if is_reusable {
                    let rp = self.residency.reusable_dormant_ids.len();
                    self.residency.reusable_dormant_ids.push(slot_u32);
                    Some(rp)
                } else {
                    None
                };
                (pos, rpos)
            }
        };
        if let Some(slot) = self.slots.get_mut(slot_usize) {
            slot.index_pos = new_pos;
            slot.reusable_pos = new_rpos;
            if let Some(entry) = slot.entry.as_mut() {
                entry.state = target;
            }
        }
    }
}

fn swap_remove_tracked(
    ids: &mut Vec<u32>,
    slots: &mut [super::PoolSlot],
    pos: usize,
    update: impl FnOnce(&mut super::PoolSlot, usize),
) {
    if pos >= ids.len() {
        return;
    }
    let _removed = ids.swap_remove(pos);
    if let Some(&moved_slot) = ids.get(pos)
        && let Ok(moved_usize) = usize::try_from(moved_slot)
        && let Some(slot) = slots.get_mut(moved_usize)
    {
        update(slot, pos);
    }
}

pub(super) fn digest_map_remove(map: &mut BTreeMap<u64, Vec<u32>>, digest: u64, slot_u32: u32) {
    if let Some(bucket) = map.get_mut(&digest) {
        bucket.retain(|&s| s != slot_u32);
        if bucket.is_empty() {
            map.remove(&digest);
        }
    }
}
