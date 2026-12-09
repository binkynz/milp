//! Internal exact/direction indexing, local store mutators, and dominance/eviction helpers
//! for [`crate::pool::CutPool`] and [`crate::pool::LocalCutStore`].

use std::cmp::Ordering;

use milp_core::model::column as model_col;
use milp_core::row_origin;
use milp_core::space::{node as space_node, validity};
use milp_exact::integer;

use crate::{cut, pool, settings};

const PARALLEL_CHECK_WINDOW: usize = 512;
const HASH_INIT: u64 = 0x517c_c1b7_2722_0a95;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BaseSlotState {
    pub(super) life: pool::CutLife,
    pub(super) lp_age: settings::Age,
    pub(super) pool_age: settings::Age,
    pub(super) evicted: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct SlotMeta<'a> {
    pub(crate) cut: &'a cut::Cut,
    pub(crate) divisor: i64,
    pub(crate) life: pool::CutLife,
    pub(crate) lp_age: settings::Age,
    pub(crate) pool_age: settings::Age,
    pub(crate) round_added: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LocalEntryStatus {
    Active,
    Refused,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct LocalEntry {
    pub(super) cut: cut::Cut,
    pub(super) divisor: i64,
    pub(super) regions: Vec<(space_node::NodeId, cut::CutProof)>,
    pub(super) status: LocalEntryStatus,
}

const fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Computes canonical `(hash, gcd_divisor)` over normalized `terms / gcd` without heap allocation.
pub(super) fn normalized_hash_and_divisor(terms: &[(model_col::Id, i64)]) -> (u64, i64) {
    let mut gcd_u64 = 0_u64;
    for &(_, v) in terms {
        gcd_u64 = integer::gcd_u64(gcd_u64, v.unsigned_abs());
        if gcd_u64 == 1 {
            break;
        }
    }
    let divisor = i64::try_from(gcd_u64).ok().filter(|&d| d > 0).unwrap_or(1);
    let mut hash = mix64(HASH_INIT ^ u64::try_from(terms.len()).unwrap_or(u64::MAX));
    if divisor == 1 {
        for &(col, v) in terms {
            hash = mix64(hash ^ u64::from(col.get()));
            hash = mix64(hash ^ (v as u64));
        }
    } else {
        for &(col, v) in terms {
            hash = mix64(hash ^ u64::from(col.get()));
            hash = mix64(hash ^ ((v / divisor) as u64));
        }
    }

    (hash, divisor)
}

pub(super) fn same_normalized_direction(
    left_terms: &[(model_col::Id, i64)],
    left_divisor: i64,
    right_terms: &[(model_col::Id, i64)],
    right_divisor: i64,
) -> bool {
    if left_terms.len() != right_terms.len() {
        return false;
    }
    if left_divisor == 1 && right_divisor == 1 {
        return left_terms == right_terms;
    }

    left_terms
        .iter()
        .zip(right_terms)
        .all(|(&(lc, lv), &(rc, rv))| lc == rc && (lv / left_divisor) == (rv / right_divisor))
}

impl pool::LocalCutStore {
    pub(super) fn insert_local(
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
        let (dir_hash, divisor) = normalized_hash_and_divisor(cut.terms());
        let base_off = usize::try_from(self.base_offset).unwrap_or(0);
        let existing = self
            .by_direction
            .get(&dir_hash)
            .map_or(&[][..], Vec::as_slice);
        for &lref in existing {
            if let Some(rel) = lref.slot().checked_sub(base_off)
                && let Some(entry) = self.entries.get_mut(rel)
            {
                if entry.status == LocalEntryStatus::Refused
                    || !same_normalized_direction(
                        cut.terms(),
                        divisor,
                        entry.cut.terms(),
                        entry.divisor,
                    )
                {
                    continue;
                }
                let valid_here = match entry.cut.validity().region() {
                    validity::Region::Below(existing_node) => {
                        lineage.is_some_and(|lin| lin.holds(existing_node))
                    }
                    validity::Region::Global => true,
                };
                if !valid_here {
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

        let slot = self
            .base_offset
            .checked_add(u32::try_from(self.entries.len()).ok()?)?;
        let lref = row_origin::LocalRef::new(slot);
        let proof = cut.proof().clone();
        self.entries.push(LocalEntry {
            cut,
            divisor,
            regions: vec![(node_id, proof)],
            status: LocalEntryStatus::Active,
        });
        self.by_direction.entry(dir_hash).or_default().push(lref);

        Some(lref)
    }

    pub(super) fn mark_refused(&mut self, lref: row_origin::LocalRef) {
        let base_off = usize::try_from(self.base_offset).unwrap_or(0);
        if let Some(rel) = lref.slot().checked_sub(base_off)
            && let Some(entry) = self.entries.get_mut(rel)
        {
            entry.status = LocalEntryStatus::Refused;
        }
    }
}

impl pool::CutPool {
    pub(super) fn find_equivalent_covering(
        &self,
        cut: &cut::Cut,
        dir_hash: u64,
        divisor: i64,
    ) -> Option<row_origin::PoolRef> {
        let local_refs = self
            .direction_index
            .get(&dir_hash)
            .map_or(&[][..], Vec::as_slice);
        let base_refs = self
            .base
            .as_ref()
            .and_then(|b| b.direction_index.get(&dir_hash))
            .map_or(&[][..], Vec::as_slice);

        for &pref in local_refs.iter().chain(base_refs.iter()) {
            let Some(meta) = self.slot_meta(pref) else {
                continue;
            };
            if meta.life == pool::CutLife::Refused
                || meta.life == pool::CutLife::Retired
                || meta.life == pool::CutLife::Evicted
            {
                continue;
            }
            if !same_normalized_direction(cut.terms(), divisor, meta.cut.terms(), meta.divisor)
                || !meta.cut.validity().reach().covers(cut.validity().reach())
            {
                continue;
            }
            let lhs = i128::from(cut.upper()).checked_mul(i128::from(meta.divisor));
            let rhs = i128::from(meta.cut.upper()).checked_mul(i128::from(divisor));
            if let (Some(lhs), Some(rhs)) = (lhs, rhs)
                && lhs == rhs
            {
                return Some(pref);
            }
        }

        None
    }

    pub(crate) fn slot_meta(&self, pref: row_origin::PoolRef) -> Option<SlotMeta<'_>> {
        if pref.get() < self.base_next_slot {
            let base_rec = self.base.as_ref()?.records.get(&pref.get())?;
            if let Some(ov) = self.base_overrides.get(&pref.get()) {
                if ov.evicted {
                    return None;
                }
                return Some(SlotMeta {
                    cut: base_rec.cut(),
                    divisor: base_rec.divisor,
                    life: ov.life,
                    lp_age: ov.lp_age,
                    pool_age: ov.pool_age,
                    round_added: base_rec.round_added(),
                });
            }
            return Some(SlotMeta {
                cut: base_rec.cut(),
                divisor: base_rec.divisor,
                life: base_rec.life(),
                lp_age: base_rec.lp_age(),
                pool_age: base_rec.pool_age(),
                round_added: base_rec.round_added(),
            });
        }

        let rec = self.records.get(&pref.get())?;
        Some(SlotMeta {
            cut: rec.cut(),
            divisor: rec.divisor,
            life: rec.life(),
            lp_age: rec.lp_age(),
            pool_age: rec.pool_age(),
            round_added: rec.round_added(),
        })
    }

    pub(crate) fn set_slot_state(
        &mut self,
        pref: row_origin::PoolRef,
        life: pool::CutLife,
        lp_age: settings::Age,
        pool_age: settings::Age,
    ) {
        if pref.get() < self.base_next_slot {
            if let Some(ov) = self.base_overrides.get_mut(&pref.get()) {
                if !ov.evicted {
                    ov.life = life;
                    ov.lp_age = lp_age;
                    ov.pool_age = pool_age;
                }
                return;
            }
            if let Some(ref base) = self.base
                && let Some(base_rec) = base.records.get(&pref.get())
                && (life != base_rec.life()
                    || lp_age != base_rec.lp_age()
                    || pool_age != base_rec.pool_age())
            {
                self.base_overrides.insert(
                    pref.get(),
                    BaseSlotState {
                        life,
                        lp_age,
                        pool_age,
                        evicted: false,
                    },
                );
            }
            return;
        }

        if let Some(rec) = self.records.get_mut(&pref.get()) {
            rec.set_life(life);
            rec.set_lp_age(lp_age);
            rec.set_pool_age(pool_age);
        }
    }

    pub(super) fn reactivate_pooled(&mut self, pref: row_origin::PoolRef) -> Option<cut::Cut> {
        let cut_clone = self.slot_meta(pref)?.cut.clone();
        self.set_slot_state(
            pref,
            pool::CutLife::ActiveInLp,
            settings::Age::default(),
            settings::Age::default(),
        );

        Some(cut_clone)
    }

    pub(crate) fn is_fresh_candidate(&self, cut: &cut::Cut) -> bool {
        let (dir_hash, divisor) = normalized_hash_and_divisor(cut.terms());
        let base_refs = self
            .base
            .as_ref()
            .and_then(|b| b.direction_index.get(&dir_hash))
            .map_or(&[][..], Vec::as_slice);
        let local_refs = self
            .direction_index
            .get(&dir_hash)
            .map_or(&[][..], Vec::as_slice);
        for &pref in base_refs.iter().chain(local_refs.iter()) {
            let Some(meta) = self.slot_meta(pref) else {
                continue;
            };
            if !meta.life.is_active_in_lp()
                || !same_normalized_direction(cut.terms(), divisor, meta.cut.terms(), meta.divisor)
                || !meta.cut.validity().reach().covers(cut.validity().reach())
            {
                continue;
            }
            let lhs = i128::from(cut.upper()).checked_mul(i128::from(meta.divisor));
            let rhs = i128::from(meta.cut.upper()).checked_mul(i128::from(divisor));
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

    pub(crate) fn active_cuts_for_parallel_check(
        &self,
        point: &[f64],
    ) -> Vec<(&cut::Cut, u64, f64)> {
        let local_iter = self.records.iter().rev().filter_map(|(&slot, rec)| {
            (rec.life() == pool::CutLife::ActiveInLp || rec.life() == pool::CutLife::Sticky)
                .then(|| (rec.cut(), rec.cut().sig_mask(), rec.cut().efficacy(point)))
                .filter(|_| slot >= self.base_next_slot)
        });
        let base_iter = self
            .base
            .iter()
            .flat_map(|b| b.records.iter().rev())
            .filter_map(|(&slot, _)| {
                let meta = self.slot_meta(row_origin::PoolRef::new(slot))?;
                (meta.life == pool::CutLife::ActiveInLp || meta.life == pool::CutLife::Sticky)
                    .then(|| (meta.cut, meta.cut.sig_mask(), meta.cut.efficacy(point)))
            });

        local_iter
            .chain(base_iter)
            .take(PARALLEL_CHECK_WINDOW)
            .collect()
    }

    pub(crate) fn live_records_iter(
        &self,
    ) -> impl Iterator<Item = (row_origin::PoolRef, SlotMeta<'_>)> + '_ {
        let base_iter = self
            .base
            .iter()
            .flat_map(|b| b.records.iter())
            .filter_map(|(&slot, _)| {
                let pref = row_origin::PoolRef::new(slot);
                Some((pref, self.slot_meta(pref)?))
            });
        let local_iter = self.records.iter().map(|(&slot, rec)| {
            let pref = row_origin::PoolRef::new(slot);
            (
                pref,
                SlotMeta {
                    cut: rec.cut(),
                    divisor: rec.divisor,
                    life: rec.life(),
                    lp_age: rec.lp_age(),
                    pool_age: rec.pool_age(),
                    round_added: rec.round_added(),
                },
            )
        });

        base_iter.chain(local_iter)
    }

    #[cfg(test)]
    pub(crate) fn record_mut(
        &mut self,
        pref: row_origin::PoolRef,
    ) -> Option<&mut pool::PoolRecord> {
        self.records.get_mut(&pref.get())
    }

    pub(crate) fn evict_record(&mut self, pref: row_origin::PoolRef) -> bool {
        if pref.get() < self.base_next_slot {
            let Some(base_rec) = self.base.as_ref().and_then(|b| b.records.get(&pref.get())) else {
                return false;
            };
            if self
                .base_overrides
                .get(&pref.get())
                .is_some_and(|ov| ov.evicted)
            {
                return false;
            }
            if self.proof_retention == pool::ProofRetention::ArchiveOnEvict {
                self.archived_proofs.insert(
                    row_origin::RowRef::Pool(pref),
                    base_rec.cut().proof().clone(),
                );
            }
            self.base_overrides.insert(
                pref.get(),
                BaseSlotState {
                    life: pool::CutLife::Evicted,
                    lp_age: settings::Age::default(),
                    pool_age: settings::Age::default(),
                    evicted: true,
                },
            );
            self.live_records = self.live_records.saturating_sub(1);
            self.evicted_records = self.evicted_records.saturating_add(1);
            self.counts.evicted = self.counts.evicted.saturating_add(1);
            return true;
        }

        let Some(rec) = self.records.remove(&pref.get()) else {
            return false;
        };
        let mut remove_dir = false;
        if let Some(list) = self.direction_index.get_mut(&rec.dir_hash) {
            list.retain(|&p| p != pref);
            remove_dir = list.is_empty();
        }
        if remove_dir {
            self.direction_index.remove(&rec.dir_hash);
        }
        if self.proof_retention == pool::ProofRetention::ArchiveOnEvict {
            self.archived_proofs
                .insert(row_origin::RowRef::Pool(pref), rec.cut.into_proof());
        }
        self.live_records = self.live_records.saturating_sub(1);
        self.evicted_records = self.evicted_records.saturating_add(1);
        self.counts.evicted = self.counts.evicted.saturating_add(1);

        true
    }

    pub(super) fn commit_or_tighten_selected(
        &mut self,
        cut: cut::Cut,
        lineage: Option<&space_node::Lineage>,
        round_added: u64,
    ) -> Option<(row_origin::RowRef, bool)> {
        if cut.validity().region() != validity::Region::Global {
            return self
                .commit_cut(cut, lineage, round_added)
                .map(|rref| (rref, false));
        }

        let (dir_hash, divisor) = normalized_hash_and_divisor(cut.terms());
        let mut target_pref: Option<row_origin::PoolRef> = None;
        if let Some(list) = self.direction_index.get(&dir_hash) {
            for &pref in list {
                let Some(rec) = self.records.get(&pref.get()) else {
                    continue;
                };
                if rec.life() == pool::CutLife::Refused
                    || rec.life() == pool::CutLife::Retired
                    || rec.life() == pool::CutLife::Evicted
                {
                    continue;
                }
                if !same_normalized_direction(cut.terms(), divisor, rec.cut().terms(), rec.divisor)
                    || rec.cut().validity().region() != validity::Region::Global
                    || !cut.validity().reach().covers(rec.cut().validity().reach())
                {
                    continue;
                }
                let lhs = i128::from(cut.upper()).checked_mul(i128::from(rec.divisor));
                let rhs = i128::from(rec.cut().upper()).checked_mul(i128::from(divisor));
                if let (Some(lhs), Some(rhs)) = (lhs, rhs)
                    && lhs < rhs
                {
                    let prefer = target_pref.is_none() || rec.life().is_active_in_lp();
                    if prefer {
                        target_pref = Some(pref);
                        if rec.life().is_active_in_lp() {
                            break;
                        }
                    }
                }
            }
        }

        if let Some(pref) = target_pref {
            if let Some(rec) = self.records.get_mut(&pref.get()) {
                let next_life = if rec.life() == pool::CutLife::Sticky {
                    pool::CutLife::Sticky
                } else {
                    pool::CutLife::ActiveInLp
                };
                rec.replace_tightened(cut.clone(), divisor, dir_hash, next_life, round_added);
            }
            self.check_and_mark_dominated(pref, dir_hash, divisor, &cut);
            self.counts.committed = self.counts.committed.saturating_add(1);
            return Some((row_origin::RowRef::Pool(pref), true));
        }

        self.commit_cut(cut, lineage, round_added)
            .map(|rref| (rref, false))
    }

    pub(super) fn check_and_mark_dominated(
        &mut self,
        new_pref: row_origin::PoolRef,
        dir_hash: u64,
        new_divisor: i64,
        new_cut: &cut::Cut,
    ) {
        let mut candidates = Vec::new();
        if let Some(ref base) = self.base
            && let Some(list) = base.direction_index.get(&dir_hash)
        {
            candidates.extend_from_slice(list);
        }
        if let Some(list) = self.direction_index.get(&dir_hash) {
            candidates.extend_from_slice(list);
        }
        if candidates.is_empty() {
            return;
        }
        let new_reach = new_cut.validity().reach();
        for old_pref in candidates {
            if old_pref == new_pref {
                continue;
            }
            if let Some(old_meta) = self.slot_meta(old_pref)
                && old_meta.life == pool::CutLife::ActiveInLp
                && same_normalized_direction(
                    new_cut.terms(),
                    new_divisor,
                    old_meta.cut.terms(),
                    old_meta.divisor,
                )
                && new_reach.covers(old_meta.cut.validity().reach())
            {
                let lhs = i128::from(new_cut.upper()).checked_mul(i128::from(old_meta.divisor));
                let rhs = i128::from(old_meta.cut.upper()).checked_mul(i128::from(new_divisor));
                if let (Some(lhs), Some(rhs)) = (lhs, rhs)
                    && lhs.cmp(&rhs) == Ordering::Less
                {
                    let (lp_age, pool_age) = (old_meta.lp_age, old_meta.pool_age);
                    self.set_slot_state(old_pref, pool::CutLife::Dominated, lp_age, pool_age);
                }
            }
        }
    }
}
