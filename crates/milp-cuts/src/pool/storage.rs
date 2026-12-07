//! Internal exact/direction indexing, local store mutators, and dominance/eviction helpers
//! for [`crate::pool::CutPool`] and [`crate::pool::LocalCutStore`].

use std::cmp::Ordering;

use milp_core::model::column as model_col;
use milp_core::row_origin;
use milp_core::space::{node as space_node, validity};
use milp_exact::integer;

use crate::{cut, pool, settings};

const PARALLEL_CHECK_WINDOW: usize = 512;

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

/// Canonical primitive normal `(terms / gcd)` used for exact dominance comparison.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct DirectionKey {
    nonzeros: usize,
    direction: Vec<(model_col::Id, i64)>,
}

impl DirectionKey {
    pub(super) fn of(terms: &[(model_col::Id, i64)]) -> (Self, i64) {
        let gcd_u64 = terms.iter().fold(0_u64, |acc, &(_, v)| {
            integer::gcd_u64(acc, v.unsigned_abs())
        });
        let divisor = i64::try_from(gcd_u64).ok().filter(|&d| d > 0).unwrap_or(1);
        let direction: Vec<(model_col::Id, i64)> =
            terms.iter().map(|&(col, v)| (col, v / divisor)).collect();

        (
            Self {
                nonzeros: direction.len(),
                direction,
            },
            divisor,
        )
    }
}

/// Exact `(terms, upper)` deduplication key for [`pool::CutPool`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct ExactKey {
    terms: Vec<(model_col::Id, i64)>,
    upper: i64,
}

impl ExactKey {
    pub(super) fn of_cut(cut: &cut::Cut) -> Self {
        Self {
            terms: cut.terms().to_vec(),
            upper: cut.upper(),
        }
    }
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
        let (key, divisor) = DirectionKey::of(cut.terms());
        let base_off = usize::try_from(self.base_offset).unwrap_or(0);
        let existing = self.by_direction.get(&key).map_or(&[][..], Vec::as_slice);
        for &lref in existing {
            if let Some(rel) = lref.slot().checked_sub(base_off)
                && let Some(entry) = self.entries.get_mut(rel)
            {
                if entry.status == LocalEntryStatus::Refused {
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
        self.by_direction.entry(key).or_default().push(lref);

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
    pub(super) fn find_exact(&self, exact: &ExactKey) -> Option<row_origin::PoolRef> {
        self.exact_index
            .get(exact)
            .copied()
            .or_else(|| self.base.as_ref()?.exact_index.get(exact).copied())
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
        let exact = ExactKey::of_cut(cut);
        if let Some(pref) = self.find_exact(&exact)
            && let Some(meta) = self.slot_meta(pref)
            && meta.life.is_active_in_lp()
            && meta.cut.validity().reach().covers(cut.validity().reach())
        {
            return false;
        }
        let (dir_key, divisor) = DirectionKey::of(cut.terms());
        let base_refs = self
            .base
            .as_ref()
            .and_then(|b| b.direction_index.get(&dir_key))
            .map_or(&[][..], Vec::as_slice);
        let local_refs = self
            .direction_index
            .get(&dir_key)
            .map_or(&[][..], Vec::as_slice);
        for &pref in base_refs.iter().chain(local_refs.iter()) {
            let Some(meta) = self.slot_meta(pref) else {
                continue;
            };
            if !meta.life.is_active_in_lp()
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

    pub(crate) fn active_cuts_for_parallel_check(&self, point: &[f64]) -> Vec<(&cut::Cut, f64)> {
        let local_iter = self.records.iter().rev().filter_map(|(&slot, rec)| {
            (rec.life() == pool::CutLife::ActiveInLp || rec.life() == pool::CutLife::Sticky)
                .then(|| (rec.cut(), rec.cut().efficacy(point)))
                .filter(|_| slot >= self.base_next_slot)
        });
        let base_iter = self
            .base
            .iter()
            .flat_map(|b| b.records.iter().rev())
            .filter_map(|(&slot, _)| {
                let meta = self.slot_meta(row_origin::PoolRef::new(slot))?;
                (meta.life == pool::CutLife::ActiveInLp || meta.life == pool::CutLife::Sticky)
                    .then(|| (meta.cut, meta.cut.efficacy(point)))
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
        let exact_key = ExactKey::of_cut(&rec.cut);
        if self.exact_index.get(&exact_key).copied() == Some(pref) {
            self.exact_index.remove(&exact_key);
        }
        let (dir_key, _) = DirectionKey::of(rec.cut.terms());
        let mut remove_dir = false;
        if let Some(list) = self.direction_index.get_mut(&dir_key) {
            list.retain(|&p| p != pref);
            remove_dir = list.is_empty();
        }
        if remove_dir {
            self.direction_index.remove(&dir_key);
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

    pub(super) fn check_and_mark_dominated(
        &mut self,
        new_pref: row_origin::PoolRef,
        dir_key: &DirectionKey,
        new_divisor: i64,
        new_cut: &cut::Cut,
    ) {
        let mut candidates = Vec::new();
        if let Some(ref base) = self.base
            && let Some(list) = base.direction_index.get(dir_key)
        {
            candidates.extend_from_slice(list);
        }
        if let Some(list) = self.direction_index.get(dir_key) {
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
