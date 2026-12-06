//! Internal exact/direction indexing, local store mutators, and dominance/eviction helpers
//! for [`crate::pool::CutPool`] and [`crate::pool::LocalCutStore`].

use std::cmp::Ordering;

use milp_core::model::column as model_col;
use milp_core::row_origin;
use milp_core::space::{node as space_node, validity};
use milp_exact::integer;

use crate::{cut, pool};

const PARALLEL_CHECK_WINDOW: usize = 512;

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
        let existing = self.by_direction.get(&key).map_or(&[][..], Vec::as_slice);
        for &lref in existing {
            if let Some(entry) = self.entries.get_mut(lref.slot()) {
                if entry.status == LocalEntryStatus::Refused {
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

        let slot = u32::try_from(self.entries.len()).ok()?;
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
        if let Some(entry) = self.entries.get_mut(lref.slot()) {
            entry.status = LocalEntryStatus::Refused;
        }
    }
}

impl pool::CutPool {
    pub(crate) fn is_fresh_candidate(&self, cut: &cut::Cut) -> bool {
        let exact = ExactKey::of_cut(cut);
        if let Some(&pref) = self.exact_index.get(&exact)
            && let Some(rec) = self.get(pref)
            && rec.life().is_active_in_lp()
            && rec.cut().validity().reach().covers(cut.validity().reach())
        {
            return false;
        }
        let (dir_key, divisor) = DirectionKey::of(cut.terms());
        let Some(refs) = self.direction_index.get(&dir_key) else {
            return true;
        };
        for &pref in refs {
            let Some(rec) = self.get(pref) else {
                continue;
            };
            if !rec.life().is_active_in_lp()
                || !rec.cut().validity().reach().covers(cut.validity().reach())
            {
                continue;
            }
            let lhs = i128::from(cut.upper()).checked_mul(i128::from(rec.divisor));
            let rhs = i128::from(rec.cut.upper()).checked_mul(i128::from(divisor));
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
        self.records
            .iter()
            .rev()
            .filter_map(|entry| entry.as_ref())
            .filter(|rec| {
                rec.life() == pool::CutLife::ActiveInLp || rec.life() == pool::CutLife::Sticky
            })
            .take(PARALLEL_CHECK_WINDOW)
            .map(|rec| (rec.cut(), rec.cut().efficacy(point)))
            .collect()
    }

    pub(crate) fn records_iter(
        &self,
    ) -> impl Iterator<Item = (u32, &Option<pool::PoolRecord>)> + '_ {
        (0_u32..).zip(self.records.iter())
    }

    pub(crate) fn records_iter_mut(
        &mut self,
    ) -> impl Iterator<Item = (u32, &mut Option<pool::PoolRecord>)> + '_ {
        (0_u32..).zip(self.records.iter_mut())
    }

    pub(crate) fn record_mut(
        &mut self,
        pref: row_origin::PoolRef,
    ) -> Option<&mut pool::PoolRecord> {
        self.records.get_mut(pref.slot())?.as_mut()
    }

    pub(crate) fn evict_record(&mut self, pref: row_origin::PoolRef) -> bool {
        let Some(slot) = self.records.get_mut(pref.slot()) else {
            return false;
        };
        let Some(rec) = slot.take() else {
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
        let Some(existing) = self.direction_index.get(dir_key).cloned() else {
            return;
        };
        let new_reach = new_cut.validity().reach();
        for old_pref in existing {
            if old_pref == new_pref {
                continue;
            }
            if let Some(old_rec) = self.record_mut(old_pref)
                && old_rec.life() == pool::CutLife::ActiveInLp
                && new_reach.covers(old_rec.cut().validity().reach())
            {
                let lhs = i128::from(new_cut.upper()).checked_mul(i128::from(old_rec.divisor));
                let rhs = i128::from(old_rec.cut().upper()).checked_mul(i128::from(new_divisor));
                if let (Some(lhs), Some(rhs)) = (lhs, rhs)
                    && lhs.cmp(&rhs) == Ordering::Less
                {
                    old_rec.set_life(pool::CutLife::Dominated);
                }
            }
        }
    }
}
