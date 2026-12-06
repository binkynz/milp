//! Deterministic aging, parking, re-offering, level-transition pruning, and eviction for
//! [`pool::CutPool`].

use std::collections::BTreeSet;

use milp_core::model::level as model_level;
use milp_core::row_origin;
use milp_core::space::{node as space_node, validity};
use milp_lp::{basis, node as lp_node, structure};

use crate::{cut, pool, settings};

pub(crate) struct ReofferScan {
    pub(crate) rows: Vec<(row_origin::PoolRef, cut::Cut)>,
    pub(crate) scanned: Vec<(row_origin::PoolRef, pool::ScanStatus)>,
}

/// Scans deactivated (`Parked` / `Pooled`) records whose [`validity::Validity`] holds at
/// `(level, lineage)` and returns those violated above `min_efficacy`.
pub(crate) fn scan_reoffered(
    pool_ref: &pool::CutPool,
    level: model_level::Id,
    lineage: Option<&space_node::Lineage>,
    point: &[f64],
    min_efficacy: f64,
    config: settings::PurgeConfig,
) -> ReofferScan {
    if config.reoffer != settings::ReofferMode::On {
        return ReofferScan {
            rows: Vec::new(),
            scanned: Vec::new(),
        };
    }
    let mut rows = Vec::new();
    let mut scanned = Vec::new();
    for (slot, entry) in pool_ref.records_iter() {
        let Some(record) = entry else {
            continue;
        };
        if !record.life().is_pooled_or_parked() {
            continue;
        }
        if !structure::is_valid_at(record.cut().validity(), level, lineage) {
            continue;
        }
        let pref = row_origin::PoolRef::new(slot);
        let eff = record.cut().efficacy(point);
        if eff.is_finite() && eff >= min_efficacy {
            rows.push((pref, record.cut().clone()));
            scanned.push((pref, pool::ScanStatus::Violated));
        } else {
            scanned.push((pref, pool::ScanStatus::Satisfied));
        }
    }

    ReofferScan { rows, scanned }
}

/// Updates pool ages after a re-offer scan and retires cuts exceeding `config.pool_age`.
pub(crate) fn settle_scanned(
    pool_ref: &mut pool::CutPool,
    selected: &[row_origin::PoolRef],
    scanned: &[(row_origin::PoolRef, pool::ScanStatus)],
    config: settings::PurgeConfig,
) -> Vec<row_origin::PoolRef> {
    let selected_set: BTreeSet<row_origin::PoolRef> = selected.iter().copied().collect();
    let mut retired = Vec::new();
    for &(pref, status) in scanned {
        let taken = selected_set.contains(&pref);
        let should_age = match (taken, status, config.age_trigger) {
            (true, _, _) => false,
            (false, pool::ScanStatus::Satisfied, _) => true,
            (false, pool::ScanStatus::Violated, settings::PoolAgeTrigger::NotSelected) => true,
            (false, pool::ScanStatus::Violated, settings::PoolAgeTrigger::NotViolated) => false,
        };
        if let Some(record) = pool_ref.record_mut(pref) {
            let next_age = if should_age {
                record.pool_age().older()
            } else {
                settings::Age::default()
            };
            record.set_pool_age(next_age);
            if config.pool_age.is_some_and(|limit| next_age > limit) {
                record.set_life(pool::CutLife::Retired);
                retired.push(pref);
            }
        }
    }
    for &pref in &retired {
        pool_ref.evict_record(pref);
    }

    retired
}

/// Ages active cuts in `lp` based on basis status (`Basic` => slack in the LP optimum) and returns
/// references eligible for deactivation.
pub(crate) fn collect_aged_basic(
    pool_ref: &mut pool::CutPool,
    lp: &lp_node::NodeLp,
    fresh: &[row_origin::PoolRef],
    config: settings::PurgeConfig,
) -> Vec<row_origin::PoolRef> {
    let Some(iterate) = lp.iterate() else {
        return Vec::new();
    };
    let fresh_set: BTreeSet<row_origin::PoolRef> = fresh.iter().copied().collect();
    let mut to_park = Vec::new();

    for (slot, entry) in pool_ref.records_iter_mut() {
        let Some(record) = entry else {
            continue;
        };
        if !record.life().is_active_in_lp() || record.life() == pool::CutLife::Sticky {
            continue;
        }
        let pref = row_origin::PoolRef::new(slot);
        let row_ref = row_origin::RowRef::Pool(pref);
        let Some(status) = iterate.cut_status(row_ref) else {
            continue;
        };
        let is_basic = status == basis::VarBasisStatus::Basic;
        let next_lp_age = if is_basic {
            record.lp_age().older()
        } else {
            settings::Age::default()
        };
        record.set_lp_age(next_lp_age);

        let purge_new =
            is_basic && config.cleanup == settings::CleanupMode::New && fresh_set.contains(&pref);
        let purge_aged = is_basic && config.lp_age.is_some_and(|limit| next_lp_age >= limit);
        let purge_dominated = record.life() == pool::CutLife::Dominated;
        if purge_new || purge_aged || purge_dominated {
            to_park.push(pref);
        }
    }

    to_park
}

/// Marks deactivated pool rows as `Pooled` (if re-offering is enabled) or `Retired` and evicts
/// retired records while preserving proof metadata.
pub(crate) fn mark_deactivated(
    pool_ref: &mut pool::CutPool,
    refs: &[row_origin::PoolRef],
    config: settings::PurgeConfig,
) {
    for &pref in refs {
        let Some(record) = pool_ref.record_mut(pref) else {
            continue;
        };
        match config.reoffer {
            settings::ReofferMode::On => {
                record.set_life(pool::CutLife::Pooled);
                record.set_lp_age(settings::Age::default());
                record.set_pool_age(config.start_age);
            }
            settings::ReofferMode::Off => {
                record.set_life(pool::CutLife::Retired);
                pool_ref.evict_record(pref);
            }
        }
    }
}

/// Evicts oldest pooled cuts deterministically when live pool records exceed `capacity`.
pub(crate) fn enforce_capacity(pool_ref: &mut pool::CutPool, capacity: usize) -> usize {
    if capacity == 0 {
        return 0;
    }
    let live = pool_ref.live_count();
    if live <= capacity {
        return 0;
    }
    let excess = live.saturating_sub(capacity);
    let mut victims: Vec<(u16, u64, row_origin::PoolRef)> = pool_ref
        .records_iter()
        .filter_map(|(slot, entry)| {
            let rec = entry.as_ref()?;
            if rec.life() == pool::CutLife::Sticky || rec.life().is_active_in_lp() {
                return None;
            }
            Some((
                u16::MAX.saturating_sub(rec.pool_age().get()),
                rec.round_added(),
                row_origin::PoolRef::new(slot),
            ))
        })
        .collect();
    victims.sort();
    let mut evicted = 0_usize;
    for (_, _, pref) in victims.into_iter().take(excess) {
        if pool_ref.evict_record(pref) {
            evicted = evicted.saturating_add(1);
        }
    }

    evicted
}

/// Drops every pool record whose [`validity::Reach`] no longer holds at `level`, preserving proof
/// metadata in the archive.
pub(crate) fn drop_for_level(
    pool_ref: &mut pool::CutPool,
    level: model_level::Id,
) -> Vec<row_origin::PoolRef> {
    let mut dropped = Vec::new();
    for (slot, entry) in pool_ref.records_iter() {
        let Some(rec) = entry else {
            continue;
        };
        if !rec.cut().validity().reach().holds_at(level) {
            dropped.push(row_origin::PoolRef::new(slot));
        }
    }
    for &pref in &dropped {
        pool_ref.evict_record(pref);
    }

    dropped
}

/// Filters `validity` against `(level, lineage)` using [`structure::is_valid_at`].
pub(crate) fn is_scope_valid(
    scope: validity::Validity,
    level: model_level::Id,
    lineage: Option<&space_node::Lineage>,
) -> bool {
    structure::is_valid_at(scope, level, lineage)
}
