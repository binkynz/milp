//! Root cut-round cap calculation, slack-streak aging, pool deactivation, and ledger resync.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::{clock, domain, invariant, problem, row_origin};
use milp_cuts::control::round;
use milp_cuts::pool;
use milp_model::lp_bridge::{basis, session};
use milp_model::policy;
use milp_simplex::bound;

use super::phase;
use crate as search;
use crate::branch::trail;

pub(super) fn compute_regime_round_cap(
    problem: &problem::Problem,
    cut_loop: &policy::CutLoopPolicy,
    cuts_root_rounds: u32,
) -> u32 {
    if cuts_root_rounds == 0 {
        return 0;
    }
    let total_rows = problem.constraints().len().max(1);
    let eq_rows = problem
        .constraints()
        .iter()
        .filter_map(|(_, c)| c.as_linear())
        .filter(|lin| {
            let (lo, hi) = lin.bounds();
            lo.is_some() && lo == hi
        })
        .count();
    let eq_pm = u32::try_from(eq_rows.saturating_mul(1_000) / total_rows).unwrap_or(1_000);

    let total_cols = problem.columns().len().max(1);
    let int_cols = problem
        .columns()
        .iter()
        .filter(|(_, col)| col.integrality() == problem::column::Integrality::Integer)
        .count();
    let int_pm = u32::try_from(int_cols.saturating_mul(1_000) / total_cols).unwrap_or(1_000);

    let mut base = cut_loop.adaptive_root_pass_base.get();
    if eq_pm >= cut_loop.regime_eq_ratio_per_mille.get()
        || int_pm >= cut_loop.regime_int_ratio_per_mille.get()
    {
        base = base.saturating_mul(cut_loop.regime_nonfrac_mult.get().max(1));
    }
    base.min(cuts_root_rounds).max(1)
}

/// The measured root LP cost; the clock's LP families also hold heuristic re-solves, so they
/// only stand in when the root LP was not measured.
pub(super) fn measured_root_lp_sub_ticks(
    root_lp_sub_ticks: Option<u64>,
    det_clock: &clock::DetClock,
) -> u64 {
    root_lp_sub_ticks
        .filter(|&measured| measured > 0)
        .unwrap_or_else(|| lp_sub_ticks_from_clock(det_clock))
}

pub(super) fn lp_sub_ticks_from_clock(det_clock: &clock::DetClock) -> u64 {
    let stats = det_clock.stats();
    let weights = det_clock.weights();
    let lp_sub = [
        clock::CounterFamily::Engine,
        clock::CounterFamily::Factorisation,
        clock::CounterFamily::Update,
        clock::CounterFamily::Correction384,
        clock::CounterFamily::CorrectionWide,
    ]
    .into_iter()
    .map(|fam| weights.charge_for(fam, stats.get(fam)))
    .fold(0_u64, u64::saturating_add);
    if lp_sub > 0 {
        lp_sub
    } else {
        det_clock.spent_sub_ticks()
    }
}

pub(super) fn update_cut_slack_streaks(
    lp: &session::LpSession,
    cut_pool: &mut pool::CutPool,
    primal: &[f64],
    applied_order: &[(usize, basis::DynamicRowId, row_origin::RowRef)],
    slack_streaks: &mut BTreeMap<row_origin::RowRef, u32>,
    det_clock: &mut clock::DetClock,
) {
    if applied_order.is_empty() {
        return;
    }
    let dyn_statuses: BTreeMap<basis::DynamicRowId, basis::BasisStatus> =
        lp.dynamic_row_statuses().into_iter().collect();
    let mut scan_ops = applied_order.len().saturating_add(dyn_statuses.len());
    for &(_, dyn_id, rref) in applied_order {
        let Some(entry) = cut_pool.entry(rref) else {
            continue;
        };
        scan_ops = scan_ops.saturating_add(entry.cut().terms().len());
        let status = dyn_statuses.get(&dyn_id).copied();
        if round::is_active_cut_slack(entry.cut(), primal, status) {
            let streak = slack_streaks.entry(rref).or_insert(0);
            *streak = streak.saturating_add(1);
        } else {
            slack_streaks.insert(rref, 0);
            cut_pool.mark_active(rref);
        }
    }
    det_clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(scan_ops).unwrap_or(u64::MAX),
    );
}

pub(super) fn deactivate_stale_cuts_and_age_pool(
    mip_policy: &policy::MipPolicy,
    lp: &mut session::LpSession,
    cut_pool: &mut pool::CutPool,
    applied_dyn_rows: &mut BTreeMap<basis::DynamicRowId, row_origin::RowRef>,
    applied_order: &mut Vec<(usize, basis::DynamicRowId, row_origin::RowRef)>,
    slack_streaks: &mut BTreeMap<row_origin::RowRef, u32>,
    det_clock: &mut clock::DetClock,
) -> Result<(usize, bool), search::SearchError> {
    deactivate_stale_cuts_and_age_pool_with_age(
        mip_policy,
        lp,
        cut_pool,
        (applied_dyn_rows, applied_order, slack_streaks),
        None,
        det_clock,
    )
}

pub(super) type RootCutTrackers<'a> = (
    &'a mut BTreeMap<basis::DynamicRowId, row_origin::RowRef>,
    &'a mut Vec<(usize, basis::DynamicRowId, row_origin::RowRef)>,
    &'a mut BTreeMap<row_origin::RowRef, u32>,
);

pub(super) fn deactivate_stale_cuts_and_age_pool_with_age(
    mip_policy: &policy::MipPolicy,
    lp: &mut session::LpSession,
    cut_pool: &mut pool::CutPool,
    trackers: RootCutTrackers<'_>,
    lp_age_override: Option<u32>,
    det_clock: &mut clock::DetClock,
) -> Result<(usize, bool), search::SearchError> {
    let (applied_dyn_rows, applied_order, slack_streaks) = trackers;
    let base_lp_age = mip_policy.cuts.tail_off.stagnation_rounds.get().max(4);
    let lp_age = lp_age_override.map_or(base_lp_age, |ov| ov.min(base_lp_age).max(1));
    let pool_age = base_lp_age.saturating_mul(2).max(8);

    det_clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(
            applied_order
                .len()
                .saturating_add(cut_pool.active_len())
                .saturating_add(cut_pool.reusable_dormant_len()),
        )
        .unwrap_or(u64::MAX),
    );

    let mut stale_ids = Vec::new();
    let mut kept_order = Vec::with_capacity(applied_order.len());
    for &(mark, dyn_id, rref) in applied_order.iter() {
        let is_stale = cut_pool.entry(rref).is_none()
            || slack_streaks.get(&rref).copied().unwrap_or(0) >= lp_age;
        if is_stale {
            stale_ids.push((dyn_id, rref));
        } else {
            kept_order.push((mark, dyn_id, rref));
        }
    }

    let deactivated = stale_ids.len();
    let mut compacted = false;
    if !stale_ids.is_empty() {
        let ids_only: Vec<basis::DynamicRowId> = stale_ids.iter().map(|&(id, _)| id).collect();
        let mark_before = lp.dynamic_cut_mark();
        lp.deactivate_dynamic_cuts(&ids_only)?;
        compacted = lp.dynamic_cut_mark() < mark_before;
        *applied_order = kept_order;
        for (dyn_id, rref) in stale_ids {
            applied_dyn_rows.remove(&dyn_id);
            slack_streaks.remove(&rref);
            cut_pool.mark_dormant(rref);
        }
    }

    // Never evict a pool entry while its RowRef remains tracked in `applied_dyn_rows`;
    // parked deactivated cuts age smoothly up to `pool_age` so they remain re-offerable.
    let live_rrefs: Vec<row_origin::RowRef> = applied_dyn_rows.values().copied().collect();
    for rref in live_rrefs {
        if cut_pool
            .entry(rref)
            .is_some_and(|e| !e.is_sticky() && e.age() >= pool_age)
        {
            cut_pool.mark_active(rref);
        }
    }
    let _purged = cut_pool.age_and_purge_reusable(pool_age);

    Ok((deactivated, compacted))
}

pub(super) fn reapply_trail_fixings_to_lp(
    prob: &problem::Problem,
    root_trail: &trail::BranchTrail,
    lp: &mut session::LpSession,
) -> Result<(), search::SearchError> {
    // Apply net final bounds per touched column without attempting to widen already-tighter LP bounds.
    let mut seen = BTreeSet::new();
    for entry in root_trail.kernel().entries() {
        let col = entry.column;
        if !seen.insert(col) || prob.columns().get(col).is_none() {
            continue;
        }
        let Some(final_box) = root_trail.kernel().box_of(col) else {
            continue;
        };
        let cur = lp.column_bounds(col);
        if let Some(lo) = final_box.lower.finite()
            && cur.is_none_or(|b| lo > b.lower())
        {
            match lp.tighten_column(col, domain::Side::Lower, lo)? {
                bound::Tightened::Applied | bound::Tightened::Unchanged => {}
                bound::Tightened::Empty => {
                    return Err(search::SearchError::Invariant {
                        detail: invariant::Error::new(
                            &"root_cuts::reapply_trail_fixings_to_lp::lp_box_desync",
                        ),
                    });
                }
            }
        }
        if let Some(hi) = final_box.upper.finite()
            && cur.is_none_or(|b| hi < b.upper())
        {
            match lp.tighten_column(col, domain::Side::Upper, hi)? {
                bound::Tightened::Applied | bound::Tightened::Unchanged => {}
                bound::Tightened::Empty => {
                    return Err(search::SearchError::Invariant {
                        detail: invariant::Error::new(
                            &"root_cuts::reapply_trail_fixings_to_lp::lp_box_desync",
                        ),
                    });
                }
            }
        }
    }

    Ok(())
}

pub(super) fn resync_ledger(
    lp: &session::LpSession,
    cut_pool: &pool::CutPool,
    ledger: &mut phase::AppliedCutLedger,
    det_clock: &mut clock::DetClock,
) {
    resync_applied_order_after_compaction(
        lp,
        cut_pool,
        &mut ledger.applied_dyn_rows,
        &mut ledger.applied_order,
        det_clock,
    );
}

pub(super) fn resync_applied_order_after_compaction(
    lp: &session::LpSession,
    cut_pool: &pool::CutPool,
    applied_dyn_rows: &mut BTreeMap<basis::DynamicRowId, row_origin::RowRef>,
    applied_order: &mut Vec<(usize, basis::DynamicRowId, row_origin::RowRef)>,
    det_clock: &mut clock::DetClock,
) {
    let active_rows = lp.active_dynamic_cut_rows();
    det_clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(active_rows.len().saturating_add(applied_order.len())).unwrap_or(u64::MAX),
    );
    type CutRowKey<'a> = ((Option<i64>, Option<i64>), &'a [(problem::column::Id, i64)]);

    let mut active_by_terms: BTreeMap<CutRowKey<'_>, Vec<usize>> = BTreeMap::new();
    for (pos, row) in active_rows.iter().enumerate() {
        active_by_terms
            .entry((row.range.bounds(), row.terms))
            .or_default()
            .push(pos);
    }
    let mut used_active = vec![false; active_rows.len()];
    let mut retained = Vec::with_capacity(applied_order.len().min(active_rows.len()));

    for &(_, dyn_id, rref) in applied_order.iter() {
        let Some(entry) = cut_pool.entry(rref) else {
            continue;
        };
        let target_bounds = domain::Range::AtMost(entry.cut().upper()).bounds();
        let Some(positions) = active_by_terms.get(&(target_bounds, entry.cut().terms())) else {
            continue;
        };
        let chosen = positions
            .iter()
            .copied()
            .find(|&idx| {
                !used_active.get(idx).copied().unwrap_or(true)
                    && active_rows.get(idx).is_some_and(|r| r.row_id == dyn_id)
            })
            .or_else(|| {
                positions
                    .iter()
                    .copied()
                    .find(|&idx| !used_active.get(idx).copied().unwrap_or(true))
            });
        if let Some(pos) = chosen
            && let Some(row) = active_rows.get(pos)
        {
            if let Some(slot) = used_active.get_mut(pos) {
                *slot = true;
            }
            retained.push((pos, row.row_id, rref));
        }
    }

    retained.sort_by_key(|&(pos, _, _)| pos);
    applied_dyn_rows.clear();
    for &(_, dyn_id, rref) in &retained {
        applied_dyn_rows.insert(dyn_id, rref);
    }
    *applied_order = retained;
}
