//! Root cut-round cap calculation, stale-cut deactivation, and trail fixing replay.

use std::collections::BTreeSet;

use milp_core::{clock, domain, invariant, problem};
use milp_cuts::pool;
use milp_model::lp_bridge::session;
use milp_model::policy;
use milp_simplex::bound;

use super::ledger;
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
    let eq_pm = search::eq_row_ratio_pm(problem);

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

/// Drops applied cuts that are gone from the pool or slack for `lp_age` rounds (lowered by
/// `lp_age_override`) from the LP, then ages the pool without evicting any still applied entry.
pub(super) fn deactivate_stale_cuts_and_age_pool(
    mip_policy: &policy::MipPolicy,
    lp: &mut session::LpSession,
    cut_pool: &mut pool::CutPool,
    applied: &mut ledger::RootCutLedger,
    lp_age_override: Option<u32>,
    det_clock: &mut clock::DetClock,
) -> Result<ledger::Deactivation, search::SearchError> {
    let base_lp_age = mip_policy.cuts.tail_off.stagnation_rounds.get().max(4);
    let lp_age = lp_age_override.map_or(base_lp_age, |ov| ov.min(base_lp_age).max(1));
    let pool_age = base_lp_age.saturating_mul(2).max(8);

    det_clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(
            applied
                .len()
                .saturating_add(cut_pool.active_len())
                .saturating_add(cut_pool.reusable_dormant_len()),
        )
        .unwrap_or(u64::MAX),
    );

    let deactivation =
        applied.deactivate_and_sync(lp, cut_pool, |row, pool| row.is_stale(pool, lp_age))?;

    // Parked deactivated cuts age smoothly up to `pool_age` so they remain re-offerable.
    applied.protect_from_eviction(cut_pool, pool_age);
    let _purged = cut_pool.age_and_purge_reusable(pool_age);

    Ok(deactivation)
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
