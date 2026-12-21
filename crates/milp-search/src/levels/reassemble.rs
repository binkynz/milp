//! Parent incumbent reassembly, tie-fixing collection, ray lifting, and fixing remapping.

use std::collections::BTreeMap;

use milp_core::{check, clock, domain, problem, proof, space};
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::metrics;
use milp_model::policy;
use milp_presolve::postsolve;

use crate::branch::reduced_costs;
use crate::{self as search, holds_apply};

pub(super) fn collect_parent_tie_fixings(
    blocks: &[super::ActiveBlock],
    fixed_parent_cols: &[Option<i64>],
    last_lvl_id: problem::objective::LevelId,
    no_drops: bool,
) -> Vec<(problem::column::Id, domain::Side, i64)> {
    let mut best: BTreeMap<(problem::column::Id, domain::Side), i64> = BTreeMap::new();
    for (slot, maybe_val) in fixed_parent_cols.iter().enumerate() {
        if let Some(val) = *maybe_val
            && let Ok(idx) = u32::try_from(slot)
        {
            let col = problem::column::Id::new(idx);
            best.insert((col, domain::Side::Lower), val);
            best.insert((col, domain::Side::Upper), val);
        }
    }
    if no_drops {
        for block in blocks {
            if !block.settled_optimal {
                continue;
            }
            let Some(ref reading) = block.last_reading else {
                continue;
            };
            let local_fixings =
                holds_apply::extract_optimal_face_fixings(holds_apply::FaceExtractionInput {
                    problem: &block.working.current_problem,
                    active_level: last_lvl_id,
                    exact_hold_satisfied: true,
                    postsolve: block.last_postsolve.as_deref(),
                    safe_rc: block.last_reduced_costs.as_ref(),
                    incumbent: reading,
                });
            for (local_col, side, val) in local_fixings {
                let parent_col = match &block.orig_col_map {
                    Some(map) => match map.get(local_col.slot()) {
                        Some(&c) => c,
                        None => continue,
                    },
                    None => local_col,
                };
                best.entry((parent_col, side))
                    .and_modify(|cur| {
                        *cur = match side {
                            domain::Side::Lower => (*cur).max(val),
                            domain::Side::Upper => (*cur).min(val),
                        };
                    })
                    .or_insert(val);
            }
        }
    }

    best.into_iter().map(|((c, s), v)| (c, s, v)).collect()
}

// A block's ray in its parent problem's columns; `None` if a column has no parent.
pub(super) fn parent_ray(
    ray: Option<proof::Ray>,
    orig_col_map: Option<&[problem::column::Id]>,
) -> Option<proof::Ray> {
    let ray = ray?;
    let Some(map) = orig_col_map else {
        return Some(ray);
    };
    let mut entries = ray
        .entries()
        .iter()
        .map(|&(column, step)| map.get(column.slot()).map(|&parent| (parent, step)))
        .collect::<Option<Vec<_>>>()?;
    entries.sort_by_key(|&(column, _)| column);
    Some(proof::Ray::new(entries))
}

pub(super) fn merge_transition_clock(
    mip_policy: &policy::MipPolicy,
    cumulative_sub_ticks: &mut u64,
    cumulative_stats: &mut clock::UnweightedStats,
    delta: clock::ClockDelta,
) -> u64 {
    let before = *cumulative_sub_ticks;
    let mut gc = clock::GlobalClock::with_historical(
        mip_policy.execution.family_weights(),
        *cumulative_sub_ticks,
        *cumulative_stats,
    );
    gc.merge_deltas([delta]);
    *cumulative_sub_ticks = gc.cumulative_sub_ticks();
    *cumulative_stats = gc.cumulative_stats();
    cumulative_sub_ticks.saturating_sub(before)
}

pub(super) fn reassemble_parent_incumbent(
    parent_problem: &problem::Problem,
    blocks: &[super::ActiveBlock],
    fixed_parent_cols: &[Option<i64>],
    fail_closed: bool,
    trail: search::IncumbentTrail,
) -> Option<search::IncumbentRecord> {
    let expected_levels = parent_problem.objectives().levels().count();
    if blocks.len() == 1
        && let Some(only) = blocks.first()
        && only.orig_col_map.is_none()
        && fixed_parent_cols.iter().all(Option::is_none)
        && only
            .working
            .carried_incumbent
            .as_ref()
            .is_none_or(|inc| inc.rank_objectives.len() == expected_levels)
    {
        return only.working.carried_incumbent.clone();
    }

    let n_cols = parent_problem.columns().len();
    let mut full = vec![number::Rational::zero(); n_cols];
    let mut seen = vec![false; n_cols];

    for (slot, maybe_val) in fixed_parent_cols.iter().enumerate() {
        if let Some(val) = *maybe_val
            && let Some(dst) = full.get_mut(slot)
            && let Some(flag) = seen.get_mut(slot)
        {
            *dst = number::Rational::from(val);
            *flag = true;
        }
    }

    for b in blocks {
        let Some(ref inc) = b.working.carried_incumbent else {
            if fail_closed {
                return None;
            }
            continue;
        };
        match &b.orig_col_map {
            Some(map) => {
                for (l_idx, &orig_col) in map.iter().enumerate() {
                    if let Some(val) = inc.point.values.get(l_idx)
                        && let Some(dst) = full.get_mut(orig_col.slot())
                        && let Some(flag) = seen.get_mut(orig_col.slot())
                    {
                        *dst = val.clone();
                        *flag = true;
                    }
                }
            }
            None => {
                for (idx, val) in inc.point.values.iter().enumerate() {
                    if let Some(dst) = full.get_mut(idx)
                        && let Some(flag) = seen.get_mut(idx)
                    {
                        *dst = val.clone();
                        *flag = true;
                    }
                }
            }
        }
    }

    if fail_closed && !seen.into_iter().all(|s| s) {
        return None;
    }

    let lvls = check::check_problem(parent_problem, &full, check::CheckMode::Integral).ok()?;
    let active_obj = lvls.last().cloned().unwrap_or_else(number::Rational::zero);

    let rebuilt = search::IncumbentRecord::new(
        heur::PrimalCandidate {
            values: full,
            objective: active_obj,
            source: heur::CandidateSource::PreLpTrivial,
            rule: None,
        },
        0,
        0,
        lvls,
        space::lazy::Source::Heuristic,
        search::Discovery::new(heur::ExecutionStage::PreLp, metrics::Phase::Presolve, 0),
    );
    Some(match (trail.first, trail.last) {
        (Some(first), Some(last)) => rebuilt.with_lineage(first, last),
        _ => rebuilt,
    })
}

/// First/final incumbent attribution of one level's parent-model incumbent.
///
/// The parent holds a complete incumbent only once every block has one, so block stamps combine
/// by the latest. From the second level on, the point carried from the previous level (whose
/// final attribution is `carried`) is the level's first incumbent and also covers columns fixed
/// or folded out of the remaining blocks. `O(blocks)` telemetry per level; charges no work.
pub(super) fn level_incumbent_trail(
    blocks: &[super::ActiveBlock],
    carried: Option<search::IncumbentAttribution>,
) -> search::IncumbentTrail {
    let mut first = carried;
    let mut last = carried;
    for b in blocks {
        let Some(inc) = b.working.carried_incumbent.as_ref() else {
            return search::IncumbentTrail::default();
        };
        if carried.is_none() {
            first = Some(first.map_or(inc.first_found(), |f| f.later(inc.first_found())));
        }
        last = Some(last.map_or(inc.found(), |l| l.later(inc.found())));
    }
    search::IncumbentTrail { first, last }
}

pub(super) fn combine_with_fixed_offset(
    fixed_offset: i128,
    vals: &[Option<number::Rational>],
    blocks_empty: bool,
) -> Option<number::Rational> {
    if blocks_empty {
        return Some(number::Rational::from(fixed_offset));
    }
    if vals.is_empty() || vals.iter().any(Option::is_none) {
        return None;
    }
    let mut sum = number::Rational::from(fixed_offset);
    for v in vals.iter().flatten() {
        sum += v;
    }

    Some(sum)
}

pub(super) fn map_fixings_to_working(
    fixings: &[reduced_costs::GlobalFixing],
    ps: Option<&postsolve::Postsolve>,
) -> Vec<reduced_costs::GlobalFixing> {
    let Some(ps) = ps else {
        return Vec::new();
    };
    if ps.is_identity() {
        return fixings.to_vec();
    }
    fixings
        .iter()
        .filter_map(|fix| {
            let orig_col = ps.unmerged_original_column(fix.column)?;
            Some(reduced_costs::GlobalFixing::new(
                orig_col,
                fix.side,
                fix.value,
                fix.validity,
            ))
        })
        .collect()
}
