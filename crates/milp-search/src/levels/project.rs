//! Column-map composition, incumbent/hold/warm-start projection, and unconstrained-slice folding.

use milp_core::{check, problem};
use milp_exact::number;
use milp_heur as heur;
use milp_presolve::component;

use crate as search;

pub(super) fn compose_orig_col_map(
    parent_map: &Option<Vec<problem::column::Id>>,
    slice_orig_cols: &[problem::column::Id],
) -> Vec<problem::column::Id> {
    match parent_map {
        Some(map) => slice_orig_cols
            .iter()
            .filter_map(|c| map.get(c.slot()).copied())
            .collect(),
        None => slice_orig_cols.to_vec(),
    }
}

pub(super) fn project_incumbent_to_slice(
    slice: &component::ProblemSlice,
    parent_inc: Option<&search::IncumbentRecord>,
    next_lvl_idx: usize,
    child_ws: &mut Vec<Vec<number::Rational>>,
) -> Option<search::IncumbentRecord> {
    let inc = parent_inc?;
    let vals: Vec<number::Rational> = slice
        .orig_cols
        .iter()
        .map(|c| {
            inc.point
                .values
                .get(c.slot())
                .cloned()
                .unwrap_or_else(number::Rational::zero)
        })
        .collect();
    if !child_ws.contains(&vals) {
        child_ws.insert(0, vals.clone());
    }
    let lvls = check::check_problem(&slice.problem, &vals, check::CheckMode::Integral).ok()?;
    let next_obj = lvls
        .get(next_lvl_idx)
        .cloned()
        .unwrap_or_else(number::Rational::zero);

    Some(
        search::IncumbentRecord::new(
            heur::PrimalCandidate {
                values: vals,
                objective: next_obj,
                source: inc.point.source,
                rule: inc.point.rule,
            },
            0,
            0,
            lvls,
            inc.found().origin,
            inc.found().discovery,
        )
        .with_attribution_of(inc),
    )
}

pub(super) struct HoldProjectionInput<'a> {
    pub(super) parent_prob: &'a problem::Problem,
    pub(super) parent_holds: &'a [(problem::objective::LevelId, number::Rational)],
    pub(super) kept_slices: &'a [component::ProblemSlice],
    pub(super) child_incs: &'a [search::IncumbentRecord],
    pub(super) offsets_before: &'a [i128],
    pub(super) offsets_after: &'a [i128],
    pub(super) current_lvl_id: problem::objective::LevelId,
    pub(super) exact_hold_satisfied: bool,
    pub(super) last_reading: Option<&'a number::Rational>,
}

pub(super) fn project_holds_to_slices(
    input: HoldProjectionInput<'_>,
) -> Option<Vec<Vec<(problem::objective::LevelId, number::Rational)>>> {
    let HoldProjectionInput {
        parent_prob,
        parent_holds,
        kept_slices,
        child_incs,
        offsets_before,
        offsets_after,
        current_lvl_id,
        exact_hold_satisfied,
        last_reading,
    } = input;
    let mut per_slice = vec![Vec::with_capacity(parent_holds.len()); kept_slices.len()];
    for &(h_lvl, ref h_lim) in parent_holds {
        let h_slot = h_lvl.slot();
        let folded_delta = offsets_after
            .get(h_slot)
            .copied()
            .unwrap_or(0)
            .saturating_sub(offsets_before.get(h_slot).copied().unwrap_or(0));
        let folded_rat = number::Rational::from(folded_delta);

        let mut slice_vals = Vec::with_capacity(kept_slices.len());
        let mut sum_slice = number::Rational::zero();
        let mut owner_indices = Vec::new();
        for (s_idx, (slice, inc)) in kept_slices.iter().zip(child_incs.iter()).enumerate() {
            let val = inc.rank_objectives.get(h_slot)?.clone();
            sum_slice += &val;
            slice_vals.push(val);
            let sl_lvl = slice.problem.objectives().level(h_lvl)?;
            let sl_obj = slice.problem.objectives().objective(sl_lvl.objective())?;
            if sl_obj.terms().iter().any(|&(_, c)| c != 0) {
                owner_indices.push(s_idx);
            }
        }

        let total_at_inc = &sum_slice + &folded_rat;
        if &total_at_inc > h_lim {
            return None;
        }
        if h_lvl == current_lvl_id
            && exact_hold_satisfied
            && let Some(reading) = last_reading
            && &total_at_inc != reading
        {
            return None;
        }

        match owner_indices.as_slice() {
            [] => {
                for (dst, val) in per_slice.iter_mut().zip(slice_vals) {
                    dst.push((h_lvl, val));
                }
            }
            &[owner_idx] => {
                let mut non_owner_sum = folded_rat;
                for (s_idx, val) in slice_vals.iter().enumerate() {
                    if s_idx != owner_idx {
                        non_owner_sum += val;
                    }
                }
                for (s_idx, (dst, val)) in per_slice.iter_mut().zip(slice_vals).enumerate() {
                    if s_idx == owner_idx {
                        dst.push((h_lvl, h_lim - &non_owner_sum));
                    } else {
                        dst.push((h_lvl, val));
                    }
                }
            }
            _ => {
                let is_exact_rule = parent_prob
                    .objectives()
                    .level(h_lvl)
                    .is_some_and(|l| matches!(l.rule(), problem::objective::HoldRule::Exact));
                if is_exact_rule && &total_at_inc == h_lim {
                    for (dst, val) in per_slice.iter_mut().zip(slice_vals) {
                        dst.push((h_lvl, val));
                    }
                } else {
                    let mut box_ubs = Vec::with_capacity(kept_slices.len());
                    let mut sum_ubs = folded_rat;
                    for slice in kept_slices {
                        let ub = compute_level_box_upper_bound(&slice.problem, h_lvl)?;
                        sum_ubs += &ub;
                        box_ubs.push(ub);
                    }
                    if &sum_ubs > h_lim {
                        return None;
                    }
                    for (dst, ub) in per_slice.iter_mut().zip(box_ubs) {
                        dst.push((h_lvl, ub));
                    }
                }
            }
        }
    }

    Some(per_slice)
}

/// Folds an unconstrained `ProblemSlice` directly into exact `fixed_parent_cols` and
/// `all_fixed_obj_offsets` when every column's improving direction is closed/finite across
/// `start_lvl_idx..` and earlier levels / tie-orders leave the variables unaffected.
pub(super) fn try_fold_unconstrained_slice(
    slice: &component::ProblemSlice,
    start_lvl_idx: usize,
    parent_orig_map: Option<&[problem::column::Id]>,
    fixed_parent_cols: &mut [Option<i64>],
    all_fixed_obj_offsets: &mut [i128],
) -> bool {
    let prob = &slice.problem;
    if !prob.constraints().is_empty() || !prob.tie().entries().is_empty() {
        return false;
    }

    let levels: Vec<problem::objective::Level> =
        prob.objectives().levels().map(|(_, l)| *l).collect();
    let num_levels = levels.len();
    if num_levels != all_fixed_obj_offsets.len() {
        return false;
    }
    for (i, lvl) in levels.iter().enumerate() {
        if i >= start_lvl_idx
            && i + 1 < num_levels
            && !matches!(lvl.rule(), problem::objective::HoldRule::Exact)
        {
            return false;
        }
    }

    let ncols = prob.columns().len();
    let mut per_col_terms: Vec<Vec<(usize, i64)>> = vec![Vec::new(); ncols];
    for (lvl_slot, lvl) in levels.iter().enumerate() {
        let Some(obj) = prob.objectives().objective(lvl.objective()) else {
            return false;
        };
        for &(cid, coeff) in obj.terms() {
            if coeff == 0 {
                continue;
            }
            if lvl_slot < start_lvl_idx {
                return false;
            }
            let Some(slot_terms) = per_col_terms.get_mut(cid.slot()) else {
                return false;
            };
            slot_terms.push((lvl_slot, coeff));
        }
    }

    let mut chosen_vals = Vec::with_capacity(ncols);
    for (local_idx, (_, col)) in prob.columns().iter().enumerate() {
        let first_coeff = per_col_terms
            .get(local_idx)
            .and_then(|v| v.first())
            .map_or(0, |&(_, c)| c);
        let val = if first_coeff > 0 {
            let Some(lo) = col.lower().finite() else {
                return false;
            };
            lo
        } else if first_coeff < 0 {
            let Some(hi) = col.upper().finite() else {
                return false;
            };
            hi
        } else {
            let Some(bounds) = col.finite() else {
                return false;
            };
            if bounds.lower() <= 0 && 0 <= bounds.upper() {
                0
            } else {
                bounds.lower()
            }
        };
        chosen_vals.push(val);
    }

    let mut level_deltas: Vec<i128> = levels
        .iter()
        .map(problem::objective::Level::offset)
        .collect();
    for (local_idx, terms) in per_col_terms.iter().enumerate() {
        let val = i128::from(chosen_vals.get(local_idx).copied().unwrap_or(0));
        for &(lvl_slot, coeff) in terms {
            let Some(prod) = i128::from(coeff).checked_mul(val) else {
                return false;
            };
            let Some(dst) = level_deltas.get_mut(lvl_slot) else {
                return false;
            };
            let Some(next) = dst.checked_add(prod) else {
                return false;
            };
            *dst = next;
        }
    }
    for (dst, &delta) in all_fixed_obj_offsets.iter_mut().zip(level_deltas.iter()) {
        if dst.checked_add(delta).is_none() {
            return false;
        }
    }

    for (local_idx, &val) in chosen_vals.iter().enumerate() {
        let Some(&local_orig) = slice.orig_cols.get(local_idx) else {
            continue;
        };
        let parent_col = match parent_orig_map {
            Some(map) => match map.get(local_orig.slot()) {
                Some(&c) => c,
                None => continue,
            },
            None => local_orig,
        };
        if let Some(dst) = fixed_parent_cols.get_mut(parent_col.slot()) {
            *dst = Some(val);
        }
    }
    for (dst, delta) in all_fixed_obj_offsets.iter_mut().zip(level_deltas) {
        *dst = dst.saturating_add(delta);
    }

    true
}

pub(super) fn adjust_single_child_holds(
    parent_holds: &[(problem::objective::LevelId, number::Rational)],
    offsets_before: &[i128],
    offsets_after: &[i128],
) -> Vec<(problem::objective::LevelId, number::Rational)> {
    parent_holds
        .iter()
        .map(|&(lvl_id, ref val)| {
            let slot = lvl_id.slot();
            let folded_delta = offsets_after
                .get(slot)
                .copied()
                .unwrap_or(0)
                .saturating_sub(offsets_before.get(slot).copied().unwrap_or(0));
            let next_val = if folded_delta == 0 {
                val.clone()
            } else {
                val - &number::Rational::from(folded_delta)
            };
            (lvl_id, next_val)
        })
        .collect()
}

pub(super) fn compute_level_box_upper_bound(
    prob: &problem::Problem,
    lvl_id: problem::objective::LevelId,
) -> Option<number::Rational> {
    let lvl = prob.objectives().level(lvl_id)?;
    let obj = prob.objectives().objective(lvl.objective())?;
    let mut sum = lvl.offset();
    for &(col_id, coeff) in obj.terms() {
        if coeff == 0 {
            continue;
        }
        let col = prob.columns().get(col_id)?;
        let endpoint = if coeff > 0 {
            col.upper().finite()?
        } else {
            col.lower().finite()?
        };
        let term = i128::from(coeff).checked_mul(i128::from(endpoint))?;
        sum = sum.checked_add(term)?;
    }

    Some(number::Rational::from(sum))
}

pub(super) fn record_fixed_columns(
    orig_col_map: &Option<Vec<problem::column::Id>>,
    fixed: &[component::FixedColumn],
    fixed_parent_cols: &mut [Option<i64>],
) {
    for &fc in fixed {
        let orig = match orig_col_map {
            Some(map) => match map.get(fc.column.slot()) {
                Some(&c) => c,
                None => continue,
            },
            None => fc.column,
        };
        if let Some(dst) = fixed_parent_cols.get_mut(orig.slot()) {
            *dst = Some(fc.value);
        }
    }
}

pub(super) fn project_warm_starts(
    warm_starts: &[Vec<number::Rational>],
    orig_cols: &[problem::column::Id],
) -> Vec<Vec<number::Rational>> {
    warm_starts
        .iter()
        .filter_map(|pt| {
            let projected: Vec<_> = orig_cols
                .iter()
                .map(|c| pt.get(c.slot()).cloned())
                .collect::<Option<Vec<_>>>()?;
            Some(projected)
        })
        .collect()
}

pub(super) fn set_local_hold(
    holds: &mut Vec<(problem::objective::LevelId, number::Rational)>,
    lvl_id: problem::objective::LevelId,
    limit: number::Rational,
) {
    if let Some((_, existing)) = holds.iter_mut().find(|(id, _)| *id == lvl_id) {
        *existing = limit;
    } else {
        holds.push((lvl_id, limit));
    }
}
