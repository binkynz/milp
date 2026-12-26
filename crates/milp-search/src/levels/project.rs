//! Column-map composition, incumbent/hold/warm-start projection, and unconstrained-slice folding.

use milp_core::space::coord;
use milp_core::{check, invariant, problem};
use milp_exact::number;
use milp_heur as heur;
use milp_presolve::component;

use crate as search;

/// Column of the whole problem that `col` of a block under `map` stands for.
pub(super) fn orig_column(
    map: Option<&super::BlockColumns>,
    col: coord::BlockCol,
) -> Option<coord::OrigCol> {
    match map {
        Some(map) => map.get(col).copied(),
        None => Some(col.id().into()),
    }
}

/// Maps the columns of a slice of the block under `parent_map` onto the whole problem.
pub(super) fn compose_orig_col_map(
    parent_map: Option<&super::BlockColumns>,
    slice_cols: &super::BlockColumns,
) -> super::BlockColumns {
    slice_cols
        .values()
        .iter()
        .filter_map(|parent| orig_column(parent_map, parent.id().into()))
        .collect()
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
        .values()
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

/// Returns the fixed objective offset of the level at `slot`.
pub(super) fn level_offset(offsets: &[i128], slot: usize) -> Result<i128, invariant::Error> {
    offsets
        .get(slot)
        .copied()
        .ok_or_else(|| invariant::Error::new(&"levels::project::level_offset"))
}

/// Parent hold paired with the objective offset folded out of its level by a split.
pub(super) struct FoldedHold<'a> {
    pub(super) level: problem::objective::LevelId,
    pub(super) limit: &'a number::Rational,
    pub(super) folded_delta: i128,
}

/// Pairs every parent hold with the change of its level offset from `before` to `after`.
pub(super) fn fold_parent_holds<'a>(
    parent_holds: &'a [(problem::objective::LevelId, number::Rational)],
    before: &[i128],
    after: &[i128],
) -> Result<Vec<FoldedHold<'a>>, invariant::Error> {
    parent_holds
        .iter()
        .map(|&(level, ref limit)| {
            let slot = level.slot();
            let folded_delta = level_offset(after, slot)?
                .checked_sub(level_offset(before, slot)?)
                .ok_or_else(|| invariant::Error::new(&"levels::project::folded_delta"))?;
            Ok(FoldedHold {
                level,
                limit,
                folded_delta,
            })
        })
        .collect()
}

pub(super) struct HoldProjectionInput<'a> {
    pub(super) parent_prob: &'a problem::Problem,
    pub(super) parent_holds: &'a [FoldedHold<'a>],
    pub(super) kept_slices: &'a [component::ProblemSlice],
    pub(super) child_incs: &'a [search::IncumbentRecord],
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
        current_lvl_id,
        exact_hold_satisfied,
        last_reading,
    } = input;
    let mut per_slice = vec![Vec::with_capacity(parent_holds.len()); kept_slices.len()];
    for &FoldedHold {
        level: h_lvl,
        limit: h_lim,
        folded_delta,
    } in parent_holds
    {
        let h_slot = h_lvl.slot();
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
    parent_orig_map: Option<&super::BlockColumns>,
    fixed_parent_cols: &mut [Option<i64>],
    all_fixed_obj_offsets: &mut [i128],
) -> Result<bool, invariant::Error> {
    let prob = &slice.problem;
    if !prob.constraints().is_empty() || !prob.tie().entries().is_empty() {
        return Ok(false);
    }

    let levels: Vec<problem::objective::Level> =
        prob.objectives().levels().map(|(_, l)| *l).collect();
    let num_levels = levels.len();
    if num_levels != all_fixed_obj_offsets.len() {
        return Ok(false);
    }
    for (i, lvl) in levels.iter().enumerate() {
        if i >= start_lvl_idx
            && i + 1 < num_levels
            && !matches!(lvl.rule(), problem::objective::HoldRule::Exact)
        {
            return Ok(false);
        }
    }

    let ncols = prob.columns().len();
    let mut per_col_terms: Vec<Vec<(usize, i64)>> = vec![Vec::new(); ncols];
    for (lvl_slot, lvl) in levels.iter().enumerate() {
        let Some(obj) = prob.objectives().objective(lvl.objective()) else {
            return Ok(false);
        };
        for &(cid, coeff) in obj.terms() {
            if coeff == 0 {
                continue;
            }
            if lvl_slot < start_lvl_idx {
                return Ok(false);
            }
            let Some(slot_terms) = per_col_terms.get_mut(cid.slot()) else {
                return Ok(false);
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
                return Ok(false);
            };
            lo
        } else if first_coeff < 0 {
            let Some(hi) = col.upper().finite() else {
                return Ok(false);
            };
            hi
        } else {
            let Some(bounds) = col.finite() else {
                return Ok(false);
            };
            if bounds.lower() <= 0 && 0 <= bounds.upper() {
                0
            } else {
                bounds.lower()
            }
        };
        chosen_vals.push(val);
    }

    let Some(level_deltas) = fixed_level_deltas(&levels, &per_col_terms, &chosen_vals)? else {
        return Ok(false);
    };
    for (dst, &delta) in all_fixed_obj_offsets.iter_mut().zip(level_deltas.iter()) {
        if dst.checked_add(delta).is_none() {
            return Ok(false);
        }
    }

    for (&val, parent) in chosen_vals.iter().zip(slice.orig_cols.values()) {
        let Some(parent_col) = orig_column(parent_orig_map, parent.id().into()) else {
            continue;
        };
        if let Some(dst) = fixed_parent_cols.get_mut(parent_col.slot()) {
            *dst = Some(val);
        }
    }
    for (dst, delta) in all_fixed_obj_offsets.iter_mut().zip(level_deltas) {
        *dst = dst.saturating_add(delta);
    }

    Ok(true)
}

/// Sums each level's offset and the objective terms of columns fixed at `chosen_vals`, or
/// returns `None` when a sum overflows. Fails when a column has no chosen value.
fn fixed_level_deltas(
    levels: &[problem::objective::Level],
    per_col_terms: &[Vec<(usize, i64)>],
    chosen_vals: &[i64],
) -> Result<Option<Vec<i128>>, invariant::Error> {
    let mut level_deltas: Vec<i128> = levels
        .iter()
        .map(problem::objective::Level::offset)
        .collect();
    for (local_idx, terms) in per_col_terms.iter().enumerate() {
        let val = chosen_vals
            .get(local_idx)
            .copied()
            .map(i128::from)
            .ok_or_else(|| invariant::Error::new(&"levels::project::fixed_level_deltas"))?;
        for &(lvl_slot, coeff) in terms {
            let Some(dst) = level_deltas.get_mut(lvl_slot) else {
                return Ok(None);
            };
            let Some(next) = i128::from(coeff)
                .checked_mul(val)
                .and_then(|prod| dst.checked_add(prod))
            else {
                return Ok(None);
            };
            *dst = next;
        }
    }

    Ok(Some(level_deltas))
}

pub(super) fn adjust_single_child_holds(
    parent_holds: &[FoldedHold<'_>],
) -> Vec<(problem::objective::LevelId, number::Rational)> {
    parent_holds
        .iter()
        .map(|hold| {
            let next_limit = if hold.folded_delta == 0 {
                hold.limit.clone()
            } else {
                hold.limit - &number::Rational::from(hold.folded_delta)
            };
            (hold.level, next_limit)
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
    orig_col_map: Option<&super::BlockColumns>,
    fixed: &[component::FixedColumn],
    fixed_parent_cols: &mut [Option<i64>],
) {
    for &fc in fixed {
        let Some(orig) = orig_column(orig_col_map, fc.column.into()) else {
            continue;
        };
        if let Some(dst) = fixed_parent_cols.get_mut(orig.slot()) {
            *dst = Some(fc.value);
        }
    }
}

pub(super) fn project_warm_starts(
    warm_starts: &[Vec<number::Rational>],
    orig_cols: &super::BlockColumns,
) -> Vec<Vec<number::Rational>> {
    warm_starts
        .iter()
        .filter_map(|pt| {
            let projected: Vec<_> = orig_cols
                .values()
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

#[cfg(test)]
mod tests {
    use milp_core::problem::objective;
    use milp_exact::number;

    fn hold(level: u32, limit: i128) -> (objective::LevelId, number::Rational) {
        (
            objective::LevelId::new(level),
            number::Rational::from(limit),
        )
    }

    #[test]
    fn level_offset_fails_loudly_past_the_last_level() {
        assert_eq!(super::level_offset(&[3, -5], 1), Ok(-5));

        let err = super::level_offset(&[3, -5], 2).unwrap_err();
        assert_eq!(err.at(), "levels::project::level_offset");
    }

    #[test]
    fn single_child_holds_subtract_the_offset_folded_at_their_own_level() {
        let holds = [hold(0, 10), hold(1, 20)];
        let folded = super::fold_parent_holds(&holds, &[1, 2], &[1, 9]).unwrap();
        assert_eq!(
            super::adjust_single_child_holds(&folded),
            vec![hold(0, 10), hold(1, 13)]
        );
    }

    #[test]
    fn folding_holds_fails_loudly_on_missing_or_overflowing_offsets() {
        let holds = [hold(0, 10), hold(1, 20)];
        for (before, after, site) in [
            (vec![0], vec![0, 0], "levels::project::level_offset"),
            (vec![0, 0], vec![0], "levels::project::level_offset"),
            (
                vec![0, 1],
                vec![0, i128::MIN],
                "levels::project::folded_delta",
            ),
        ] {
            let err = super::fold_parent_holds(&holds, &before, &after)
                .err()
                .unwrap();
            assert_eq!(err.at(), site);
        }
    }

    #[test]
    fn fixed_level_deltas_fail_loudly_for_a_column_without_a_value() {
        let level = objective::Level::new(
            objective::ObjectiveId::new(0),
            7,
            None,
            objective::HoldRule::exact(),
            None,
            objective::Position::Last,
        );
        let terms = [vec![(0, 2)], vec![(0, -3)]];

        let deltas = |vals: &[i64]| super::fixed_level_deltas(&[level], &terms, vals);
        assert_eq!(deltas(&[5, 1]), Ok(Some(vec![14])));
        assert_eq!(
            deltas(&[5]).unwrap_err().at(),
            "levels::project::fixed_level_deltas"
        );
    }
}
