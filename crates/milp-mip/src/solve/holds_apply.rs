//! Exact problem-level lowering of settled lexicographic objective holds into row bounds.

use std::borrow::Cow;
use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_traits::{Signed as _, ToPrimitive as _};

use milp_core::model::{column, key, level, problem, row, value};
use milp_core::{clock, domain, scale};
use milp_exact::{integer, number};
use milp_lp::propagation::activity;

use crate::solve::holds;

const MIN_PROP_CAP_ENTRIES: u64 = 1024;
const PROP_CAP_NNZ_FACTOR: u64 = 16;

pub(super) fn apply_exact_holds_to_problem(
    problem: &problem::MipProblem,
    held: &[(level::Id, number::Rational)],
) -> Result<problem::MipProblem, holds::HoldError> {
    lower_holds_internal(problem, held, &[], None)
}

pub(super) fn apply_exact_holds_and_face_fixings(
    problem: &problem::MipProblem,
    held: &[(level::Id, number::Rational)],
    face_fixings: &[(column::Id, domain::Side, i64)],
    prop_clock: &mut clock::WorkClock,
) -> Result<problem::MipProblem, holds::HoldError> {
    lower_holds_internal(problem, held, face_fixings, Some(prop_clock))
}

fn lower_holds_internal(
    problem: &problem::MipProblem,
    held: &[(level::Id, number::Rational)],
    face_fixings: &[(column::Id, domain::Side, i64)],
    mut prop_clock: Option<&mut clock::WorkClock>,
) -> Result<problem::MipProblem, holds::HoldError> {
    if held.is_empty() && face_fixings.is_empty() {
        return Ok(problem.clone());
    }

    let mut working_prob: Cow<'_, problem::MipProblem> = Cow::Borrowed(problem);
    if !face_fixings.is_empty() {
        let mut cols: Vec<column::Column> =
            working_prob.columns().iter().map(|(_, c)| *c).collect();
        let mut any_changed = false;
        for &(col_id, side, val) in face_fixings {
            let Some(col) = cols.get_mut(col_id.slot()) else {
                continue;
            };
            if col.integrality() != column::Integrality::Integer {
                continue;
            }
            if apply_bound_tightening(col, side, val)? {
                any_changed = true;
            }
        }
        if any_changed {
            let rows_vec: Vec<row::Row> =
                working_prob.rows().iter().map(|(_, r)| r.clone()).collect();
            let next = rebuild_with(&working_prob, cols, rows_vec)?;
            let swept = if let Some(clk) = prop_clock.as_deref_mut() {
                run_activity_sweep(&next, clk)?
            } else {
                next
            };
            working_prob = Cow::Owned(swept);
        }
    }

    let mut cols: Vec<column::Column> = working_prob.columns().iter().map(|(_, c)| *c).collect();
    let mut rows: Vec<row::Row> = working_prob.rows().iter().map(|(_, r)| r.clone()).collect();
    let mut cols_tightened = false;

    for (hold_level, limit) in held {
        let Some(listed) = working_prob.objectives().level(*hold_level) else {
            continue;
        };
        let Some(obj) = working_prob.objectives().objective(listed.objective()) else {
            continue;
        };
        if obj.terms().is_empty() {
            continue;
        }

        let is_external_row = listed
            .row()
            .and_then(|r| rows.get(r.slot()))
            .is_some_and(|r| r.origin() != row::Origin::Level(*hold_level));

        if let Some(grid) = listed.grid().filter(|&g| g > 0) {
            let rhs_i64 = compute_grid_rhs_i64(limit, grid, listed.offset())?;
            if is_external_row {
                apply_rhs_to_level_row(&mut rows, listed, obj.terms(), rhs_i64, *hold_level)?;
            } else {
                simplify_and_lower_integer_hold(
                    &mut cols,
                    &mut rows,
                    listed,
                    obj.terms(),
                    rhs_i64,
                    *hold_level,
                    &mut cols_tightened,
                )?;
            }
            continue;
        }

        if let Some(whole) = limit.as_i128() {
            let Some(rhs_i128) = whole.checked_sub(listed.offset()) else {
                return Err(holds::HoldError::Overflow);
            };
            let rhs_i64 = i64::try_from(rhs_i128).map_err(|_| holds::HoldError::Overflow)?;
            if is_external_row {
                apply_rhs_to_level_row(&mut rows, listed, obj.terms(), rhs_i64, *hold_level)?;
            } else {
                simplify_and_lower_integer_hold(
                    &mut cols,
                    &mut rows,
                    listed,
                    obj.terms(),
                    rhs_i64,
                    *hold_level,
                    &mut cols_tightened,
                )?;
            }
            continue;
        }

        // Exact non-integral hold `c^T x + offset <= p / q` (`q > 1`) when no integer objective
        // lattice exists: absorb fixed columns first when valid, scale `(q * c)^T x <= p - q * eff_offset`,
        // verifying coefficient, RHS, and clipped row activity limits before simplifying.
        let big = limit.to_big_rational();
        let Some((fixed_sum, unfixed_terms)) = split_fixed_terms(&cols, obj.terms()) else {
            return Err(holds::HoldError::Overflow);
        };
        if unfixed_terms.is_empty() {
            let Some(eff_off) = listed.offset().checked_add(fixed_sum) else {
                return Err(holds::HoldError::Overflow);
            };
            if num_rational::BigRational::from_integer(BigInt::from(eff_off)) > big {
                return Err(holds::HoldError::Infeasible);
            }
            elide_level_row_if_attached(&mut rows, listed, *hold_level);
            continue;
        }
        let Some(eff_offset) = listed.offset().checked_add(fixed_sum) else {
            return Err(holds::HoldError::Overflow);
        };
        let cols_table = column::Columns::new(cols.clone());
        let Some((scaled_terms, scaled_rhs)) =
            scale_fractional_hold_row(&cols_table, &unfixed_terms, eff_offset, &big)
        else {
            return Err(holds::HoldError::Overflow);
        };
        let rem_rat = big - num_rational::BigRational::from_integer(BigInt::from(eff_offset));
        if !simplify_pre_scaled_hold(
            &mut cols,
            &mut rows,
            listed,
            PreScaledHoldSpec {
                unfixed_terms: &unfixed_terms,
                rem_rat: &rem_rat,
                scaled_terms,
                scaled_rhs,
                hold_level: *hold_level,
            },
            &mut cols_tightened,
        )? {
            continue;
        }
    }

    let mut result = rebuild_with(&working_prob, cols, rows)?;
    if let Some(clk) = prop_clock
        && cols_tightened
    {
        result = run_activity_sweep(&result, clk)?;
        result = re_elide_level_rows(&result)?;
    }

    Ok(result)
}

fn compute_grid_rhs_i64(
    limit: &number::Rational,
    grid: i128,
    offset: i128,
) -> Result<i64, holds::HoldError> {
    if let Some(whole) = limit.as_i128()
        && whole % grid == 0
    {
        let Some(rhs_i128) = whole.checked_sub(offset) else {
            return Err(holds::HoldError::Overflow);
        };
        return i64::try_from(rhs_i128).map_err(|_| holds::HoldError::Overflow);
    }

    let big = limit.to_big_rational();
    let grid_big = BigInt::from(grid);
    let grid_rat = num_rational::BigRational::from_integer(grid_big.clone());
    let tightened_big = (big / grid_rat).floor().to_integer() * grid_big;
    let rhs_big = tightened_big - BigInt::from(offset);
    let Some(rhs_i64) = rhs_big.to_i64() else {
        return Err(holds::HoldError::Overflow);
    };
    if !domain::Bounds::admits(i128::from(rhs_i64)) {
        return Err(holds::HoldError::Overflow);
    }

    Ok(rhs_i64)
}

fn apply_bound_tightening(
    col: &mut column::Column,
    side: domain::Side,
    val: i64,
) -> Result<bool, holds::HoldError> {
    if !domain::Bounds::admits(i128::from(val)) {
        return Err(holds::HoldError::Overflow);
    }
    let cur_lo = col.lower();
    let cur_hi = col.upper();
    let (next_lo, next_hi, changed) = match side {
        domain::Side::Lower => {
            let tighten = cur_lo.finite().is_none_or(|lo| val > lo);
            if !tighten {
                return Ok(false);
            }
            if cur_hi.finite().is_some_and(|hi| val > hi) {
                return Err(holds::HoldError::Infeasible);
            }
            (column::Side::Finite(val), cur_hi, true)
        }
        domain::Side::Upper => {
            let tighten = cur_hi.finite().is_none_or(|hi| val < hi);
            if !tighten {
                return Ok(false);
            }
            if cur_lo.finite().is_some_and(|lo| val < lo) {
                return Err(holds::HoldError::Infeasible);
            }
            (cur_lo, column::Side::Finite(val), true)
        }
    };
    if changed {
        *col = column::Column::sided(next_lo, next_hi, col.integrality())
            .map_err(|_| holds::HoldError::InvalidState)?;
    }

    Ok(changed)
}

fn run_activity_sweep(
    problem: &problem::MipProblem,
    prop_clock: &mut clock::WorkClock,
) -> Result<problem::MipProblem, holds::HoldError> {
    let nnz: u64 = problem
        .rows()
        .iter()
        .map(|(_, r)| r.terms().len() as u64)
        .sum();
    let cap = nnz
        .saturating_mul(PROP_CAP_NNZ_FACTOR)
        .max(MIN_PROP_CAP_ENTRIES);
    let mut prop = activity::ActivityPropagator::new(problem);
    if prop.propagate(cap, prop_clock) == activity::PropagationVerdict::Empty {
        return Err(holds::HoldError::Infeasible);
    }

    let mut cols = Vec::with_capacity(problem.columns().len());
    let mut any_changed = false;
    for (col_id, col) in problem.columns().iter() {
        let Some((lo_ep, hi_ep)) = prop.bounds(col_id) else {
            cols.push(*col);
            continue;
        };
        let lo_side = endpoint_to_col_side(lo_ep);
        let hi_side = endpoint_to_col_side(hi_ep);
        if lo_side != col.lower() || hi_side != col.upper() {
            any_changed = true;
            let next_col = column::Column::sided(lo_side, hi_side, col.integrality())
                .map_err(|_| holds::HoldError::Infeasible)?;
            cols.push(next_col);
        } else {
            cols.push(*col);
        }
    }
    if !any_changed {
        return Ok(problem.clone());
    }

    let rows: Vec<row::Row> = problem.rows().iter().map(|(_, r)| r.clone()).collect();
    rebuild_with(problem, cols, rows)
}

const fn endpoint_to_col_side(ep: domain::Endpoint) -> column::Side {
    match ep {
        domain::Endpoint::Finite(v) => column::Side::Finite(v),
        domain::Endpoint::Free => column::Side::Free,
    }
}

fn split_fixed_terms(
    cols: &[column::Column],
    terms: &[(column::Id, i64)],
) -> Option<(i128, Vec<(column::Id, i64)>)> {
    let mut merged: BTreeMap<column::Id, i128> = BTreeMap::new();
    for &(col_id, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let slot = merged.entry(col_id).or_insert(0);
        *slot = slot.checked_add(i128::from(coeff))?;
    }

    let mut fixed_sum = 0_i128;
    let mut unfixed = Vec::new();
    for (col_id, coeff_128) in merged {
        if coeff_128 == 0 {
            continue;
        }
        let col = cols.get(col_id.slot())?;
        if let Some(b) = col.finite()
            && b.is_fixed()
        {
            let term = coeff_128.checked_mul(i128::from(b.lower()))?;
            fixed_sum = fixed_sum.checked_add(term)?;
        } else {
            let c64 = i64::try_from(coeff_128).ok()?;
            unfixed.push((col_id, c64));
        }
    }

    Some((fixed_sum, unfixed))
}

fn elide_level_row_if_attached(
    rows: &mut [row::Row],
    listed: &level::Level,
    hold_level: level::Id,
) {
    if let Some(row_id) = listed.row()
        && let Some(existing) = rows.get_mut(row_id.slot())
        && existing.origin() == row::Origin::Level(hold_level)
    {
        *existing = row::Row::at_most(Vec::new(), 0, row::Origin::Level(hold_level));
    }
}

struct SimplifiedLevelHold {
    level: level::Id,
    row_slot: Option<row::Id>,
    terms: Vec<(column::Id, i64)>,
    rem_lo: Option<i128>,
    rem_hi: i128,
}

fn simplify_and_lower_integer_hold(
    cols: &mut [column::Column],
    rows: &mut Vec<row::Row>,
    listed: &level::Level,
    obj_terms: &[(column::Id, i64)],
    rhs_i64: i64,
    hold_level: level::Id,
    cols_tightened: &mut bool,
) -> Result<(), holds::HoldError> {
    let Some((fixed_sum, unfixed_terms)) = split_fixed_terms(cols, obj_terms) else {
        return apply_rhs_to_level_row(rows, listed, obj_terms, rhs_i64, hold_level);
    };

    let Some(obj_rem_hi) = i128::from(rhs_i64).checked_sub(fixed_sum) else {
        return apply_rhs_to_level_row(rows, listed, obj_terms, rhs_i64, hold_level);
    };

    let mut target_row_slot = listed.row();
    let mut rem_lo = None;
    let mut rem_hi = obj_rem_hi;

    if let Some(row_id) = listed.row()
        && let Some(existing) = rows.get(row_id.slot())
        && existing.origin() == row::Origin::Level(hold_level)
    {
        if existing.terms().is_empty() {
            if !existing.range().contains(0) {
                return Err(holds::HoldError::Infeasible);
            }
        } else {
            let Some((ex_fixed, ex_unfixed)) = split_fixed_terms(cols, existing.terms()) else {
                return apply_rhs_to_level_row(rows, listed, obj_terms, rhs_i64, hold_level);
            };
            if ex_unfixed == unfixed_terms {
                let (ex_lo, ex_hi) = existing.bounds();
                if let Some(hi) = ex_hi {
                    let Some(ex_rem_hi) = i128::from(hi).checked_sub(ex_fixed) else {
                        return apply_rhs_to_level_row(
                            rows, listed, obj_terms, rhs_i64, hold_level,
                        );
                    };
                    rem_hi = rem_hi.min(ex_rem_hi);
                }
                if let Some(lo) = ex_lo {
                    let Some(ex_rem_lo) = i128::from(lo).checked_sub(ex_fixed) else {
                        return apply_rhs_to_level_row(
                            rows, listed, obj_terms, rhs_i64, hold_level,
                        );
                    };
                    if ex_rem_lo > rem_hi {
                        return Err(holds::HoldError::Infeasible);
                    }
                    rem_lo = Some(ex_rem_lo);
                }
            } else {
                // Keep any distinct existing level row intact and lower the hold cleanly.
                target_row_slot = None;
            }
        }
    }

    let spec = SimplifiedLevelHold {
        level: hold_level,
        row_slot: target_row_slot,
        terms: unfixed_terms,
        rem_lo,
        rem_hi,
    };

    simplify_upper_hold_terms(cols, rows, spec, cols_tightened)
}

struct PreScaledHoldSpec<'a> {
    unfixed_terms: &'a [(column::Id, i64)],
    rem_rat: &'a num_rational::BigRational,
    scaled_terms: Vec<(column::Id, i64)>,
    scaled_rhs: i64,
    hold_level: level::Id,
}

fn simplify_pre_scaled_hold(
    cols: &mut [column::Column],
    rows: &mut Vec<row::Row>,
    listed: &level::Level,
    spec: PreScaledHoldSpec<'_>,
    cols_tightened: &mut bool,
) -> Result<bool, holds::HoldError> {
    let PreScaledHoldSpec {
        unfixed_terms,
        rem_rat,
        scaled_terms,
        mut scaled_rhs,
        hold_level,
    } = spec;

    if let [single] = scaled_terms.as_slice() {
        let (col_id, coeff) = *single;
        let Some(col) = cols.get(col_id.slot()) else {
            return Err(holds::HoldError::InvalidState);
        };
        let rhs_128 = i128::from(scaled_rhs);
        let can_elide = col.integrality() == column::Integrality::Integer
            || (coeff != 0 && rhs_128 % i128::from(coeff) == 0);
        if can_elide
            && let Some(bound_val) = exact_single_term_bound(coeff, rhs_128)
            && domain::Bounds::admits(bound_val)
            && let Ok(bound_i64) = i64::try_from(bound_val)
            && let Some(slot) = cols.get_mut(col_id.slot())
        {
            let side = if coeff > 0 {
                domain::Side::Upper
            } else {
                domain::Side::Lower
            };
            if apply_bound_tightening(slot, side, bound_i64)? {
                *cols_tightened = true;
            }
            elide_level_row_if_attached(rows, listed, hold_level);
            return Ok(false);
        }
    }

    let (min_act, max_act) = unfixed_activity_range(cols, &scaled_terms);
    let rhs_128 = i128::from(scaled_rhs);
    if min_act.is_some_and(|mn| mn > rhs_128) {
        return Err(holds::HoldError::Infeasible);
    }
    if max_act.is_some_and(|mx| mx <= rhs_128) {
        elide_level_row_if_attached(rows, listed, hold_level);
        return Ok(false);
    }

    let mut replace_slot = None;
    if let Some(row_id) = listed.row()
        && let Some(existing) = rows.get(row_id.slot())
        && existing.origin() == row::Origin::Level(hold_level)
    {
        if existing.terms().is_empty() {
            if !existing.range().contains(0) {
                return Err(holds::HoldError::Infeasible);
            }
            replace_slot = Some(row_id.slot());
        } else if let Some((ex_fixed, ex_unfixed)) = split_fixed_terms(cols, existing.terms()) {
            let (ex_lo, ex_hi) = existing.bounds();
            if ex_lo.is_none()
                && let Some(hi) = ex_hi
                && let Some(ex_rem_hi) = i128::from(hi).checked_sub(ex_fixed)
            {
                if ex_unfixed == scaled_terms {
                    if let Ok(ex_hi_i64) = i64::try_from(ex_rem_hi) {
                        scaled_rhs = scaled_rhs.min(ex_hi_i64);
                        replace_slot = Some(row_id.slot());
                    }
                } else if ex_unfixed == unfixed_terms
                    && num_rational::BigRational::from_integer(BigInt::from(ex_rem_hi)) >= *rem_rat
                {
                    replace_slot = Some(row_id.slot());
                }
            }
        }
    }

    let new_row = row::Row::at_most(scaled_terms, scaled_rhs, row::Origin::Level(hold_level));
    if let Some(slot) = replace_slot
        && let Some(existing) = rows.get_mut(slot)
    {
        *existing = new_row;
    } else {
        rows.push(new_row);
    }

    Ok(true)
}

fn simplify_upper_hold_terms(
    cols: &mut [column::Column],
    rows: &mut Vec<row::Row>,
    spec: SimplifiedLevelHold,
    cols_tightened: &mut bool,
) -> Result<(), holds::HoldError> {
    if spec.terms.is_empty() {
        let lo_ok = spec.rem_lo.is_none_or(|rl| 0 >= rl);
        if !lo_ok || 0 > spec.rem_hi {
            return Err(holds::HoldError::Infeasible);
        }
        if let Some(row_id) = spec.row_slot
            && let Some(existing) = rows.get_mut(row_id.slot())
            && existing.origin() == row::Origin::Level(spec.level)
        {
            *existing = row::Row::at_most(Vec::new(), 0, row::Origin::Level(spec.level));
        }
        return Ok(());
    }

    if spec.rem_lo.is_none()
        && let [single] = spec.terms.as_slice()
    {
        let (col_id, coeff) = *single;
        let Some(col) = cols.get(col_id.slot()) else {
            return Err(holds::HoldError::InvalidState);
        };
        let can_elide = col.integrality() == column::Integrality::Integer
            || (coeff != 0 && spec.rem_hi % i128::from(coeff) == 0);
        if can_elide
            && let Some(bound_val) = exact_single_term_bound(coeff, spec.rem_hi)
            && domain::Bounds::admits(bound_val)
            && let Ok(bound_i64) = i64::try_from(bound_val)
            && let Some(slot) = cols.get_mut(col_id.slot())
        {
            let side = if coeff > 0 {
                domain::Side::Upper
            } else {
                domain::Side::Lower
            };
            if apply_bound_tightening(slot, side, bound_i64)? {
                *cols_tightened = true;
            }
            if let Some(row_id) = spec.row_slot
                && let Some(existing) = rows.get_mut(row_id.slot())
                && existing.origin() == row::Origin::Level(spec.level)
            {
                *existing = row::Row::at_most(Vec::new(), 0, row::Origin::Level(spec.level));
            }
            return Ok(());
        }
    }

    let (min_act, max_act) = unfixed_activity_range(cols, &spec.terms);
    if min_act.is_some_and(|mn| mn > spec.rem_hi)
        || spec
            .rem_lo
            .is_some_and(|rl| max_act.is_some_and(|mx| mx < rl))
    {
        return Err(holds::HoldError::Infeasible);
    }
    let lo_sat = spec
        .rem_lo
        .is_none_or(|rl| min_act.is_some_and(|mn| mn >= rl));
    let hi_sat = max_act.is_some_and(|mx| mx <= spec.rem_hi);
    if lo_sat && hi_sat {
        if let Some(row_id) = spec.row_slot
            && let Some(existing) = rows.get_mut(row_id.slot())
            && existing.origin() == row::Origin::Level(spec.level)
        {
            *existing = row::Row::at_most(Vec::new(), 0, row::Origin::Level(spec.level));
        }
        return Ok(());
    }

    let rem_hi_i64 = i64::try_from(spec.rem_hi).map_err(|_| holds::HoldError::Overflow)?;
    let updated_row = match spec.rem_lo {
        Some(rl) => {
            let rl_i64 = i64::try_from(rl).map_err(|_| holds::HoldError::Overflow)?;
            row::Row::between(
                spec.terms,
                rl_i64,
                rem_hi_i64,
                row::Origin::Level(spec.level),
            )
            .map_err(|_| holds::HoldError::Infeasible)?
        }
        None => row::Row::at_most(spec.terms, rem_hi_i64, row::Origin::Level(spec.level)),
    };

    if let Some(row_id) = spec.row_slot
        && let Some(existing) = rows.get_mut(row_id.slot())
        && existing.origin() == row::Origin::Level(spec.level)
    {
        *existing = updated_row;
    } else {
        rows.push(updated_row);
    }

    Ok(())
}

fn re_elide_level_rows(
    problem: &problem::MipProblem,
) -> Result<problem::MipProblem, holds::HoldError> {
    let mut cols: Vec<column::Column> = problem.columns().iter().map(|(_, c)| *c).collect();
    let mut rows: Vec<row::Row> = problem.rows().iter().map(|(_, r)| r.clone()).collect();
    let mut changed = false;

    for row in &mut rows {
        let row::Origin::Level(lvl_id) = row.origin() else {
            continue;
        };
        if row.terms().is_empty() {
            if !row.range().contains(0) {
                return Err(holds::HoldError::Infeasible);
            }
            continue;
        }
        let Some((fixed_sum, unfixed_terms)) = split_fixed_terms(&cols, row.terms()) else {
            continue;
        };
        let (r_lo, r_hi) = row.bounds();
        let Some(r_hi) = r_hi else {
            continue;
        };
        let Some(rem_hi) = i128::from(r_hi).checked_sub(fixed_sum) else {
            continue;
        };
        let rem_lo = match r_lo {
            Some(l) => match i128::from(l).checked_sub(fixed_sum) {
                Some(v) => Some(v),
                None => continue,
            },
            None => None,
        };
        if unfixed_terms.is_empty() {
            if 0 > rem_hi || rem_lo.is_some_and(|rl| 0 < rl) {
                return Err(holds::HoldError::Infeasible);
            }
            *row = row::Row::at_most(Vec::new(), 0, row::Origin::Level(lvl_id));
            changed = true;
            continue;
        }
        if rem_lo.is_none()
            && let [single] = unfixed_terms.as_slice()
        {
            let (col_id, coeff) = *single;
            let is_int = cols
                .get(col_id.slot())
                .is_some_and(|c| c.integrality() == column::Integrality::Integer);
            let exact_div = coeff != 0 && rem_hi % i128::from(coeff) == 0;
            if (is_int || exact_div)
                && let Some(bound_val) = exact_single_term_bound(coeff, rem_hi)
                && domain::Bounds::admits(bound_val)
                && let Ok(bound_i64) = i64::try_from(bound_val)
                && let Some(slot) = cols.get_mut(col_id.slot())
            {
                let side = if coeff > 0 {
                    domain::Side::Upper
                } else {
                    domain::Side::Lower
                };
                let _ = apply_bound_tightening(slot, side, bound_i64)?;
                *row = row::Row::at_most(Vec::new(), 0, row::Origin::Level(lvl_id));
                changed = true;
                continue;
            }
        }
        let (min_act, max_act) = unfixed_activity_range(&cols, &unfixed_terms);
        if min_act.is_some_and(|mn| mn > rem_hi)
            || rem_lo.is_some_and(|rl| max_act.is_some_and(|mx| mx < rl))
        {
            return Err(holds::HoldError::Infeasible);
        }
        let lo_sat = rem_lo.is_none_or(|rl| min_act.is_some_and(|mn| mn >= rl));
        let hi_sat = max_act.is_some_and(|mx| mx <= rem_hi);
        if lo_sat && hi_sat {
            *row = row::Row::at_most(Vec::new(), 0, row::Origin::Level(lvl_id));
            changed = true;
        }
    }

    if !changed {
        return Ok(problem.clone());
    }

    rebuild_with(problem, cols, rows)
}

const fn exact_single_term_bound(coeff: i64, rem_hi: i128) -> Option<i128> {
    let c128 = coeff as i128;
    if coeff > 0 {
        Some(rem_hi.div_euclid(c128))
    } else if coeff < 0 {
        let neg_c = -c128;
        let q = rem_hi.div_euclid(neg_c);
        q.checked_neg()
    } else {
        None
    }
}

fn unfixed_activity_range(
    cols: &[column::Column],
    terms: &[(column::Id, i64)],
) -> (Option<i128>, Option<i128>) {
    let mut act_min: Option<i128> = Some(0);
    let mut act_max: Option<i128> = Some(0);

    for &(col_id, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let Some(col) = cols.get(col_id.slot()) else {
            return (None, None);
        };
        let c128 = i128::from(coeff);
        let (lo_ep, hi_ep) = if coeff > 0 {
            (col.lower().finite(), col.upper().finite())
        } else {
            (col.upper().finite(), col.lower().finite())
        };
        act_min = match (act_min, lo_ep) {
            (Some(acc), Some(v)) => c128
                .checked_mul(i128::from(v))
                .and_then(|t| acc.checked_add(t)),
            _ => None,
        };
        act_max = match (act_max, hi_ep) {
            (Some(acc), Some(v)) => c128
                .checked_mul(i128::from(v))
                .and_then(|t| acc.checked_add(t)),
            _ => None,
        };
    }

    (act_min, act_max)
}

fn rebuild_with(
    base: &problem::MipProblem,
    cols: Vec<column::Column>,
    rows: Vec<row::Row>,
) -> Result<problem::MipProblem, holds::HoldError> {
    let num_cols = cols.len();
    let num_rows = rows.len();
    let mut next = problem::MipProblem::new(
        column::Columns::new(cols),
        row::Rows::new(rows),
        base.indicators().clone(),
        base.objectives().clone(),
        base.tie().clone(),
        base.priorities().clone(),
        base.annotations().clone(),
    );
    if !base.families().is_empty() {
        next = next
            .with_families(base.families().clone())
            .map_err(|_| holds::HoldError::InvalidState)?;
    }
    if !base.keys().is_empty() && base.keys().columns().len() == num_cols {
        let mut row_keys = base.keys().rows().to_vec();
        if row_keys.len() <= num_rows {
            row_keys.resize(num_rows, None);
            let mapped = key::Keys::new(base.keys().columns().to_vec(), row_keys);
            if mapped.fits(num_cols, num_rows)
                && let Ok(keyed) = next.clone().keyed(mapped)
            {
                next = keyed;
            }
        }
    }

    Ok(next)
}

fn scale_fractional_hold_row(
    columns: &column::Columns,
    terms: &[(column::Id, i64)],
    offset: i128,
    limit: &num_rational::BigRational,
) -> Option<(Vec<(column::Id, i64)>, i64)> {
    let mut coeff_gcd = 0_u128;
    for &(_, coeff) in terms {
        if coeff != 0 {
            coeff_gcd = integer::gcd_u128(coeff_gcd, u128::from(coeff.unsigned_abs()));
        }
    }
    if coeff_gcd == 0 {
        return None;
    }

    let g_i128 = i128::try_from(coeff_gcd).ok()?;
    let rem_rat = limit - num_rational::BigRational::from_integer(BigInt::from(offset));
    let all_int = terms.iter().all(|&(col, coeff)| {
        coeff == 0
            || columns
                .get(col)
                .is_some_and(|c| c.integrality() == column::Integrality::Integer)
    });

    if all_int {
        let div_rat = rem_rat / num_rational::BigRational::from_integer(BigInt::from(coeff_gcd));
        let rhs_128 = div_rat.floor().to_integer().to_i128()?;
        if !domain::Bounds::admits(rhs_128) {
            return None;
        }
        let scaled_rhs = i64::try_from(rhs_128).ok()?;
        let mut scaled_terms = Vec::with_capacity(terms.len());
        for &(col, coeff) in terms {
            if coeff == 0 {
                continue;
            }
            let reduced = i128::from(coeff) / g_i128;
            if !domain::Coefficient::admits(reduced) {
                return None;
            }
            let c64 = i64::try_from(reduced).ok()?;
            scaled_terms.push((col, c64));
        }
        if !clipped_activity_within_bound_limit(columns, &scaled_terms, scaled_rhs) {
            return None;
        }

        return Some((scaled_terms, scaled_rhs));
    }

    let q = rem_rat.denom().to_i128()?;
    let p_rem = rem_rat.numer();
    let rem_mod_g = (p_rem.abs() % BigInt::from(coeff_gcd)).to_u128()?;
    let common_d = integer::gcd_u128(coeff_gcd, rem_mod_g).max(1);
    let d_i128 = i128::try_from(common_d).ok()?;
    let rhs_128 = (p_rem / BigInt::from(common_d)).to_i128()?;
    if !domain::Bounds::admits(rhs_128) {
        return None;
    }
    let scaled_rhs = i64::try_from(rhs_128).ok()?;

    let mut scaled_terms = Vec::with_capacity(terms.len());
    for &(col, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let reduced = i128::from(coeff) / d_i128;
        let scaled = reduced.checked_mul(q)?;
        if !domain::Coefficient::admits(scaled) {
            return None;
        }
        let c64 = i64::try_from(scaled).ok()?;
        scaled_terms.push((col, c64));
    }

    if !clipped_activity_within_bound_limit(columns, &scaled_terms, scaled_rhs) {
        return None;
    }

    Some((scaled_terms, scaled_rhs))
}

fn clipped_activity_within_bound_limit(
    columns: &column::Columns,
    terms: &[(column::Id, i64)],
    upper_rhs: i64,
) -> bool {
    let mut act_lower: Option<i128> = Some(0);
    let mut act_upper: Option<i128> = Some(0);
    for &(col_id, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let Some(col) = columns.get(col_id) else {
            return false;
        };
        let coeff_128 = i128::from(coeff);
        let lo_term = match col.lower() {
            column::Side::Finite(l) => match coeff_128.checked_mul(i128::from(l)) {
                Some(v) => Some(v),
                None => return false,
            },
            column::Side::Free => None,
        };
        let hi_term = match col.upper() {
            column::Side::Finite(u) => match coeff_128.checked_mul(i128::from(u)) {
                Some(v) => Some(v),
                None => return false,
            },
            column::Side::Free => None,
        };
        let (min_contrib, max_contrib) = if coeff > 0 {
            (lo_term, hi_term)
        } else {
            (hi_term, lo_term)
        };
        act_lower = match (act_lower, min_contrib) {
            (Some(acc), Some(t)) => match acc.checked_add(t) {
                Some(sum) => Some(sum),
                None => return false,
            },
            _ => None,
        };
        act_upper = match (act_upper, max_contrib) {
            (Some(acc), Some(t)) => match acc.checked_add(t) {
                Some(sum) => Some(sum),
                None => return false,
            },
            _ => None,
        };
    }

    let rhs_128 = i128::from(upper_rhs);
    let clipped_upper = act_upper.map_or(rhs_128, |hi| hi.min(rhs_128));

    act_lower.is_none_or(domain::Bounds::admits) && domain::Bounds::admits(clipped_upper)
}

fn apply_rhs_to_level_row(
    rows: &mut Vec<row::Row>,
    listed: &level::Level,
    obj_terms: &[(column::Id, i64)],
    rhs_i64: i64,
    hold_level: level::Id,
) -> Result<(), holds::HoldError> {
    if let Some(row_id) = listed.row()
        && let Some(existing) = rows.get_mut(row_id.slot())
    {
        if existing.origin() == row::Origin::Level(hold_level) && existing.terms().is_empty() {
            if !existing.range().contains(0) {
                return Err(holds::HoldError::Infeasible);
            }
            *existing =
                row::Row::at_most(obj_terms.to_vec(), rhs_i64, row::Origin::Level(hold_level));
            return Ok(());
        }
        let (cur_lo, cur_hi) = existing.bounds();
        let new_hi = cur_hi.map_or(rhs_i64, |u| u.min(rhs_i64));
        let updated = match cur_lo {
            Some(lo) => {
                if lo > new_hi {
                    return Err(holds::HoldError::Infeasible);
                }
                row::Row::between(existing.terms().to_vec(), lo, new_hi, existing.origin())
                    .map_err(|_| holds::HoldError::Overflow)?
            }
            None => row::Row::at_most(existing.terms().to_vec(), new_hi, existing.origin()),
        };
        *existing = updated;
    } else {
        rows.push(row::Row::at_most(
            obj_terms.to_vec(),
            rhs_i64,
            row::Origin::Level(hold_level),
        ));
    }

    Ok(())
}

pub(super) fn apply_rule_rational(
    rule: level::Rule,
    val: &number::Rational,
    rescale: Option<&scale::ObjectiveRescale>,
) -> Result<number::Rational, holds::HoldError> {
    if let Some(obj_rescale) = rescale {
        return obj_rescale
            .hold_limit(rule, val)
            .map_err(|_| holds::HoldError::InvalidState);
    }
    if let Some((num, den)) = val.as_ratio_i128()
        && let Some(core_val) = value::Value::ratio(num, den)
        && let Ok(held_val) = rule.hold(core_val)
    {
        return Ok(value_to_rational(held_val));
    }
    match rule {
        level::Rule::Exact => Ok(val.clone()),
        level::Rule::Absolute { amount } if amount >= 0 => {
            Ok(val.clone() + number::Rational::from(amount))
        }
        level::Rule::AbsoluteRatio {
            numerator,
            denominator,
        } if numerator >= 0 && denominator > 0 => {
            let slack = number::Rational::new(numerator, denominator)
                .map_err(|_| holds::HoldError::InvalidState)?;

            Ok(val.clone() + slack)
        }
        level::Rule::Tolerance {
            numerator,
            denominator,
        } if denominator > 0 => {
            if numerator == 0 || val.is_zero() {
                return Ok(val.clone());
            }
            let big = val.to_big_rational();
            let abs_big = if big.is_negative() {
                -big.clone()
            } else {
                big.clone()
            };
            let ratio =
                num_rational::BigRational::new(BigInt::from(numerator), BigInt::from(denominator));
            Ok(number::Rational::from_big(big + abs_big * ratio))
        }
        _ => Err(holds::HoldError::InvalidState),
    }
}

pub(super) fn rational_to_core_value_ceil(r: &number::Rational) -> value::Value {
    if let Some((n, d)) = r.as_ratio_i128()
        && let Some(v) = value::Value::ratio(n, d)
    {
        return v;
    }
    let ceil_big = r.to_big_rational().ceil().to_integer();
    let clamped = ceil_big.to_i128().unwrap_or_else(|| {
        if ceil_big.is_negative() {
            i128::MIN
        } else {
            i128::MAX
        }
    });

    value::Value::from(clamped)
}

pub(super) fn value_to_rational(v: value::Value) -> number::Rational {
    if let Some(whole) = v.integral() {
        return number::Rational::from(whole);
    }
    let big =
        num_rational::BigRational::new(BigInt::from(v.numerator()), BigInt::from(v.denominator()));

    number::Rational::from_big(big)
}
