//! Pass 2: infeasibility, redundancy, forcing rows, and exact activity-based bound tightening
//! powered solely by the incremental `crate::presolve::activity::RowBoundsCache`.

use std::cmp::Ordering;
use std::ops::ControlFlow;

use milp_core::clock::{CounterFamily, Ops};
use milp_core::domain::{BoundSide, Endpoint, Interval};
use milp_core::util::usize_to_u64;
use milp_exact::wide::Wide;

use crate::presolve::activity::{RowActivity, cmp_wide_coeff, exact_div_coeff};
use crate::presolve::ops::{ForcedVar, RecoveryOp};
use crate::presolve::state::PresolveState;
use crate::presolve::{PassStats, PresolvePass, PresolveTerminal};
use crate::types::{Coeff, Error, LpCol, LpRow, RunControl};

const MAX_TIGHTEN_ROW_LEN: usize = 32;

/// Detects infeasible, redundant, and forcing rows plus exact bound tightenings.
#[derive(Clone, Copy, Debug, Default)]
pub(in crate::presolve) struct ForcingRow;

impl PresolvePass for ForcingRow {
    fn name(&self) -> &'static str {
        "forcing_row"
    }

    fn run(
        &self,
        state: &mut PresolveState,
        control: &mut RunControl<'_>,
    ) -> Result<ControlFlow<PresolveTerminal, PassStats>, Error> {
        let mut tallies = PassStats::default();
        let row_count = state.orig_row_count();
        for idx in 0..row_count {
            if let Some(stop) = control.check_stop() {
                return Ok(ControlFlow::Break(PresolveTerminal::Stopped(stop)));
            }
            let row = LpRow::new(u32::try_from(idx).map_err(|_| Error::DimensionMismatch)?);
            if !state.is_row_active(row) {
                continue;
            }
            let Some(act) = state.activity(row) else {
                continue;
            };
            let _ = control.record(CounterFamily::Propagation, Ops::new(usize_to_u64(1)));
            let row_iv = state.row_bounds(row)?;
            if let Some(term) = check_infeasible(row, row_iv, act) {
                return Ok(ControlFlow::Break(term));
            }
            if is_redundant(row_iv, act) {
                state.deactivate_row(row)?;
                state.record_op(RecoveryOp::DropRedundantRow { row });
                tallies.rows_removed = tallies.rows_removed.saturating_add(1);
                continue;
            }
            if let Some(binding_side) = detect_forcing(row_iv, act)
                && try_apply_forcing_row(state, row, binding_side, &mut tallies)?
            {
                continue;
            }
            let deg = state.row_degree(row)?;
            if (2..=MAX_TIGHTEN_ROW_LEN).contains(&deg) {
                tighten_row_vars(state, row, row_iv, &mut tallies)?;
            }
        }
        Ok(ControlFlow::Continue(tallies))
    }
}

fn check_infeasible(
    row: LpRow,
    row_iv: Interval<Coeff>,
    act: RowActivity,
) -> Option<PresolveTerminal> {
    if act.lo_inf == 0
        && let Endpoint::Finite(hi) = *row_iv.upper()
        && cmp_wide_coeff(act.lo, hi) == Ordering::Greater
    {
        return Some(PresolveTerminal::Infeasible(vec![(row, -1)]));
    }
    if act.hi_inf == 0
        && let Endpoint::Finite(lo) = *row_iv.lower()
        && cmp_wide_coeff(act.hi, lo) == Ordering::Less
    {
        return Some(PresolveTerminal::Infeasible(vec![(row, 1)]));
    }
    None
}

fn is_redundant(row_iv: Interval<Coeff>, act: RowActivity) -> bool {
    let lo_ok = match *row_iv.lower() {
        Endpoint::Unbounded => true,
        Endpoint::Finite(lo) => act.lo_inf == 0 && cmp_wide_coeff(act.lo, lo) != Ordering::Less,
    };
    let hi_ok = match *row_iv.upper() {
        Endpoint::Unbounded => true,
        Endpoint::Finite(hi) => act.hi_inf == 0 && cmp_wide_coeff(act.hi, hi) != Ordering::Greater,
    };
    lo_ok && hi_ok
}

fn detect_forcing(row_iv: Interval<Coeff>, act: RowActivity) -> Option<BoundSide> {
    if act.lo_inf == 0
        && let Endpoint::Finite(hi) = *row_iv.upper()
        && cmp_wide_coeff(act.lo, hi) == Ordering::Equal
    {
        return Some(BoundSide::Upper);
    }
    if act.hi_inf == 0
        && let Endpoint::Finite(lo) = *row_iv.lower()
        && cmp_wide_coeff(act.hi, lo) == Ordering::Equal
    {
        return Some(BoundSide::Lower);
    }
    None
}

fn try_apply_forcing_row(
    state: &mut PresolveState,
    row: LpRow,
    binding_side: BoundSide,
    tallies: &mut PassStats,
) -> Result<bool, Error> {
    let entries = state.active_row_entries(row)?;
    let mut plan: Vec<(LpCol, Coeff, bool)> = Vec::with_capacity(entries.len());
    for &(col, coeff) in &entries {
        let iv = state.var_bounds(col)?;
        let use_lower = matches!(
            (binding_side, coeff.get() > 0),
            (BoundSide::Upper, true) | (BoundSide::Lower, false)
        );
        let target = if use_lower {
            iv.lower().as_finite().copied()
        } else {
            iv.upper().as_finite().copied()
        };
        let Some(val) = target else {
            return Ok(false);
        };
        let was_free = iv.lower() != iv.upper();
        plan.push((col, val, was_free));
    }

    // Pre-validate all shifts on every other incident row so state never partially mutates.
    let mut pending_shifts: Vec<(LpRow, i128)> = Vec::new();
    let mut forced_vars = Vec::with_capacity(plan.len());
    for &(col, val, was_free) in &plan {
        let other_entries: Vec<(LpRow, Coeff)> = state
            .active_col_entries(col)?
            .into_iter()
            .filter(|&(r, _)| r != row)
            .collect();
        for &(other_row, a) in &other_entries {
            let delta = i128::from(a.get()) * i128::from(val.get());
            if let Some(pos) = pending_shifts.iter().position(|&(r, _)| r == other_row) {
                if let Some((_, sum)) = pending_shifts.get_mut(pos) {
                    let Some(next) = sum.checked_add(delta) else {
                        return Ok(false);
                    };
                    *sum = next;
                }
            } else {
                pending_shifts.push((other_row, delta));
            }
        }
        forced_vars.push(ForcedVar {
            col,
            value: val,
            min_obj: state.min_obj(col)?,
            was_free_to_move: was_free,
            other_entries,
        });
    }

    let mut validated_bounds = Vec::with_capacity(pending_shifts.len());
    for &(other_row, total_shift) in &pending_shifts {
        let Some(next_iv) = state.can_shift_row(other_row, total_shift)? else {
            return Ok(false);
        };
        validated_bounds.push((other_row, next_iv));
    }

    // Check objective offset accumulation.
    let mut obj_shift = Wide::ZERO;
    for fv in &forced_vars {
        let term = Wide::from_i128(i128::from(fv.min_obj.get()) * i128::from(fv.value.get()));
        let Some(next) = obj_shift.checked_add(&term) else {
            return Ok(false);
        };
        obj_shift = next;
    }
    if !state.add_obj_offset(obj_shift) {
        return Ok(false);
    }

    // Commit atomically: drop forcing row, shift other rows, deactivate forced variables.
    state.deactivate_row(row)?;
    for (other_row, next_iv) in validated_bounds {
        let entries_other = state.active_row_entries(other_row)?;
        state.replace_row(other_row, next_iv, entries_other)?;
    }
    for fv in &forced_vars {
        state.deactivate_col(fv.col)?;
        let fixed = Interval::new(Endpoint::Finite(fv.value), Endpoint::Finite(fv.value))
            .map_err(|_| Error::InvalidBound("fixed forcing interval"))?;
        state.set_var_bounds(fv.col, fixed)?;
    }
    tallies.rows_removed = tallies.rows_removed.saturating_add(1);
    tallies.cols_removed = tallies.cols_removed.saturating_add(forced_vars.len());
    state.record_op(RecoveryOp::ForcingRow {
        row,
        binding_side,
        row_entries: entries,
        forced_vars,
    });
    Ok(true)
}

fn tighten_row_vars(
    state: &mut PresolveState,
    row: LpRow,
    row_iv: Interval<Coeff>,
    tallies: &mut PassStats,
) -> Result<(), Error> {
    let entries = state.active_row_entries(row)?;
    for &(col, coeff) in &entries {
        let col_iv = state.var_bounds(col)?;
        let Some(excl) = state.activity_excluding(row, coeff, col_iv) else {
            continue;
        };
        // Implied from row_lo: a * x >= row_lo - excl.hi (when excl.hi_inf == 0).
        if excl.hi_inf == 0
            && let Endpoint::Finite(lo) = *row_iv.lower()
            && let Some(rhs) = Wide::from_i64(lo.get()).checked_sub(&excl.hi)
            && let Some(bound) = exact_div_coeff(rhs, coeff)
        {
            let side = if coeff.get() > 0 {
                BoundSide::Lower
            } else {
                BoundSide::Upper
            };
            apply_tightening(
                state,
                TightenSpec {
                    row,
                    col,
                    coeff,
                    side,
                    bound,
                },
                tallies,
            )?;
        }
        // Implied from row_hi: a * x <= row_hi - excl.lo (when excl.lo_inf == 0).
        let col_iv = state.var_bounds(col)?;
        let Some(excl) = state.activity_excluding(row, coeff, col_iv) else {
            continue;
        };
        if excl.lo_inf == 0
            && let Endpoint::Finite(hi) = *row_iv.upper()
            && let Some(rhs) = Wide::from_i64(hi.get()).checked_sub(&excl.lo)
            && let Some(bound) = exact_div_coeff(rhs, coeff)
        {
            let side = if coeff.get() > 0 {
                BoundSide::Upper
            } else {
                BoundSide::Lower
            };
            apply_tightening(
                state,
                TightenSpec {
                    row,
                    col,
                    coeff,
                    side,
                    bound,
                },
                tallies,
            )?;
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct TightenSpec {
    row: LpRow,
    col: LpCol,
    coeff: Coeff,
    side: BoundSide,
    bound: Coeff,
}

fn apply_tightening(
    state: &mut PresolveState,
    spec: TightenSpec,
    tallies: &mut PassStats,
) -> Result<(), Error> {
    let old = state.var_bounds(spec.col)?;
    let Some((next, true)) = PresolveState::tighten_interval_side(old, spec.side, spec.bound)
    else {
        return Ok(());
    };
    let min_obj = state.min_obj(spec.col)?;
    let other_entries: Vec<_> = state
        .active_col_entries(spec.col)?
        .into_iter()
        .filter(|&(r, _)| r != spec.row)
        .collect();
    state.set_var_bounds(spec.col, next)?;
    state.record_op(RecoveryOp::TightenByRow {
        row: spec.row,
        col: spec.col,
        coeff: spec.coeff,
        side: spec.side,
        new_bound: spec.bound,
        min_obj,
        other_entries,
    });
    tallies.bounds_tightened = tallies.bounds_tightened.saturating_add(1);
    Ok(())
}
