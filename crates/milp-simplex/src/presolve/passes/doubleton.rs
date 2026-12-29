//! Pass: exact doubleton equality substitution (`a*x + b*y = rhs`).
//!
//! Eliminates the lower-degree variable when exact divisibility holds for every incident row
//! and the objective, and strictly preserves unboxed LP variable bounds (never turning an
//! unbounded endpoint of the surviving variable into a finite bound unless the variable becomes
//! fixed).

use std::ops::ControlFlow;

use milp_core::clock::{CounterFamily, Ops};
use milp_core::domain::{Endpoint, Interval};
use milp_core::util::usize_to_u64;
use milp_exact::wide::Wide;

use crate::presolve::activity::{exact_div_i128_coeff, wide_to_coeff};
use crate::presolve::ops::RecoveryOp;
use crate::presolve::state::PresolveState;
use crate::presolve::{PassStats, PresolvePass, PresolveTerminal};
use crate::types::{Coeff, Error, LpCol, LpRow, RunControl};

/// Substitutes degree-2 equality rows without creating artificial finite bounds.
#[derive(Clone, Copy, Debug, Default)]
pub(in crate::presolve) struct Doubleton;

impl PresolvePass for Doubleton {
    fn name(&self) -> &'static str {
        "doubleton"
    }

    fn run(
        &self,
        state: &mut PresolveState,
        control: &mut RunControl<'_>,
    ) -> Result<ControlFlow<PresolveTerminal, PassStats>, Error> {
        let mut tallies = PassStats::default();
        let row_count = state.orig_row_count();
        if row_count == 0 {
            return Ok(ControlFlow::Continue(tallies));
        }
        let start = state.pass_cursor(0) % row_count;
        let mut row_buf = Vec::new();
        for off in 0..row_count {
            let idx = (start + off) % row_count;
            if let Some(stop) = control.check_stop() {
                state.set_pass_cursor(0, idx);
                return Ok(ControlFlow::Break(PresolveTerminal::Stopped(stop)));
            }
            let row = LpRow::new(crate::types::checked_u32(
                idx,
                milp_core::index::TableKind::Rows,
            )?);
            if !state.is_row_active(row) || state.row_degree(row)? != 2 {
                continue;
            }
            let row_iv = state.row_bounds(row)?;
            let (Endpoint::Finite(lo), Endpoint::Finite(hi)) = (*row_iv.lower(), *row_iv.upper())
            else {
                continue;
            };
            if lo != hi {
                continue;
            }
            state.fill_row_entries(row, &mut row_buf)?;
            let &[(c1, a1), (c2, a2)] = row_buf.as_slice() else {
                continue;
            };
            let d1 = state.col_degree(c1)?;
            let d2 = state.col_degree(c2)?;
            if let Err(Error::LimitReached(stop)) = control.charge_ops_or_stop(
                CounterFamily::Scan,
                Ops::new(usize_to_u64(d1.saturating_add(d2).max(2))),
            ) {
                state.set_pass_cursor(0, idx);
                return Ok(ControlFlow::Break(PresolveTerminal::Stopped(stop)));
            }
            let order = if (d1, c1) <= (d2, c2) {
                [(c1, a1, c2, a2), (c2, a2, c1, a1)]
            } else {
                [(c2, a2, c1, a1), (c1, a1, c2, a2)]
            };
            for (col_x, coeff_x, col_y, coeff_y) in order {
                let spec = DoubletonRow {
                    row,
                    rhs: lo,
                    col_x,
                    coeff_x,
                    col_y,
                    coeff_y,
                };
                match try_substitute(state, spec, &mut tallies, control) {
                    Ok(true) => break,
                    Ok(false) => {}
                    Err(Error::LimitReached(stop)) => {
                        state.set_pass_cursor(0, idx);
                        return Ok(ControlFlow::Break(PresolveTerminal::Stopped(stop)));
                    }
                    Err(err) => return Err(err),
                }
            }
        }
        state.set_pass_cursor(0, (start + 1) % row_count);
        Ok(ControlFlow::Continue(tallies))
    }
}

struct BoundTransfer {
    next_y: Interval<Coeff>,
    tightened_lo: Option<Coeff>,
    tightened_hi: Option<Coeff>,
}

/// Transfers `x`'s finite bounds onto `y` via `y = (rhs - coeff_x * x) / coeff_y`, returning
/// `None` if an exact integer representation fails, the interval inverts, or an unbounded side
/// of `y` would become finite without fixing `y`.
fn transfer_bounds(
    iv_x: Interval<Coeff>,
    iv_y: Interval<Coeff>,
    coeff_x: Coeff,
    coeff_y: Coeff,
    rhs: Coeff,
) -> Option<BoundTransfer> {
    let map_end = |ep: Endpoint<Coeff>| -> Option<Option<Coeff>> {
        let Endpoint::Finite(vx) = ep else {
            return Some(None);
        };
        let num = i128::from(rhs.get()) - i128::from(coeff_x.get()) * i128::from(vx.get());
        exact_div_i128_coeff(num, coeff_y).map(Some)
    };
    let same_sign = (coeff_x.get() > 0) == (coeff_y.get() > 0);
    // y = (rhs - cx * x) / cy is decreasing in x when same_sign, increasing otherwise.
    let (ind_lo, ind_hi) = if same_sign {
        (map_end(*iv_x.upper())?, map_end(*iv_x.lower())?)
    } else {
        (map_end(*iv_x.lower())?, map_end(*iv_x.upper())?)
    };

    let mut next_lo = *iv_y.lower();
    let mut tightened_lo = None;
    let mut created_lo = false;
    if let Some(cand_lo) = ind_lo {
        match *iv_y.lower() {
            Endpoint::Unbounded => {
                next_lo = Endpoint::Finite(cand_lo);
                tightened_lo = Some(cand_lo);
                created_lo = true;
            }
            Endpoint::Finite(cur) if cand_lo > cur => {
                next_lo = Endpoint::Finite(cand_lo);
                tightened_lo = Some(cand_lo);
            }
            Endpoint::Finite(_) => {}
        }
    }

    let mut next_hi = *iv_y.upper();
    let mut tightened_hi = None;
    let mut created_hi = false;
    if let Some(cand_hi) = ind_hi {
        match *iv_y.upper() {
            Endpoint::Unbounded => {
                next_hi = Endpoint::Finite(cand_hi);
                tightened_hi = Some(cand_hi);
                created_hi = true;
            }
            Endpoint::Finite(cur) if cand_hi < cur => {
                next_hi = Endpoint::Finite(cand_hi);
                tightened_hi = Some(cand_hi);
            }
            Endpoint::Finite(_) => {}
        }
    }

    let next_y = Interval::new(next_lo, next_hi).ok()?;
    let is_fixed = next_y.lower() == next_y.upper();
    if (created_lo || created_hi) && !is_fixed {
        return None;
    }
    Some(BoundTransfer {
        next_y,
        tightened_lo,
        tightened_hi,
    })
}

#[derive(Clone, Copy)]
struct DoubletonRow {
    row: LpRow,
    rhs: Coeff,
    col_x: LpCol,
    coeff_x: Coeff,
    col_y: LpCol,
    coeff_y: Coeff,
}

fn try_substitute(
    state: &mut PresolveState,
    spec: DoubletonRow,
    tallies: &mut PassStats,
    control: &mut RunControl<'_>,
) -> Result<bool, Error> {
    let DoubletonRow {
        row,
        rhs,
        col_x,
        coeff_x,
        col_y,
        coeff_y,
    } = spec;
    let iv_x = state.var_bounds(col_x)?;
    let iv_y = state.var_bounds(col_y)?;
    let Some(transfer) = transfer_bounds(iv_x, iv_y, coeff_x, coeff_y, rhs) else {
        return Ok(false);
    };
    let min_obj_x = state.min_obj(col_x)?;
    let min_obj_y = state.min_obj(col_y)?;
    let Some(mult_c) = exact_div_i128_coeff(i128::from(min_obj_x.get()), coeff_x) else {
        return Ok(false);
    };
    let obj_shift = Wide::from_i128(i128::from(mult_c.get()) * i128::from(rhs.get()));
    let next_obj_y_w = Wide::from_i64(min_obj_y.get()).checked_sub(&Wide::from_i128(
        i128::from(mult_c.get()) * i128::from(coeff_y.get()),
    ));
    let Some(next_obj_y) = next_obj_y_w.and_then(wide_to_coeff) else {
        return Ok(false);
    };

    let x_other_entries: Vec<(LpRow, Coeff)> = state
        .active_col_entries(col_x)?
        .into_iter()
        .filter(|&(r, _)| r != row)
        .collect();
    let y_other_entries: Vec<(LpRow, Coeff)> = state
        .active_col_entries(col_y)?
        .into_iter()
        .filter(|&(r, _)| r != row)
        .collect();

    let mut row_updates = Vec::with_capacity(x_other_entries.len());
    for &(other_row, d_ix) in &x_other_entries {
        if let Some(stop) = control.check_stop() {
            return Err(Error::LimitReached(stop));
        }
        let Some(mult_r) = exact_div_i128_coeff(i128::from(d_ix.get()), coeff_x) else {
            return Ok(false);
        };
        let shift = i128::from(mult_r.get()) * i128::from(rhs.get());
        let Some(next_iv) = state.can_shift_row(other_row, shift)? else {
            return Ok(false);
        };
        let mut entries = state.active_row_entries(other_row)?;
        control.charge_ops_or_stop(
            CounterFamily::Propagation,
            Ops::new(usize_to_u64(entries.len().max(1))),
        )?;
        let delta_y = Wide::from_i128(i128::from(mult_r.get()) * i128::from(coeff_y.get()));
        let mut found_y = false;
        entries.retain(|&(c, _)| c != col_x);
        for (c, v) in &mut entries {
            if *c == col_y {
                let Some(nv) = Wide::from_i64(v.get())
                    .checked_sub(&delta_y)
                    .and_then(wide_to_coeff)
                else {
                    return Ok(false);
                };
                *v = nv;
                found_y = true;
                break;
            }
        }
        if !found_y {
            let Some(nv) = Wide::ZERO.checked_sub(&delta_y).and_then(wide_to_coeff) else {
                return Ok(false);
            };
            if !nv.is_zero() {
                entries.push((col_y, nv));
            }
        }
        row_updates.push((other_row, next_iv, entries));
    }

    if !state.add_obj_offset(obj_shift) {
        return Ok(false);
    }
    state.deactivate_row(row)?;
    state.deactivate_col(col_x)?;
    state.set_min_obj(col_y, next_obj_y)?;
    if transfer.next_y != iv_y {
        state.set_var_bounds(col_y, transfer.next_y)?;
        if transfer.tightened_lo.is_some() {
            tallies.bounds_tightened = tallies.bounds_tightened.saturating_add(1);
        }
        if transfer.tightened_hi.is_some() {
            tallies.bounds_tightened = tallies.bounds_tightened.saturating_add(1);
        }
    }
    for (other_row, next_iv, entries) in row_updates {
        tallies.coeffs_changed = tallies.coeffs_changed.saturating_add(entries.len());
        state.replace_row(other_row, next_iv, entries)?;
    }
    state.record_op(RecoveryOp::Doubleton {
        row,
        col_x,
        col_y,
        coeff_x,
        coeff_y,
        rhs,
        min_obj_x,
        min_obj_y,
        x_other_entries,
        y_other_entries,
        tightened_lo: transfer.tightened_lo,
        tightened_hi: transfer.tightened_hi,
    });
    tallies.rows_removed = tallies.rows_removed.saturating_add(1);
    tallies.cols_removed = tallies.cols_removed.saturating_add(1);
    Ok(true)
}
