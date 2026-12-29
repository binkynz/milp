//! Pass 3: empty columns (including fixed columns) and free equality singleton columns.

use std::ops::ControlFlow;

use milp_core::clock::{CounterFamily, Ops};
use milp_core::domain::Endpoint;
use milp_core::util::usize_to_u64;
use milp_exact::wide::Wide;

use crate::presolve::activity::{exact_div_i128_coeff, wide_to_coeff};
use crate::presolve::ops::RecoveryOp;
use crate::presolve::state::PresolveState;
use crate::presolve::{PassStats, PresolvePass, PresolveTerminal};
use crate::types::{Coeff, Error, LpCol, LpRow, RunControl};

/// Eliminates fixed/empty columns and free singleton columns in equality rows.
#[derive(Clone, Copy, Debug, Default)]
pub(in crate::presolve) struct SingletonCol;

impl PresolvePass for SingletonCol {
    fn name(&self) -> &'static str {
        "singleton_col"
    }

    fn run(
        &self,
        state: &mut PresolveState,
        control: &mut RunControl<'_>,
    ) -> Result<ControlFlow<PresolveTerminal, PassStats>, Error> {
        let mut tallies = PassStats::default();
        let var_count = state.orig_var_count();
        for idx in 0..var_count {
            if let Some(stop) = control.check_stop() {
                return Ok(ControlFlow::Break(PresolveTerminal::Stopped(stop)));
            }
            let col = LpCol::new(crate::types::checked_u32(
                idx,
                milp_core::index::TableKind::Columns,
            )?);
            if !state.is_col_active(col) {
                continue;
            }
            let iv = state.var_bounds(col)?;
            // Always eliminate already-fixed active variables first.
            if let (Endpoint::Finite(lo), Endpoint::Finite(hi)) = (*iv.lower(), *iv.upper())
                && lo == hi
            {
                let _ = control.record(CounterFamily::Propagation, Ops::new(usize_to_u64(1)));
                if state.try_fix_col(col, lo)? {
                    tallies.cols_removed = tallies.cols_removed.saturating_add(1);
                }
                continue;
            }
            let deg = state.col_degree(col)?;
            if deg == 0 {
                let _ = control.record(CounterFamily::Propagation, Ops::new(usize_to_u64(1)));
                handle_empty_col(state, col, &mut tallies)?;
            } else if deg == 1 {
                let _ = control.record(CounterFamily::Propagation, Ops::new(usize_to_u64(deg)));
                try_eliminate_free_singleton_col(state, col, &mut tallies)?;
            }
        }
        Ok(ControlFlow::Continue(tallies))
    }
}

fn handle_empty_col(
    state: &mut PresolveState,
    col: LpCol,
    tallies: &mut PassStats,
) -> Result<(), Error> {
    let c = state.min_obj(col)?.get();
    let iv = state.var_bounds(col)?;
    let target = match c.cmp(&0) {
        std::cmp::Ordering::Greater => iv.lower().as_finite().copied(),
        std::cmp::Ordering::Less => iv.upper().as_finite().copied(),
        std::cmp::Ordering::Equal => iv
            .lower()
            .as_finite()
            .or_else(|| iv.upper().as_finite())
            .copied()
            .or(Some(Coeff::ZERO)),
    };
    if let Some(val) = target
        && state.try_fix_col(col, val)?
    {
        tallies.cols_removed = tallies.cols_removed.saturating_add(1);
    }
    Ok(())
}

/// Eliminates a free singleton column in an equality row when objective updates stay exact.
pub(super) fn try_eliminate_free_singleton_col(
    state: &mut PresolveState,
    col: LpCol,
    tallies: &mut PassStats,
) -> Result<bool, Error> {
    let col_iv = state.var_bounds(col)?;
    if col_iv.lower().is_finite() || col_iv.upper().is_finite() {
        return Ok(false);
    }
    let entries = state.active_col_entries(col)?;
    let &[(row, coeff)] = entries.as_slice() else {
        return Ok(false);
    };
    try_elim_col_in_eq_row(state, col, row, coeff, tallies)
}

/// Shared exact singleton elimination helper reused by [`super::implied_free`].
pub(super) fn try_elim_col_in_eq_row(
    state: &mut PresolveState,
    col: LpCol,
    row: LpRow,
    coeff: Coeff,
    tallies: &mut PassStats,
) -> Result<bool, Error> {
    let row_iv = state.row_bounds(row)?;
    let (Endpoint::Finite(lo), Endpoint::Finite(hi)) = (*row_iv.lower(), *row_iv.upper()) else {
        return Ok(false);
    };
    if lo != hi {
        return Ok(false);
    }
    let rhs = lo;
    let min_obj_col = state.min_obj(col)?;
    let row_entries: Vec<(LpCol, Coeff)> = state
        .active_row_entries(row)?
        .into_iter()
        .filter(|&(c, _)| c != col)
        .collect();

    // Require exact integer objective multiplier m = min_obj_col / coeff (or min_obj_col == 0).
    let mut new_costs: Vec<(LpCol, Coeff)> = Vec::new();
    let mut obj_shift = Wide::ZERO;
    if !min_obj_col.is_zero() {
        let Some(mult) = exact_div_i128_coeff(i128::from(min_obj_col.get()), coeff) else {
            return Ok(false);
        };
        obj_shift = Wide::from_i128(i128::from(mult.get()) * i128::from(rhs.get()));
        new_costs.reserve(row_entries.len());
        for &(other, a_k) in &row_entries {
            let delta = Wide::from_i128(i128::from(mult.get()) * i128::from(a_k.get()));
            let cur = Wide::from_i64(state.min_obj(other)?.get());
            let Some(next) = cur.checked_sub(&delta).and_then(wide_to_coeff) else {
                return Ok(false);
            };
            new_costs.push((other, next));
        }
    }
    if !state.add_obj_offset(obj_shift) {
        return Ok(false);
    }
    for (other, next_c) in new_costs {
        state.set_min_obj(other, next_c)?;
        tallies.coeffs_changed = tallies.coeffs_changed.saturating_add(1);
    }
    state.deactivate_row(row)?;
    state.deactivate_col(col)?;
    state.record_op(RecoveryOp::SubstituteFreeCol {
        col,
        row,
        coeff,
        rhs,
        min_obj_col,
        row_entries,
        col_other_entries: Vec::new(),
    });
    tallies.rows_removed = tallies.rows_removed.saturating_add(1);
    tallies.cols_removed = tallies.cols_removed.saturating_add(1);
    Ok(true)
}
