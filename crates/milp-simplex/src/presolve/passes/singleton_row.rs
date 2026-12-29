//! Pass 1: empty rows and singleton rows (`a * x_j in [l_r, u_r]`).

use std::ops::ControlFlow;

use milp_core::clock::{CounterFamily, Ops};
use milp_core::domain::{BoundSide, Endpoint, Interval};
use milp_core::util::usize_to_u64;
use milp_exact::wide::Wide;

use crate::presolve::activity::exact_div_i128_coeff;
use crate::presolve::ops::RecoveryOp;
use crate::presolve::state::PresolveState;
use crate::presolve::{PassStats, PresolvePass, PresolveTerminal};
use crate::types::{Coeff, Error, LpRow, RunControl};

/// Eliminates empty rows and exact-divisible singleton rows.
#[derive(Clone, Copy, Debug, Default)]
pub(in crate::presolve) struct SingletonRow;

impl PresolvePass for SingletonRow {
    fn name(&self) -> &'static str {
        "singleton_row"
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
            let row = LpRow::new(crate::types::checked_u32(
                idx,
                milp_core::index::TableKind::Rows,
            )?);
            if !state.is_row_active(row) {
                continue;
            }
            let deg = state.row_degree(row)?;
            if deg > 1 {
                continue;
            }
            let _ = control.record(
                CounterFamily::Propagation,
                Ops::new(usize_to_u64(deg.max(1))),
            );
            if deg == 0 {
                if let Some(term) = handle_empty_row(state, row, &mut tallies)? {
                    return Ok(ControlFlow::Break(term));
                }
            } else if let Some(term) = handle_singleton_row(state, row, &mut tallies)? {
                return Ok(ControlFlow::Break(term));
            }
        }
        Ok(ControlFlow::Continue(tallies))
    }
}

fn handle_empty_row(
    state: &mut PresolveState,
    row: LpRow,
    tallies: &mut PassStats,
) -> Result<Option<PresolveTerminal>, Error> {
    let iv = state.row_bounds(row)?;
    if matches!(*iv.lower(), Endpoint::Finite(lo) if lo.get() > 0) {
        return Ok(Some(PresolveTerminal::Infeasible(vec![(row, 1)])));
    }
    if matches!(*iv.upper(), Endpoint::Finite(hi) if hi.get() < 0) {
        return Ok(Some(PresolveTerminal::Infeasible(vec![(row, -1)])));
    }
    state.deactivate_row(row)?;
    state.record_op(RecoveryOp::DropRedundantRow { row });
    tallies.rows_removed = tallies.rows_removed.saturating_add(1);
    Ok(None)
}

fn handle_singleton_row(
    state: &mut PresolveState,
    row: LpRow,
    tallies: &mut PassStats,
) -> Result<Option<PresolveTerminal>, Error> {
    let entries = state.active_row_entries(row)?;
    let &[(col, coeff)] = entries.as_slice() else {
        return Ok(None);
    };
    let row_iv = state.row_bounds(row)?;
    let col_iv = state.var_bounds(col)?;

    // Check exact infeasibility without dividing (handles non-integer conflicts cleanly).
    if let Some(act) = state.activity(row) {
        if act.lo_inf == 0
            && let Endpoint::Finite(hi) = *row_iv.upper()
            && act.lo > Wide::from_i64(hi.get())
        {
            return Ok(Some(PresolveTerminal::Infeasible(vec![(row, -1)])));
        }
        if act.hi_inf == 0
            && let Endpoint::Finite(lo) = *row_iv.lower()
            && act.hi < Wide::from_i64(lo.get())
        {
            return Ok(Some(PresolveTerminal::Infeasible(vec![(row, 1)])));
        }
    }

    // Only drop the row when every finite implied bound is an exact Coeff integer.
    let (imp_lo, imp_hi) = if coeff.get() > 0 {
        (
            exact_endpoint(*row_iv.lower(), coeff),
            exact_endpoint(*row_iv.upper(), coeff),
        )
    } else {
        (
            exact_endpoint(*row_iv.upper(), coeff),
            exact_endpoint(*row_iv.lower(), coeff),
        )
    };
    let (Some(imp_lo), Some(imp_hi)) = (imp_lo, imp_hi) else {
        return Ok(None);
    };

    let mut next_iv = col_iv;
    let mut tightened_lo: Option<Coeff> = None;
    let mut tightened_hi: Option<Coeff> = None;
    if let Endpoint::Finite(b) = imp_lo {
        let Some((iv, changed)) =
            PresolveState::tighten_interval_side(next_iv, BoundSide::Lower, b)
        else {
            return Ok(None);
        };
        if changed {
            next_iv = iv;
            tightened_lo = Some(b);
        }
    }
    if let Endpoint::Finite(b) = imp_hi {
        let Some((iv, changed)) =
            PresolveState::tighten_interval_side(next_iv, BoundSide::Upper, b)
        else {
            return Ok(None);
        };
        if changed {
            next_iv = iv;
            tightened_hi = Some(b);
        }
    }
    if Interval::new(*next_iv.lower(), *next_iv.upper()).is_err() {
        return Ok(None);
    }

    let min_obj = state.min_obj(col)?;
    let other_entries: Vec<_> = state
        .active_col_entries(col)?
        .into_iter()
        .filter(|&(r, _)| r != row)
        .collect();
    state.deactivate_row(row)?;
    if tightened_lo.is_some() || tightened_hi.is_some() {
        state.set_var_bounds(col, next_iv)?;
        if tightened_lo.is_some() {
            tallies.bounds_tightened = tallies.bounds_tightened.saturating_add(1);
        }
        if tightened_hi.is_some() {
            tallies.bounds_tightened = tallies.bounds_tightened.saturating_add(1);
        }
        state.record_op(RecoveryOp::TightenBySingletonRow {
            row,
            col,
            coeff,
            min_obj,
            other_entries,
            tightened_lo,
            tightened_hi,
        });
    } else {
        state.record_op(RecoveryOp::DropRedundantRow { row });
    }
    tallies.rows_removed = tallies.rows_removed.saturating_add(1);
    Ok(None)
}

fn exact_endpoint(ep: Endpoint<Coeff>, coeff: Coeff) -> Option<Endpoint<Coeff>> {
    match ep {
        Endpoint::Unbounded => Some(Endpoint::Unbounded),
        Endpoint::Finite(v) => {
            exact_div_i128_coeff(i128::from(v.get()), coeff).map(Endpoint::Finite)
        }
    }
}
