//! Pass 5: dual fixing for variables locked by objective and constraint sign agreement.

use std::ops::ControlFlow;

use milp_core::clock::{CounterFamily, Ops};
use milp_core::util::usize_to_u64;

use crate::presolve::state::PresolveState;
use crate::presolve::{PassStats, PresolvePass, PresolveTerminal};
use crate::types::{Error, LpCol, RunControl};

/// Fixes variables whose cost and every incident row agree that leaving a bound is never helpful.
#[derive(Clone, Copy, Debug, Default)]
pub(in crate::presolve) struct DualFix;

impl PresolvePass for DualFix {
    fn name(&self) -> &'static str {
        "dual_fix"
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
            if !state.is_col_active(col) || state.col_degree(col)? == 0 {
                continue;
            }
            let _ = control.record(
                CounterFamily::Propagation,
                Ops::new(usize_to_u64(state.col_degree(col)?.max(1))),
            );
            let c = state.min_obj(col)?.get();
            let iv = state.var_bounds(col)?;
            let entries = state.active_col_entries(col)?;

            let mut lock_lower = c >= 0;
            let mut lock_upper = c <= 0;
            for &(row, coeff) in &entries {
                let row_iv = state.row_bounds(row)?;
                if coeff.get() > 0 {
                    lock_lower &= row_iv.lower().is_unbounded();
                    lock_upper &= row_iv.upper().is_unbounded();
                } else {
                    lock_lower &= row_iv.upper().is_unbounded();
                    lock_upper &= row_iv.lower().is_unbounded();
                }
                if !lock_lower && !lock_upper {
                    break;
                }
            }

            if lock_lower
                && let Some(&lo) = iv.lower().as_finite()
                && state.try_fix_col(col, lo)?
            {
                tallies.cols_removed = tallies.cols_removed.saturating_add(1);
                continue;
            }
            if lock_upper
                && let Some(&hi) = iv.upper().as_finite()
                && state.try_fix_col(col, hi)?
            {
                tallies.cols_removed = tallies.cols_removed.saturating_add(1);
            }
        }
        Ok(ControlFlow::Continue(tallies))
    }
}
