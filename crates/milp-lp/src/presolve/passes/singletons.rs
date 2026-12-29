//! Passes 1, 3, and 5: singleton rows, singleton columns, and dual fixing.

use std::cmp::Ordering;
use std::ops::ControlFlow;

use milp_core::clock::{CounterFamily, Ops, RunControl};
use milp_core::coord::{LpCol, LpRow};
use milp_core::domain::{BoundSide, Coeff, Endpoint, Interval, NonZeroCoeff};
use milp_core::index::TableKind;
use milp_core::util::usize_to_u64;
use milp_exact::wide::Wide;

use crate::error::Error;
use crate::presolve::ops::{RecoveryOp, SubstituteFreeColOp, TightenBySingletonRowOp};
use crate::presolve::state::PresolveState;
use crate::presolve::{PassStats, PresolveTerminal};

impl PresolveState {
    /// Eliminates empty rows and exact-divisible singleton rows.
    pub(in crate::presolve) fn run_singleton_row_pass(
        &mut self,
        control: &mut RunControl<'_>,
    ) -> Result<ControlFlow<PresolveTerminal, PassStats>, Error> {
        let mut tallies = PassStats::default();
        let row_count = self.orig_row_count();
        for idx in 0..row_count {
            if let Some(stop) = control.check_stop() {
                return Ok(ControlFlow::Break(PresolveTerminal::Stopped(stop)));
            }
            let row = LpRow::new(TableKind::Rows.check_u32(idx)?);
            if !self.is_row_active(row) {
                continue;
            }
            let deg = self.row_degree(row)?;
            if deg > 1 {
                continue;
            }
            let _ = control.record(
                CounterFamily::Propagation,
                Ops::new(usize_to_u64(deg.max(1))),
            );
            if deg == 0 {
                if let Some(term) = self.handle_empty_row(row, &mut tallies)? {
                    return Ok(ControlFlow::Break(term));
                }
            } else if let Some(term) = self.handle_singleton_row(row, &mut tallies)? {
                return Ok(ControlFlow::Break(term));
            }
        }
        Ok(ControlFlow::Continue(tallies))
    }

    fn handle_empty_row(
        &mut self,
        row: LpRow,
        tallies: &mut PassStats,
    ) -> Result<Option<PresolveTerminal>, Error> {
        let iv = self.row_bounds(row)?;
        if matches!(*iv.lower(), Endpoint::Finite(lo) if lo.get() > 0)
            && let Some(ray) = NonZeroCoeff::from_i64(1)
        {
            return Ok(Some(PresolveTerminal::Infeasible(vec![(row, ray)])));
        }
        if matches!(*iv.upper(), Endpoint::Finite(hi) if hi.get() < 0)
            && let Some(ray) = NonZeroCoeff::from_i64(-1)
        {
            return Ok(Some(PresolveTerminal::Infeasible(vec![(row, ray)])));
        }
        self.deactivate_row(row)?;
        self.record_op(RecoveryOp::DropRedundantRow(row));
        tallies.rows_removed = tallies.rows_removed.saturating_add(1);
        Ok(None)
    }

    fn handle_singleton_row(
        &mut self,
        row: LpRow,
        tallies: &mut PassStats,
    ) -> Result<Option<PresolveTerminal>, Error> {
        let entries = self.active_row_entries(row)?;
        let &[(col, coeff)] = entries.as_slice() else {
            return Ok(None);
        };
        let Some(nz_coeff) = NonZeroCoeff::new(coeff) else {
            return Ok(None);
        };
        let row_iv = self.row_bounds(row)?;
        let col_iv = self.var_bounds(col)?;

        // Check exact infeasibility without dividing (handles non-integer conflicts cleanly).
        if let Some(act) = self.activity(row) {
            if act.lo.inf == 0
                && let Endpoint::Finite(hi) = *row_iv.upper()
                && act.lo.sum > hi.to_wide()
                && let Some(ray) = NonZeroCoeff::from_i64(-1)
            {
                return Ok(Some(PresolveTerminal::Infeasible(vec![(row, ray)])));
            }
            if act.hi.inf == 0
                && let Endpoint::Finite(lo) = *row_iv.lower()
                && act.hi.sum < lo.to_wide()
                && let Some(ray) = NonZeroCoeff::from_i64(1)
            {
                return Ok(Some(PresolveTerminal::Infeasible(vec![(row, ray)])));
            }
        }

        // Only drop the row when every finite implied bound is an exact Coeff integer.
        let (imp_lo, imp_hi) = if nz_coeff.sign().is_pos() {
            (
                Self::exact_endpoint(*row_iv.lower(), coeff),
                Self::exact_endpoint(*row_iv.upper(), coeff),
            )
        } else {
            (
                Self::exact_endpoint(*row_iv.upper(), coeff),
                Self::exact_endpoint(*row_iv.lower(), coeff),
            )
        };
        let (Some(imp_lo), Some(imp_hi)) = (imp_lo, imp_hi) else {
            return Ok(None);
        };

        let mut next_iv = col_iv;
        let mut tightened_lo: Option<Coeff> = None;
        let mut tightened_hi: Option<Coeff> = None;
        if let Endpoint::Finite(b) = imp_lo {
            let Some((iv, changed)) = Self::tighten_interval_side(next_iv, BoundSide::Lower, b)
            else {
                return Ok(None);
            };
            if changed {
                next_iv = iv;
                tightened_lo = Some(b);
            }
        }
        if let Endpoint::Finite(b) = imp_hi {
            let Some((iv, changed)) = Self::tighten_interval_side(next_iv, BoundSide::Upper, b)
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

        let min_obj = self.min_obj(col)?;
        let other_entries: Vec<_> = self
            .active_col_entries(col)?
            .into_iter()
            .filter(|&(r, _)| r != row)
            .collect();
        self.deactivate_row(row)?;
        if tightened_lo.is_some() || tightened_hi.is_some() {
            self.set_var_bounds(col, next_iv)?;
            if tightened_lo.is_some() {
                tallies.bounds_tightened = tallies.bounds_tightened.saturating_add(1);
            }
            if tightened_hi.is_some() {
                tallies.bounds_tightened = tallies.bounds_tightened.saturating_add(1);
            }
            self.record_op(RecoveryOp::TightenBySingletonRow(TightenBySingletonRowOp {
                row,
                col,
                coeff: nz_coeff,
                min_obj,
                other_entries,
                tightened_lo,
                tightened_hi,
            }));
        } else {
            self.record_op(RecoveryOp::DropRedundantRow(row));
        }
        tallies.rows_removed = tallies.rows_removed.saturating_add(1);
        Ok(None)
    }

    fn exact_endpoint(ep: Endpoint<Coeff>, coeff: Coeff) -> Option<Endpoint<Coeff>> {
        match ep {
            Endpoint::Unbounded => Some(Endpoint::Unbounded),
            Endpoint::Finite(v) => {
                Coeff::div_exact_i128(i128::from(v.get()), coeff).map(Endpoint::Finite)
            }
        }
    }

    /// Eliminates fixed/empty columns and free singleton columns in equality rows.
    pub(in crate::presolve) fn run_singleton_col_pass(
        &mut self,
        control: &mut RunControl<'_>,
    ) -> Result<ControlFlow<PresolveTerminal, PassStats>, Error> {
        let mut tallies = PassStats::default();
        let var_count = self.orig_var_count();
        for idx in 0..var_count {
            if let Some(stop) = control.check_stop() {
                return Ok(ControlFlow::Break(PresolveTerminal::Stopped(stop)));
            }
            let col = LpCol::new(TableKind::Columns.check_u32(idx)?);
            if !self.is_col_active(col) {
                continue;
            }
            let iv = self.var_bounds(col)?;
            // Always eliminate already-fixed active variables first.
            if let (Endpoint::Finite(lo), Endpoint::Finite(hi)) = (*iv.lower(), *iv.upper())
                && lo == hi
            {
                let _ = control.record(CounterFamily::Propagation, Ops::new(usize_to_u64(1)));
                if self.try_fix_col(col, lo)? {
                    tallies.cols_removed = tallies.cols_removed.saturating_add(1);
                }
                continue;
            }
            let deg = self.col_degree(col)?;
            if deg == 0 {
                let _ = control.record(CounterFamily::Propagation, Ops::new(usize_to_u64(1)));
                self.handle_empty_col(col, &mut tallies)?;
            } else if deg == 1 {
                let _ = control.record(CounterFamily::Propagation, Ops::new(usize_to_u64(deg)));
                let _ = self.try_eliminate_free_singleton_col(col, &mut tallies)?;
            }
        }
        Ok(ControlFlow::Continue(tallies))
    }

    fn handle_empty_col(&mut self, col: LpCol, tallies: &mut PassStats) -> Result<(), Error> {
        let c = self.min_obj(col)?.get();
        let iv = self.var_bounds(col)?;
        let target = match c.cmp(&0) {
            Ordering::Greater => iv.lower().as_finite().copied(),
            Ordering::Less => iv.upper().as_finite().copied(),
            Ordering::Equal => iv
                .lower()
                .as_finite()
                .or_else(|| iv.upper().as_finite())
                .copied()
                .or(Some(Coeff::ZERO)),
        };
        if let Some(val) = target
            && self.try_fix_col(col, val)?
        {
            tallies.cols_removed = tallies.cols_removed.saturating_add(1);
        }
        Ok(())
    }

    fn try_eliminate_free_singleton_col(
        &mut self,
        col: LpCol,
        tallies: &mut PassStats,
    ) -> Result<bool, Error> {
        let col_iv = self.var_bounds(col)?;
        if col_iv.lower().is_finite() || col_iv.upper().is_finite() {
            return Ok(false);
        }
        let entries = self.active_col_entries(col)?;
        let &[(row, coeff)] = entries.as_slice() else {
            return Ok(false);
        };
        self.try_elim_col_in_eq_row(col, row, coeff, tallies)
    }

    /// Shared exact singleton elimination helper reused by `implied_free`.
    pub(super) fn try_elim_col_in_eq_row(
        &mut self,
        col: LpCol,
        row: LpRow,
        coeff: Coeff,
        tallies: &mut PassStats,
    ) -> Result<bool, Error> {
        let Some(nz_coeff) = NonZeroCoeff::new(coeff) else {
            return Ok(false);
        };
        let row_iv = self.row_bounds(row)?;
        let (Endpoint::Finite(lo), Endpoint::Finite(hi)) = (*row_iv.lower(), *row_iv.upper())
        else {
            return Ok(false);
        };
        if lo != hi {
            return Ok(false);
        }
        let rhs = lo;
        let min_obj_col = self.min_obj(col)?;
        let row_entries: Vec<(LpCol, Coeff)> = self
            .active_row_entries(row)?
            .into_iter()
            .filter(|&(c, _)| c != col)
            .collect();

        // Require exact integer objective multiplier m = min_obj_col / coeff (or min_obj_col == 0).
        let mut new_costs: Vec<(LpCol, Coeff)> = Vec::new();
        let mut obj_shift = Wide::ZERO;
        if !min_obj_col.is_zero() {
            let Some(mult) = Coeff::div_exact_i128(i128::from(min_obj_col.get()), coeff) else {
                return Ok(false);
            };
            obj_shift = Wide::from_i128(i128::from(mult.get()) * i128::from(rhs.get()));
            new_costs.reserve(row_entries.len());
            for &(other, a_k) in &row_entries {
                let delta = Wide::from_i128(i128::from(mult.get()) * i128::from(a_k.get()));
                let cur = Wide::from_i64(self.min_obj(other)?.get());
                let Some(next) = cur.checked_sub(&delta).and_then(Coeff::from_wide) else {
                    return Ok(false);
                };
                new_costs.push((other, next));
            }
        }
        if !self.add_obj_offset(obj_shift) {
            return Ok(false);
        }
        for (other, next_c) in new_costs {
            self.set_min_obj(other, next_c)?;
            tallies.coeffs_changed = tallies.coeffs_changed.saturating_add(1);
        }
        self.deactivate_row(row)?;
        self.deactivate_col(col)?;
        self.record_op(RecoveryOp::SubstituteFreeCol(SubstituteFreeColOp {
            col,
            row,
            coeff: nz_coeff,
            rhs,
            min_obj_col,
            row_entries,
            col_other_entries: Vec::new(),
        }));
        tallies.rows_removed = tallies.rows_removed.saturating_add(1);
        tallies.cols_removed = tallies.cols_removed.saturating_add(1);
        Ok(true)
    }

    /// Fixes variables whose cost and every incident row agree that leaving a bound is never helpful.
    pub(in crate::presolve) fn run_dual_fix_pass(
        &mut self,
        control: &mut RunControl<'_>,
    ) -> Result<ControlFlow<PresolveTerminal, PassStats>, Error> {
        let mut tallies = PassStats::default();
        let var_count = self.orig_var_count();
        for idx in 0..var_count {
            if let Some(stop) = control.check_stop() {
                return Ok(ControlFlow::Break(PresolveTerminal::Stopped(stop)));
            }
            let col = LpCol::new(TableKind::Columns.check_u32(idx)?);
            if !self.is_col_active(col) || self.col_degree(col)? == 0 {
                continue;
            }
            let _ = control.record(
                CounterFamily::Propagation,
                Ops::new(usize_to_u64(self.col_degree(col)?.max(1))),
            );
            let c = self.min_obj(col)?.get();
            let iv = self.var_bounds(col)?;
            let entries = self.active_col_entries(col)?;

            let mut lock_lower = c >= 0;
            let mut lock_upper = c <= 0;
            for &(row, coeff) in &entries {
                let row_iv = self.row_bounds(row)?;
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
                && self.try_fix_col(col, lo)?
            {
                tallies.cols_removed = tallies.cols_removed.saturating_add(1);
                continue;
            }
            if lock_upper
                && let Some(&hi) = iv.upper().as_finite()
                && self.try_fix_col(col, hi)?
            {
                tallies.cols_removed = tallies.cols_removed.saturating_add(1);
            }
        }
        Ok(ControlFlow::Continue(tallies))
    }
}
