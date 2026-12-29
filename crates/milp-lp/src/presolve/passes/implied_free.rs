//! Pass 4: implied-free singleton column elimination and fill-in-capped free equality
//! substitution (`|coeff| == 1`).

use std::cmp::Ordering;
use std::ops::ControlFlow;

use milp_core::clock::{CounterFamily, Ops, RunControl};
use milp_core::coord::{LpCol, LpRow};
use milp_core::domain::{Coeff, Endpoint, NonZeroCoeff};
use milp_core::index::TableKind;
use milp_core::util::usize_to_u64;
use milp_exact::wide::Wide;

use crate::error::Error;
use crate::presolve::ops::{RecoveryOp, SubstituteFreeColOp};
use crate::presolve::state::PresolveState;
use crate::presolve::{PassStats, PresolveTerminal};

struct SubstCandidate {
    row: LpRow,
    coeff: NonZeroCoeff,
    rhs: Coeff,
    row_entries: Vec<(LpCol, Coeff)>,
}

impl SubstCandidate {
    /// Linear two-pointer merge of sorted `other_entries` (skipping `skip_col`) with
    /// `-factor * pivot_entries`, returning `None` on overflow.
    fn merge_row(
        other_entries: &[(LpCol, Coeff)],
        skip_col: LpCol,
        pivot_entries: &[(LpCol, Coeff)],
        factor: i128,
    ) -> Option<Vec<(LpCol, Coeff)>> {
        let mut out = Vec::with_capacity(other_entries.len().saturating_add(pivot_entries.len()));
        let (mut i, mut j) = (0_usize, 0_usize);
        while i < other_entries.len() || j < pivot_entries.len() {
            while let Some(&(c, _)) = other_entries.get(i) {
                if c == skip_col {
                    i += 1;
                } else {
                    break;
                }
            }
            let (col, combined) = match (other_entries.get(i), pivot_entries.get(j)) {
                (Some(&(c1, v1)), Some(&(c2, v2))) => match c1.cmp(&c2) {
                    Ordering::Less => {
                        i += 1;
                        (c1, Wide::from_i64(v1.get()))
                    }
                    Ordering::Greater => {
                        j += 1;
                        let delta = Wide::from_i128(factor * i128::from(v2.get()));
                        (c2, Wide::ZERO.checked_sub(&delta)?)
                    }
                    Ordering::Equal => {
                        i += 1;
                        j += 1;
                        let delta = Wide::from_i128(factor * i128::from(v2.get()));
                        (c1, Wide::from_i64(v1.get()).checked_sub(&delta)?)
                    }
                },
                (Some(&(c1, v1)), None) => {
                    i += 1;
                    (c1, Wide::from_i64(v1.get()))
                }
                (None, Some(&(c2, v2))) => {
                    j += 1;
                    let delta = Wide::from_i128(factor * i128::from(v2.get()));
                    (c2, Wide::ZERO.checked_sub(&delta)?)
                }
                (None, None) => break,
            };
            if combined != Wide::ZERO {
                out.push((col, Coeff::from_wide(combined)?));
            }
        }
        Some(out)
    }
}

impl PresolveState {
    /// Eliminates implied-free equality singletons and fill-budgeted free equality variables.
    pub(in crate::presolve) fn run_implied_free_pass(
        &mut self,
        control: &mut RunControl<'_>,
    ) -> Result<ControlFlow<PresolveTerminal, PassStats>, Error> {
        let mut tallies = PassStats::default();
        let var_count = self.orig_var_count();
        if var_count == 0 {
            return Ok(ControlFlow::Continue(tallies));
        }
        let start = self.implied_free_cursor() % var_count;
        let mut fill_budget = self.active_nnz() / 8 + 64;
        for off in 0..var_count {
            let idx = (start + off) % var_count;
            if let Some(stop) = control.check_stop() {
                self.set_implied_free_cursor(idx);
                return Ok(ControlFlow::Break(PresolveTerminal::Stopped(stop)));
            }
            let col = LpCol::new(TableKind::Columns.check_u32(idx)?);
            if !self.is_col_active(col) {
                continue;
            }
            let deg = self.col_degree(col)?;
            if deg == 0 {
                continue;
            }
            if let Err(stop) =
                control.charge_ops_or_stop(CounterFamily::Propagation, Ops::new(usize_to_u64(deg)))
            {
                self.set_implied_free_cursor(idx);
                return Ok(ControlFlow::Break(PresolveTerminal::Stopped(stop)));
            }
            if deg == 1 {
                self.try_implied_free_singleton(col, &mut tallies)?;
            } else if fill_budget > 0 {
                self.try_substitute_free_col(col, &mut fill_budget, &mut tallies)?;
            }
        }
        self.set_implied_free_cursor((start + 1) % var_count);
        Ok(ControlFlow::Continue(tallies))
    }

    /// Returns `true` when equality row `row` implies both finite bounds of `col` via activity bounds.
    fn is_implied_free_by_eq_row(
        &self,
        col: LpCol,
        row: LpRow,
        coeff: Coeff,
    ) -> Result<bool, Error> {
        let col_iv = self.var_bounds(col)?;
        if col_iv.lower().is_unbounded() && col_iv.upper().is_unbounded() {
            return Ok(true);
        }
        let row_iv = self.row_bounds(row)?;
        let (Endpoint::Finite(lo), Endpoint::Finite(hi)) = (*row_iv.lower(), *row_iv.upper())
        else {
            return Ok(false);
        };
        if lo != hi {
            return Ok(false);
        }
        let Some(excl) = self.activity_excluding(row, coeff, col_iv) else {
            return Ok(false);
        };
        let rhs = Wide::from_i64(lo.get());
        let a = i128::from(coeff.get());

        // From coeff * x = rhs - sum_{k != j} a_k x_k, coeff * x in [rhs - excl.hi, rhs - excl.lo].
        let (imp_lo_ok, imp_hi_ok) = if a > 0 {
            let lo_ok = match *col_iv.lower() {
                Endpoint::Unbounded => true,
                Endpoint::Finite(l) => {
                    excl.hi.inf == 0
                        && rhs
                            .checked_sub(&excl.hi.sum)
                            .is_some_and(|v| v >= Wide::from_i128(a * i128::from(l.get())))
                }
            };
            let hi_ok = match *col_iv.upper() {
                Endpoint::Unbounded => true,
                Endpoint::Finite(u) => {
                    excl.lo.inf == 0
                        && rhs
                            .checked_sub(&excl.lo.sum)
                            .is_some_and(|v| v <= Wide::from_i128(a * i128::from(u.get())))
                }
            };
            (lo_ok, hi_ok)
        } else {
            // For a < 0: a * l >= rhs - excl.lo and a * u <= rhs - excl.hi.
            let lo_ok = match *col_iv.lower() {
                Endpoint::Unbounded => true,
                Endpoint::Finite(l) => {
                    excl.lo.inf == 0
                        && rhs
                            .checked_sub(&excl.lo.sum)
                            .is_some_and(|v| v <= Wide::from_i128(a * i128::from(l.get())))
                }
            };
            let hi_ok = match *col_iv.upper() {
                Endpoint::Unbounded => true,
                Endpoint::Finite(u) => {
                    excl.hi.inf == 0
                        && rhs
                            .checked_sub(&excl.hi.sum)
                            .is_some_and(|v| v >= Wide::from_i128(a * i128::from(u.get())))
                }
            };
            (lo_ok, hi_ok)
        };
        Ok(imp_lo_ok && imp_hi_ok)
    }

    fn try_implied_free_singleton(
        &mut self,
        col: LpCol,
        tallies: &mut PassStats,
    ) -> Result<(), Error> {
        let entries = self.active_col_entries(col)?;
        let &[(row, coeff)] = entries.as_slice() else {
            return Ok(());
        };
        if self.is_implied_free_by_eq_row(col, row, coeff)? {
            let _ = self.try_elim_col_in_eq_row(col, row, coeff, tallies)?;
        }
        Ok(())
    }

    fn try_substitute_free_col(
        &mut self,
        col: LpCol,
        fill_budget: &mut usize,
        tallies: &mut PassStats,
    ) -> Result<(), Error> {
        let col_iv = self.var_bounds(col)?;
        if col_iv.lower().is_finite() || col_iv.upper().is_finite() {
            return Ok(());
        }
        let col_entries = self.active_col_entries(col)?;
        if col_entries.len() < 2 {
            return Ok(());
        }
        let mut chosen: Option<(SubstCandidate, usize)> = None;
        for &(row, coeff) in &col_entries {
            if coeff.abs() != 1 {
                continue;
            }
            let Some(nz_coeff) = NonZeroCoeff::new(coeff) else {
                continue;
            };
            let row_iv = self.row_bounds(row)?;
            let (Endpoint::Finite(lo), Endpoint::Finite(hi)) = (*row_iv.lower(), *row_iv.upper())
            else {
                continue;
            };
            if lo != hi {
                continue;
            }
            let mut row_entries: Vec<(LpCol, Coeff)> = self
                .active_row_entries(row)?
                .into_iter()
                .filter(|&(c, _)| c != col)
                .collect();
            let other_rows = col_entries.len().saturating_sub(1);
            let fill_est = other_rows.saturating_mul(row_entries.len());
            if fill_est > *fill_budget {
                continue;
            }
            row_entries.sort_unstable_by_key(|&(c, _)| c);
            if chosen.as_ref().is_none_or(|(_, best)| fill_est < *best) {
                chosen = Some((
                    SubstCandidate {
                        row,
                        coeff: nz_coeff,
                        rhs: lo,
                        row_entries,
                    },
                    fill_est,
                ));
            }
        }
        let Some((cand, fill_est)) = chosen else {
            return Ok(());
        };
        if self.commit_substitution(col, cand, col_entries, tallies)? {
            *fill_budget = fill_budget.saturating_sub(fill_est);
        }
        Ok(())
    }

    fn commit_substitution(
        &mut self,
        col: LpCol,
        cand: SubstCandidate,
        col_entries: Vec<(LpRow, Coeff)>,
        tallies: &mut PassStats,
    ) -> Result<bool, Error> {
        let SubstCandidate {
            row: pivot_row,
            coeff,
            rhs,
            row_entries: pivot_entries,
        } = cand;
        let sign = i128::from(coeff.get()); // ±1
        let min_obj_col = self.min_obj(col)?;
        let col_other_entries: Vec<(LpRow, Coeff)> = col_entries
            .into_iter()
            .filter(|&(r, _)| r != pivot_row)
            .collect();

        // Pre-validate objective updates.
        let obj_shift =
            Wide::from_i128(i128::from(min_obj_col.get()) * sign * i128::from(rhs.get()));
        let mut new_costs = Vec::with_capacity(pivot_entries.len());
        for &(k, a_k) in &pivot_entries {
            let delta =
                Wide::from_i128(i128::from(min_obj_col.get()) * sign * i128::from(a_k.get()));
            let cur = Wide::from_i64(self.min_obj(k)?.get());
            let Some(next) = cur.checked_sub(&delta).and_then(Coeff::from_wide) else {
                return Ok(false);
            };
            new_costs.push((k, next));
        }

        // Pre-validate every modified row.
        let mut row_updates = Vec::with_capacity(col_other_entries.len());
        for &(other_row, a_ij) in &col_other_entries {
            let shift = i128::from(a_ij.get()) * sign * i128::from(rhs.get());
            let Some(next_iv) = self.can_shift_row(other_row, shift)? else {
                return Ok(false);
            };
            let mut other_entries = self.active_row_entries(other_row)?;
            other_entries.sort_unstable_by_key(|&(c, _)| c);
            let Some(finalized) = SubstCandidate::merge_row(
                &other_entries,
                col,
                &pivot_entries,
                i128::from(a_ij.get()) * sign,
            ) else {
                return Ok(false);
            };
            row_updates.push((other_row, next_iv, finalized));
        }

        if !self.add_obj_offset(obj_shift) {
            return Ok(false);
        }
        self.deactivate_row(pivot_row)?;
        self.deactivate_col(col)?;
        for (k, next_c) in new_costs {
            self.set_min_obj(k, next_c)?;
            tallies.coeffs_changed = tallies.coeffs_changed.saturating_add(1);
        }
        for (other_row, next_iv, finalized) in row_updates {
            tallies.coeffs_changed = tallies.coeffs_changed.saturating_add(finalized.len());
            self.replace_row(other_row, next_iv, finalized)?;
        }
        self.record_op(RecoveryOp::SubstituteFreeCol(SubstituteFreeColOp {
            col,
            row: pivot_row,
            coeff,
            rhs,
            min_obj_col,
            row_entries: pivot_entries,
            col_other_entries,
        }));
        tallies.rows_removed = tallies.rows_removed.saturating_add(1);
        tallies.cols_removed = tallies.cols_removed.saturating_add(1);
        Ok(true)
    }
}
