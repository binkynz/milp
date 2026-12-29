//! Pass: deterministic proportional/duplicate column merging with exact bound summation and
//! split primal/dual/ray postsolve.

use std::ops::ControlFlow;

use milp_core::clock::{CounterFamily, Ops, RunControl};
use milp_core::coord::{LpCol, LpRow};
use milp_core::domain::{Coeff, Endpoint, Interval, NonZeroCoeff};
use milp_core::index::TableKind;
use milp_core::util::usize_to_u64;
use milp_exact::integer::gcd_u128;

use crate::error::Error;
use crate::presolve::ops::{ParallelColsOp, RecoveryOp};
use crate::presolve::state::PresolveState;
use crate::presolve::{PassStats, PresolveTerminal, PresolveWorkspace};

struct ColSig {
    hash: u64,
    deg: usize,
    col: LpCol,
    scale: i128,
}

impl PresolveState {
    /// Merges proportional columns whose costs scale identically, preserving unboxed endpoints.
    pub(in crate::presolve) fn run_parallel_cols_pass(
        &mut self,
        ws: &mut PresolveWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<ControlFlow<PresolveTerminal, PassStats>, Error> {
        let mut tallies = PassStats::default();
        let var_count = self.orig_var_count();
        let mut sigs = Vec::new();
        let buf = &mut ws.col_buf;
        for idx in 0..var_count {
            if let Some(stop) = control.check_stop() {
                return Ok(ControlFlow::Break(PresolveTerminal::Stopped(stop)));
            }
            let col = LpCol::new(TableKind::Columns.check_u32(idx)?);
            if !self.is_col_active(col) {
                continue;
            }
            let iv = self.var_bounds(col)?;
            if iv.lower().is_finite() && iv.lower() == iv.upper() {
                continue;
            }
            let deg = self.col_degree(col)?;
            if deg < 2 {
                continue;
            }
            if let Err(stop) =
                control.charge_ops_or_stop(CounterFamily::Scan, Ops::new(usize_to_u64(deg)))
            {
                return Ok(ControlFlow::Break(PresolveTerminal::Stopped(stop)));
            }
            self.fill_col_entries(col, buf)?;
            let (hash, scale) = Self::normalize_line_sig(buf, LpRow::get);
            sigs.push(ColSig {
                hash,
                deg,
                col,
                scale,
            });
        }
        sigs.sort_unstable_by_key(|s| (s.hash, s.deg, s.col));

        let mut buf_a = Vec::new();
        let mut buf_b = Vec::new();
        let mut start = 0_usize;
        while start < sigs.len() {
            if let Some(stop) = control.check_stop() {
                return Ok(ControlFlow::Break(PresolveTerminal::Stopped(stop)));
            }
            let Some(head) = sigs.get(start) else {
                break;
            };
            let mut end = start + 1;
            while let Some(next) = sigs.get(end) {
                if next.hash == head.hash && next.deg == head.deg {
                    end += 1;
                } else {
                    break;
                }
            }
            if end - start >= 2 {
                for i in start..end {
                    if let Some(stop) = control.check_stop() {
                        return Ok(ControlFlow::Break(PresolveTerminal::Stopped(stop)));
                    }
                    let Some(si) = sigs.get(i) else {
                        continue;
                    };
                    if !self.is_col_active(si.col) {
                        continue;
                    }
                    if let Err(stop) = control
                        .charge_ops_or_stop(CounterFamily::Scan, Ops::new(usize_to_u64(si.deg)))
                    {
                        return Ok(ControlFlow::Break(PresolveTerminal::Stopped(stop)));
                    }
                    self.fill_col_entries(si.col, &mut buf_a)?;
                    let _ = Self::normalize_line_sig(&mut buf_a, LpRow::get);
                    for j in (i + 1)..end {
                        let Some(sj) = sigs.get(j) else {
                            continue;
                        };
                        if !self.is_col_active(sj.col) {
                            continue;
                        }
                        if let Err(stop) = control.charge_ops_or_stop(
                            CounterFamily::Scan,
                            Ops::new(usize_to_u64(sj.deg.max(1))),
                        ) {
                            return Ok(ControlFlow::Break(PresolveTerminal::Stopped(stop)));
                        }
                        self.fill_col_entries(sj.col, &mut buf_b)?;
                        let _ = Self::normalize_line_sig(&mut buf_b, LpRow::get);
                        if buf_a != buf_b {
                            continue;
                        }
                        let prev_cols = tallies.cols_removed;
                        let _ =
                            self.try_merge_cols(si.col, si.scale, sj.col, sj.scale, &mut tallies)?;
                        if tallies.cols_removed > prev_cols {
                            let _ = control
                                .record(CounterFamily::Propagation, Ops::new(usize_to_u64(si.deg)));
                        }
                        if !self.is_col_active(si.col) {
                            break;
                        }
                    }
                }
            }
            start = end;
        }
        Ok(ControlFlow::Continue(tallies))
    }

    fn sum_interval(
        kept_iv: Interval<Coeff>,
        dropped_iv: Interval<Coeff>,
        alpha: NonZeroCoeff,
    ) -> Option<Interval<Coeff>> {
        let a = i128::from(alpha.get());
        let scale_ep = |ep: Endpoint<Coeff>| -> Option<Endpoint<Coeff>> {
            match ep {
                Endpoint::Unbounded => Some(Endpoint::Unbounded),
                Endpoint::Finite(v) => i128::from(v.get())
                    .checked_mul(a)
                    .and_then(|n| i64::try_from(n).ok())
                    .and_then(Coeff::from_non_min)
                    .map(Endpoint::Finite),
            }
        };
        let (d_lo, d_hi) = if alpha.sign().is_pos() {
            (
                scale_ep(*dropped_iv.lower())?,
                scale_ep(*dropped_iv.upper())?,
            )
        } else {
            (
                scale_ep(*dropped_iv.upper())?,
                scale_ep(*dropped_iv.lower())?,
            )
        };
        let add_ep = |e1: Endpoint<Coeff>, e2: Endpoint<Coeff>| -> Option<Endpoint<Coeff>> {
            match (e1, e2) {
                (Endpoint::Unbounded, _) | (_, Endpoint::Unbounded) => Some(Endpoint::Unbounded),
                (Endpoint::Finite(v1), Endpoint::Finite(v2)) => i128::from(v1.get())
                    .checked_add(i128::from(v2.get()))
                    .and_then(|n| i64::try_from(n).ok())
                    .and_then(Coeff::from_non_min)
                    .map(Endpoint::Finite),
            }
        };
        let lo = add_ep(*kept_iv.lower(), d_lo)?;
        let hi = add_ep(*kept_iv.upper(), d_hi)?;
        Interval::new(lo, hi).ok()
    }

    fn try_merge_cols(
        &mut self,
        c1: LpCol,
        s1: i128,
        c2: LpCol,
        s2: i128,
        tallies: &mut PassStats,
    ) -> Result<bool, Error> {
        let Ok(k) = i128::try_from(gcd_u128(s1.unsigned_abs(), s2.unsigned_abs())) else {
            return Ok(false);
        };
        let k = k.max(1);
        let m1 = s1 / k;
        let m2 = s2 / k;
        let obj1 = i128::from(self.min_obj(c1)?.get());
        let obj2 = i128::from(self.min_obj(c2)?.get());
        if obj2.checked_mul(m1) != obj1.checked_mul(m2) {
            return Ok(false);
        }
        let (kept_col, dropped_col, alpha_i128) = if m1.abs() == 1 {
            (c1, c2, m2 / m1)
        } else if m2.abs() == 1 {
            (c2, c1, m1 / m2)
        } else {
            return Ok(false);
        };
        let Some(alpha) = i64::try_from(alpha_i128)
            .ok()
            .and_then(NonZeroCoeff::from_i64)
        else {
            return Ok(false);
        };
        let kept_orig_bounds = self.var_bounds(kept_col)?;
        let dropped_orig_bounds = self.var_bounds(dropped_col)?;
        let Some(next_iv) = Self::sum_interval(kept_orig_bounds, dropped_orig_bounds, alpha) else {
            return Ok(false);
        };

        self.deactivate_col(dropped_col)?;
        self.set_var_bounds(kept_col, next_iv)?;
        self.record_op(RecoveryOp::ParallelCols(ParallelColsOp {
            kept_col,
            dropped_col,
            alpha,
            kept_orig_bounds,
            dropped_orig_bounds,
        }));
        tallies.cols_removed = tallies.cols_removed.saturating_add(1);
        Ok(true)
    }
}
