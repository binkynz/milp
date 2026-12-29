//! Pass: deterministic proportional/duplicate row merging via exact GCD normalization and
//! cross-multiplied rational bounds comparison.

use std::cmp::Ordering;
use std::ops::ControlFlow;

use milp_core::clock::{CounterFamily, Ops};
use milp_core::domain::{Endpoint, Interval};
use milp_core::util::usize_to_u64;
use milp_exact::wide::Wide;

use crate::presolve::activity::exact_div_i128_coeff;
use crate::presolve::ops::RecoveryOp;
use crate::presolve::state::PresolveState;
use crate::presolve::{PassStats, PresolvePass, PresolveTerminal};
use crate::types::{Coeff, Error, LpCol, LpRow, RunControl};

/// Merges duplicate or proportional rows with exact integer bound tightening or Farkas detection.
#[derive(Clone, Copy, Debug, Default)]
pub(in crate::presolve) struct ParallelRows;

struct RowSig {
    hash: u64,
    deg: usize,
    row: LpRow,
    scale: i128,
}

impl PresolvePass for ParallelRows {
    fn name(&self) -> &'static str {
        "parallel_rows"
    }

    fn run(
        &self,
        state: &mut PresolveState,
        control: &mut RunControl<'_>,
    ) -> Result<ControlFlow<PresolveTerminal, PassStats>, Error> {
        let mut tallies = PassStats::default();
        let row_count = state.orig_row_count();
        let mut sigs = Vec::new();
        let mut buf = Vec::new();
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
            if deg < 2 {
                continue;
            }
            if let Err(Error::LimitReached(stop)) =
                control.charge_ops_or_stop(CounterFamily::Scan, Ops::new(usize_to_u64(deg)))
            {
                return Ok(ControlFlow::Break(PresolveTerminal::Stopped(stop)));
            }
            state.fill_row_entries(row, &mut buf)?;
            let (hash, scale) = normalize_line_sig(&mut buf, LpCol::get);
            sigs.push(RowSig {
                hash,
                deg,
                row,
                scale,
            });
        }
        sigs.sort_unstable_by_key(|s| (s.hash, s.deg, s.row));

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
                    if !state.is_row_active(si.row) {
                        continue;
                    }
                    if let Err(Error::LimitReached(stop)) = control
                        .charge_ops_or_stop(CounterFamily::Scan, Ops::new(usize_to_u64(si.deg)))
                    {
                        return Ok(ControlFlow::Break(PresolveTerminal::Stopped(stop)));
                    }
                    state.fill_row_entries(si.row, &mut buf_a)?;
                    let _ = normalize_line_sig(&mut buf_a, LpCol::get);
                    for j in (i + 1)..end {
                        let Some(sj) = sigs.get(j) else {
                            continue;
                        };
                        if !state.is_row_active(sj.row) {
                            continue;
                        }
                        if let Err(Error::LimitReached(stop)) = control.charge_ops_or_stop(
                            CounterFamily::Scan,
                            Ops::new(usize_to_u64(sj.deg.max(1))),
                        ) {
                            return Ok(ControlFlow::Break(PresolveTerminal::Stopped(stop)));
                        }
                        state.fill_row_entries(sj.row, &mut buf_b)?;
                        let _ = normalize_line_sig(&mut buf_b, LpCol::get);
                        if buf_a != buf_b {
                            continue;
                        }
                        let prev_rows = tallies.rows_removed;
                        if let Some(term) =
                            try_merge_pair(state, si.row, si.scale, sj.row, sj.scale, &mut tallies)?
                        {
                            let _ = control
                                .record(CounterFamily::Propagation, Ops::new(usize_to_u64(si.deg)));
                            return Ok(ControlFlow::Break(term));
                        }
                        if tallies.rows_removed > prev_rows {
                            let _ = control
                                .record(CounterFamily::Propagation, Ops::new(usize_to_u64(si.deg)));
                        }
                        if !state.is_row_active(si.row) {
                            break;
                        }
                    }
                }
            }
            start = end;
        }
        Ok(ControlFlow::Continue(tallies))
    }
}

pub(super) fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

pub(super) fn normalize_line_sig<I: Copy + Ord>(
    entries: &mut [(I, Coeff)],
    raw: impl Fn(I) -> u32,
) -> (u64, i128) {
    entries.sort_unstable_by_key(|&(id, _)| id);
    let g = entries
        .iter()
        .fold(0_u64, |acc, &(_, v)| gcd_u64(acc, v.get().unsigned_abs()))
        .max(1);
    let g_i = i128::from(g);
    let flip = entries.first().is_some_and(|&(_, v)| v.get() < 0);
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for (id, v) in entries.iter_mut() {
        let mag = v.get().unsigned_abs() / g;
        let is_neg = (v.get() < 0) != flip;
        let q_u64 = if is_neg { 0_u64.wrapping_sub(mag) } else { mag };
        if let Some(qc) = Coeff::from_non_min(q_u64.cast_signed()) {
            *v = qc;
        }
        h = h
            .wrapping_mul(0x0000_0100_0000_01b3)
            .wrapping_add(u64::from(raw(*id)));
        h = h.wrapping_mul(0x0000_0100_0000_01b3).wrapping_add(q_u64);
    }
    let scale = if flip { -g_i } else { g_i };
    (h, scale)
}

fn cmp_rat(n1: i128, d1: i128, n2: i128, d2: i128) -> Option<Ordering> {
    let lhs = Wide::from_i128(n1).checked_mul(&Wide::from_i128(d2))?;
    let rhs = Wide::from_i128(n2).checked_mul(&Wide::from_i128(d1))?;
    Some(lhs.cmp(&rhs))
}

fn oriented_bounds(iv: Interval<Coeff>, scale: i128) -> (Option<i128>, Option<i128>, i128) {
    let den = scale.abs();
    if scale > 0 {
        (
            iv.lower().as_finite().map(|v| i128::from(v.get())),
            iv.upper().as_finite().map(|v| i128::from(v.get())),
            den,
        )
    } else {
        (
            iv.upper().as_finite().map(|v| -i128::from(v.get())),
            iv.lower().as_finite().map(|v| -i128::from(v.get())),
            den,
        )
    }
}

fn try_merge_pair(
    state: &mut PresolveState,
    r1: LpRow,
    s1: i128,
    r2: LpRow,
    s2: i128,
    tallies: &mut PassStats,
) -> Result<Option<PresolveTerminal>, Error> {
    let iv1 = state.row_bounds(r1)?;
    let iv2 = state.row_bounds(r2)?;
    let Ok(k) = i128::try_from(gcd_u128(s1.unsigned_abs(), s2.unsigned_abs())) else {
        return Ok(None);
    };
    let k = k.max(1);
    let m1 = s1 / k;
    let m2 = s2 / k;

    // Check exact infeasibility using cross-multiplied oriented bounds on the common vector.
    let (lo1, hi1, d1) = oriented_bounds(iv1, s1);
    let (lo2, hi2, d2) = oriented_bounds(iv2, s2);
    if let (Some(l1), Some(u2)) = (lo1, hi2)
        && cmp_rat(l1, d1, u2, d2) == Some(Ordering::Greater)
        && let (Ok(y1), Ok(y2)) = (
            i64::try_from(m2.abs().saturating_mul(s1.signum())),
            i64::try_from(-m1.abs().saturating_mul(s2.signum())),
        )
    {
        return Ok(Some(PresolveTerminal::Infeasible(vec![(r1, y1), (r2, y2)])));
    }
    if let (Some(l2), Some(u1)) = (lo2, hi1)
        && cmp_rat(l2, d2, u1, d1) == Some(Ordering::Greater)
        && let (Ok(y1), Ok(y2)) = (
            i64::try_from(-m2.abs().saturating_mul(s1.signum())),
            i64::try_from(m1.abs().saturating_mul(s2.signum())),
        )
    {
        return Ok(Some(PresolveTerminal::Infeasible(vec![(r1, y1), (r2, y2)])));
    }

    let kept1 = ScaledRow {
        row: r1,
        iv: iv1,
        mult: m1,
    };
    let kept2 = ScaledRow {
        row: r2,
        iv: iv2,
        mult: m2,
    };
    if attempt_absorb(state, kept1, kept2, tallies)? {
        return Ok(None);
    }
    let _ = attempt_absorb(state, kept2, kept1, tallies)?;
    Ok(None)
}

#[derive(Clone, Copy)]
struct ScaledRow {
    row: LpRow,
    iv: Interval<Coeff>,
    mult: i128,
}

fn attempt_absorb(
    state: &mut PresolveState,
    kept_r: ScaledRow,
    dropped_r: ScaledRow,
    tallies: &mut PassStats,
) -> Result<bool, Error> {
    let ScaledRow {
        row: kept,
        iv: kept_iv,
        mult: m_kept,
    } = kept_r;
    let ScaledRow {
        row: dropped,
        iv: dropped_iv,
        mult: m_dropped,
    } = dropped_r;
    let Some(num) = i64::try_from(m_dropped).ok().and_then(Coeff::from_non_min) else {
        return Ok(false);
    };
    let Some(den) = i64::try_from(m_kept).ok().and_then(Coeff::from_non_min) else {
        return Ok(false);
    };
    let same_sign = (m_kept > 0) == (m_dropped > 0);
    let (d_lo_src, d_hi_src) = if same_sign {
        (*dropped_iv.lower(), *dropped_iv.upper())
    } else {
        (*dropped_iv.upper(), *dropped_iv.lower())
    };
    let abs_dropped = m_dropped.abs();
    let sign_ratio = if same_sign { 1_i128 } else { -1_i128 };
    let abs_kept = m_kept.abs();

    let mut next_lo = *kept_iv.lower();
    let mut took_lo = false;
    if let Endpoint::Finite(d_lo) = d_lo_src {
        let num_d = i128::from(d_lo.get()) * abs_kept * sign_ratio;
        let stricter = match *kept_iv.lower() {
            Endpoint::Unbounded => true,
            Endpoint::Finite(k_lo) => {
                match cmp_rat(num_d, abs_dropped, i128::from(k_lo.get()), 1) {
                    Some(ord) => ord == Ordering::Greater,
                    None => return Ok(false),
                }
            }
        };
        if stricter {
            let Some(m_d_coeff) = i64::try_from(abs_dropped)
                .ok()
                .and_then(Coeff::from_non_min)
            else {
                return Ok(false);
            };
            let Some(bound) = exact_div_i128_coeff(num_d, m_d_coeff) else {
                return Ok(false);
            };
            next_lo = Endpoint::Finite(bound);
            took_lo = true;
        }
    }

    let mut next_hi = *kept_iv.upper();
    let mut took_hi = false;
    if let Endpoint::Finite(d_hi) = d_hi_src {
        let num_d = i128::from(d_hi.get()) * abs_kept * sign_ratio;
        let stricter = match *kept_iv.upper() {
            Endpoint::Unbounded => true,
            Endpoint::Finite(k_hi) => {
                match cmp_rat(num_d, abs_dropped, i128::from(k_hi.get()), 1) {
                    Some(ord) => ord == Ordering::Less,
                    None => return Ok(false),
                }
            }
        };
        if stricter {
            let Some(m_d_coeff) = i64::try_from(abs_dropped)
                .ok()
                .and_then(Coeff::from_non_min)
            else {
                return Ok(false);
            };
            let Some(bound) = exact_div_i128_coeff(num_d, m_d_coeff) else {
                return Ok(false);
            };
            next_hi = Endpoint::Finite(bound);
            took_hi = true;
        }
    }

    let Ok(next_iv) = Interval::new(next_lo, next_hi) else {
        return Ok(false);
    };
    state.deactivate_row(dropped)?;
    if next_iv != kept_iv {
        state.set_row_bounds(kept, next_iv)?;
        if took_lo {
            tallies.bounds_tightened = tallies.bounds_tightened.saturating_add(1);
        }
        if took_hi {
            tallies.bounds_tightened = tallies.bounds_tightened.saturating_add(1);
        }
    }
    state.record_op(RecoveryOp::ParallelRows {
        kept_row: kept,
        dropped_row: dropped,
        num,
        den,
        took_lo_from_dropped: took_lo,
        took_hi_from_dropped: took_hi,
    });
    tallies.rows_removed = tallies.rows_removed.saturating_add(1);
    Ok(true)
}
