//! Pass: exact two-column dominance scanning the shortest locking row with zero-allocation
//! `i128` cross-multiplied cost and row checks.

use std::cmp::Ordering;
use std::ops::ControlFlow;

use milp_core::clock::{CounterFamily, Ops};
use milp_core::domain::BoundSide;
use milp_core::util::usize_to_u64;

use super::parallel_rows::gcd_u128;
use crate::presolve::state::PresolveState;
use crate::presolve::{PassStats, PresolvePass, PresolveTerminal};
use crate::types::{Coeff, Error, LpCol, LpRow, RunControl};

/// Fixes variables strictly dominated by another variable that is unbounded in its compensating
/// direction, guaranteeing exact dual and Farkas validity without changing multipliers.
#[derive(Clone, Copy, Debug, Default)]
pub(in crate::presolve) struct Dominance;

impl PresolvePass for Dominance {
    fn name(&self) -> &'static str {
        "dominance"
    }

    fn run(
        &self,
        state: &mut PresolveState,
        control: &mut RunControl<'_>,
    ) -> Result<ControlFlow<PresolveTerminal, PassStats>, Error> {
        let mut tallies = PassStats::default();
        let var_count = state.orig_var_count();
        if var_count == 0 {
            return Ok(ControlFlow::Continue(tallies));
        }
        let start = state.pass_cursor(1) % var_count;
        let mut entries_d = Vec::new();
        let mut entries_k = Vec::new();
        let mut lock_cols = Vec::new();

        for off in 0..var_count {
            let idx = (start + off) % var_count;
            if let Some(stop) = control.check_stop() {
                state.set_pass_cursor(1, idx);
                return Ok(ControlFlow::Break(PresolveTerminal::Stopped(stop)));
            }
            let col_d = LpCol::new(crate::types::checked_u32(
                idx,
                milp_core::index::TableKind::Columns,
            )?);
            if !state.is_col_active(col_d) || state.col_degree(col_d)? == 0 {
                continue;
            }
            let iv_d = state.var_bounds(col_d)?;
            if iv_d.lower().is_finite() && iv_d.lower() == iv_d.upper() {
                continue;
            }
            state.fill_col_entries(col_d, &mut entries_d)?;
            entries_d.sort_unstable_by_key(|&(r, _)| r);
            let deg_d = entries_d.len();
            let sort_d =
                deg_d.saturating_mul(usize::BITS.saturating_sub(deg_d.leading_zeros()) as usize);
            if let Err(Error::LimitReached(stop)) = control.charge_ops_or_stop(
                CounterFamily::Scan,
                Ops::new(usize_to_u64(deg_d.saturating_add(sort_d).max(1))),
            ) {
                state.set_pass_cursor(1, idx);
                return Ok(ControlFlow::Break(PresolveTerminal::Stopped(stop)));
            }

            for (side, bound_opt) in [
                (BoundSide::Lower, iv_d.lower().as_finite().copied()),
                (BoundSide::Upper, iv_d.upper().as_finite().copied()),
            ] {
                let Some(target) = bound_opt else {
                    continue;
                };
                if let Some(lock_row) = shortest_locking_row(state, &entries_d, side)? {
                    let row_deg = state.row_degree(lock_row)?;
                    if let Err(Error::LimitReached(stop)) = control.charge_ops_or_stop(
                        CounterFamily::Scan,
                        Ops::new(usize_to_u64(row_deg.max(1))),
                    ) {
                        state.set_pass_cursor(1, idx);
                        return Ok(ControlFlow::Break(PresolveTerminal::Stopped(stop)));
                    }
                    if row_deg < 2 {
                        continue;
                    }
                    state.fill_row_entries(lock_row, &mut lock_cols)?;
                    let Some(&(_, a_rd)) = entries_d.iter().find(|&&(r, _)| r == lock_row) else {
                        continue;
                    };
                    let dom = DomTarget {
                        col_d,
                        side,
                        target,
                        a_rd,
                        entries_d: &entries_d,
                        lock_cols: &lock_cols,
                    };
                    match try_dominate_from_row(state, dom, &mut entries_k, control) {
                        Ok(true) => {
                            tallies.cols_removed = tallies.cols_removed.saturating_add(1);
                            break;
                        }
                        Ok(false) => {}
                        Err(Error::LimitReached(stop)) => {
                            state.set_pass_cursor(1, idx);
                            return Ok(ControlFlow::Break(PresolveTerminal::Stopped(stop)));
                        }
                        Err(err) => return Err(err),
                    }
                }
            }
        }
        state.set_pass_cursor(1, (start + 1) % var_count);
        Ok(ControlFlow::Continue(tallies))
    }
}

fn shortest_locking_row(
    state: &PresolveState,
    entries_d: &[(LpRow, Coeff)],
    side: BoundSide,
) -> Result<Option<LpRow>, Error> {
    let mut best: Option<(usize, LpRow)> = None;
    for &(row, coeff) in entries_d {
        let row_iv = state.row_bounds(row)?;
        let locks = match side {
            BoundSide::Lower => {
                (coeff.get() > 0 && row_iv.lower().is_finite())
                    || (coeff.get() < 0 && row_iv.upper().is_finite())
            }
            BoundSide::Upper => {
                (coeff.get() > 0 && row_iv.upper().is_finite())
                    || (coeff.get() < 0 && row_iv.lower().is_finite())
            }
        };
        if !locks {
            continue;
        }
        let deg = state.row_degree(row)?;
        if best.is_none_or(|(bd, _)| deg < bd) {
            best = Some((deg, row));
        }
    }
    Ok(best.map(|(_, r)| r))
}

#[derive(Clone, Copy)]
struct DomTarget<'a> {
    col_d: LpCol,
    side: BoundSide,
    target: Coeff,
    a_rd: Coeff,
    entries_d: &'a [(LpRow, Coeff)],
    lock_cols: &'a [(LpCol, Coeff)],
}

#[derive(Clone, Copy)]
struct DomScale {
    side: BoundSide,
    sign_k: i128,
    num: i128,
    den: i128,
}

fn try_dominate_from_row(
    state: &mut PresolveState,
    dom: DomTarget<'_>,
    entries_k: &mut Vec<(LpRow, Coeff)>,
    control: &mut RunControl<'_>,
) -> Result<bool, Error> {
    let c_d = i128::from(state.min_obj(dom.col_d)?.get());
    for &(col_k, a_rk) in dom.lock_cols {
        if let Some(stop) = control.check_stop() {
            return Err(Error::LimitReached(stop));
        }
        if col_k == dom.col_d || !state.is_col_active(col_k) {
            continue;
        }
        let iv_k = state.var_bounds(col_k)?;
        let c_k = i128::from(state.min_obj(col_k)?.get());
        let Ok(g) = i128::try_from(gcd_u128(
            u128::from(dom.a_rd.get().unsigned_abs()),
            u128::from(a_rk.get().unsigned_abs()),
        )) else {
            continue;
        };
        let g = g.max(1);
        let num = i128::from(dom.a_rd.get().unsigned_abs()) / g;
        let den = i128::from(a_rk.get().unsigned_abs()) / g;

        for sign_k in [1_i128, -1_i128] {
            let k_unbounded = if sign_k > 0 {
                iv_k.upper().is_unbounded()
            } else {
                iv_k.lower().is_unbounded()
            };
            if !k_unbounded {
                continue;
            }
            // Quick check on the locking row sign before loading col_k entries.
            let delta_lock = match dom.side {
                BoundSide::Lower => {
                    sign_k * num * i128::from(a_rk.get()) - den * i128::from(dom.a_rd.get())
                }
                BoundSide::Upper => {
                    sign_k * num * i128::from(a_rk.get()) + den * i128::from(dom.a_rd.get())
                }
            };
            if delta_lock != 0 {
                continue;
            }
            let Some(cost_ok) = check_cost(dom.side, sign_k, num, den, c_k, c_d) else {
                continue;
            };
            if !cost_ok {
                continue;
            }
            let deg_k = state.col_degree(col_k)?;
            control.charge_ops_or_stop(
                CounterFamily::Scan,
                Ops::new(usize_to_u64(
                    deg_k.saturating_add(dom.entries_d.len()).max(1),
                )),
            )?;
            state.fill_col_entries(col_k, entries_k)?;
            entries_k.sort_unstable_by_key(|&(r, _)| r);
            let len_k = entries_k.len();
            let sort_k =
                len_k.saturating_mul(usize::BITS.saturating_sub(len_k.leading_zeros()) as usize);
            control
                .charge_ops_or_stop(CounterFamily::Scan, Ops::new(usize_to_u64(sort_k.max(1))))?;
            let scale = DomScale {
                side: dom.side,
                sign_k,
                num,
                den,
            };
            if check_all_rows(state, scale, dom.entries_d, entries_k)? {
                let _ = control.record(
                    CounterFamily::Propagation,
                    Ops::new(usize_to_u64(dom.entries_d.len().max(1))),
                );
                return state.try_fix_col(dom.col_d, dom.target);
            }
        }
    }
    Ok(false)
}

fn check_cost(
    side: BoundSide,
    sign_k: i128,
    num: i128,
    den: i128,
    c_k: i128,
    c_d: i128,
) -> Option<bool> {
    let lhs = sign_k.checked_mul(num)?.checked_mul(c_k)?;
    let rhs = den.checked_mul(c_d)?;
    Some(match side {
        BoundSide::Lower => lhs <= rhs,
        BoundSide::Upper => lhs.checked_add(rhs)? <= 0,
    })
}

fn check_all_rows(
    state: &PresolveState,
    scale: DomScale,
    entries_d: &[(LpRow, Coeff)],
    entries_k: &[(LpRow, Coeff)],
) -> Result<bool, Error> {
    let DomScale {
        side,
        sign_k,
        num,
        den,
    } = scale;
    let (mut i, mut j) = (0_usize, 0_usize);
    while i < entries_d.len() || j < entries_k.len() {
        let (row, a_d, a_k) = match (entries_d.get(i), entries_k.get(j)) {
            (Some(&(rd, vd)), Some(&(rk, vk))) => match rd.cmp(&rk) {
                Ordering::Less => {
                    i += 1;
                    (rd, i128::from(vd.get()), 0_i128)
                }
                Ordering::Greater => {
                    j += 1;
                    (rk, 0_i128, i128::from(vk.get()))
                }
                Ordering::Equal => {
                    i += 1;
                    j += 1;
                    (rd, i128::from(vd.get()), i128::from(vk.get()))
                }
            },
            (Some(&(rd, vd)), None) => {
                i += 1;
                (rd, i128::from(vd.get()), 0_i128)
            }
            (None, Some(&(rk, vk))) => {
                j += 1;
                (rk, 0_i128, i128::from(vk.get()))
            }
            (None, None) => break,
        };
        let Some(t_k) = sign_k.checked_mul(num).and_then(|v| v.checked_mul(a_k)) else {
            return Ok(false);
        };
        let Some(t_d) = den.checked_mul(a_d) else {
            return Ok(false);
        };
        let delta = match side {
            BoundSide::Lower => t_k.checked_sub(t_d),
            BoundSide::Upper => t_k.checked_add(t_d),
        };
        let Some(delta) = delta else {
            return Ok(false);
        };
        if delta != 0 {
            let row_iv = state.row_bounds(row)?;
            if delta > 0 && row_iv.upper().is_finite() {
                return Ok(false);
            }
            if delta < 0 && row_iv.lower().is_finite() {
                return Ok(false);
            }
        }
    }
    Ok(true)
}
