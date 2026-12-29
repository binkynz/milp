//! Pass: exact two-column dominance scanning the shortest locking row with zero-allocation
//! `i128` cross-multiplied cost and row checks.

use std::cmp::Ordering;
use std::ops::ControlFlow;

use milp_core::clock::{CounterFamily, Ops, RunControl};
use milp_core::coord::{LpCol, LpRow};
use milp_core::domain::{BoundSide, Coeff, Sign};
use milp_core::index::TableKind;
use milp_core::util::usize_to_u64;
use milp_exact::integer::gcd_u128;

use crate::error::Error;
use crate::presolve::state::PresolveState;
use crate::presolve::{PassStats, PresolveTerminal, PresolveWorkspace};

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
    sign_k: Sign,
    num: i128,
    den: i128,
}

impl DomScale {
    fn check_cost(self, c_k: i128, c_d: i128) -> Option<bool> {
        let lhs = self
            .sign_k
            .as_i128()
            .checked_mul(self.num)?
            .checked_mul(c_k)?;
        let rhs = self.den.checked_mul(c_d)?;
        Some(match self.side {
            BoundSide::Lower => lhs <= rhs,
            BoundSide::Upper => lhs.checked_add(rhs)? <= 0,
        })
    }
}

impl PresolveState {
    /// Fixes variables strictly dominated by another variable that is unbounded in its compensating
    /// direction, guaranteeing exact dual and Farkas validity without changing multipliers.
    pub(in crate::presolve) fn run_dominance_pass(
        &mut self,
        ws: &mut PresolveWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<ControlFlow<PresolveTerminal, PassStats>, Error> {
        let mut tallies = PassStats::default();
        let var_count = self.orig_var_count();
        if var_count == 0 {
            return Ok(ControlFlow::Continue(tallies));
        }
        let start = self.dominance_cursor() % var_count;
        let entries_d = &mut ws.col_buf;
        let mut entries_k = Vec::new();
        let lock_cols = &mut ws.row_buf;

        for off in 0..var_count {
            let idx = (start + off) % var_count;
            if let Some(stop) = control.check_stop() {
                self.set_dominance_cursor(idx);
                return Ok(ControlFlow::Break(PresolveTerminal::Stopped(stop)));
            }
            let col_d = LpCol::new(TableKind::Columns.check_u32(idx)?);
            if !self.is_col_active(col_d) || self.col_degree(col_d)? == 0 {
                continue;
            }
            let iv_d = self.var_bounds(col_d)?;
            if iv_d.lower().is_finite() && iv_d.lower() == iv_d.upper() {
                continue;
            }
            self.fill_col_entries(col_d, entries_d)?;
            entries_d.sort_unstable_by_key(|&(r, _)| r);
            let deg_d = entries_d.len();
            let sort_d =
                deg_d.saturating_mul(usize::BITS.saturating_sub(deg_d.leading_zeros()) as usize);
            if let Err(stop) = control.charge_ops_or_stop(
                CounterFamily::Scan,
                Ops::new(usize_to_u64(deg_d.saturating_add(sort_d).max(1))),
            ) {
                self.set_dominance_cursor(idx);
                return Ok(ControlFlow::Break(PresolveTerminal::Stopped(stop)));
            }

            for (side, bound_opt) in [
                (BoundSide::Lower, iv_d.lower().as_finite().copied()),
                (BoundSide::Upper, iv_d.upper().as_finite().copied()),
            ] {
                let Some(target) = bound_opt else {
                    continue;
                };
                if let Some(lock_row) = self.shortest_locking_row(entries_d, side)? {
                    let row_deg = self.row_degree(lock_row)?;
                    if let Err(stop) = control.charge_ops_or_stop(
                        CounterFamily::Scan,
                        Ops::new(usize_to_u64(row_deg.max(1))),
                    ) {
                        self.set_dominance_cursor(idx);
                        return Ok(ControlFlow::Break(PresolveTerminal::Stopped(stop)));
                    }
                    if row_deg < 2 {
                        continue;
                    }
                    self.fill_row_entries(lock_row, lock_cols)?;
                    let Some(&(_, a_rd)) = entries_d.iter().find(|&&(r, _)| r == lock_row) else {
                        continue;
                    };
                    let dom = DomTarget {
                        col_d,
                        side,
                        target,
                        a_rd,
                        entries_d,
                        lock_cols,
                    };
                    match self.try_dominate_from_row(dom, &mut entries_k, control) {
                        Ok(true) => {
                            tallies.cols_removed = tallies.cols_removed.saturating_add(1);
                            break;
                        }
                        Ok(false) => {}
                        Err(Error::LimitReached(stop)) => {
                            self.set_dominance_cursor(idx);
                            return Ok(ControlFlow::Break(PresolveTerminal::Stopped(stop)));
                        }
                        Err(err) => return Err(err),
                    }
                }
            }
        }
        self.set_dominance_cursor((start + 1) % var_count);
        Ok(ControlFlow::Continue(tallies))
    }

    fn shortest_locking_row(
        &self,
        entries_d: &[(LpRow, Coeff)],
        side: BoundSide,
    ) -> Result<Option<LpRow>, Error> {
        let mut best: Option<(usize, LpRow)> = None;
        for &(row, coeff) in entries_d {
            let row_iv = self.row_bounds(row)?;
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
            let deg = self.row_degree(row)?;
            if best.is_none_or(|(bd, _)| deg < bd) {
                best = Some((deg, row));
            }
        }
        Ok(best.map(|(_, r)| r))
    }

    fn try_dominate_from_row(
        &mut self,
        dom: DomTarget<'_>,
        entries_k: &mut Vec<(LpRow, Coeff)>,
        control: &mut RunControl<'_>,
    ) -> Result<bool, Error> {
        let c_d = i128::from(self.min_obj(dom.col_d)?.get());
        for &(col_k, a_rk) in dom.lock_cols {
            if let Some(stop) = control.check_stop() {
                return Err(Error::LimitReached(stop));
            }
            if col_k == dom.col_d || !self.is_col_active(col_k) {
                continue;
            }
            let iv_k = self.var_bounds(col_k)?;
            let c_k = i128::from(self.min_obj(col_k)?.get());
            let Ok(g) = i128::try_from(gcd_u128(
                u128::from(dom.a_rd.get().unsigned_abs()),
                u128::from(a_rk.get().unsigned_abs()),
            )) else {
                continue;
            };
            let g = g.max(1);
            let num = i128::from(dom.a_rd.get().unsigned_abs()) / g;
            let den = i128::from(a_rk.get().unsigned_abs()) / g;

            for sign_k in [Sign::Pos, Sign::Neg] {
                let k_unbounded = match sign_k {
                    Sign::Pos => iv_k.upper().is_unbounded(),
                    Sign::Neg => iv_k.lower().is_unbounded(),
                };
                if !k_unbounded {
                    continue;
                }
                // Quick check on the locking row sign before loading col_k entries.
                let s = sign_k.as_i128();
                let delta_lock = match dom.side {
                    BoundSide::Lower => {
                        s * num * i128::from(a_rk.get()) - den * i128::from(dom.a_rd.get())
                    }
                    BoundSide::Upper => {
                        s * num * i128::from(a_rk.get()) + den * i128::from(dom.a_rd.get())
                    }
                };
                if delta_lock != 0 {
                    continue;
                }
                let scale = DomScale {
                    side: dom.side,
                    sign_k,
                    num,
                    den,
                };
                if scale.check_cost(c_k, c_d) != Some(true) {
                    continue;
                }
                let deg_k = self.col_degree(col_k)?;
                control.charge_ops_or_stop(
                    CounterFamily::Scan,
                    Ops::new(usize_to_u64(
                        deg_k.saturating_add(dom.entries_d.len()).max(1),
                    )),
                )?;
                self.fill_col_entries(col_k, entries_k)?;
                entries_k.sort_unstable_by_key(|&(r, _)| r);
                let len_k = entries_k.len();
                let sort_k = len_k
                    .saturating_mul(usize::BITS.saturating_sub(len_k.leading_zeros()) as usize);
                control.charge_ops_or_stop(
                    CounterFamily::Scan,
                    Ops::new(usize_to_u64(sort_k.max(1))),
                )?;
                if self.check_all_dom_rows(scale, dom.entries_d, entries_k)? {
                    let _ = control.record(
                        CounterFamily::Propagation,
                        Ops::new(usize_to_u64(dom.entries_d.len().max(1))),
                    );
                    return self.try_fix_col(dom.col_d, dom.target);
                }
            }
        }
        Ok(false)
    }

    fn check_all_dom_rows(
        &self,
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
        let s = sign_k.as_i128();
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
            let Some(t_k) = s.checked_mul(num).and_then(|v| v.checked_mul(a_k)) else {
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
                let row_iv = self.row_bounds(row)?;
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
}
