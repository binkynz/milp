//! Activity-based exact variable bound tightening helper for [`super::super::PresolvePassId::ForcingRow`].

use milp_core::clock::{CounterFamily, Ops};
use milp_core::domain::{BoundSide, Endpoint, Interval};
use milp_core::util::usize_to_u64;
use milp_exact::wide::Wide;

use crate::engine::presolve::activity::exact_div_coeff;
use crate::engine::presolve::ops::RecoveryOp;
use crate::engine::presolve::passes::PresolveWorkspace;
use crate::engine::presolve::state::PresolveState;
use crate::engine::presolve::{PassStats, PresolveTerminal};
use crate::engine::types::{Coeff, Error, LpCol, LpRow, RunControl};

fn finite_term(coeff: Coeff, ep: Endpoint<Coeff>) -> Option<Wide> {
    ep.as_finite()
        .map(|&v| Wide::from_i128(i128::from(coeff.get()) * i128::from(v.get())))
}

enum BoundTightenStep {
    Infeasible(PresolveTerminal),
    Tightened(Interval<Coeff>, (BoundSide, Coeff)),
    Unchanged,
}

#[derive(Clone, Copy)]
struct TightenBound {
    row_bound: Endpoint<Coeff>,
    excl_sum: Wide,
    excl_inf: u32,
    extreme_ep: Endpoint<Coeff>,
    from_lower: bool,
}

fn try_tighten_from_row_bound(
    row: LpRow,
    coeff: Coeff,
    next: Interval<Coeff>,
    spec: TightenBound,
) -> BoundTightenStep {
    let Endpoint::Finite(r_val) = spec.row_bound else {
        return BoundTightenStep::Unchanged;
    };
    if spec.excl_inf != 0 {
        return BoundTightenStep::Unchanged;
    }
    let Some(rhs) = Wide::from_i64(r_val.get()).checked_sub(&spec.excl_sum) else {
        return BoundTightenStep::Unchanged;
    };
    if let Some(term) = finite_term(coeff, spec.extreme_ep) {
        let violated = if spec.from_lower {
            term < rhs
        } else {
            term > rhs
        };
        if violated {
            let ray_sign = if spec.from_lower { 1 } else { -1 };
            return BoundTightenStep::Infeasible(PresolveTerminal::Infeasible(vec![(
                row, ray_sign,
            )]));
        }
    }
    let Some(bound) = exact_div_coeff(rhs, coeff) else {
        return BoundTightenStep::Unchanged;
    };
    let side = match (spec.from_lower, coeff.get() > 0) {
        (true, true) | (false, false) => BoundSide::Lower,
        (true, false) | (false, true) => BoundSide::Upper,
    };
    match PresolveState::tighten_interval_side(next, side, bound) {
        Some((cand, true)) => BoundTightenStep::Tightened(cand, (side, bound)),
        _ => BoundTightenStep::Unchanged,
    }
}

pub(super) fn tighten_row_vars(
    state: &mut PresolveState,
    row: LpRow,
    row_iv: Interval<Coeff>,
    ws: &mut PresolveWorkspace,
    tallies: &mut PassStats,
    control: &mut RunControl<'_>,
) -> Result<Option<PresolveTerminal>, Error> {
    let PresolveWorkspace {
        row_buf, col_buf, ..
    } = ws;
    state.fill_row_entries(row, row_buf)?;
    for &(col, coeff) in row_buf.iter() {
        if let Some(stop) = control.check_stop() {
            return Err(Error::LimitReached(stop));
        }
        let col_iv = state.var_bounds(col)?;
        if col_iv.lower() == col_iv.upper() {
            continue;
        }
        let Some(excl) = state.activity_excluding(row, coeff, col_iv) else {
            continue;
        };
        let (min_ep, max_ep) = if coeff.get() > 0 {
            (*col_iv.lower(), *col_iv.upper())
        } else {
            (*col_iv.upper(), *col_iv.lower())
        };
        let mut next = col_iv;
        let lo_fix = match try_tighten_from_row_bound(
            row,
            coeff,
            next,
            TightenBound {
                row_bound: *row_iv.lower(),
                excl_sum: excl.hi,
                excl_inf: excl.hi_inf,
                extreme_ep: max_ep,
                from_lower: true,
            },
        ) {
            BoundTightenStep::Infeasible(term) => return Ok(Some(term)),
            BoundTightenStep::Tightened(cand, fix) => {
                next = cand;
                Some(fix)
            }
            BoundTightenStep::Unchanged => None,
        };
        let hi_fix = match try_tighten_from_row_bound(
            row,
            coeff,
            next,
            TightenBound {
                row_bound: *row_iv.upper(),
                excl_sum: excl.lo,
                excl_inf: excl.lo_inf,
                extreme_ep: min_ep,
                from_lower: false,
            },
        ) {
            BoundTightenStep::Infeasible(term) => return Ok(Some(term)),
            BoundTightenStep::Tightened(cand, fix) => {
                next = cand;
                Some(fix)
            }
            BoundTightenStep::Unchanged => None,
        };

        // In LP presolve, turning an unbounded endpoint into a finite implied bound from an
        // active row creates redundant boxed breakpoints that trigger BFRT churn. Commit when
        // the variable is fixed, or only for sides that were already finite.
        let is_fixed = next.lower() == next.upper();
        let (keep_lo, keep_hi) = if is_fixed {
            (lo_fix, hi_fix)
        } else {
            let keep = |fix: Option<(BoundSide, Coeff)>| match fix {
                Some((BoundSide::Lower, b)) if col_iv.lower().is_finite() => {
                    Some((BoundSide::Lower, b))
                }
                Some((BoundSide::Upper, b)) if col_iv.upper().is_finite() => {
                    Some((BoundSide::Upper, b))
                }
                Some(_) | None => None,
            };
            (keep(lo_fix), keep(hi_fix))
        };
        if keep_lo.is_some() || keep_hi.is_some() {
            let mut commit_iv = col_iv;
            for &(side, b) in [keep_lo, keep_hi].iter().flatten() {
                if let Some((cand, _)) = PresolveState::tighten_interval_side(commit_iv, side, b) {
                    commit_iv = cand;
                }
            }
            commit_row_fixing(
                state,
                RowFixing {
                    row,
                    col,
                    coeff,
                    next: commit_iv,
                    lo_fix: keep_lo,
                    hi_fix: keep_hi,
                },
                col_buf,
                tallies,
                control,
            )?;
        }
    }
    Ok(None)
}

#[derive(Clone, Copy)]
struct RowFixing {
    row: LpRow,
    col: LpCol,
    coeff: Coeff,
    next: Interval<Coeff>,
    lo_fix: Option<(BoundSide, Coeff)>,
    hi_fix: Option<(BoundSide, Coeff)>,
}

fn commit_row_fixing(
    state: &mut PresolveState,
    fix: RowFixing,
    col_buf: &mut Vec<(LpRow, Coeff)>,
    tallies: &mut PassStats,
    control: &mut RunControl<'_>,
) -> Result<(), Error> {
    let min_obj = state.min_obj(fix.col)?;
    state.fill_col_entries(fix.col, col_buf)?;
    control.charge_ops_or_stop(
        CounterFamily::Propagation,
        Ops::new(usize_to_u64(col_buf.len().max(1))),
    )?;
    let other_entries: Vec<_> = col_buf
        .iter()
        .copied()
        .filter(|&(r, _)| r != fix.row)
        .collect();
    state.set_var_bounds(fix.col, fix.next)?;
    for &(side, new_bound) in [fix.lo_fix, fix.hi_fix].iter().flatten() {
        state.record_op(RecoveryOp::TightenByRow {
            row: fix.row,
            col: fix.col,
            coeff: fix.coeff,
            side,
            new_bound,
            min_obj,
            other_entries: other_entries.clone(),
        });
        tallies.bounds_tightened = tallies.bounds_tightened.saturating_add(1);
    }
    Ok(())
}
