//! Exact rational basis vertex reconstruction for continuous LP completion.

use num_traits::Zero as _;

use milp_core::{clock, domain};
use milp_exact::{linear, number, value};
use milp_lp::reconstruct;
use milp_simplex::session as simplex_session;

use crate::kernel::model;
use crate::lp_bridge::{completion, session};

/// Reconstructs exact continuous variable values from the tight basis rows of `basis_snap`.
pub(crate) fn reconstruct_basis_rationals(
    ctx: &completion::CompletionAttemptCtx<'_>,
    basis_snap: &simplex_session::snapshot::Snapshot,
    dixon_limit: linear::Limit,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<Vec<number::Rational>> {
    let (km, cont_cols, reduced_rows, s_cols) =
        (ctx.km, ctx.cont_cols, ctx.reduced_rows, ctx.s_cols);
    let mut fixed: Vec<Option<i64>> = Vec::with_capacity(cont_cols.len());
    let mut basic_slot: Vec<Option<usize>> = vec![None; cont_cols.len()];
    let mut basic_cols: Vec<usize> = Vec::new();

    for (c_idx, (&orig_slot, &sid)) in cont_cols.iter().zip(s_cols.iter()).enumerate() {
        let spec = km.columns().get(orig_slot)?;
        let st = basis_snap.status(sid)?;
        let val = match st {
            simplex_session::snapshot::Status::Basic => {
                let b_idx = basic_cols.len();
                if let Some(slot) = basic_slot.get_mut(c_idx) {
                    *slot = Some(b_idx);
                }
                basic_cols.push(c_idx);
                None
            }
            simplex_session::snapshot::Status::Lower => match spec.lower {
                domain::Endpoint::Finite(v) => Some(v),
                domain::Endpoint::Free => {
                    if spec.upper.is_free() {
                        Some(0)
                    } else {
                        None
                    }
                }
            },
            simplex_session::snapshot::Status::Upper => match spec.upper {
                domain::Endpoint::Finite(v) => Some(v),
                domain::Endpoint::Free => {
                    if spec.lower.is_free() {
                        Some(0)
                    } else {
                        None
                    }
                }
            },
        };
        if st != simplex_session::snapshot::Status::Basic && val.is_none() {
            return None;
        }
        fixed.push(val);
    }

    let mut system = reconstruct::DirectLinearSystem::with_capacity(basic_cols.len());
    let mut row_terms: Vec<(usize, i64)> = Vec::new();
    for (r_idx, r) in reduced_rows.iter().enumerate() {
        let Ok(raw_r_u32) = u32::try_from(r_idx) else {
            return None;
        };
        let Some(row_st) = basis_snap.row_status_at(raw_r_u32) else {
            continue;
        };
        if row_st == simplex_session::snapshot::Status::Basic {
            continue;
        }
        let (lo, hi) = clipped_row_bounds(&r.terms, km, cont_cols, r.range);
        let rhs_i128 = match row_st {
            simplex_session::snapshot::Status::Lower => lo?,
            simplex_session::snapshot::Status::Upper => hi?,
            simplex_session::snapshot::Status::Basic => return None,
        };
        let mut rhs = reconstruct::RhsAcc::new(rhs_i128);
        row_terms.clear();
        for &(c_idx, coeff) in &r.terms {
            match fixed.get(c_idx).copied().flatten() {
                Some(fv) => rhs.sub_prod(coeff, fv),
                None => {
                    let b_idx = basic_slot.get(c_idx).copied().flatten()?;
                    row_terms.push((b_idx, coeff));
                }
            }
        }
        system.push_row(&row_terms, rhs.into_bigint());
    }

    if basic_cols.is_empty() && system.row_count() == 0 {
        let vals = fixed
            .into_iter()
            .map(|v| {
                number::Rational::from_value(value::Value::from_i128(i128::from(v.unwrap_or(0))))
            })
            .collect();
        return Some(vals);
    }

    if system.row_count() < basic_cols.len() {
        return None;
    }

    let eq_nnz = system.nnz();
    let base_ops = u64::try_from(basic_cols.len().saturating_add(eq_nnz))
        .unwrap_or(u64::MAX)
        .max(1);

    let mut out = Vec::with_capacity(cont_cols.len());
    if system.row_count() == basic_cols.len() {
        let (numerators, common_den) = session::exact::solve_square_linear_metered(
            &system,
            basic_cols.len(),
            base_ops,
            dixon_limit,
            cancel,
            clock,
        )?;
        let mut numer_iter = numerators.into_iter().enumerate();
        for (c_idx, &mv) in fixed.iter().enumerate() {
            match mv {
                Some(v) => out.push(number::Rational::from_value(value::Value::from_i128(
                    i128::from(v),
                ))),
                None => {
                    let b_idx = basic_slot.get(c_idx).copied().flatten()?;
                    let (expected_idx, numer) = numer_iter.next()?;
                    debug_assert_eq!(expected_idx, b_idx);
                    out.push(reconstruct::rational_from_scaled_numerator(
                        numer,
                        &common_den,
                    )?);
                }
            }
        }
    } else {
        let eqs = system.into_rational_equations();
        let Some(solved) = linear::solve_rational_scaled_with(
            eqs,
            linear::DixonPolicy::AlwaysFirst,
            dixon_limit,
            cancel.map(clock::CancelToken::as_atomic),
        ) else {
            session::exact::record_factorisation_failure(clock, dixon_limit, base_ops);
            return None;
        };
        let (numer_map, common_den) = solved.solution;
        clock.record(
            clock::CounterFamily::Factorisation,
            session::exact::scaled_solve_ops(solved.markowitz_ops, &common_den, base_ops),
        );
        if common_den.is_zero() {
            return None;
        }
        for (c_idx, &mv) in fixed.iter().enumerate() {
            match mv {
                Some(v) => out.push(number::Rational::from_value(value::Value::from_i128(
                    i128::from(v),
                ))),
                None => {
                    let b_idx = basic_slot.get(c_idx).copied().flatten()?;
                    let numer = numer_map.get(&b_idx)?.clone();
                    out.push(reconstruct::rational_from_scaled_numerator(
                        numer,
                        &common_den,
                    )?);
                }
            }
        }
    }

    Some(out)
}

fn clipped_row_bounds(
    terms: &[(usize, i64)],
    km: &model::Model,
    cont_cols: &[usize],
    range: domain::Range,
) -> (Option<i128>, Option<i128>) {
    let mut act_lo: Option<i128> = Some(0);
    let mut act_hi: Option<i128> = Some(0);
    for &(c_idx, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let Some(spec) = cont_cols
            .get(c_idx)
            .and_then(|&orig_slot| km.columns().get(orig_slot))
        else {
            act_lo = None;
            act_hi = None;
            break;
        };
        let col_lo = match spec.lower {
            domain::Endpoint::Finite(v) => Some(v),
            domain::Endpoint::Free => None,
        };
        let col_hi = match spec.upper {
            domain::Endpoint::Finite(v) => Some(v),
            domain::Endpoint::Free => None,
        };
        let (min_end, max_end) = if coeff > 0 {
            (col_lo, col_hi)
        } else {
            (col_hi, col_lo)
        };
        act_lo = match (act_lo, min_end) {
            (Some(acc), Some(v)) => i128::from(coeff)
                .checked_mul(i128::from(v))
                .and_then(|t| acc.checked_add(t)),
            _ => None,
        };
        act_hi = match (act_hi, max_end) {
            (Some(acc), Some(v)) => i128::from(coeff)
                .checked_mul(i128::from(v))
                .and_then(|t| acc.checked_add(t)),
            _ => None,
        };
    }

    let (req_lo, req_hi) = range.bounds();
    let eff_lo = match (req_lo.map(i128::from), act_lo) {
        (Some(r), Some(a)) => Some(r.max(a)),
        (Some(r), None) => Some(r),
        (None, Some(a)) => Some(a),
        (None, None) => None,
    };
    let eff_hi = match (req_hi.map(i128::from), act_hi) {
        (Some(r), Some(a)) => Some(r.min(a)),
        (Some(r), None) => Some(r),
        (None, Some(a)) => Some(a),
        (None, None) => None,
    };

    (eff_lo, eff_hi)
}
