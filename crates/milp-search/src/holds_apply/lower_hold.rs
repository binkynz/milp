//! Single-level exact hold lowering, attached-row elision, and GCD coefficient scaling.

use num_traits::{Signed as _, ToPrimitive as _, Zero as _};

use milp_core::{domain, problem, util};
use milp_exact::{integer, number};

use super::face_fixings;
use crate::{self as search, bigint_math};

pub(super) fn lower_single_hold(
    source: &problem::Problem,
    cols: &mut [problem::column::Column],
    constraints: &mut Vec<Option<problem::constraint::Constraint>>,
    lvl_id: problem::objective::LevelId,
    limit: &number::Rational,
) -> Result<bool, search::SearchError> {
    let Some(listed) = source.objectives().level(lvl_id) else {
        return Ok(true);
    };
    let Some(obj) = source.objectives().objective(listed.objective()) else {
        return Ok(true);
    };

    let mut rhs_rat = limit.to_big_rational()
        - num_rational::BigRational::from_integer(num_bigint::BigInt::from(listed.offset()));
    let mut unfixed_terms = Vec::with_capacity(obj.terms().len());
    for &(col_id, coeff) in obj.terms() {
        if coeff == 0 {
            continue;
        }
        if let Some(fixed_val) = face_fixings::fixed_col_value(cols, col_id) {
            let delta = num_bigint::BigInt::from(coeff) * num_bigint::BigInt::from(fixed_val);
            rhs_rat -= num_rational::BigRational::from_integer(delta);
        } else {
            unfixed_terms.push((col_id, coeff));
        }
    }

    if unfixed_terms.is_empty() {
        clear_level_rows(constraints, lvl_id);
        return Ok(!rhs_rat.is_negative());
    }

    let all_integer = unfixed_terms.iter().all(|&(c, _)| {
        cols.get(c.slot())
            .is_some_and(|col| col.integrality() == problem::column::Integrality::Integer)
    });

    let (scaled_terms, rhs_i64) = if all_integer {
        simplify_integer_hold_row(&unfixed_terms, &rhs_rat)?
    } else {
        scale_fractional_hold_row(&unfixed_terms, &rhs_rat)?
    };

    if scaled_terms.len() == 1
        && let Some(&(col_id, coeff)) = scaled_terms.first()
        && let Some(col) = cols.get(col_id.slot())
    {
        let exact_singleton = if col.integrality() == problem::column::Integrality::Integer {
            integer_singleton_bound(i128::from(rhs_i64), coeff)
        } else if i128::from(rhs_i64) % i128::from(coeff) == 0 {
            let bound_128 = i128::from(rhs_i64) / i128::from(coeff);
            Some(if coeff > 0 {
                (domain::Side::Upper, bound_128)
            } else {
                (domain::Side::Lower, bound_128)
            })
        } else {
            None
        };

        if let Some((side, bound_128)) = exact_singleton
            && let Ok(bound_i64) = i64::try_from(bound_128)
            && domain::Bounds::admits(bound_128)
            && let Some(col_mut) = cols.get_mut(col_id.slot())
        {
            clear_level_rows(constraints, lvl_id);
            return face_fixings::tighten_column_side(col_mut, side, bound_i64);
        }
    }

    if update_existing_level_row(constraints, lvl_id, &scaled_terms, rhs_i64) {
        return Ok(true);
    }
    if let Some(attached_id) = listed.row()
        && try_elide_attached_row(cols, constraints, attached_id, &scaled_terms, rhs_i64)
    {
        return Ok(true);
    }

    let lin =
        problem::constraint::LinearConstraint::new(scaled_terms, domain::Range::AtMost(rhs_i64));
    constraints.push(Some(problem::constraint::Constraint::linear(
        lin,
        problem::constraint::Origin::Level(lvl_id),
    )));

    Ok(true)
}

/// Integer bound on `x` implied by `coeff * x <= rhs`: an upper bound when `coeff > 0`, a lower
/// bound when `coeff < 0`, and `None` when `coeff == 0` or the bound overflows `i128`.
pub(super) fn integer_singleton_bound(rhs: i128, coeff: i64) -> Option<(domain::Side, i128)> {
    let den = i128::from(coeff);
    if coeff > 0 {
        util::floor_div_i128(rhs, den).map(|bound| (domain::Side::Upper, bound))
    } else {
        util::ceil_div_i128(rhs, den).map(|bound| (domain::Side::Lower, bound))
    }
}

fn clear_level_rows(
    constraints: &mut [Option<problem::constraint::Constraint>],
    lvl_id: problem::objective::LevelId,
) {
    for slot in constraints.iter_mut() {
        if let Some(con) = slot
            && con.origin() == problem::constraint::Origin::Level(lvl_id)
        {
            *slot = None;
        }
    }
}

fn update_existing_level_row(
    constraints: &mut [Option<problem::constraint::Constraint>],
    lvl_id: problem::objective::LevelId,
    scaled_terms: &[(problem::column::Id, i64)],
    rhs_i64: i64,
) -> bool {
    let mut updated = false;
    for slot in constraints.iter_mut() {
        let Some(con) = slot.as_ref() else {
            continue;
        };
        if con.origin() != problem::constraint::Origin::Level(lvl_id) {
            continue;
        }
        if !updated {
            let effective_rhs = if let Some(cur_lin) = con.as_linear()
                && cur_lin.terms() == scaled_terms
                && let domain::Range::AtMost(cur_hi) = cur_lin.range()
            {
                cur_hi.min(rhs_i64)
            } else {
                rhs_i64
            };
            let lin = problem::constraint::LinearConstraint::new(
                scaled_terms.to_vec(),
                domain::Range::AtMost(effective_rhs),
            );
            *slot = Some(problem::constraint::Constraint::linear(
                lin,
                problem::constraint::Origin::Level(lvl_id),
            ));
            updated = true;
        } else {
            *slot = None;
        }
    }

    updated
}

fn try_elide_attached_row(
    cols: &[problem::column::Column],
    constraints: &mut [Option<problem::constraint::Constraint>],
    attached_id: problem::constraint::Id,
    held_terms: &[(problem::column::Id, i64)],
    held_rhs: i64,
) -> bool {
    let Some(slot) = constraints.get_mut(attached_id.slot()) else {
        return false;
    };
    let Some(con) = slot.as_ref() else {
        return false;
    };
    let Some(lin) = con.as_linear() else {
        return false;
    };

    let mut fixed_shift = 0_i128;
    let mut att_unfixed = Vec::with_capacity(lin.terms().len());
    for &(col_id, coeff) in lin.terms() {
        if coeff == 0 {
            continue;
        }
        if let Some(fixed_val) = face_fixings::fixed_col_value(cols, col_id) {
            let Some(prod) = i128::from(coeff).checked_mul(i128::from(fixed_val)) else {
                return false;
            };
            let Some(next) = fixed_shift.checked_add(prod) else {
                return false;
            };
            fixed_shift = next;
        } else {
            att_unfixed.push((col_id, coeff));
        }
    }

    let Some(scale_rat) = proportional_positive_ratio(&att_unfixed, held_terms) else {
        return false;
    };
    let (rhs_num, rhs_den) = (
        scale_rat.numer() * num_bigint::BigInt::from(held_rhs),
        scale_rat.denom().clone(),
    );
    let (lo, hi) = lin.range().bounds();

    let unfixed_all_int = att_unfixed.iter().all(|&(c, _)| {
        cols.get(c.slot())
            .is_some_and(|col| col.integrality() == problem::column::Integrality::Integer)
    });
    let adj_ub_big = if unfixed_all_int {
        bigint_math::floor_div(&rhs_num, &rhs_den)
    } else if (&rhs_num % &rhs_den).is_zero() {
        &rhs_num / &rhs_den
    } else {
        return false;
    };

    let Some(adj_ub) = num_bigint::BigInt::to_i128(&adj_ub_big) else {
        return false;
    };
    let Some(full_ub) = adj_ub.checked_add(fixed_shift) else {
        return false;
    };
    let Ok(full_ub_i64) = i64::try_from(full_ub) else {
        return false;
    };

    let new_hi = Some(hi.map_or(full_ub_i64, |cur| cur.min(full_ub_i64)));
    let next_range = match (lo, new_hi) {
        (Some(l), Some(u)) if l > u => return false,
        (Some(l), Some(u)) if l == u => domain::Range::Equal(l),
        (Some(l), Some(u)) => match domain::Range::between(l, u) {
            Ok(r) => r,
            Err(_) => return false,
        },
        (None, Some(u)) => domain::Range::AtMost(u),
        (Some(l), None) => domain::Range::AtLeast(l),
        (None, None) => return false,
    };

    let updated = problem::constraint::LinearConstraint::new(lin.terms().to_vec(), next_range);
    *slot = Some(problem::constraint::Constraint::linear(
        updated,
        con.origin(),
    ));

    true
}

fn proportional_positive_ratio(
    att_terms: &[(problem::column::Id, i64)],
    held_terms: &[(problem::column::Id, i64)],
) -> Option<num_rational::BigRational> {
    if att_terms.len() != held_terms.len() || att_terms.is_empty() {
        return None;
    }
    let mut ratio: Option<num_rational::BigRational> = None;
    for (&(c_a, v_a), &(c_h, v_h)) in att_terms.iter().zip(held_terms.iter()) {
        if c_a != c_h || v_h == 0 || v_a == 0 {
            return None;
        }
        let r = num_rational::BigRational::new(
            num_bigint::BigInt::from(v_a),
            num_bigint::BigInt::from(v_h),
        );
        if !r.is_positive() {
            return None;
        }
        match &ratio {
            None => ratio = Some(r),
            Some(expected) if *expected != r => return None,
            Some(_) => {}
        }
    }

    ratio
}

fn simplify_integer_hold_row(
    terms: &[(problem::column::Id, i64)],
    rhs_rat: &num_rational::BigRational,
) -> Result<(Vec<(problem::column::Id, i64)>, i64), search::SearchError> {
    let rhs_floor = floor_big_rational(rhs_rat);
    let g = gcd_coeffs_bigint(terms);
    let div_rhs = if g > num_bigint::BigInt::from(1_i64) {
        bigint_math::floor_div(&rhs_floor, &g)
    } else {
        rhs_floor
    };
    let div_terms: Option<Vec<(problem::column::Id, i64)>> = terms
        .iter()
        .map(|&(c, a)| {
            let scaled = num_bigint::BigInt::from(a) / &g;
            i64::try_from(&scaled)
                .ok()
                .filter(|&v| domain::Coefficient::admits(i128::from(v)))
                .map(|v| (c, v))
        })
        .collect();
    if let (Some(st), Ok(rhs_i64)) = (div_terms, i64::try_from(&div_rhs))
        && domain::Bounds::admits(i128::from(rhs_i64))
    {
        return Ok((st, rhs_i64));
    }

    Err(search::SearchError::Model {
        detail: "integer lexicographic hold RHS exceeds representable i64 range".to_owned(),
    })
}

fn scale_fractional_hold_row(
    terms: &[(problem::column::Id, i64)],
    rhs_rat: &num_rational::BigRational,
) -> Result<(Vec<(problem::column::Id, i64)>, i64), search::SearchError> {
    let n = rhs_rat.numer().clone();
    let d = rhs_rat.denom().clone();
    let row_gcd = gcd_coeffs_bigint(terms);
    let g_all = integer::gcd_bigint(&row_gcd, &n);
    let g_all = if g_all.is_zero() {
        num_bigint::BigInt::from(1_i64)
    } else {
        g_all
    };

    let scaled_rhs = &n / &g_all;
    let Some(rhs_i64) = i64::try_from(&scaled_rhs)
        .ok()
        .filter(|&rhs| domain::Bounds::admits(i128::from(rhs)))
    else {
        return Err(search::SearchError::Model {
            detail: "fractional lexicographic hold RHS exceeds the row-side limit".to_owned(),
        });
    };

    let mut out_terms = Vec::with_capacity(terms.len());
    for &(col, a) in terms {
        let num = num_bigint::BigInt::from(a) * &d;
        let coeff_big = num / &g_all;
        let Ok(coeff_i64) = i64::try_from(&coeff_big) else {
            return Err(search::SearchError::Model {
                detail: "fractional lexicographic hold scaling exceeds coefficient range"
                    .to_owned(),
            });
        };
        if !domain::Coefficient::admits(i128::from(coeff_i64)) {
            return Err(search::SearchError::Model {
                detail: "fractional lexicographic hold coefficient exceeds 2^46 limit".to_owned(),
            });
        }
        out_terms.push((col, coeff_i64));
    }

    Ok((out_terms, rhs_i64))
}

fn gcd_coeffs_bigint(terms: &[(problem::column::Id, i64)]) -> num_bigint::BigInt {
    let mut g = num_bigint::BigInt::zero();
    for &(_, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        g = if g.is_zero() {
            num_bigint::BigInt::from(coeff).abs()
        } else {
            integer::gcd_bigint(&g, &num_bigint::BigInt::from(coeff))
        };
        if g == num_bigint::BigInt::from(1_i64) {
            return g;
        }
    }

    if g.is_zero() {
        num_bigint::BigInt::from(1_i64)
    } else {
        g
    }
}

fn floor_big_rational(r: &num_rational::BigRational) -> num_bigint::BigInt {
    bigint_math::floor_div(r.numer(), r.denom())
}

#[cfg(test)]
mod tests {
    use milp_core::domain;

    #[test]
    fn integer_singleton_bound_rounds_inward_and_rejects_undefined_quotients() {
        let bound = super::integer_singleton_bound;

        // 3x <= 7, 3x <= -7, -3x <= 7, -3x <= -7.
        assert_eq!(bound(7, 3), Some((domain::Side::Upper, 2)));
        assert_eq!(bound(-7, 3), Some((domain::Side::Upper, -3)));
        assert_eq!(bound(7, -3), Some((domain::Side::Lower, -2)));
        assert_eq!(bound(-7, -3), Some((domain::Side::Lower, 3)));

        assert_eq!(bound(7, 0), None);
        assert_eq!(bound(i128::MIN, -1), None);
    }
}
