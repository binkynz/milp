//! Exact rational candidate, indicator, and cardinality verification helpers.

use num_traits::Zero as _;

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{column, constraint};
use milp_exact::number;
use milp_lp::verify as lp_verify;

use crate::kernel::model;
use crate::lp_bridge::completion;

/// Independently verifies exact rational assignments `values` against all bounds, linear
/// constraints, indicators, and cardinalities in `km`, charging one
/// [`clock::CounterFamily::Propagation`] unit per column and per constraint nonzero to `clock`:
/// acceptance decisions steer the search, so they are priced.
pub fn verify_exact_rational_candidate(
    km: &model::Model,
    values: &[number::Rational],
    clock: &mut clock::DetClock,
) -> Result<(), super::VerifyError> {
    if values.len() != km.num_cols() {
        return Err(super::VerifyError::RationalCandidateInvalid);
    }

    let mut integer_vals: Vec<i128> = Vec::with_capacity(values.len());
    for (col_spec, q) in km.columns().iter().zip(values.iter()) {
        clock.record(clock::CounterFamily::Propagation, 1);
        if col_spec.integrality == column::Integrality::Integer {
            if !q.is_integer() {
                return Err(super::VerifyError::RationalCandidateInvalid);
            }
            let Some(v) = q.as_i128() else {
                return Err(super::VerifyError::RationalCandidateInvalid);
            };
            integer_vals.push(v);
        }
        if let Some(x_i128) = q.as_i128() {
            if let domain::Endpoint::Finite(lo) = col_spec.lower
                && x_i128 < i128::from(lo)
            {
                return Err(super::VerifyError::RationalCandidateInvalid);
            }
            if let domain::Endpoint::Finite(hi) = col_spec.upper
                && x_i128 > i128::from(hi)
            {
                return Err(super::VerifyError::RationalCandidateInvalid);
            }
        } else {
            let q_big = q.to_big_rational();
            if let domain::Endpoint::Finite(lo) = col_spec.lower
                && q_big < num_rational::BigRational::from_integer(num_bigint::BigInt::from(lo))
            {
                return Err(super::VerifyError::RationalCandidateInvalid);
            }
            if let domain::Endpoint::Finite(hi) = col_spec.upper
                && q_big > num_rational::BigRational::from_integer(num_bigint::BigInt::from(hi))
            {
                return Err(super::VerifyError::RationalCandidateInvalid);
            }
        }
    }

    let all_int_i128 = integer_vals.len() == values.len();
    if all_int_i128 {
        for (row_slot, row_spec) in km.linear_rows().iter().enumerate() {
            let terms = km.linear_terms(row_slot);
            clock.record(
                clock::CounterFamily::Propagation,
                u64::try_from(terms.len().max(1)).unwrap_or(u64::MAX),
            );
            let mut acc = Some(0_i128);
            for term in terms {
                let Some(&v) = integer_vals.get(term.column.slot()) else {
                    return Err(super::VerifyError::RationalCandidateInvalid);
                };
                if v != 0 && term.coeff != 0 {
                    acc = acc.and_then(|a| {
                        i128::from(term.coeff)
                            .checked_mul(v)
                            .and_then(|p| a.checked_add(p))
                    });
                    if acc.is_none() {
                        break;
                    }
                }
            }
            let ok = match acc {
                Some(a) => {
                    let (lo, hi) = row_spec.range.bounds();
                    lo.is_none_or(|l| a >= i128::from(l)) && hi.is_none_or(|h| a <= i128::from(h))
                }
                None => {
                    let mut big_acc = num_bigint::BigInt::zero();
                    for term in terms {
                        let Some(&v) = integer_vals.get(term.column.slot()) else {
                            return Err(super::VerifyError::RationalCandidateInvalid);
                        };
                        if v != 0 && term.coeff != 0 {
                            big_acc +=
                                num_bigint::BigInt::from(term.coeff) * num_bigint::BigInt::from(v);
                        }
                    }
                    let (lo, hi) = row_spec.range.bounds();
                    lo.is_none_or(|l| big_acc >= num_bigint::BigInt::from(l))
                        && hi.is_none_or(|h| big_acc <= num_bigint::BigInt::from(h))
                }
            };
            if !ok {
                return Err(super::VerifyError::RationalCandidateInvalid);
            }
        }
    } else {
        let mut row_terms: Vec<(usize, i64)> = Vec::new();
        for (row_slot, row_spec) in km.linear_rows().iter().enumerate() {
            let terms = km.linear_terms(row_slot);
            clock.record(
                clock::CounterFamily::Propagation,
                u64::try_from(terms.len().max(1)).unwrap_or(u64::MAX),
            );
            row_terms.clear();
            row_terms.extend(terms.iter().map(|t| (t.column.slot(), t.coeff)));
            if !lp_verify::verify_linear_row_rational(&row_terms, row_spec.range, values) {
                return Err(super::VerifyError::RationalCandidateInvalid);
            }
        }
    }

    if all_int_i128 {
        if km.check_candidate(&integer_vals) != model::CandidateVerdict::Satisfied {
            return Err(super::VerifyError::RationalCandidateInvalid);
        }
    } else if !completion::verify_indicators_and_cardinalities_exact(km, values, clock) {
        return Err(super::VerifyError::RationalCandidateInvalid);
    }

    Ok(())
}

/// Result and scanned operation count from exact indicator and cardinality verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndicatorCardCheck {
    /// Whether every indicator and cardinality constraint holds exactly.
    pub valid: bool,
    /// Number of constraint operations visited before completion or the first failure
    /// (`len.max(1)` per constraint visited).
    pub visited_ops: usize,
}

/// Checks every indicator and cardinality constraint in `km` against exact rational `values`
/// without recording clock work, returning validity and visited operation count.
#[must_use]
pub fn check_indicators_and_cardinalities_exact(
    km: &model::Model,
    values: &[number::Rational],
) -> IndicatorCardCheck {
    let mut visited_ops = 0_usize;
    for (slot, ind) in km.indicators().iter().enumerate() {
        let ind_terms = km.indicator_terms(slot);
        visited_ops = visited_ops.saturating_add(ind_terms.len().max(1));
        let Some(lit_val) = values.get(ind.literal.slot()) else {
            return IndicatorCardCheck {
                valid: false,
                visited_ops,
            };
        };
        let active_target = ind.active_on.value();
        let lit_active = lit_val.as_i128() == Some(i128::from(active_target));
        let lit_inactive = lit_val.as_i128() == Some(i128::from(ind.active_on.other().value()));
        if !lit_active && !lit_inactive {
            return IndicatorCardCheck {
                valid: false,
                visited_ops,
            };
        }

        let mut act = num_rational::BigRational::zero();
        for term in ind_terms {
            let Some(val) = values.get(term.column.slot()) else {
                return IndicatorCardCheck {
                    valid: false,
                    visited_ops,
                };
            };
            act += val.to_big_rational() * num_bigint::BigInt::from(term.coeff);
        }
        let (lo, hi) = ind.range.bounds();
        let payload_holds = lo.is_none_or(|l| {
            act >= num_rational::BigRational::from_integer(num_bigint::BigInt::from(l))
        }) && hi.is_none_or(|u| {
            act <= num_rational::BigRational::from_integer(num_bigint::BigInt::from(u))
        });

        let holds = match ind.mode {
            constraint::IndicatorMode::If => !lit_active || payload_holds,
            constraint::IndicatorMode::OnlyIf => !payload_holds || lit_active,
            constraint::IndicatorMode::Iff => lit_active == payload_holds,
            _ => false,
        };
        if !holds {
            return IndicatorCardCheck {
                valid: false,
                visited_ops,
            };
        }
    }

    for (slot, card) in km.cardinalities().iter().enumerate() {
        let cols_slice = km.cardinality_columns(slot);
        visited_ops = visited_ops.saturating_add(cols_slice.len().max(1));
        let mut ones: i128 = 0;
        for col in cols_slice {
            let Some(val) = values.get(col.slot()) else {
                return IndicatorCardCheck {
                    valid: false,
                    visited_ops,
                };
            };
            let Some(int_v) = val.as_i128() else {
                return IndicatorCardCheck {
                    valid: false,
                    visited_ops,
                };
            };
            if int_v != 0 && int_v != 1 {
                return IndicatorCardCheck {
                    valid: false,
                    visited_ops,
                };
            }
            ones = ones.saturating_add(int_v);
        }
        let rhs = i128::from(card.rhs);
        let holds = match card.sense {
            constraint::CardinalitySense::AtMost => ones <= rhs,
            constraint::CardinalitySense::AtLeast => ones >= rhs,
            constraint::CardinalitySense::Equal => ones == rhs,
        };
        if !holds {
            return IndicatorCardCheck {
                valid: false,
                visited_ops,
            };
        }
    }

    IndicatorCardCheck {
        valid: true,
        visited_ops,
    }
}
