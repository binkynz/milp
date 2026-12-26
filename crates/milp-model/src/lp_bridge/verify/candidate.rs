//! Exact rational candidate, indicator, and cardinality verification helpers.

use num_traits::Zero as _;

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{column, constraint};
use milp_core::util;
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
    for (col_spec, q) in km.columns().iter().zip(values) {
        clock.record(clock::CounterFamily::Propagation, 1);
        if col_spec.integrality == column::Integrality::Integer {
            let Some(v) = q.as_i128().filter(|_| q.is_integer()) else {
                return Err(super::VerifyError::RationalCandidateInvalid);
            };
            integer_vals.push(v);
        }
        if !within_bounds(q, col_spec) {
            return Err(super::VerifyError::RationalCandidateInvalid);
        }
    }

    let all_int = integer_vals.len() == values.len();
    let mut row_terms: Vec<(usize, i64)> = Vec::new();
    for (row_slot, row_spec) in km.linear_rows().iter().enumerate() {
        let terms = km.linear_terms(row_slot);
        clock.record(
            clock::CounterFamily::Propagation,
            util::sat_u64(terms.len().max(1)),
        );
        let holds = if all_int {
            integer_row_holds(terms, row_spec.range, &integer_vals)
        } else {
            row_terms.clear();
            row_terms.extend(terms.iter().map(|t| (t.column.slot(), t.coeff)));
            lp_verify::verify_linear_row_rational(&row_terms, row_spec.range, values)
        };
        if !holds {
            return Err(super::VerifyError::RationalCandidateInvalid);
        }
    }

    let rest_holds = if all_int {
        km.check_candidate(&integer_vals) == model::CandidateVerdict::Satisfied
    } else {
        completion::verify_indicators_and_cardinalities_exact(km, values, clock)
    };
    if rest_holds {
        Ok(())
    } else {
        Err(super::VerifyError::RationalCandidateInvalid)
    }
}

fn within_bounds(q: &number::Rational, spec: &model::ColumnSpec) -> bool {
    let (lo, hi) = (spec.lower.finite(), spec.upper.finite());
    if let Some(x) = q.as_i128() {
        return lo.is_none_or(|lo| x >= i128::from(lo)) && hi.is_none_or(|hi| x <= i128::from(hi));
    }
    let q = q.to_big_rational();
    let integer = |v: i64| num_rational::BigRational::from_integer(num_bigint::BigInt::from(v));
    lo.is_none_or(|lo| q >= integer(lo)) && hi.is_none_or(|hi| q <= integer(hi))
}

/// Exact row check at an integer point, widening to big integers when `i128` overflows.
fn integer_row_holds(terms: &[model::CsrTerm], range: domain::Range, values: &[i128]) -> bool {
    let (lo, hi) = range.bounds();
    let mut narrow = Some(0_i128);
    for term in terms {
        let Some(&v) = values.get(term.column.slot()) else {
            return false;
        };
        if v == 0 || term.coeff == 0 {
            continue;
        }
        narrow = narrow.and_then(|acc| {
            let prod = i128::from(term.coeff).checked_mul(v)?;
            acc.checked_add(prod)
        });
        if narrow.is_none() {
            break;
        }
    }
    if let Some(acc) = narrow {
        return lo.is_none_or(|l| acc >= i128::from(l)) && hi.is_none_or(|h| acc <= i128::from(h));
    }

    let mut wide = num_bigint::BigInt::zero();
    for term in terms {
        let Some(&v) = values.get(term.column.slot()) else {
            return false;
        };
        if v != 0 && term.coeff != 0 {
            wide += num_bigint::BigInt::from(term.coeff) * num_bigint::BigInt::from(v);
        }
    }
    lo.is_none_or(|l| wide >= num_bigint::BigInt::from(l))
        && hi.is_none_or(|h| wide <= num_bigint::BigInt::from(h))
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
