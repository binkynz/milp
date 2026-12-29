//! Unit and property tests for [`Value`].

use std::collections::BTreeSet;
use std::num::{NonZeroU32, NonZeroU64};

use proptest::prelude::*;

use super::Value;
use crate::wide::Wide;

fn wide(value: i64) -> Wide {
    Wide::from_i64(value)
}

fn value(numerator: i64, denominator: i64) -> Value {
    Value::new(wide(numerator), wide(denominator)).unwrap()
}

fn any_value() -> impl Strategy<Value = Value> {
    (any::<i64>(), any::<i64>()).prop_filter_map("zero denominator", |(numerator, denominator)| {
        Value::new(wide(numerator), wide(denominator))
    })
}

#[test]
fn construction_reduces_and_normalizes_signs() {
    let half = value(-6, -12);
    assert_eq!((half.numerator(), half.denominator()), (Wide::ONE, wide(2)));
    let negative = value(6, -4);
    assert_eq!(
        (negative.numerator(), negative.denominator()),
        (wide(-3), wide(2))
    );
    assert_eq!(value(0, -9), Value::ZERO);
    assert_eq!(value(5, 5), Value::ONE);
    assert_eq!(Value::new(Wide::ONE, Wide::ZERO), None);
    assert_eq!(Value::new(Wide::ONE, Wide::MIN), None);
}

#[test]
fn equal_values_collapse_in_ordered_sets() {
    let set: BTreeSet<Value> = [value(1, 2), value(2, 4), value(-1, -2), value(1, 3)].into();
    assert_eq!(
        set.into_iter().collect::<Vec<_>>(),
        [value(1, 3), value(1, 2)]
    );
}

#[test]
fn rounding_goes_outwards_for_both_signs() {
    for (numerator, denominator, floor, ceil) in [
        (7, 2, 3, 4),
        (-7, 2, -4, -3),
        (6, 3, 2, 2),
        (-1, 9, -1, 0),
        (0, 1, 0, 0),
    ] {
        let exact = value(numerator, denominator);
        assert_eq!(exact.floor(), Some(wide(floor)));
        assert_eq!(exact.ceil(), Some(wide(ceil)));
    }
    assert_eq!(Value::from_integer(Wide::MIN).floor(), Some(Wide::MIN));
    assert_eq!(Value::from_integer(Wide::MAX).ceil(), Some(Wide::MAX));
}

#[test]
fn arithmetic_refuses_overflow_and_zero_division() {
    let most = Value::from_integer(Wide::MAX);
    assert_eq!(most.checked_add(&Value::ONE), None);
    assert_eq!(most.checked_mul(&value(2, 1)), None);
    assert_eq!(most.checked_div(&Value::ZERO), None);
    assert_eq!(Value::from_integer(Wide::MIN).checked_neg(), None);
    assert_eq!(Value::from_integer(Wide::MIN).checked_abs(), None);
    // Common factors cancel before anything is multiplied.
    let inverse = Value::new(Wide::ONE, Wide::MAX).unwrap();
    assert_eq!(most.checked_mul(&inverse), Some(Value::ONE));
}

#[test]
fn comparison_is_exact_where_cross_products_leave_the_range() {
    let smaller = Wide::MAX.checked_sub(&Wide::ONE).unwrap();
    let below = Value::new(smaller, Wide::MAX).unwrap();
    let above = Value::new(Wide::MAX, smaller).unwrap();
    assert!(below < Value::ONE && Value::ONE < above);
    assert!(below < above);
    assert!(above.checked_neg() < below.checked_neg());
}

#[test]
fn display_omits_a_unit_denominator() {
    assert_eq!(value(-6, 4).to_string(), "-3/2");
    assert_eq!(value(-6, 3).to_string(), "-2");
    assert_eq!(Value::ZERO.to_string(), "0");
}

#[test]
fn from_f64_converts_exact_dyadics_and_rejects_out_of_range() {
    assert_eq!(Value::from_f64(0.0), Some(Value::ZERO));
    assert_eq!(Value::from_f64(-0.0), Some(Value::ZERO));
    assert_eq!(Value::from_f64(f64::NAN), None);
    assert_eq!(Value::from_f64(f64::INFINITY), None);
    assert_eq!(Value::from_f64(f64::NEG_INFINITY), None);
    assert_eq!(Value::from_f64(-0.75), Some(value(-3, 4)));
    assert_eq!(Value::from_f64(1024.0), Some(Value::from_i64(1024)));
    assert_eq!(Value::from_f64(1e200), None);
    assert_eq!(Value::from_f64(1e-200), None);
}

#[test]
fn is_positive_and_checked_recip_cover_signs_and_bounds() {
    assert!(!Value::ZERO.is_positive());
    assert!(Value::ONE.is_positive());
    assert!(value(3, 7).is_positive());
    assert!(!value(-3, 7).is_positive());

    assert_eq!(Value::ZERO.checked_recip(), None);
    assert_eq!(Value::ONE.checked_recip(), Some(Value::ONE));
    assert_eq!(value(3, 7).checked_recip(), Some(value(7, 3)));
    assert_eq!(value(-3, 7).checked_recip(), Some(value(-7, 3)));
    assert_eq!(Value::from_integer(Wide::MIN).checked_recip(), None);
    assert_eq!(
        Value::from_integer(Wide::MAX).checked_recip(),
        Value::new(Wide::ONE, Wide::MAX)
    );
}

#[test]
fn from_convergent_exact_recovers_exact_and_bounded_rationals() {
    let nz64 = |n| NonZeroU64::new(n).unwrap();
    let nz32 = |n| NonZeroU32::new(n).unwrap();

    // Exact rational with zero tolerance and negative sign.
    let target = value(-2, 7);
    assert_eq!(
        Value::from_convergent_exact(&target, nz64(10), &Value::ZERO, nz32(16)),
        Some(target)
    );
    // Zero and small magnitude within exact abs_tol snap to zero.
    assert_eq!(
        Value::from_convergent_exact(&Value::ZERO, nz64(10), &Value::ZERO, nz32(1)),
        Some(Value::ZERO)
    );
    assert_eq!(
        Value::from_convergent_exact(&value(1, 1000), nz64(10), &value(1, 100), nz32(8)),
        Some(Value::ZERO)
    );
    // Negative tolerance is rejected.
    assert_eq!(
        Value::from_convergent_exact(&value(1, 3), nz64(10), &value(-1, 100), nz32(8)),
        None
    );
    // Continued fraction approximation of 355/113.
    let pi_approx = value(355, 113);
    assert_eq!(
        Value::from_convergent_exact(&pi_approx, nz64(10), &value(1, 100), nz32(16)),
        Some(value(22, 7))
    );
    assert_eq!(
        Value::from_convergent_exact(&pi_approx, nz64(10), &value(1, 1000), nz32(16)),
        None
    );
    // Step limit stops early.
    assert_eq!(
        Value::from_convergent_exact(&pi_approx, nz64(10), &value(1, 100), nz32(1)),
        None
    );
    // Cross-multiplication remains exact for near-Wide::MAX values.
    let big_num = Wide::MAX.checked_sub(&Wide::ONE).unwrap();
    let near_one = Value::new(big_num, Wide::MAX).unwrap();
    assert_eq!(
        Value::from_convergent_exact(&near_one, nz64(10), &value(1, 100), nz32(8)),
        Some(Value::ONE)
    );
}

#[test]
fn lossless_from_impls_preserve_values() {
    assert_eq!(Value::from(42_i64), Value::from_i64(42));
    assert_eq!(Value::from(-99_i128), Value::from_i128(-99));
    assert_eq!(Value::from(Wide::MAX), Value::from_integer(Wide::MAX));
    assert_eq!(Wide::from(42_i64), Wide::from_i64(42));
    assert_eq!(Wide::from(-99_i128), Wide::from_i128(-99));
    assert_eq!(
        crate::vast::Vast::from(Wide::MIN).to_wide(),
        Some(Wide::MIN)
    );
}

#[test]
fn exhaustive_i8_domain_preserves_lowest_terms_rounding_and_negation() {
    for num in i8::MIN..=i8::MAX {
        for den in i8::MIN..=i8::MAX {
            if den == 0 {
                assert_eq!(Value::new(wide(i64::from(num)), Wide::ZERO), None);
                continue;
            }
            let val = value(i64::from(num), i64::from(den));
            assert!(!val.denominator().is_negative() && !val.denominator().is_zero());
            assert_eq!(val.numerator().gcd(&val.denominator()), Some(Wide::ONE));

            let floor = Value::from_integer(val.floor().unwrap());
            let ceil = Value::from_integer(val.ceil().unwrap());
            assert!(floor <= val && val <= ceil);
            let expected_gap = if val.is_integer() {
                Value::ZERO
            } else {
                Value::ONE
            };
            assert_eq!(ceil.checked_sub(&floor), Some(expected_gap));

            let neg = val.checked_neg().unwrap();
            assert_eq!(neg.checked_neg(), Some(val));
            assert_eq!(val.cmp(&Value::ZERO), Value::ZERO.cmp(&neg));
        }
    }
}

proptest! {
    #[test]
    fn field_laws_hold(a in any_value(), b in any_value(), c in any_value()) {
        let sum = a.checked_add(&b).unwrap();
        prop_assert_eq!(b.checked_add(&a), Some(sum));
        prop_assert_eq!(sum.checked_sub(&b), Some(a));
        let left = sum.checked_mul(&c);
        let right = a
            .checked_mul(&c)
            .and_then(|ac| ac.checked_add(&b.checked_mul(&c)?));
        prop_assert!(left.is_some());
        prop_assert_eq!(left, right);
        if !b.is_zero() {
            let quotient = a.checked_div(&b).unwrap();
            prop_assert_eq!(quotient.checked_mul(&b), Some(a));
        }
    }

    #[test]
    fn results_stay_in_lowest_terms(a in any_value(), b in any_value()) {
        for result in [a.checked_add(&b), a.checked_mul(&b), a.checked_sub(&b)] {
            let result = result.unwrap();
            prop_assert!(result.denominator() > Wide::ZERO);
            prop_assert_eq!(result.numerator().gcd(&result.denominator()), Some(Wide::ONE));
        }
    }

    #[test]
    fn order_matches_the_sign_of_the_difference(a in any_value(), b in any_value()) {
        let difference = a.checked_sub(&b).unwrap();
        prop_assert_eq!(a.cmp(&b), difference.cmp(&Value::ZERO));
    }

    #[test]
    fn floor_and_ceil_bracket_the_value(a in any_value()) {
        let floor = Value::from_integer(a.floor().unwrap());
        let ceil = Value::from_integer(a.ceil().unwrap());
        prop_assert!(floor <= a && a <= ceil);
        let gap = if a.is_integer() { Value::ZERO } else { Value::ONE };
        prop_assert_eq!(ceil.checked_sub(&floor), Some(gap));
    }
}
