//! Unit tests for exact certificate reconstruction and >384-bit escalation.

use milp_exact::value::Value;
use milp_exact::wide::Wide;

use super::Certifier;

#[test]
fn reconstructs_common_rationals_and_rejects_non_finite() {
    let third = Certifier::reconstruct_f64(1.0 / 3.0, 1_000, 1e-9);
    assert_eq!(third, Value::new(Wide::from_i64(1), Wide::from_i64(3)));

    let neg_seventh = Certifier::reconstruct_f64(-2.0 / 7.0, 1_000, 1e-9);
    assert_eq!(
        neg_seventh,
        Value::new(Wide::from_i64(-2), Wide::from_i64(7))
    );

    assert_eq!(
        Certifier::reconstruct_f64(-0.0, 1_000, 1e-9),
        Some(Value::ZERO)
    );
    assert_eq!(
        Certifier::reconstruct_f64(1e-15, 1_000, 1e-9),
        Some(Value::ZERO)
    );
    assert_eq!(Certifier::reconstruct_f64(f64::NAN, 1_000, 1e-9), None);
    assert_eq!(Certifier::reconstruct_f64(f64::INFINITY, 1_000, 1e-9), None);
    assert_eq!(
        Certifier::reconstruct_f64(f64::NEG_INFINITY, 1_000, 1e-9),
        None
    );
    assert_eq!(Certifier::reconstruct_f64(1e154, 1_000, 1e-9), None);
}

#[test]
fn reconstruct_handles_full_ieee_edge_alphabet_without_panic() {
    for &value in milp_testkit::numeric::IEEE_EDGE_F64 {
        let result = Certifier::reconstruct_f64(value, 1_000_000, 1e-9);
        if !value.is_finite() || value.abs() > 1e18 {
            assert_eq!(result, None, "value={value:?}");
        } else if value.abs() <= 1e-13 {
            assert_eq!(result, Some(Value::ZERO), "value={value:?}");
        } else if let Some(exact) = result {
            assert!(exact.denominator() >= Wide::ONE);
        }
    }
}

#[cfg(feature = "bigint")]
#[test]
fn cert_value_preserves_and_verifies_over_384_bit_rational() {
    use milp_core::domain::{Endpoint, Interval};
    use milp_core::index::IndexVec;
    use milp_exact::Rational;

    use crate::cert::{CertValue, OptimalityCertificate};
    use crate::model::Model;

    // Construct an exact rational whose reduced denominator exceeds 384 bits using only Rational.
    let mut huge_den = Rational::from(1_i64);
    let step = Rational::from(i64::MAX);
    for _ in 0..8 {
        huge_den = &huge_den * &step;
    }
    huge_den += Rational::ONE;
    let huge_rat = (Rational::ONE / huge_den).expect("nonzero");
    let cert_val = CertValue::from_rational(huge_rat.clone());
    assert!(matches!(cert_val, CertValue::Big(_)));
    assert_eq!(cert_val.as_value(), None);
    assert_eq!(cert_val.to_rational(), huge_rat);
    assert!(!cert_val.is_zero());

    // Build a 1-var feasible LP and verify an exact >384-bit optimal primal/dual pair:
    // min 0 * x s.t. 0 <= x <= 1 -> x = 1/huge_den, y = 0 is optimal with obj 0.
    let mut b = Model::builder();
    let _x = b
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Finite(1)).expect("iv"),
            0,
        )
        .expect("x");
    let model = b.build().expect("model");
    let primal = IndexVec::try_from_iter([cert_val]).expect("primal");
    let dual = IndexVec::new();
    let cert = OptimalityCertificate::verify_exact(&model, primal, dual).expect("verify big");
    assert!(cert.objective().is_zero());
    cert.reverify(&model).expect("reverify big");
}
