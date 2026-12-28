use milp_core::domain::{Endpoint, Interval, ObjSense};
use milp_core::index::IndexVec;
use milp_exact::value::Value;
use milp_exact::wide::Wide;

use super::{FarkasCertificate, OptimalityCertificate, UnboundedRayCertificate, dyadic_from_f64};
use crate::error::Error;
use crate::model::Model;
use crate::slot::Row;

#[test]
fn dyadic_conversion_is_exact_for_powers_and_halves() {
    assert_eq!(dyadic_from_f64(0.0), Some(Value::ZERO));
    assert_eq!(dyadic_from_f64(-0.0), Some(Value::ZERO));
    assert_eq!(dyadic_from_f64(f64::NAN), None);
    assert_eq!(dyadic_from_f64(f64::INFINITY), None);

    let expected = Value::new(Wide::from_i64(-3), Wide::from_i64(4)).expect("val");
    assert_eq!(dyadic_from_f64(-0.75), Some(expected));
    assert_eq!(dyadic_from_f64(1024.0), Some(Value::from_i64(1024)));
}

#[test]
fn optimality_certificate_minimize_and_maximize() {
    // min x0 + 2 x1 s.t. x0 + x1 >= 3, x0 >= 0, x1 >= 0 -> x* = (3, 0), y* = 1, obj = 3.
    let mut builder = Model::builder().with_sense(ObjSense::Minimize);
    let x0 = builder
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).expect("iv"),
            1,
        )
        .expect("x0");
    let x1 = builder
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).expect("iv"),
            2,
        )
        .expect("x1");
    let _r0 = builder
        .add_row_with_entries(
            Interval::new(Endpoint::Finite(3), Endpoint::Unbounded).expect("r0"),
            &[(x0, 1), (x1, 1)],
        )
        .expect("r0");
    let model = builder.build().expect("model");

    let mut primal = IndexVec::new();
    primal.push(Value::from_i64(3)).expect("x0");
    primal.push(Value::from_i64(0)).expect("x1");
    let mut dual = IndexVec::new();
    dual.push(Value::from_i64(1)).expect("y0");

    let cert = OptimalityCertificate::verify(&model, primal.clone(), dual.clone()).expect("cert");
    assert_eq!(cert.objective(), Value::from_i64(3));
    cert.reverify(&model).expect("reverify");

    // Wrong dual sign fails certification.
    let mut bad_dual = IndexVec::new();
    bad_dual.push(Value::from_i64(-1)).expect("y0");
    assert_eq!(
        OptimalityCertificate::verify(&model, primal, bad_dual),
        Err(Error::InvalidCertificate {
            reason: "dual_infeasible"
        })
    );

    // Maximize twin: max -x0 - 2 x1 s.t. x0 + x1 >= 3, x >= 0 -> obj = -3.
    let mut max_b = Model::builder().with_sense(ObjSense::Maximize);
    let mx0 = max_b
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).expect("iv"),
            -1,
        )
        .expect("mx0");
    let mx1 = max_b
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).expect("iv"),
            -2,
        )
        .expect("mx1");
    let _mr0 = max_b
        .add_row_with_entries(
            Interval::new(Endpoint::Finite(3), Endpoint::Unbounded).expect("mr0"),
            &[(mx0, 1), (mx1, 1)],
        )
        .expect("mr0");
    let max_model = max_b.build().expect("max_model");
    let mut m_primal = IndexVec::new();
    m_primal.push(Value::from_i64(3)).expect("mx0");
    m_primal.push(Value::from_i64(0)).expect("mx1");
    let m_cert = OptimalityCertificate::verify(&max_model, m_primal, dual).expect("max cert");
    assert_eq!(m_cert.objective(), Value::from_i64(-3));
    m_cert.reverify(&max_model).expect("max reverify");
}

#[test]
fn farkas_certificate_proves_infeasibility_and_rejects_bad_rays() {
    // x0 >= 0, x1 >= 0, x0 + x1 <= 1, x0 + x1 >= 3 (infeasible).
    let mut builder = Model::builder();
    let x0 = builder
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).expect("iv"),
            0,
        )
        .expect("x0");
    let x1 = builder
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).expect("iv"),
            0,
        )
        .expect("x1");
    let r0 = builder
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(1)).expect("r0"),
            &[(x0, 1), (x1, 1)],
        )
        .expect("r0");
    let r1 = builder
        .add_row_with_entries(
            Interval::new(Endpoint::Finite(3), Endpoint::Unbounded).expect("r1"),
            &[(x0, 1), (x1, 1)],
        )
        .expect("r1");
    let model = builder.build().expect("model");

    // y = (-1, 1) -> margin = (-1)*1 + 1*3 = 2 > 0, r = 0.
    let cert = FarkasCertificate::verify(
        &model,
        &[(r0, Value::from_i64(-1)), (r1, Value::from_i64(1))],
    )
    .expect("farkas");
    assert_eq!(cert.margin(), Value::from_i64(2));
    cert.reverify(&model).expect("reverify");

    // Flipped sign violates row bound finiteness.
    assert_eq!(
        FarkasCertificate::verify(&model, &[(Row::new(0), Value::from_i64(1))]),
        Err(Error::InvalidCertificate {
            reason: "farkas_row_sign"
        })
    );
}

#[test]
fn unbounded_ray_certificate_verifies_improving_recession() {
    // min -x0 + x1 s.t. x0 - x1 >= 0, x0 >= 0, x1 >= 0 -> ray (1, 0), rate = -1.
    let mut builder = Model::builder().with_sense(ObjSense::Minimize);
    let x0 = builder
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).expect("iv"),
            -1,
        )
        .expect("x0");
    let x1 = builder
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).expect("iv"),
            1,
        )
        .expect("x1");
    let _r0 = builder
        .add_row_with_entries(
            Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).expect("r0"),
            &[(x0, 1), (x1, -1)],
        )
        .expect("r0");
    let model = builder.build().expect("model");

    let mut base = IndexVec::new();
    base.push(Value::ZERO).expect("x0");
    base.push(Value::ZERO).expect("x1");

    let cert = UnboundedRayCertificate::verify(&model, &base, &[(x0, Value::ONE)]).expect("ray");
    assert_eq!(cert.obj_rate(), Value::from_i64(-1));
    cert.reverify(&model, &base).expect("reverify");

    // Blocked direction (0, 1) violates row 0 lower bound.
    assert_eq!(
        UnboundedRayCertificate::verify(&model, &base, &[(x1, Value::ONE)]),
        Err(Error::InvalidCertificate {
            reason: "ray_blocked_lower"
        })
    );
}
