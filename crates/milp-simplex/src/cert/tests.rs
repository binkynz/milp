use milp_core::domain::{Endpoint, Interval, ObjSense};
use milp_core::index::IndexVec;
use milp_exact::value::Value;
use milp_exact::wide::Wide;
use proptest::prelude::*;

use super::{FarkasCertificate, OptimalityCertificate, UnboundedRayCertificate, exact_residuals};
use crate::error::{CertFailure, Error};
use crate::model::Model;
use crate::slot::{LpCol, LpRow};

#[test]
fn dyadic_conversion_is_exact_for_powers_and_halves() {
    assert_eq!(Value::from_f64(0.0), Some(Value::ZERO));
    assert_eq!(Value::from_f64(-0.0), Some(Value::ZERO));
    assert_eq!(Value::from_f64(f64::NAN), None);
    assert_eq!(Value::from_f64(f64::INFINITY), None);

    let expected = Value::new(Wide::from_i64(-3), Wide::from_i64(4)).expect("val");
    assert_eq!(Value::from_f64(-0.75), Some(expected));
    assert_eq!(Value::from_f64(1024.0), Some(Value::from_i64(1024)));
}

#[test]
fn optimality_certificate_minimize_and_maximize() {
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

    let mut bad_dual = IndexVec::new();
    bad_dual.push(Value::from_i64(-1)).expect("y0");
    assert_eq!(
        OptimalityCertificate::verify(&model, primal, bad_dual),
        Err(Error::InvalidCertificate {
            reason: CertFailure::DualInfeasible,
        })
    );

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

    let cert = FarkasCertificate::verify(
        &model,
        &[(r0, Value::from_i64(-1)), (r1, Value::from_i64(1))],
    )
    .expect("farkas");
    assert_eq!(cert.margin(), Value::from_i64(2));
    cert.reverify(&model).expect("reverify");

    assert_eq!(
        FarkasCertificate::verify(&model, &[(LpRow::new(0), Value::from_i64(1))]),
        Err(Error::InvalidCertificate {
            reason: CertFailure::FarkasRowSign,
        })
    );

    #[cfg(feature = "bigint")]
    {
        let core_farkas = cert.try_into_core_farkas().expect("bridge");
        assert_eq!(core_farkas.multipliers().len(), 2);
    }
}

#[test]
fn unbounded_ray_certificate_is_self_contained_and_reverifiable() {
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
    assert!(
        cert.base_primal()
            .iter()
            .zip(base.iter())
            .all(|((_, a), (_, b))| a == b)
    );
    cert.reverify(&model).expect("reverify");

    assert_eq!(
        UnboundedRayCertificate::verify(&model, &base, &[(x1, Value::ONE)]),
        Err(Error::InvalidCertificate {
            reason: CertFailure::RayBlockedLower,
        })
    );

    #[cfg(feature = "bigint")]
    {
        let core_ray = cert.try_into_core_ray().expect("bridge");
        assert_eq!(core_ray.entries().len(), 1);
    }
}

proptest! {
    #[test]
    fn exact_optimality_cert_holds_for_box_lps(
        costs in prop::collection::vec(-10_i64..=10, 1..6),
        los in prop::collection::vec(-5_i64..=5, 6),
        spans in prop::collection::vec(0_i64..=5, 6),
    ) {
        let mut builder = Model::builder().with_sense(ObjSense::Minimize);
        let mut primal: IndexVec<LpCol, Value> = IndexVec::new();
        for (idx, &cost) in costs.iter().enumerate() {
            let lo = los.get(idx).copied().unwrap_or(0);
            let span = spans.get(idx).copied().unwrap_or(0);
            let hi = lo + span;
            let interval =
                Interval::new(Endpoint::Finite(lo), Endpoint::Finite(hi)).expect("interval");
            let _ = builder.add_var(interval, cost).expect("var");
            let opt_x = if cost >= 0 { lo } else { hi };
            let _ = primal.push(Value::from_i64(opt_x)).expect("x");
        }
        let model = builder.build().expect("model");
        let dual: IndexVec<LpRow, Value> = IndexVec::new();
        let residuals = exact_residuals(&model, &primal, &dual).expect("residuals");
        prop_assert!(residuals.is_optimal());
        let cert = OptimalityCertificate::verify(&model, primal, dual).expect("cert");
        cert.reverify(&model).expect("reverify");
    }
}
