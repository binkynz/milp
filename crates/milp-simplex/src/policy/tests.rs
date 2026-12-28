use milp_core::units::FiniteF64;

use super::{PricingMode, RefactorLimits, ScalingMode, SimplexPolicy};
use crate::error::Error;

fn fin(value: f64) -> FiniteF64 {
    FiniteF64::new(value).expect("finite test literal")
}

#[test]
fn default_policy_validates_cleanly() {
    let policy = SimplexPolicy::default();
    assert_eq!(policy.validate(), Ok(()));
    assert_eq!(policy.scaling(), ScalingMode::Equilibrate);
    assert_eq!(policy.pricing(), PricingMode::SteepestEdge);
    assert_eq!(policy.max_iterations(), None);
    assert!(policy.zero_tol() < policy.pivot_tol());
    assert!(policy.zero_tol() < policy.primal_tol());
    assert!(policy.zero_tol() < policy.dual_tol());
}

#[test]
fn rejects_invalid_field_values() {
    let base = SimplexPolicy::default();
    assert_eq!(
        base.with_primal_tol(FiniteF64::ZERO),
        Err(Error::InvalidPolicy {
            field: "primal_tol"
        })
    );
    assert_eq!(
        base.with_dual_tol(FiniteF64::ONE),
        Err(Error::InvalidPolicy { field: "dual_tol" })
    );
    assert_eq!(
        base.with_zero_tol(fin(-1e-9)),
        Err(Error::InvalidPolicy { field: "zero_tol" })
    );
    assert_eq!(
        base.with_pivot_tol(FiniteF64::ZERO),
        Err(Error::InvalidPolicy { field: "pivot_tol" })
    );
    assert_eq!(
        base.with_markowitz_tol(fin(1.5)),
        Err(Error::InvalidPolicy {
            field: "markowitz_tol"
        })
    );
    assert_eq!(
        base.with_growth_limit(FiniteF64::ONE),
        Err(Error::InvalidPolicy {
            field: "growth_limit"
        })
    );
    assert_eq!(
        base.with_min_edge_weight(FiniteF64::ZERO),
        Err(Error::InvalidPolicy {
            field: "min_edge_weight"
        })
    );
    assert_eq!(
        base.with_refactor(RefactorLimits {
            max_etas: 0,
            max_fill_ratio: fin(2.0),
        }),
        Err(Error::InvalidPolicy {
            field: "refactor.max_etas"
        })
    );
    assert_eq!(
        base.with_refactor(RefactorLimits {
            max_etas: 50,
            max_fill_ratio: fin(0.5),
        }),
        Err(Error::InvalidPolicy {
            field: "refactor.max_fill_ratio"
        })
    );
}

#[test]
fn rejects_cross_field_ordering_violations() {
    let bad_zero = SimplexPolicy::default()
        .with_zero_tol(fin(1e-6))
        .expect("in open unit");
    assert_eq!(
        bad_zero.validate(),
        Err(Error::InvalidPolicy { field: "zero_tol" })
    );

    let bad_primal = SimplexPolicy::default()
        .with_pivot_tol(fin(1e-5))
        .expect("pivot ok")
        .with_zero_tol(fin(1e-6))
        .expect("zero ok")
        .with_primal_tol(fin(1e-6))
        .expect("primal ok");
    assert_eq!(
        bad_primal.validate(),
        Err(Error::InvalidPolicy {
            field: "primal_tol"
        })
    );

    let valid_custom = SimplexPolicy::default()
        .with_scaling(ScalingMode::Off)
        .with_pricing(PricingMode::Devex)
        .with_max_iterations(Some(5_000));
    assert_eq!(valid_custom.validate(), Ok(()));
    assert_eq!(valid_custom.max_iterations(), Some(5_000));
}
