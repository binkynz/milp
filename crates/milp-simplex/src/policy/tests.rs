use core::num::NonZeroU32;

use milp_core::units::{FiniteF64, GeOneF64};

use super::{
    EngineKind, Numerics, PricingMode, RefactorLimits, ScalingMode, SimplexPolicy,
    SimplexPolicyBuilder, SolveStrategy,
};
use crate::error::{Error, PolicyField};

fn fin(value: f64) -> FiniteF64 {
    FiniteF64::new(value).expect("finite test literal")
}

#[test]
fn default_policy_satisfies_invariants() {
    let policy = SimplexPolicy::default();
    assert_eq!(policy.scaling(), ScalingMode::Equilibrate);
    assert_eq!(policy.pricing(), PricingMode::SteepestEdge);
    assert_eq!(policy.strategy(), SolveStrategy::Auto);
    assert!(policy.zero_tol() <= policy.pivot_tol());
    assert!(policy.pivot_tol() < policy.primal_tol());
    assert!(policy.pivot_tol() < policy.dual_tol());
    assert_eq!(
        policy
            .with_strategy(SolveStrategy::Explicit(EngineKind::Dual))
            .strategy(),
        SolveStrategy::Explicit(EngineKind::Dual)
    );
}

#[test]
fn builder_rejects_invalid_fields_and_cross_field_ordering() {
    assert_eq!(
        SimplexPolicyBuilder::new()
            .primal_tol(FiniteF64::ZERO)
            .build(),
        Err(Error::InvalidPolicy {
            field: PolicyField::PrimalTol
        })
    );
    assert_eq!(
        SimplexPolicyBuilder::new().dual_tol(FiniteF64::ONE).build(),
        Err(Error::InvalidPolicy {
            field: PolicyField::DualTol
        })
    );
    assert_eq!(
        SimplexPolicyBuilder::new().zero_tol(fin(-1e-9)).build(),
        Err(Error::InvalidPolicy {
            field: PolicyField::ZeroTol
        })
    );
    assert_eq!(
        SimplexPolicyBuilder::new()
            .pivot_tol(FiniteF64::ZERO)
            .build(),
        Err(Error::InvalidPolicy {
            field: PolicyField::PivotTol
        })
    );
    assert_eq!(
        SimplexPolicyBuilder::new().markowitz_tol(fin(1.5)).build(),
        Err(Error::InvalidPolicy {
            field: PolicyField::MarkowitzTol
        })
    );
    assert_eq!(
        SimplexPolicyBuilder::new()
            .growth_limit(FiniteF64::ONE)
            .build(),
        Err(Error::InvalidPolicy {
            field: PolicyField::GrowthLimit
        })
    );
    assert_eq!(
        SimplexPolicyBuilder::new()
            .min_edge_weight(FiniteF64::ZERO)
            .build(),
        Err(Error::InvalidPolicy {
            field: PolicyField::MinEdgeWeight
        })
    );
    assert_eq!(
        SimplexPolicyBuilder::new()
            .zero_tol(fin(1e-7))
            .pivot_tol(fin(1e-8))
            .build(),
        Err(Error::InvalidPolicy {
            field: PolicyField::ZeroTol
        })
    );
    assert_eq!(
        SimplexPolicyBuilder::new()
            .zero_tol(fin(1e-9))
            .pivot_tol(fin(1e-7))
            .primal_tol(fin(1e-7))
            .build(),
        Err(Error::InvalidPolicy {
            field: PolicyField::PrimalTol
        })
    );
    assert_eq!(
        SimplexPolicyBuilder::new()
            .zero_tol(fin(1e-9))
            .pivot_tol(fin(1e-7))
            .primal_tol(fin(1e-6))
            .dual_tol(fin(1e-7))
            .build(),
        Err(Error::InvalidPolicy {
            field: PolicyField::DualTol
        })
    );

    let custom = SimplexPolicy::builder()
        .scaling(ScalingMode::Off)
        .pricing(PricingMode::Devex)
        .refactor(RefactorLimits::new(
            NonZeroU32::new(50).expect("nonzero"),
            GeOneF64::new(3.0).expect("ge one"),
        ))
        .build()
        .expect("valid custom policy");
    assert_eq!(custom.refactor().max_etas().get(), 50);
    assert_eq!(
        custom.refactor().max_fill_ratio().get().total_cmp(&3.0),
        std::cmp::Ordering::Equal
    );
}

#[test]
fn numerics_checks_pivot_agreement_strictly() {
    assert!(Numerics::pivots_agree(1.0, 1.0 + 1e-8));
    assert!(!Numerics::pivots_agree(1.0, -1.0));
    assert!(!Numerics::pivots_agree(1.0, 0.0));
    assert!(!Numerics::pivots_agree(1.0, 1.0 + 1e-6));
    assert!(!Numerics::pivots_agree(f64::INFINITY, f64::INFINITY));
    assert!(!Numerics::pivots_agree(f64::NAN, 1.0));
}
