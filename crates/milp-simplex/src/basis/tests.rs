use milp_core::clock::{DetClock, FamilyWeights};
use milp_core::coord::WorkerId;
use milp_core::domain::{Endpoint, Interval, ObjSense};
use milp_core::index::IndexVec;
use milp_core::units::FiniteF64;

use super::{PricingWeights, RefactorReason, RefactorTrigger, SimplexCore};
use crate::counter::RunControl;
use crate::model::Model;
use crate::policy::{PricingMode, RefactorLimits, SimplexPolicy};
use crate::slot::{Position, Row};
use crate::state::{Status, structural_col};

fn small_model() -> Model {
    let mut builder = Model::builder().with_sense(ObjSense::Minimize);
    let x0 = builder
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Finite(5)).expect("iv"),
            -3,
        )
        .expect("x0");
    let x1 = builder
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Finite(5)).expect("iv"),
            -2,
        )
        .expect("x1");
    let _r0 = builder
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(4)).expect("r0"),
            &[(x0, 2), (x1, 1)],
        )
        .expect("r0");
    let _r1 = builder
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(5)).expect("r1"),
            &[(x0, 1), (x1, 3)],
        )
        .expect("r1");
    builder.build().expect("model")
}

#[test]
fn pricing_weights_variants_and_updates() {
    let min_w = FiniteF64::new(1e-4).expect("finite");

    let dantzig = PricingWeights::new(PricingMode::Dantzig, 3, min_w);
    assert!((dantzig.weight(Position::new(0)) - 1.0).abs() < 1e-12);
    assert_eq!(dantzig.devex_updates(), 0);

    let mut se = PricingWeights::new(PricingMode::SteepestEdge, 2, min_w);
    let mut pivot_col: IndexVec<Position, f64> = IndexVec::new();
    pivot_col.push(2.0).expect("a0");
    pivot_col.push(1.0).expect("a1");
    let mut tau: IndexVec<Position, f64> = IndexVec::new();
    tau.push(1.0).expect("t0");
    tau.push(0.25).expect("t1");
    se.update_steepest_edge(Position::new(0), &pivot_col, &tau, 1.0)
        .expect("se update");
    // gamma'[0] = 1 / 2^2 = 0.25
    assert!((se.weight(Position::new(0)) - 0.25).abs() < 1e-12);
    // gamma'[1] = 1 - 2*(0.5)*(0.25) + 0.25*1.0 = 1.0
    assert!((se.weight(Position::new(1)) - 1.0).abs() < 1e-12);

    let mut devex = PricingWeights::new(PricingMode::Devex, 2, min_w);
    assert!(
        !devex
            .update_devex(Position::new(0), &pivot_col, 4.0, 2)
            .expect("d1")
    );
    assert_eq!(devex.devex_updates(), 1);
    assert!(
        devex
            .update_devex(Position::new(0), &pivot_col, 4.0, 2)
            .expect("d2")
    );
    devex.reset(2);
    assert_eq!(devex.devex_updates(), 0);
}

#[test]
fn refactor_trigger_prioritizes_drift_then_etas_then_fill() {
    let limits = RefactorLimits {
        max_etas: 10,
        max_fill_ratio: FiniteF64::new(2.0).expect("fill"),
    };
    let drift = FiniteF64::new(1e-5).expect("drift");
    let trigger = RefactorTrigger::new(limits, drift);

    assert_eq!(trigger.check(2, 1.2, 1e-8), None);
    assert!(matches!(
        trigger.check(10, 3.0, 1e-3),
        Some(RefactorReason::NumericalDrift { .. })
    ));
    assert!(matches!(
        trigger.check(10, 3.0, 1e-8),
        Some(RefactorReason::EtaLimit { count: 10, max: 10 })
    ));
    assert!(matches!(
        trigger.check(3, 2.5, 1e-8),
        Some(RefactorReason::FillRatio { .. })
    ));

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            trigger.check(0, 1.0, bad),
            Some(RefactorReason::SingularUpdate)
        );
        assert_eq!(
            trigger.check(0, bad, 0.0),
            Some(RefactorReason::SingularUpdate)
        );
        assert_eq!(
            trigger.check(10, bad, 0.0),
            Some(RefactorReason::SingularUpdate)
        );
    }
}

#[test]
fn simplex_core_lifecycle_and_pivot() {
    let model = small_model();
    let policy = SimplexPolicy::default();
    let mut core = SimplexCore::new(&model, policy).expect("core");
    let mut clock = DetClock::new(WorkerId::new(0), FamilyWeights::default());
    let mut control = RunControl::new(&mut clock);

    assert_eq!(core.check_refactor(0.0), Some(RefactorReason::Initial));
    core.ensure_factor(&model, &mut control).expect("factor");
    core.recompute_duals(&model, &mut control).expect("duals");
    core.recompute_primal_basic(&model, &mut control)
        .expect("primal");
    assert!(core.max_primal_residual(&model) < 1e-12);
    assert!(core.max_dual_residual(&model) < 1e-12);

    // Pivot x0 into slot 0 replacing logical s0.
    let reason = core
        .pivot(
            &model,
            Position::new(0),
            structural_col(crate::slot::Var::new(0)),
            Status::AtUpper,
            &mut control,
        )
        .expect("pivot");
    assert_eq!(reason, None);
    core.recompute_duals(&model, &mut control).expect("duals2");
    core.recompute_primal_basic(&model, &mut control)
        .expect("primal2");
    assert!(core.max_primal_residual(&model) < 1e-11);
    assert!(core.max_dual_residual(&model) < 1e-11);
    assert_eq!(
        core.factor().map(crate::factor::Factorization::eta_count),
        Some(1)
    );
    assert_eq!(control.tallies().refactorizations, 1);
    assert_eq!(control.tallies().updates, 1);
    assert!((core.state().dual().get(Row::new(0)).copied().unwrap_or(0.0) - (-1.5)).abs() < 1e-12);
    assert_eq!(core.recompute_count(), 4);

    // Sparse column extraction matches dense extraction.
    let dim_u32 = crate::slot::checked_len("basis.rows", model.row_count()).expect("dim");
    let mut sparse_col = milp_core::sparse::Scattered::new(dim_u32);
    core.extract_col_sparse(
        &model,
        structural_col(crate::slot::Var::new(0)),
        &mut sparse_col,
    )
    .expect("extract sparse");
    let dense_col = core
        .extract_col(&model, structural_col(crate::slot::Var::new(0)))
        .expect("extract dense");
    for (row, &val) in dense_col.iter() {
        assert!((sparse_col.get(row).expect("row") - val).abs() < 1e-12);
    }

    // reset_to_logical restores logical basis, clears stale factor, and refactorizes.
    core.reset_to_logical(&model, &mut control)
        .expect("reset logical");
    assert_eq!(
        core.factor().map(crate::factor::Factorization::eta_count),
        Some(0)
    );
    assert!(core.state().partition().verify().is_ok());
}

#[test]
fn status_helpers_cover_all_bounds_and_signs() {
    let fixed = Interval::point(7);
    assert_eq!(Status::default_nonbasic(fixed), (Status::Fixed, 7));

    let bounded = Interval::new(Endpoint::Finite(2), Endpoint::Finite(9)).expect("iv");
    assert_eq!(Status::default_nonbasic(bounded), (Status::AtLower, 2));

    let upper_only = Interval::new(Endpoint::Unbounded, Endpoint::Finite(-3)).expect("iv");
    assert_eq!(Status::default_nonbasic(upper_only), (Status::AtUpper, -3));

    assert_eq!(
        Status::default_nonbasic(Interval::unbounded()),
        (Status::SuperBasic, 0)
    );

    assert!((Status::AtLower.dual_violation(-0.5, 1e-7) - 0.5).abs() < 1e-15);
    assert!(Status::AtLower.dual_violation(0.5, 1e-7).abs() < 1e-15);
    assert_eq!(Status::AtLower.entering_sign(-0.5, 1e-7), Some(1.0));
    assert_eq!(Status::AtLower.entering_sign(0.5, 1e-7), None);

    assert!((Status::AtUpper.dual_violation(0.25, 1e-7) - 0.25).abs() < 1e-15);
    assert_eq!(Status::AtUpper.entering_sign(0.25, 1e-7), Some(-1.0));
    assert_eq!(Status::AtUpper.entering_sign(-0.25, 1e-7), None);

    assert!((Status::SuperBasic.dual_violation(-0.2, 1e-7) - 0.2).abs() < 1e-15);
    assert_eq!(Status::SuperBasic.entering_sign(-0.2, 1e-7), Some(1.0));
    assert_eq!(Status::SuperBasic.entering_sign(0.2, 1e-7), Some(-1.0));
    assert_eq!(Status::Fixed.entering_sign(-10.0, 1e-7), None);
}
