use std::ops::ControlFlow;

use milp_core::domain::ObjSense;

use super::{Engine, Iterate, MAX_REGULARIZATION, Progress};
use crate::barrier::BarrierOutcome;
use crate::barrier::fixtures::{NONNEG, model, unlimited_clock};
use crate::barrier::standard::{Conversion, StandardForm, StdCap, StdCol, StdRow};
use crate::barrier::vector::Table;
use crate::counter::RunControl;
use crate::error::Error;
use crate::model::Model;
use crate::policy::SimplexPolicy;

const BAD: [f64; 4] = [f64::NAN, -f64::NAN, f64::INFINITY, f64::NEG_INFINITY];

/// Runs `check` on a fresh engine for a model with one row and one capped column.
fn with_engine(check: impl FnOnce(&mut Engine<'_>, &mut RunControl<'_>)) {
    let lp: Model = model(
        ObjSense::Minimize,
        &[(NONNEG, 1), ((Some(0), Some(3)), 2)],
        &[((Some(2), Some(2)), &[1, 1])],
    );
    let policy = SimplexPolicy::default();
    let Conversion::Ready(form) = StandardForm::convert(&lp, &policy).expect("convert") else {
        panic!("unexpected infeasible conversion");
    };
    let mut clock = unlimited_clock();
    let mut control = RunControl::new(&mut clock);
    let ControlFlow::Continue(mut engine) =
        Engine::new(&lp, &policy, &form, &mut control).expect("engine")
    else {
        panic!("unexpected stop");
    };
    check(&mut engine, &mut control);
}

fn is_numerical<T>(result: &Result<T, Error>) -> bool {
    matches!(result, Err(Error::NumericalFailure { .. }))
}

#[test]
fn scalar_step_rejects_non_finite_input() {
    for bad in BAD {
        assert!(is_numerical(&Iterate::scalar_step(1.0, bad, 1.0)), "{bad}");
        assert!(is_numerical(&Iterate::scalar_step(bad, -1.0, 1.0)), "{bad}");
    }
    assert_eq!(Iterate::scalar_step(1.0, -4.0, 1.0), Ok(0.25));
    assert_eq!(Iterate::scalar_step(1.0, 4.0, 0.5), Ok(0.5));
}

#[test]
fn residual_norm_keeps_non_finite_entries() {
    with_engine(|engine, _| {
        let clean = engine.residuals(&engine.point).expect("residuals");
        assert!(clean.norm().is_finite());
        for bad in BAD {
            let mut primal = clean.clone();
            *primal.primal.at_mut(StdRow::new(0)).expect("row") = bad;
            let mut cap = clean.clone();
            *cap.cap.at_mut(StdCap::new(0)).expect("cap") = bad;
            let mut dual = clean.clone();
            *dual.dual.at_mut(StdCol::new(0)).expect("col") = bad;
            let mut gap = clean.clone();
            gap.gap = bad;
            for residuals in [primal, cap, dual, gap] {
                assert!(!residuals.norm().is_finite(), "{residuals:?}");
            }
        }
    });
}

#[test]
fn classify_needs_finite_evidence() {
    with_engine(|engine, _| {
        engine.point.tau = 0.0;
        engine.point.kappa = 1.0;
        let mut clean = engine.residuals(&engine.point).expect("residuals");
        clean.primal.as_mut_slice().fill(0.0);
        clean.cap.as_mut_slice().fill(0.0);
        clean.dual.as_mut_slice().fill(0.0);

        let mut primal_ray = clean.clone();
        primal_ray.dual_obj = 1.0;
        primal_ray.primal_obj = 0.0;
        assert!(matches!(
            engine.classify(&primal_ray),
            Ok(Some(BarrierOutcome::PrimalInfeasible))
        ));
        let mut dual_ray = clean;
        dual_ray.dual_obj = 0.0;
        dual_ray.primal_obj = -1.0;
        assert!(matches!(
            engine.classify(&dual_ray),
            Ok(Some(BarrierOutcome::DualInfeasible))
        ));

        for bad in BAD {
            let mut entry = primal_ray.clone();
            *entry.dual.at_mut(StdCol::new(0)).expect("col") = bad;
            let mut dual_obj = primal_ray.clone();
            dual_obj.dual_obj = bad;
            let mut row = dual_ray.clone();
            *row.primal.at_mut(StdRow::new(0)).expect("row") = bad;
            let mut cap = dual_ray.clone();
            *cap.cap.at_mut(StdCap::new(0)).expect("cap") = bad;
            let mut primal_obj = dual_ray.clone();
            primal_obj.primal_obj = bad;
            for residuals in [entry, dual_obj, row, cap, primal_obj] {
                assert!(
                    matches!(engine.classify(&residuals), Ok(None)),
                    "{residuals:?}"
                );
            }
        }
    });
}

#[test]
fn optimality_needs_a_positive_finite_tau() {
    with_engine(|engine, _| {
        let mut residuals = engine.residuals(&engine.point).expect("residuals");
        residuals.primal.as_mut_slice().fill(0.0);
        residuals.cap.as_mut_slice().fill(0.0);
        residuals.dual.as_mut_slice().fill(0.0);
        residuals.primal_obj = 0.0;
        residuals.dual_obj = 0.0;
        for tau in BAD.into_iter().chain([0.0, -1.0]) {
            engine.point.tau = tau;
            assert!(
                matches!(engine.optimal_point(&residuals), Ok(None)),
                "{tau}"
            );
        }
    });
}

#[test]
fn underflowed_denominators_are_breakdowns() {
    with_engine(|engine, control| {
        let residuals = engine.residuals(&engine.point).expect("residuals");
        let healthy = engine.point.clone();
        engine.update_weights().expect("weights");

        *engine.point.x.at_mut(StdCol::new(0)).expect("col") = 0.0;
        assert!(is_numerical(&engine.update_weights()));
        let mut points = vec![engine.point.clone()];
        let mut slack = healthy.clone();
        *slack.cap_slack.at_mut(StdCap::new(0)).expect("cap") = 0.0;
        points.push(slack);
        let mut tau = healthy.clone();
        tau.tau = 0.0;
        points.push(tau);
        for point in points {
            engine.point = point;
            let progress = engine.solve_step(&residuals, control).expect("step");
            assert!(matches!(progress, Progress::Breakdown), "{progress:?}");
        }
    });
}

#[test]
fn non_finite_residuals_never_yield_a_step() {
    for bad in BAD {
        with_engine(|engine, control| {
            engine.regularization = MAX_REGULARIZATION;
            engine.update_weights().expect("weights");
            let mut residuals = engine.residuals(&engine.point).expect("residuals");
            *residuals.dual.at_mut(StdCol::new(0)).expect("col") = bad;
            let progress = engine.solve_step(&residuals, control).expect("step");
            assert!(matches!(progress, Progress::Breakdown), "{progress:?}");
        });
    }
}
