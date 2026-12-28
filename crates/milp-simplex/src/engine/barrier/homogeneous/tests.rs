use std::ops::ControlFlow;

use milp_core::domain::ObjSense;
use milp_core::index::IndexVec;

use super::space::{Iterate, StepLengths};
use super::{
    BASE_REGULARIZATION, CLEAN_STEPS_TO_RELAX, Engine, MAX_REGULARIZATION, Progress,
    REGULARIZATION_GROWTH,
};
use crate::counter::RunControl;
use crate::engine::barrier::BarrierOutcome;
use crate::engine::barrier::fixtures::{NONNEG, model, unlimited_clock};
use crate::engine::barrier::standard::{Conversion, StandardForm, StdCap, StdCol, StdRow};
use crate::engine::bound::WorkingView;
use crate::engine::scale::Scaling;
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
    let view = WorkingView::from_model(&lp);
    let scaling = Scaling::compute(&view, policy.scaling());
    let numerics = policy.numerics();
    let Conversion::Ready(form) = StandardForm::convert(view, &scaling, numerics).expect("convert")
    else {
        panic!("unexpected infeasible conversion");
    };
    let mut clock = unlimited_clock();
    let mut control = RunControl::new(&mut clock);
    let ControlFlow::Continue(mut engine) =
        Engine::new(view, numerics, &form, &mut control).expect("engine")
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
    with_engine(|_, _| {
        for bad in BAD {
            assert!(is_numerical(&Iterate::scalar_step(1.0, bad, 1.0)), "{bad}");
            assert!(is_numerical(&Iterate::scalar_step(bad, -1.0, 1.0)), "{bad}");
        }
        assert_eq!(Iterate::scalar_step(1.0, -4.0, 1.0), Ok(0.25));
        assert_eq!(Iterate::scalar_step(1.0, 4.0, 0.5), Ok(0.5));
    });
}

#[test]
fn residual_norm_keeps_non_finite_entries() {
    with_engine(|engine, _| {
        let clean = engine.residuals(&engine.state.point).expect("residuals");
        assert!(clean.norm().is_finite());
        for bad in BAD {
            let mut primal = clean.clone();
            *primal.primal.get_checked_mut(StdRow::new(0)).expect("row") = bad;
            let mut cap = clean.clone();
            *cap.cap.get_checked_mut(StdCap::new(0)).expect("cap") = bad;
            let mut dual = clean.clone();
            *dual.dual.get_checked_mut(StdCol::new(0)).expect("col") = bad;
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
        engine.state.point.tau = 0.0;
        engine.state.point.kappa = 1.0;
        let mut clean = engine.residuals(&engine.state.point).expect("residuals");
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
            *entry.dual.get_checked_mut(StdCol::new(0)).expect("col") = bad;
            let mut dual_obj = primal_ray.clone();
            dual_obj.dual_obj = bad;
            let mut row = dual_ray.clone();
            *row.primal.get_checked_mut(StdRow::new(0)).expect("row") = bad;
            let mut cap = dual_ray.clone();
            *cap.cap.get_checked_mut(StdCap::new(0)).expect("cap") = bad;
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
        let mut residuals = engine.residuals(&engine.state.point).expect("residuals");
        residuals.primal.as_mut_slice().fill(0.0);
        residuals.cap.as_mut_slice().fill(0.0);
        residuals.dual.as_mut_slice().fill(0.0);
        residuals.primal_obj = 0.0;
        residuals.dual_obj = 0.0;
        for tau in BAD.into_iter().chain([0.0, -1.0]) {
            engine.state.point.tau = tau;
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
        let residuals = engine.residuals(&engine.state.point).expect("residuals");
        let healthy = engine.state.point.clone();
        engine.update_weights().expect("weights");

        *engine
            .state
            .point
            .x
            .get_checked_mut(StdCol::new(0))
            .expect("col") = 0.0;
        assert!(is_numerical(&engine.update_weights()));
        let mut points = vec![engine.state.point.clone()];
        let mut slack = healthy.clone();
        *slack
            .cap_slack
            .get_checked_mut(StdCap::new(0))
            .expect("cap") = 0.0;
        points.push(slack);
        let mut tau = healthy.clone();
        tau.tau = 0.0;
        points.push(tau);
        for point in points {
            engine.state.point = point;
            let progress = engine.solve_step(&residuals, control).expect("step");
            assert!(matches!(progress, Progress::Breakdown), "{progress:?}");
        }
    });
}

#[test]
fn non_finite_residuals_never_yield_a_step() {
    for bad in BAD {
        with_engine(|engine, control| {
            engine.state.regularization = MAX_REGULARIZATION;
            engine.update_weights().expect("weights");
            let mut residuals = engine.residuals(&engine.state.point).expect("residuals");
            *residuals.dual.get_checked_mut(StdCol::new(0)).expect("col") = bad;
            let progress = engine.solve_step(&residuals, control).expect("step");
            assert!(matches!(progress, Progress::Breakdown), "{progress:?}");
        });
    }
}

#[test]
fn split_step_lengths_advance_independently() {
    with_engine(|engine, _| {
        let mut point = engine.state.point.clone();
        point.tau = 1.0;
        point.kappa = 1.0;
        *point.x.get_checked_mut(StdCol::new(0)).expect("col") = 1.0;
        *point.z.get_checked_mut(StdCol::new(0)).expect("col") = 1.0;
        let mut dir = Iterate {
            x: IndexVec::constant(point.x.len(), 0.0),
            z: IndexVec::constant(point.z.len(), 0.0),
            cap_slack: IndexVec::constant(point.cap_slack.len(), 0.0),
            cap_dual: IndexVec::constant(point.cap_dual.len(), 0.0),
            y: IndexVec::constant(point.y.len(), 0.0),
            tau: 0.0,
            kappa: 0.0,
        };
        *dir.x.get_checked_mut(StdCol::new(0)).expect("col") = -4.0;
        *dir.z.get_checked_mut(StdCol::new(0)).expect("col") = -2.0;
        let steps = point.max_steps(&dir).expect("steps");
        assert!((steps.primal - 0.25).abs() < 1e-12);
        assert!((steps.dual - 0.5).abs() < 1e-12);
        let predicted = point.complementarity_after(steps, &dir).expect("predicted");
        point.advance(steps, &dir).expect("advance");
        let actual = point.complementarity().expect("actual");
        assert!((predicted - actual).abs() < 1e-12);
        assert!((*point.x.get_checked(StdCol::new(0)).expect("x")).abs() < 1e-12);
        assert!((*point.z.get_checked(StdCol::new(0)).expect("z")).abs() < 1e-12);
        assert!((StepLengths::uniform(0.3).min() - 0.3).abs() < 1e-12);
    });
}

#[test]
fn relaxable_regularization_escalates_and_relaxes() {
    with_engine(|engine, _| {
        assert!((engine.state.regularization - BASE_REGULARIZATION).abs() < 1e-18);
        engine.state.regularization = BASE_REGULARIZATION * REGULARIZATION_GROWTH;
        let raised = engine.state.regularization;
        engine.update_regularization_after_step(0.01);
        assert!((engine.state.regularization - raised).abs() < 1e-18);
        for _ in 0..CLEAN_STEPS_TO_RELAX {
            engine.update_regularization_after_step(0.5);
        }
        assert!(engine.state.regularization < raised);
        for _ in 0..(CLEAN_STEPS_TO_RELAX * 4) {
            engine.update_regularization_after_step(0.5);
        }
        assert!((engine.state.regularization - BASE_REGULARIZATION).abs() < 1e-18);
    });
}
