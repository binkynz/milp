//! Unit tests for scoped methods, one-step configuration and the trace path across absorbed
//! diagnostics.

use crate::model::{builder, fixture};
use crate::session::{self, snapshot};
use crate::{policy, solve, state};

const FAULT: session::InvariantError = session::InvariantError {
    at: &"test::reconfigured",
};

fn settings(engine: &session::Session) -> (policy::Method, policy::Scaling, policy::Scaling, u64) {
    let settings = engine.policy();
    (
        settings.dispatch.method,
        settings.scaling.mode,
        engine.spec.problem.mode,
        settings.perturbation.seed,
    )
}

fn other_scaling(engine: &session::Session) -> policy::Scaling {
    match engine.policy().scaling.mode {
        policy::Scaling::BoxRow => policy::Scaling::Equilibrated,
        policy::Scaling::Equilibrated => policy::Scaling::BoxRow,
    }
}

// Boxes of a model the engine does not solve, which no rebuild can carry over.
fn foreign_state(engine: &session::Session) -> state::State {
    let mut wider = builder::Builder::new();
    let columns: Vec<_> = (0..engine.model().columns() + engine.model().rows() + 1)
        .map(|_| wider.column(fixture::bounds(0, 1)).unwrap())
        .collect();
    let first = *columns.first().unwrap();
    let (wider, _) = wider.objective(fixture::terms([(first, 1)])).unwrap();
    let model = wider.build();
    state::State::slack(&model, &crate::scale::Scaling::new(&model))
}

#[test]
fn a_method_guard_solves_as_a_switched_session_and_gives_the_method_back() {
    for method in [
        policy::Method::Dual,
        policy::Method::Primal,
        policy::Method::Sifting,
        policy::Method::Auto,
    ] {
        let mut switched = super::choose_three();
        let configured = switched.policy().dispatch.method;
        switched.set_method(method).unwrap();
        let _ = switched.solve(super::request(None)).unwrap();

        let mut scoped = super::choose_three();
        let mut guard = scoped.with_method(method).unwrap();
        assert_eq!(guard.policy().dispatch.method, method);
        assert!(matches!(
            guard.solve(super::request(None)).unwrap(),
            solve::Outcome::Optimal(_)
        ));
        drop(guard);

        assert_eq!(scoped.policy().dispatch.method, configured);
        assert_eq!(scoped.counters(), switched.counters(), "{method:?}");
        assert_eq!(scoped.diagnostics(), switched.diagnostics(), "{method:?}");
    }
}

#[test]
fn a_method_guard_gives_the_method_back_when_the_work_under_it_fails() {
    fn fail(engine: &mut session::Session) -> Result<(), solve::Error> {
        let mut guard = engine.with_method(policy::Method::Primal)?;
        guard.body.fault = Some(FAULT);
        let _ = guard.solve(super::request(None))?;
        Ok(())
    }

    let mut engine = super::choose_three();
    let configured = engine.policy().dispatch.method;
    assert_ne!(configured, policy::Method::Primal);
    assert!(matches!(
        fail(&mut engine),
        Err(solve::Error::Invariant(FAULT))
    ));
    assert_eq!(engine.policy().dispatch.method, configured);
}

#[test]
fn a_method_guard_that_cannot_switch_leaves_the_method() {
    let mut engine = super::choose_three();
    let configured = engine.policy().dispatch.method;
    engine.body.state.drop_primal_for_fault_test();

    let fault = engine.with_method(policy::Method::Primal).unwrap_err();
    assert_eq!(engine.policy().dispatch.method, configured);
    assert_eq!(engine.body.fault, Some(fault));
}

#[test]
fn a_method_guard_gives_back_the_method_it_found_over_any_set_under_it() {
    let mut engine = super::choose_three();
    let configured = engine.policy().dispatch.method;
    {
        let mut outer = engine.with_method(policy::Method::Primal).unwrap();
        outer.set_method(policy::Method::Sifting).unwrap();
        let inner = outer.with_method(policy::Method::Auto).unwrap();
        assert_eq!(inner.policy().dispatch.method, policy::Method::Auto);
        drop(inner);
        assert_eq!(outer.policy().dispatch.method, policy::Method::Sifting);
    }
    assert_eq!(engine.policy().dispatch.method, configured);
}

#[test]
fn one_step_configuration_equals_the_three_setters_in_turn() {
    for warm in [false, true] {
        for method in [
            policy::Method::Dual,
            policy::Method::Primal,
            policy::Method::Auto,
        ] {
            let [mut stepped, mut at_once] = [(); 2].map(|()| {
                let mut engine = super::choose_three();
                if warm {
                    let _ = engine.solve(super::request(None)).unwrap();
                }
                engine
            });
            let (scaling, seed) = (other_scaling(&stepped), 77);

            stepped.set_method(method).unwrap();
            stepped.set_scaling(scaling).unwrap();
            stepped.set_perturbation_seed(seed);
            at_once.apply_config(method, scaling, seed).unwrap();

            assert_eq!(settings(&at_once), (method, scaling, scaling, seed));
            assert_eq!(at_once.pending_copies(), stepped.pending_copies());
            for engine in [&mut stepped, &mut at_once] {
                assert!(matches!(
                    engine.solve(super::request(None)).unwrap(),
                    solve::Outcome::Optimal(_)
                ));
            }
            assert_eq!(at_once.counters(), stepped.counters(), "{method:?} {warm}");
        }
    }
}

#[test]
fn a_configuration_that_fails_changes_no_setting_and_stands_until_renewal() {
    let mut engine = super::choose_three();
    let (mark, basis) = (engine.mark(), engine.basis(snapshot::Weights::Drop));
    let before = settings(&engine);
    let scaling = other_scaling(&engine);
    let sound = std::mem::replace(
        &mut engine.body.state,
        foreign_state(&super::choose_three()),
    );

    let Err(snapshot::Error::Invariant(fault)) =
        engine.apply_config(policy::Method::Auto, scaling, before.3.wrapping_add(1))
    else {
        panic!("a foreign iterate was rebuilt");
    };
    assert_eq!(settings(&engine), before);
    assert!(matches!(
        engine.solve(super::request(None)),
        Err(solve::Error::Invariant(found)) if found == fault
    ));

    engine.body.state = sound;
    engine.renew(mark, &basis).unwrap();
    engine
        .apply_config(policy::Method::Auto, scaling, before.3)
        .unwrap();
    assert!(matches!(
        engine.solve(super::request(None)).unwrap(),
        solve::Outcome::Optimal(_)
    ));
}

#[test]
fn absorbed_diagnostics_count_without_moving_the_trace_path() {
    let mut other = super::choose_three();
    let _ = other.solve(super::request(None)).unwrap();
    let absorbed = other.diagnostics();
    assert_ne!(absorbed.trace.path, 0);

    let mut engine = super::choose_three();
    engine.stats.diagnostics.trace.path = 41;
    let alpha = engine.stats.diagnostics.trace.alpha;
    let returned: Result<(), session::InvariantError> = engine.preserve_trace_path(|session| {
        session.stats.diagnostics.absorb(&absorbed);
        assert_eq!(session.stats.diagnostics.trace.path, absorbed.trace.path);
        Err(FAULT)
    });

    assert_eq!(returned, Err(FAULT));
    assert_eq!(engine.stats.diagnostics.trace.path, 41);
    assert_ne!(engine.stats.diagnostics.trace.alpha, alpha);
}

// The proof a rebuild drops made no pivots, so its own path digest is blank.
#[test]
fn a_cold_rescale_keeps_the_path_digest_of_the_engines_it_tallied() {
    let mut fresh = super::choose_three();
    fresh.tally();
    let digest = fresh.stats.diagnostics.trace.path;
    assert_ne!(digest, 0);

    let mut engine = super::choose_three();
    engine.set_scaling(other_scaling(&engine)).unwrap();
    assert_eq!(engine.stats.diagnostics.trace.path, digest);
}
