//! What a session builds only once something first needs it.

use std::sync::{Arc, LazyLock};

use crate::session::{self, driver, engine};
use crate::{basis as shared_basis, dual, model, policy, scale, state};

type Build = Box<dyn FnOnce() -> Body + Send + Sync>;

/// Scaled matrix, iterate, basis and engines, all of which take passes over the model to build.
#[derive(Debug)]
pub(super) struct Body {
    pub(super) scaling: scale::Scaling,
    pub(super) state: state::State,
    pub(super) basis: shared_basis::Basis,
    pub(super) engines: engine::EngineBank,
    // The optimum the solve under way, or stopped on its budget, pivots on from.
    pub(super) accepted: Option<Box<driver::accepted::Accepted>>,
    // What went wrong while building or configuring the start. Every solve reports it until a
    // renewal.
    pub(super) fault: Option<session::InvariantError>,
}

/// A [`Body`] built on first access.
///
/// The build depends only on the model and settings a session was created with, so when it
/// happens shows in no result or work count.
pub(super) type Lazy = LazyLock<Body, Build>;

impl Body {
    /// Defers the start `settings` ask for: the slack basis or a crash basis.
    pub(super) fn deferred(model: Arc<model::Model>, settings: policy::SimplexPolicy) -> Lazy {
        LazyLock::new(Box::new(move || {
            let scaling = scale::Scaling::of(&model, settings.scaling);

            Body::start(&model, scaling, settings)
        }))
    }

    /// Wraps a body that already stands.
    pub(super) fn ready(self) -> Lazy {
        LazyLock::new(Box::new(move || self))
    }

    // Initial basis on creation, chosen from settings.
    fn start(
        model: &model::Model,
        scaling: scale::Scaling,
        settings: policy::SimplexPolicy,
    ) -> Body {
        let mut fault = None;
        let crashed = match settings.dispatch.crash {
            policy::Crash::Off => Ok(state::State::slack(model, &scaling)),
            policy::Crash::Triangular => state::State::try_crash(model, &scaling),
            policy::Crash::Auto => state::State::try_crash_auto(model, &scaling),
        };
        let mut state = crashed.unwrap_or_else(|err| {
            fault = Some(err);
            state::State::slack(model, &scaling)
        });
        if fault.is_none()
            && settings.dispatch.method == policy::Method::Primal
            && let Err(err) = state.reposition_for_primal_cold(model)
        {
            fault = Some(err);
            state = state::State::slack(model, &scaling);
        }
        let mut basis = shared_basis::Basis::new(&scaling, settings);
        let mut dual = Box::new(dual::Dual::new(&scaling, settings));
        if state.partition().has_structurals(model.columns()) {
            dual.mark_unweighed();
            basis.mark_crashed();
        }

        Body {
            scaling,
            state,
            basis,
            engines: engine::EngineBank::from_parts(dual, None),
            accepted: None,
            fault,
        }
    }

    /// Recomputes y and d for the active objective and moves every nonbasic to the side its d_j
    /// selects.
    pub(super) fn reprice(&mut self) -> Result<(), session::InvariantError> {
        self.engines
            .dual_mut()
            .reprice(&mut self.basis, &mut self.state, &self.scaling)
    }

    /// Recomputes y and d and leaves every nonbasic where it is.
    pub(super) fn recompute_duals(&mut self) -> Result<(), session::InvariantError> {
        let _ = self.basis.recompute_duals(&mut self.state, &self.scaling)?;
        Ok(())
    }

    /// Has every engine but the dual take its standing from the iterate again.
    pub(super) fn invalidate_non_dual(&mut self) {
        self.engines.invalidate_non_dual(&self.scaling);
    }

    /// Has the basis and engines follow `settings` from here on.
    pub(super) fn apply_policy(&mut self, settings: policy::SimplexPolicy) {
        self.basis.set_tolerances(settings);
        self.engines.apply_policy(&self.scaling, settings);
    }

    /// Replaces basis and engines by fresh ones.
    pub(super) fn refresh(&mut self, settings: policy::SimplexPolicy) {
        self.basis = shared_basis::Basis::new(&self.scaling, settings);
        self.engines = engine::EngineBank::new(&self.scaling, settings);
    }

    /// A body on the all-logical slack basis, for rebuild and repair paths.
    pub(super) fn slack(
        model: &model::Model,
        scaling: scale::Scaling,
        settings: policy::SimplexPolicy,
    ) -> Result<Body, session::InvariantError> {
        let mut state = state::State::slack(model, &scaling);
        if settings.dispatch.method == policy::Method::Primal {
            state.reposition_for_primal_cold(model)?;
        }
        let basis = shared_basis::Basis::new(&scaling, settings);
        let dual = Box::new(dual::Dual::new(&scaling, settings));

        Ok(Body {
            scaling,
            state,
            basis,
            engines: engine::EngineBank::from_parts(dual, None),
            accepted: None,
            fault: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, LazyLock};

    use milp_core::exec;

    use crate::model::{builder, fixture, row};
    use crate::session::{self, body};
    use crate::{policy, solve};

    fn covering() -> Arc<crate::model::Model> {
        let mut builder = builder::Builder::new();
        let columns: Vec<_> = (0..4)
            .map(|_| builder.column(fixture::bounds(0, 3)).unwrap())
            .collect();
        for pair in columns.windows(2) {
            builder
                .row(
                    fixture::terms(pair.iter().map(|&column| (column, 700))),
                    row::Range::AtLeast(1_400),
                )
                .unwrap();
        }
        let (builder, _) = builder
            .objective(fixture::terms(columns.iter().copied().zip(1..)))
            .unwrap();
        Arc::new(builder.build())
    }

    fn built(session: &session::Session) -> bool {
        LazyLock::get(&session.body).is_some()
    }

    fn request() -> solve::Request {
        solve::Request::new(solve::Budget::new(solve::Pivots::new(1_000)))
    }

    #[test]
    fn a_session_is_built_no_sooner_than_something_needs_it() {
        let settings = policy::SimplexPolicy::default();
        let mut lazy = session::Session::new(covering(), settings);
        lazy.apply_config(
            policy::Method::Auto,
            settings.scaling.mode,
            settings.perturbation.seed,
        )
        .unwrap();
        lazy.set_execution(exec::Execution::Inline);
        let _ = (lazy.model().rows(), lazy.counters(), lazy.mark());
        assert!(!built(&lazy));

        let mut eager = session::Session::new(covering(), settings);
        LazyLock::force(&eager.body);
        assert!(built(&eager));

        for engine in [&mut lazy, &mut eager] {
            let outcome = engine.solve(request()).unwrap();
            assert!(matches!(outcome, solve::Outcome::Optimal(_)));
        }
        assert!(built(&lazy));
        assert_eq!(lazy.counters(), eager.counters());
        assert_eq!(
            lazy.state().primal().values(),
            eager.state().primal().values()
        );
    }

    #[test]
    fn a_primal_start_set_before_the_build_is_the_one_set_after() {
        let settings = policy::SimplexPolicy::default();
        for method in [policy::Method::Primal, policy::Method::Sifting] {
            let mut lazy = session::Session::new(covering(), settings);
            lazy.set_method(method).unwrap();
            let mut eager = session::Session::new(covering(), settings);
            LazyLock::force(&eager.body);
            eager.set_method(method).unwrap();

            assert_eq!(
                lazy.state().primal().values(),
                eager.state().primal().values()
            );
        }
    }

    #[test]
    fn a_fault_of_the_build_is_reported_by_the_first_solve_and_every_later_one() {
        const FAULT: session::InvariantError = session::InvariantError { at: &"body::tests" };
        let settings = policy::SimplexPolicy::default();
        let model = covering();
        let mut session = session::Session::new(Arc::clone(&model), settings);
        session.body = LazyLock::new(Box::new(move || {
            let scaling = crate::scale::Scaling::of(&model, settings.scaling);
            let mut body = body::Body::slack(&model, scaling, settings).unwrap();
            body.fault = Some(FAULT);
            body
        }));

        for _ in 0..2 {
            let failed = session.solve(request());
            assert!(matches!(failed, Err(solve::Error::Invariant(FAULT))));
        }
        assert_eq!(session.set_method(policy::Method::Dual), Err(FAULT));
    }
}
