//! The exact bound of the barrier's dual iterate, for a race that stops before either arm ends.
//!
//! The barrier has a good bound long before it has a vertex, while the simplex may have waited all
//! that time. Its multipliers steer alone: the bound rests on their exact evaluation over the
//! boxes and rows the session stands at.

use milp_core::clock;

use crate::barrier::hsd;
use crate::basis::unscaled;
use crate::bound::{evaluation, multiplier, proof};
use crate::{scale, session};

/// The last multipliers of the barrier a race evaluated, and the bound they proved.
#[derive(Clone, Copy, Debug)]
pub(super) struct Proved {
    // The bound the barrier expected of them, by which better ones are told.
    expected: f64,
    held: Option<unscaled::Held>,
}

impl Proved {
    /// Whether `dual` promises no more than the multipliers behind this.
    pub(super) fn covers(self, dual: &hsd::Dual) -> bool {
        dual.bound <= self.expected
    }

    /// Evaluates `dual` over what `session` stands at.
    pub(super) fn of(
        dual: &hsd::Dual,
        session: &mut session::Session,
        clock: &mut clock::DetClock,
    ) -> Result<Proved, session::InvariantError> {
        let binding = session.binding();
        let (model, state) = (session.spec.problem.model(), &session.body.state);
        let (scaling, exponent) = (&session.body.scaling, state.costs().exponent());
        let duals = dual
            .multipliers
            .iter()
            .zip(scaling.row_exponents_slice())
            .map(|(value, row)| value * scale::Scaling::power(row - exponent));
        let objective = model
            .objective(state.costs().objective())
            .ok_or_else(super::invariant)?;
        let mut multipliers = multiplier::Multipliers::new(model.rows());
        multipliers.round(scaling, exponent, state.rows().zeroed(duals))?;
        multipliers.clamp(model)?;

        let mut evaluation = evaluation::Evaluation::new(model.rows(), model.columns());
        let reading = evaluation.evaluate_bound_with(
            &multipliers,
            model,
            (state.domain().boxes(), state.rows()),
            objective,
            evaluation::CorrectionPolicy::Skip,
        );
        let pass = model.pass();
        session.stats.counters.passed_bound(pass);
        proof::Proof::record_evaluation_clock(pass, &evaluation.effort(), clock);

        Ok(Proved {
            expected: dual.bound,
            held: reading
                .value()
                .map(|value| unscaled::Held::new(value, binding)),
        })
    }

    /// Has `session` answer with this bound wherever its own iterate gives a lesser one, until it
    /// moves or solves afresh.
    pub(super) fn hold(self, session: &mut session::Session) {
        let binding = session.binding();
        let own = self.held.and_then(|held| held.value(binding));
        let (best, _) = unscaled::Held::better(session.last_held(binding), own);
        let effective = session.effective_last_engine();
        let engines = &mut session.body.engines;
        let lifecycle = match effective {
            session::ActiveEngine::Dual => Some(engines.dual_mut().lifecycle_mut()),
            session::ActiveEngine::Primal | session::ActiveEngine::Sifting => engines
                .primal
                .as_deref_mut()
                .map(|primal| primal.lifecycle_mut()),
        };
        if let Some(lifecycle) = lifecycle {
            lifecycle.hold(best.map(|value| unscaled::Held::new(value, binding)));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::barrier::fixture;
    use crate::policy;

    // Whatever the barrier hands over, and whatever it expects of it, the bound is one.
    #[test]
    fn any_multipliers_prove_a_bound_or_none() {
        let program = fixture::Planted {
            rows: 60,
            columns: 140,
            dense: 0,
            seed: 5,
        }
        .boxed(6);
        let rows = program.model.rows();
        let mut session =
            session::Session::new(Arc::new(program.model), policy::SimplexPolicy::default());
        let mut proved = 0;
        for scale in [0.0, 1e-9, 1.0, 1e6, f64::MAX, f64::INFINITY, f64::NAN] {
            for sign in [1.0, -1.0] {
                let dual = hsd::Dual {
                    multipliers: (0..rows)
                        .map(|row| sign * scale * f64::from(row % 7))
                        .collect(),
                    bound: f64::MAX,
                };
                let of = Proved::of(&dual, &mut session, &mut fixture::clock()).unwrap();
                assert!(of.covers(&dual));
                let value = of.held.and_then(|held| held.value(session.binding()));
                assert!(
                    value.is_none_or(|value| !value.exceeds(program.optimum)),
                    "{scale}"
                );
                proved += usize::from(value.is_some());
            }
        }
        assert!(proved > 0);
    }
}
