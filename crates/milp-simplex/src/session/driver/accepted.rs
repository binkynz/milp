//! The optimum a solve goes back to when pivoting on from it under a strict tolerance fails.
//!
//! Strict tolerances leave fewer pivots to choose from, and on some bases none that is stable. The
//! optimum they were taken up from still stands within the policy's own tolerances, so it is kept
//! until the solve ends, over any stop on a budget, and answers for one that ends in numerical
//! trouble once every other engine the driver would try has failed as well.

use crate::basis as shared_basis;
use crate::scale;
use crate::session::{self, engine};
use crate::solve::solution;
use crate::state;

/// An optimum as it was accepted and refined.
#[derive(Clone, Debug)]
pub(in crate::session) struct Accepted {
    state: state::HeldState,
    basis: shared_basis::HeldBasis,
    // The held prices are those of the objective at this exponent.
    exponent: i32,
    confirmation: solution::VertexConfirmation,
}

impl Accepted {
    /// Keeps the optimum `ctx` stands at in place of an earlier one, charging the copy to the
    /// solve. One under altered costs is none of the model's, and is not kept.
    ///
    /// The basis may already hold the strict tolerance the solve goes on under: taking it up moves
    /// nothing else, and the policy's own are held beside it for `restore` to go back to.
    pub(super) fn keep(
        ctx: &mut engine::EngineCtx<'_>,
        confirmation: solution::VertexConfirmation,
    ) {
        if ctx.state.costs().altered() {
            return;
        }
        *ctx.accepted = Some(Box::new(Accepted {
            state: ctx.state.capture_hold(),
            basis: ctx.basis.capture_hold(),
            exponent: ctx.state.costs().exponent(),
            confirmation: match confirmation {
                solution::VertexConfirmation::Confirmed => solution::VertexConfirmation::Doubted,
                unconfirmed => unconfirmed,
            },
        }));
        let copied = ctx
            .state
            .hold_footprint()
            .saturating_add(ctx.basis.footprint());
        ctx.basis.owe_copied(copied);
    }

    /// Puts `session` back at the optimum, under its policy's own tolerances and with the active
    /// objective at the model's exponent, as the end of a solve leaves it.
    pub(super) fn restore(
        self,
        session: &mut session::Session,
    ) -> Result<(), session::InvariantError> {
        let effective = session.effective_last_engine();
        let counters = &mut session.stats.counters;
        let body = &mut *session.body;
        let copied = body
            .state
            .resumed_hold_footprint(&self.state)
            .saturating_add(self.basis.footprint());
        let refilled = body.state.resume_hold(&self.state)?;
        let shift = self.exponent.saturating_sub(body.state.costs().exponent());
        if shift != 0 {
            counters.passed(body.state.scale_prices(scale::Scaling::power(shift)));
        }
        body.basis.resume_hold(&self.basis);
        body.basis.relax();
        body.basis.recovery_mut().begin(body.state.partition());
        body.basis.owe_copied(copied.saturating_add(refilled));
        body.engines.stand_restored(effective, self.confirmation)?;
        session.proofs.proof.forget(counters);
        session.proofs.proof.settle(counters);
        Ok(())
    }
}
