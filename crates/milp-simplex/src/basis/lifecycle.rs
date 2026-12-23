//! Verification lifecycle of one solve and the work it puts on the clock, shared by both engines.
//!
//! What the engines do alike at a terminal vertex lives here once. Where they differ on purpose,
//! the difference stays with the engine:
//!
//! - **Start:** the dual opens [`Strictness::Loose`](verification::Strictness::Loose); the primal
//!   opens strict when its primal tolerance is already tight.
//! - **Failed vertex:** the dual spends one escalation per strictness, and keeps free nonbasics
//!   where its retreat put them; the primal takes loose and strict alike, refines a capped number
//!   of times before it retreats, and keeps none.
//! - **Model-unit check:** the dual rechecks an iterate it carried; the primal rechecks instead of
//!   retrying on a basis without a factor.
//! - **Retry:** the dual confirms the vertex anew and counts the rescale; the primal leaves the
//!   confirmation and charges the rescale to its budget.
//! - **Uncertified ray without a rebuild reason:** the dual pivots on; the primal stops.
//! - **Hold:** the primal's restores its [`Unscaled`](unscaled::Unscaled) measurements and pending
//!   diagnostics; the dual's leaves its measurements running.
//! - **Diagnostics:** only the dual reports the factor work it clocked.
//! - **Budget:** each engine keeps the open one beside the state its pivot loop borrows.

use milp_core::clock;
use milp_exact::value;

use crate::basis::{unscaled, verification, work};
use crate::bound::vertex;
use crate::cert;
use crate::counter::{self, touched};
use crate::solve::{self, solution};
use crate::{model, scale, session, state};

/// Where a solve's verification stands, as a hold keeps it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Lifecycle {
    pub(crate) strictness: verification::Strictness,
    pub(crate) vertex_confirmation: solution::VertexConfirmation,
    pub(crate) retry: verification::Retry,
    /// Work done between solves that the next chunk's budget pays for.
    pub(crate) debt: work::Debt,
    // The exact bound of the optimum the retry first rejected, while the solve that rejected it
    // stands.
    held: Option<unscaled::Held>,
}

impl Lifecycle {
    pub(crate) fn new(strictness: verification::Strictness) -> Lifecycle {
        Lifecycle {
            strictness,
            vertex_confirmation: solution::VertexConfirmation::Confirmed,
            retry: verification::Retry::default(),
            debt: work::Debt::default(),
            held: None,
        }
    }

    /// Opens a solve at `strictness`, still owing what was owed.
    pub(crate) fn begin(&mut self, strictness: verification::Strictness) {
        *self = Lifecycle {
            debt: self.debt,
            ..Lifecycle::new(strictness)
        };
    }

    /// The budget of the next chunk, which settles the debt.
    pub(crate) fn budget(&mut self, pivots: solve::Pivots) -> work::Budget {
        work::Budget::new(pivots, self.debt.settle())
    }

    /// Takes over what an engine this one replaces owed.
    pub(crate) fn carry(&mut self, old: &Lifecycle) {
        let mut owed = old.debt;
        self.debt.owe(owed.settle());
    }

    /// Which optima the exact vertex check holds: every one once the exponent was lowered.
    pub(crate) fn scope(&self) -> vertex::Scope {
        if self.retrying() {
            vertex::Scope::Always
        } else {
            vertex::Scope::ByWidth
        }
    }

    pub(crate) fn retrying(&self) -> bool {
        self.retry.exponent().is_some()
    }

    pub(crate) fn hold(&mut self, held: Option<unscaled::Held>) {
        self.held = held;
    }

    /// The held bound, when it was proved against `binding`.
    pub(crate) fn held(&self, binding: cert::Binding) -> Option<value::Value> {
        self.held.and_then(|held| held.value(binding))
    }

    /// Goes on past an accepted optimum: its vertex checks get their retreat back.
    pub(crate) fn sharpen(&mut self) {
        self.strictness = self.strictness.resumed();
        self.vertex_confirmation = solution::VertexConfirmation::Confirmed;
    }

    /// Checks an optimum's reduced costs in model units.
    pub(crate) fn check(
        &self,
        unscaled: &mut unscaled::Unscaled,
        (state, scaling): (&state::State, &scale::Scaling),
        dual_tolerance: f64,
        origin: verification::CarryOrigin,
    ) -> Result<unscaled::Ruling, session::InvariantError> {
        let pass = if self.retrying() {
            unscaled::RetryPass::Retrying
        } else {
            unscaled::RetryPass::Initial
        };
        unscaled.check(state, scaling, dual_tolerance, origin, pass)
    }

    /// Settles a failed vertex that rests on a stand-in pushed outward, as a surrogate.
    pub(crate) fn settle_steered(
        &mut self,
        model: &model::Model,
        state: &state::State,
        dual_tolerance: f64,
    ) -> Result<verification::Settlement, session::InvariantError> {
        let settled = verification::settle_steered(model, state, dual_tolerance)?;
        if settled == verification::Settlement::Settled {
            self.vertex_confirmation = solution::VertexConfirmation::SteeredSurrogate;
        }
        Ok(settled)
    }
}

/// Operations of one flush that an engine's pricing counts apart from the basis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Priced {
    pub(crate) engine: u64,
    pub(crate) scan: u64,
    pub(crate) update: u64,
}

/// Counters already on the clock, kept for the session's tally.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Clocked {
    pub(crate) touched: counter::Touched,
    pub(crate) work: touched::ClockWorkDeltas,
}

impl Clocked {
    /// Keeps one flush's counters and records them on `clock`, once.
    pub(crate) fn flush(
        &mut self,
        raw: counter::Touched,
        deltas: touched::ClockWorkDeltas,
        priced: Priced,
        clock: &mut clock::DetClock,
    ) {
        self.touched.absorb(raw);
        self.work.absorb(deltas);
        let engine = raw
            .solves()
            .saturating_add(raw.linear.kernel)
            .saturating_add(raw.passes.recomputed)
            .saturating_add(priced.engine);
        for (family, ops) in [
            (clock::CounterFamily::Engine, engine),
            (clock::CounterFamily::Scan, priced.scan),
            (clock::CounterFamily::Factorisation, deltas.factor_ops()),
            (
                clock::CounterFamily::Update,
                deltas.update_ops().saturating_add(priced.update),
            ),
        ] {
            if ops > 0 {
                clock.record(family, ops);
            }
        }
    }

    /// Everything kept since the last call, with `raw` not yet on a clock.
    pub(crate) fn take_touched(&mut self, raw: counter::Touched) -> counter::Touched {
        let mut out = std::mem::take(&mut self.touched);
        out.absorb(raw);
        out
    }
}

#[cfg(test)]
mod tests {
    use milp_core::clock;

    use crate::basis::{lifecycle, verification, work};
    use crate::bound::vertex;
    use crate::counter::{self, touched};
    use crate::solve::{self, solution};

    // A new solve forgets the retry and the surrogate of the last one, and still pays its debt,
    // once.
    #[test]
    fn a_solve_begins_afresh_owing_what_was_owed() {
        let mut lifecycle = lifecycle::Lifecycle::new(verification::Strictness::Loose);
        lifecycle.debt.owe(work::Work::PIVOT);
        lifecycle.retry = lifecycle.retry.round(3);
        lifecycle.vertex_confirmation = solution::VertexConfirmation::SteeredSurrogate;
        assert_eq!(lifecycle.scope(), vertex::Scope::Always);

        lifecycle.begin(verification::Strictness::Strict);
        let mut fresh = lifecycle::Lifecycle::new(verification::Strictness::Strict);
        assert_ne!(lifecycle, fresh);
        assert_eq!(lifecycle.scope(), vertex::Scope::ByWidth);
        fresh.carry(&lifecycle);
        assert_eq!(lifecycle, fresh);

        let pivots = solve::Pivots::new(5);
        let owed = work::Budget::new(pivots, work::Work::PIVOT);
        assert_eq!(lifecycle.budget(pivots), owed);
        assert_ne!(lifecycle.budget(pivots), owed);
    }

    // A flush is recorded by family as it is kept, and the tally takes what was kept once.
    #[test]
    fn a_flush_is_clocked_once_and_tallied_once() {
        let mut clock =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut clocked = lifecycle::Clocked::default();
        let mut raw = counter::Touched::default();
        raw.linear.kernel = 7;
        let deltas = touched::ClockWorkDeltas {
            factor: 5,
            devex: 2,
            ..touched::ClockWorkDeltas::default()
        };
        let priced = lifecycle::Priced {
            engine: 1,
            scan: 3,
            update: 4,
        };
        clocked.flush(raw, deltas, priced, &mut clock);

        let mut by_hand =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        for (family, ops) in [
            (clock::CounterFamily::Engine, 8),
            (clock::CounterFamily::Scan, 3),
            (clock::CounterFamily::Factorisation, 5),
            (clock::CounterFamily::Update, 6),
        ] {
            by_hand.record(family, ops);
        }
        assert_eq!(clock.spent_sub_ticks(), by_hand.spent_sub_ticks());
        assert_eq!(clocked.work, deltas);
        assert_eq!(clocked.take_touched(raw).linear.kernel, 14);
        assert_eq!(clocked.take_touched(raw).linear.kernel, 7);
    }
}
