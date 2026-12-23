//! `SimplexEngine` trait implementations for dual, primal, and sifting drivers.

use milp_exact::value;

use crate::basis::{self as shared_basis, sharpness, unscaled, verification};
use crate::bound::vertex;
use crate::cert;
use crate::counter::diagnostics as counter_diag;
use crate::dual::{self, iteration};
use crate::{primal, session, sifting, slot, solve};

impl super::SimplexEngine for dual::Dual {
    fn begin(&mut self, ctx: &mut super::EngineCtx<'_>, request: super::EngineRequest) {
        let cutoff = verification::Retry::scaled_cutoff(ctx.state, request.cutoff);
        dual::Dual::begin(self, ctx.basis, request.pivots, cutoff);
    }

    fn start(
        &mut self,
        ctx: &mut super::EngineCtx<'_>,
    ) -> Result<dual::StartOutcome, session::InvariantError> {
        dual::Dual::start(
            self,
            ctx.basis,
            ctx.state,
            ctx.scaling,
            ctx.counters,
            ctx.cancel,
            ctx.clock,
        )
    }

    fn proceed(&mut self, ctx: &mut super::EngineCtx<'_>, request: super::EngineRequest) {
        dual::Dual::proceed(
            self,
            ctx.state,
            ctx.counters,
            request.pivots,
            request.cutoff,
        );
    }

    fn iterate(
        &mut self,
        ctx: &mut super::EngineCtx<'_>,
        _pivots: solve::Pivots,
        _scaled_cutoff: Option<f64>,
    ) -> Result<iteration::Exit, session::InvariantError> {
        dual::Dual::iterate(
            self,
            ctx.basis,
            ctx.state,
            ctx.scaling,
            ctx.counters,
            ctx.cancel,
            ctx.clock,
        )
    }

    fn leave(&mut self, ctx: &mut super::EngineCtx<'_>, ending: Option<counter_diag::Ending>) {
        dual::Dual::leave(self, ctx.basis, ctx.state, ctx.counters, ending, ctx.clock);
    }

    fn scope(&self) -> vertex::Scope {
        dual::Dual::scope(self)
    }

    fn vertex_confirmation(&self) -> solve::solution::VertexConfirmation {
        dual::Dual::vertex_confirmation(self)
    }

    fn retrying(&self) -> bool {
        dual::Dual::retrying(self)
    }

    fn held(&self, binding: cert::Binding) -> Option<value::Value> {
        dual::Dual::held(self, binding)
    }

    fn hold_bound(&mut self, held: Option<unscaled::Held>) {
        dual::Dual::hold(self, held);
    }

    fn check(
        &mut self,
        ctx: &mut super::EngineCtx<'_>,
    ) -> Result<unscaled::Ruling, session::InvariantError> {
        dual::Dual::check(self, ctx.basis, ctx.state, ctx.scaling)
    }

    fn unconfirmed(
        &mut self,
        ctx: &mut super::EngineCtx<'_>,
    ) -> Result<verification::Settlement, session::InvariantError> {
        dual::Dual::unconfirmed(
            self,
            ctx.basis,
            ctx.model,
            ctx.state,
            ctx.scaling,
            ctx.counters,
            ctx.cancel,
        )
    }

    fn retry(
        &mut self,
        ctx: &mut super::EngineCtx<'_>,
        exponent: i32,
        cutoff: Option<i64>,
    ) -> Result<dual::StartOutcome, session::InvariantError> {
        dual::Dual::retry(
            self,
            ctx.basis,
            (ctx.state, ctx.scaling, ctx.counters),
            exponent,
            cutoff,
            ctx.cancel,
        )
    }

    fn sharpen(
        &mut self,
        ctx: &mut super::EngineCtx<'_>,
        doubt: sharpness::Doubt,
    ) -> Result<dual::StartOutcome, session::InvariantError> {
        dual::Dual::sharpen(
            self,
            ctx.basis,
            (ctx.state, ctx.scaling, ctx.counters),
            doubt,
            ctx.cancel,
        )
    }

    fn uncertified(
        &mut self,
        ctx: &mut super::EngineCtx<'_>,
        position: slot::Position,
    ) -> Result<Option<solve::Cause>, session::InvariantError> {
        let env = shared_basis::verify::VerifyEnv {
            state: ctx.state,
            scaling: ctx.scaling,
            counters: ctx.counters,
            cancel: ctx.cancel,
        };
        dual::Dual::uncertified(self, ctx.basis, position, env)
    }
}

impl super::SimplexEngine for primal::Primal {
    fn begin(&mut self, ctx: &mut super::EngineCtx<'_>, request: super::EngineRequest) {
        primal::Primal::begin(self, ctx.basis, request.pivots);
    }

    fn start(
        &mut self,
        ctx: &mut super::EngineCtx<'_>,
    ) -> Result<dual::StartOutcome, session::InvariantError> {
        primal::Primal::start(
            self,
            ctx.basis,
            ctx.state,
            primal::RunEnv {
                model: ctx.model,
                scaling: ctx.scaling,
                counters: ctx.counters,
                cancel: ctx.cancel,
            },
            ctx.clock,
        )
    }

    fn proceed(&mut self, ctx: &mut super::EngineCtx<'_>, request: super::EngineRequest) {
        primal::Primal::proceed(self, ctx.state, ctx.counters, request.pivots);
    }

    fn iterate(
        &mut self,
        ctx: &mut super::EngineCtx<'_>,
        _pivots: solve::Pivots,
        _scaled_cutoff: Option<f64>,
    ) -> Result<iteration::Exit, session::InvariantError> {
        primal::Primal::iterate(
            self,
            ctx.basis,
            ctx.state,
            primal::RunEnv {
                model: ctx.model,
                scaling: ctx.scaling,
                counters: ctx.counters,
                cancel: ctx.cancel,
            },
            ctx.clock,
        )
    }

    fn leave(&mut self, ctx: &mut super::EngineCtx<'_>, _ending: Option<counter_diag::Ending>) {
        primal::Primal::leave(self, ctx.basis, ctx.state, ctx.counters, ctx.clock);
    }

    fn scope(&self) -> vertex::Scope {
        primal::Primal::scope(self)
    }

    fn vertex_confirmation(&self) -> solve::solution::VertexConfirmation {
        primal::Primal::vertex_confirmation(self)
    }

    fn retrying(&self) -> bool {
        primal::Primal::retrying(self)
    }

    fn held(&self, binding: cert::Binding) -> Option<value::Value> {
        primal::Primal::held(self, binding)
    }

    fn hold_bound(&mut self, held: Option<unscaled::Held>) {
        primal::Primal::hold(self, held);
    }

    fn check(
        &mut self,
        ctx: &mut super::EngineCtx<'_>,
    ) -> Result<unscaled::Ruling, session::InvariantError> {
        primal::Primal::check(self, ctx.basis, ctx.state, ctx.scaling)
    }

    fn unconfirmed(
        &mut self,
        ctx: &mut super::EngineCtx<'_>,
    ) -> Result<verification::Settlement, session::InvariantError> {
        primal::Primal::unconfirmed(
            self,
            ctx.basis,
            ctx.state,
            primal::RunEnv {
                model: ctx.model,
                scaling: ctx.scaling,
                counters: ctx.counters,
                cancel: ctx.cancel,
            },
        )
    }

    fn retry(
        &mut self,
        ctx: &mut super::EngineCtx<'_>,
        exponent: i32,
        _cutoff: Option<i64>,
    ) -> Result<dual::StartOutcome, session::InvariantError> {
        primal::Primal::retry(
            self,
            ctx.basis,
            ctx.state,
            primal::RunEnv {
                model: ctx.model,
                scaling: ctx.scaling,
                counters: ctx.counters,
                cancel: ctx.cancel,
            },
            exponent,
            ctx.clock,
        )
    }

    fn sharpen(
        &mut self,
        ctx: &mut super::EngineCtx<'_>,
        _doubt: sharpness::Doubt,
    ) -> Result<dual::StartOutcome, session::InvariantError> {
        primal::Primal::sharpen(
            self,
            ctx.basis,
            ctx.state,
            primal::RunEnv {
                model: ctx.model,
                scaling: ctx.scaling,
                counters: ctx.counters,
                cancel: ctx.cancel,
            },
        )
    }

    fn uncertified(
        &mut self,
        ctx: &mut super::EngineCtx<'_>,
        position: slot::Position,
    ) -> Result<Option<solve::Cause>, session::InvariantError> {
        let env = shared_basis::verify::VerifyEnv {
            state: ctx.state,
            scaling: ctx.scaling,
            counters: ctx.counters,
            cancel: ctx.cancel,
        };
        primal::Primal::uncertified(self, ctx.basis, position, ctx.model, env, ctx.clock)
    }
}

/// Borrowed multi-engine coordinator adapting column sifting and its terminal subproblem family
/// to [`super::SimplexEngine`].
pub(in crate::session) struct SiftingDriver<'a> {
    sifting: &'a mut sifting::Sifting,
    dual: &'a mut dual::Dual,
    primal: &'a mut primal::Primal,
}

impl<'a> SiftingDriver<'a> {
    pub(super) fn new(
        sifting: &'a mut sifting::Sifting,
        dual: &'a mut dual::Dual,
        primal: &'a mut primal::Primal,
    ) -> SiftingDriver<'a> {
        SiftingDriver {
            sifting,
            dual,
            primal,
        }
    }

    fn uses_dual_terminal(&self) -> bool {
        self.sifting.terminal_family() == session::ActiveEngine::Dual
    }
}

impl super::SimplexEngine for SiftingDriver<'_> {
    fn begin(&mut self, ctx: &mut super::EngineCtx<'_>, request: super::EngineRequest) {
        self.sifting
            .begin(ctx.basis, self.primal, request.pivots, ctx.counters.pivots);
    }

    fn start(
        &mut self,
        ctx: &mut super::EngineCtx<'_>,
    ) -> Result<dual::StartOutcome, session::InvariantError> {
        self.sifting.start(
            ctx.model,
            ctx.state,
            ctx.basis,
            (&mut *self.dual, &mut *self.primal),
            ctx.cancel,
            ctx.clock,
        )
    }

    fn proceed(&mut self, ctx: &mut super::EngineCtx<'_>, request: super::EngineRequest) {
        self.sifting.proceed(
            (&mut *self.dual, &mut *self.primal),
            ctx.state,
            ctx.counters,
            request.pivots,
            request.cutoff,
        );
    }

    fn iterate(
        &mut self,
        ctx: &mut super::EngineCtx<'_>,
        pivots: solve::Pivots,
        scaled_cutoff: Option<f64>,
    ) -> Result<iteration::Exit, session::InvariantError> {
        self.sifting.iterate(
            ctx.basis,
            ctx.state,
            (self.dual, self.primal),
            sifting::SiftEnv {
                model: ctx.model,
                scaling: ctx.scaling,
                counters: ctx.counters,
                cutoff: scaled_cutoff,
                cancel: ctx.cancel,
            },
            pivots,
            ctx.clock,
        )
    }

    fn leave(&mut self, ctx: &mut super::EngineCtx<'_>, ending: Option<counter_diag::Ending>) {
        if self.uses_dual_terminal() {
            super::SimplexEngine::leave(self.dual, ctx, ending);
        } else {
            super::SimplexEngine::leave(self.primal, ctx, ending);
        }
    }

    fn scope(&self) -> vertex::Scope {
        if self.uses_dual_terminal() {
            self.dual.scope()
        } else {
            self.primal.scope()
        }
    }

    fn vertex_confirmation(&self) -> solve::solution::VertexConfirmation {
        if self.uses_dual_terminal() {
            self.dual.vertex_confirmation()
        } else {
            self.primal.vertex_confirmation()
        }
    }

    fn retrying(&self) -> bool {
        if self.uses_dual_terminal() {
            self.dual.retrying()
        } else {
            self.primal.retrying()
        }
    }

    fn held(&self, binding: cert::Binding) -> Option<value::Value> {
        if self.uses_dual_terminal() {
            self.dual.held(binding)
        } else {
            self.primal.held(binding)
        }
    }

    fn hold_bound(&mut self, held: Option<unscaled::Held>) {
        if self.uses_dual_terminal() {
            self.dual.hold(held);
        } else {
            self.primal.hold(held);
        }
    }

    fn check(
        &mut self,
        ctx: &mut super::EngineCtx<'_>,
    ) -> Result<unscaled::Ruling, session::InvariantError> {
        if self.uses_dual_terminal() {
            super::SimplexEngine::check(self.dual, ctx)
        } else {
            super::SimplexEngine::check(self.primal, ctx)
        }
    }

    fn unconfirmed(
        &mut self,
        ctx: &mut super::EngineCtx<'_>,
    ) -> Result<verification::Settlement, session::InvariantError> {
        if self.uses_dual_terminal() {
            super::SimplexEngine::unconfirmed(self.dual, ctx)
        } else {
            super::SimplexEngine::unconfirmed(self.primal, ctx)
        }
    }

    fn retry(
        &mut self,
        ctx: &mut super::EngineCtx<'_>,
        exponent: i32,
        cutoff: Option<i64>,
    ) -> Result<dual::StartOutcome, session::InvariantError> {
        if self.uses_dual_terminal() {
            super::SimplexEngine::retry(self.dual, ctx, exponent, cutoff)
        } else {
            super::SimplexEngine::retry(self.primal, ctx, exponent, cutoff)
        }
    }

    fn sharpen(
        &mut self,
        ctx: &mut super::EngineCtx<'_>,
        doubt: sharpness::Doubt,
    ) -> Result<dual::StartOutcome, session::InvariantError> {
        if self.uses_dual_terminal() {
            super::SimplexEngine::sharpen(self.dual, ctx, doubt)
        } else {
            super::SimplexEngine::sharpen(self.primal, ctx, doubt)
        }
    }

    fn uncertified(
        &mut self,
        ctx: &mut super::EngineCtx<'_>,
        position: slot::Position,
    ) -> Result<Option<solve::Cause>, session::InvariantError> {
        if self.uses_dual_terminal() {
            super::SimplexEngine::uncertified(self.dual, ctx, position)
        } else {
            super::SimplexEngine::uncertified(self.primal, ctx, position)
        }
    }
}
