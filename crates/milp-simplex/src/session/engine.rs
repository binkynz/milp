//! Uniform peer-engine execution contract and lazy per-session engine ownership.
//!
//! Isolating the common `SimplexEngine` control surface behind [`EngineCtx`] lets [`crate::session::driver::SolveDriver`]
//! execute Dual, Primal, and Column Sifting (and future interior-point/crossover engines) through
//! one monomorphized verification and clock-settlement loop, while [`EngineBank`] allocates Primal
//! and Sifting engine state lazily on first dispatch so Dual and MIP child-node solves pay zero
//! allocation or invalidation cost for unused engines.

use std::sync::atomic::AtomicBool;

use milp_core::clock;
use milp_exact::value;

use crate::basis::{self as shared_basis, verification};
use crate::bound::vertex;
use crate::cert;
use crate::counter::{self, diagnostics as counter_diag};
use crate::dual::{self, iteration};
use crate::{model, policy, primal, scale, session, sifting, slot, solve, state};

/// Per-run budget and cutoff parameters supplied uniformly to every simplex engine.
#[derive(Clone, Copy, Debug)]
pub(in crate::session) struct EngineRequest {
    pub(in crate::session) pivots: solve::Pivots,
    pub(in crate::session) cutoff: Option<i64>,
}

/// Shared basis, iterate, model, counter, cancellation, and clock handles borrowed for one run.
pub(in crate::session) struct EngineCtx<'a> {
    pub(in crate::session) model: &'a model::Model,
    pub(in crate::session) scaling: &'a scale::Scaling,
    pub(in crate::session) state: &'a mut state::State,
    pub(in crate::session) basis: &'a mut shared_basis::Basis,
    pub(in crate::session) counters: &'a mut counter::Counters,
    pub(in crate::session) cancel: Option<&'a AtomicBool>,
    pub(in crate::session) clock: &'a mut clock::DetClock,
}

/// Unified control-plane interface implemented by every solver engine under [`session::Session`].
pub(in crate::session) trait SimplexEngine {
    fn begin(&mut self, ctx: &mut EngineCtx<'_>, request: EngineRequest);

    fn start(
        &mut self,
        ctx: &mut EngineCtx<'_>,
    ) -> Result<dual::StartOutcome, session::InvariantError>;

    fn proceed(&mut self, ctx: &mut EngineCtx<'_>, request: EngineRequest);

    fn iterate(
        &mut self,
        ctx: &mut EngineCtx<'_>,
        pivots: solve::Pivots,
        scaled_cutoff: Option<f64>,
    ) -> Result<iteration::Exit, session::InvariantError>;

    fn leave(&mut self, ctx: &mut EngineCtx<'_>, ending: Option<counter_diag::Ending>);

    fn scope(&self) -> vertex::Scope;

    fn retrying(&self) -> bool;

    fn held(&self, binding: cert::Binding) -> Option<value::Value>;

    fn hold_bound(&mut self, held: Option<verification::Held>);

    fn check(
        &mut self,
        ctx: &mut EngineCtx<'_>,
    ) -> Result<verification::Ruling, session::InvariantError>;

    fn unconfirmed(
        &mut self,
        ctx: &mut EngineCtx<'_>,
    ) -> Result<dual::session::Settlement, session::InvariantError>;

    fn retry(
        &mut self,
        ctx: &mut EngineCtx<'_>,
        exponent: i32,
        cutoff: Option<i64>,
    ) -> Result<dual::StartOutcome, session::InvariantError>;

    fn uncertified(
        &mut self,
        ctx: &mut EngineCtx<'_>,
        position: slot::Position,
    ) -> Result<Option<solve::Cause>, session::InvariantError>;
}

impl SimplexEngine for dual::Dual {
    fn begin(&mut self, ctx: &mut EngineCtx<'_>, request: EngineRequest) {
        let cutoff = verification::Retry::scaled_cutoff(ctx.state, request.cutoff);
        dual::Dual::begin(self, ctx.basis, request.pivots, cutoff);
    }

    fn start(
        &mut self,
        ctx: &mut EngineCtx<'_>,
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

    fn proceed(&mut self, ctx: &mut EngineCtx<'_>, request: EngineRequest) {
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
        ctx: &mut EngineCtx<'_>,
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

    fn leave(&mut self, ctx: &mut EngineCtx<'_>, ending: Option<counter_diag::Ending>) {
        dual::Dual::leave(self, ctx.basis, ctx.state, ctx.counters, ending, ctx.clock);
    }

    fn scope(&self) -> vertex::Scope {
        dual::Dual::scope(self)
    }

    fn retrying(&self) -> bool {
        dual::Dual::retrying(self)
    }

    fn held(&self, binding: cert::Binding) -> Option<value::Value> {
        dual::Dual::held(self, binding)
    }

    fn hold_bound(&mut self, held: Option<verification::Held>) {
        dual::Dual::hold(self, held);
    }

    fn check(
        &mut self,
        ctx: &mut EngineCtx<'_>,
    ) -> Result<verification::Ruling, session::InvariantError> {
        dual::Dual::check(self, ctx.basis, ctx.state, ctx.scaling)
    }

    fn unconfirmed(
        &mut self,
        ctx: &mut EngineCtx<'_>,
    ) -> Result<dual::session::Settlement, session::InvariantError> {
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
        ctx: &mut EngineCtx<'_>,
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

    fn uncertified(
        &mut self,
        ctx: &mut EngineCtx<'_>,
        position: slot::Position,
    ) -> Result<Option<solve::Cause>, session::InvariantError> {
        let env = shared_basis::VerifyEnv {
            state: ctx.state,
            scaling: ctx.scaling,
            counters: ctx.counters,
            cancel: ctx.cancel,
        };
        dual::Dual::uncertified(self, ctx.basis, position, env)
    }
}

impl SimplexEngine for primal::Primal {
    fn begin(&mut self, ctx: &mut EngineCtx<'_>, request: EngineRequest) {
        primal::Primal::begin(self, ctx.basis, request.pivots);
    }

    fn start(
        &mut self,
        ctx: &mut EngineCtx<'_>,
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

    fn proceed(&mut self, ctx: &mut EngineCtx<'_>, request: EngineRequest) {
        primal::Primal::proceed(self, ctx.state, ctx.counters, request.pivots);
    }

    fn iterate(
        &mut self,
        ctx: &mut EngineCtx<'_>,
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

    fn leave(&mut self, ctx: &mut EngineCtx<'_>, ending: Option<counter_diag::Ending>) {
        primal::Primal::leave(self, ctx.basis, ctx.state, ctx.counters, ending, ctx.clock);
    }

    fn scope(&self) -> vertex::Scope {
        primal::Primal::scope(self)
    }

    fn retrying(&self) -> bool {
        primal::Primal::retrying(self)
    }

    fn held(&self, binding: cert::Binding) -> Option<value::Value> {
        primal::Primal::held(self, binding)
    }

    fn hold_bound(&mut self, held: Option<verification::Held>) {
        primal::Primal::hold(self, held);
    }

    fn check(
        &mut self,
        ctx: &mut EngineCtx<'_>,
    ) -> Result<verification::Ruling, session::InvariantError> {
        primal::Primal::check(self, ctx.basis, ctx.state, ctx.scaling)
    }

    fn unconfirmed(
        &mut self,
        ctx: &mut EngineCtx<'_>,
    ) -> Result<dual::session::Settlement, session::InvariantError> {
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
        ctx: &mut EngineCtx<'_>,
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

    fn uncertified(
        &mut self,
        ctx: &mut EngineCtx<'_>,
        position: slot::Position,
    ) -> Result<Option<solve::Cause>, session::InvariantError> {
        let env = shared_basis::VerifyEnv {
            state: ctx.state,
            scaling: ctx.scaling,
            counters: ctx.counters,
            cancel: ctx.cancel,
        };
        primal::Primal::uncertified(self, ctx.basis, position, ctx.model, env, ctx.clock)
    }
}

/// Borrowed multi-engine coordinator adapting column sifting and its terminal subproblem family
/// to [`SimplexEngine`].
pub(in crate::session) struct SiftingDriver<'a> {
    sifting: &'a mut sifting::Sifting,
    dual: &'a mut dual::Dual,
    primal: &'a mut primal::Primal,
}

impl<'a> SiftingDriver<'a> {
    fn uses_dual_terminal(&self) -> bool {
        self.sifting.terminal_family() == session::ActiveEngine::Dual
    }
}

impl SimplexEngine for SiftingDriver<'_> {
    fn begin(&mut self, ctx: &mut EngineCtx<'_>, request: EngineRequest) {
        self.sifting
            .begin(ctx.basis, self.primal, request.pivots, ctx.counters.pivots);
    }

    fn start(
        &mut self,
        ctx: &mut EngineCtx<'_>,
    ) -> Result<dual::StartOutcome, session::InvariantError> {
        Ok(self.sifting.start(
            ctx.model,
            ctx.state,
            ctx.basis,
            (&mut *self.dual, &mut *self.primal),
            ctx.cancel,
            ctx.clock,
        ))
    }

    fn proceed(&mut self, ctx: &mut EngineCtx<'_>, request: EngineRequest) {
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
        ctx: &mut EngineCtx<'_>,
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

    fn leave(&mut self, ctx: &mut EngineCtx<'_>, ending: Option<counter_diag::Ending>) {
        if self.uses_dual_terminal() {
            SimplexEngine::leave(self.dual, ctx, ending);
        } else {
            SimplexEngine::leave(self.primal, ctx, ending);
        }
    }

    fn scope(&self) -> vertex::Scope {
        if self.uses_dual_terminal() {
            self.dual.scope()
        } else {
            self.primal.scope()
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

    fn hold_bound(&mut self, held: Option<verification::Held>) {
        if self.uses_dual_terminal() {
            self.dual.hold(held);
        } else {
            self.primal.hold(held);
        }
    }

    fn check(
        &mut self,
        ctx: &mut EngineCtx<'_>,
    ) -> Result<verification::Ruling, session::InvariantError> {
        if self.uses_dual_terminal() {
            SimplexEngine::check(self.dual, ctx)
        } else {
            SimplexEngine::check(self.primal, ctx)
        }
    }

    fn unconfirmed(
        &mut self,
        ctx: &mut EngineCtx<'_>,
    ) -> Result<dual::session::Settlement, session::InvariantError> {
        if self.uses_dual_terminal() {
            SimplexEngine::unconfirmed(self.dual, ctx)
        } else {
            SimplexEngine::unconfirmed(self.primal, ctx)
        }
    }

    fn retry(
        &mut self,
        ctx: &mut EngineCtx<'_>,
        exponent: i32,
        cutoff: Option<i64>,
    ) -> Result<dual::StartOutcome, session::InvariantError> {
        if self.uses_dual_terminal() {
            SimplexEngine::retry(self.dual, ctx, exponent, cutoff)
        } else {
            SimplexEngine::retry(self.primal, ctx, exponent, cutoff)
        }
    }

    fn uncertified(
        &mut self,
        ctx: &mut EngineCtx<'_>,
        position: slot::Position,
    ) -> Result<Option<solve::Cause>, session::InvariantError> {
        if self.uses_dual_terminal() {
            SimplexEngine::uncertified(self.dual, ctx, position)
        } else {
            SimplexEngine::uncertified(self.primal, ctx, position)
        }
    }
}

/// Lazy owner of per-algorithm state under [`session::Session`], allocating Primal and Column
/// Sifting engines only on first dispatch.
#[derive(Debug)]
pub(crate) struct EngineBank {
    dual: dual::Dual,
    pub(super) primal: Option<primal::Primal>,
    sifting: Option<sifting::Sifting>,
}

impl EngineBank {
    pub(crate) fn new(scaling: &scale::Scaling, settings: policy::SimplexPolicy) -> EngineBank {
        EngineBank {
            dual: dual::Dual::new(scaling, settings),
            primal: None,
            sifting: None,
        }
    }

    pub(in crate::session) fn from_parts(
        dual: dual::Dual,
        primal: Option<primal::Primal>,
    ) -> EngineBank {
        EngineBank {
            dual,
            primal,
            sifting: None,
        }
    }

    pub(crate) fn dual(&self) -> &dual::Dual {
        &self.dual
    }

    pub(crate) fn dual_mut(&mut self) -> &mut dual::Dual {
        &mut self.dual
    }

    pub(in crate::session) fn primal_mut(
        &mut self,
        scaling: &scale::Scaling,
        settings: policy::SimplexPolicy,
    ) -> &mut primal::Primal {
        self.primal
            .get_or_insert_with(|| primal::Primal::new(scaling, settings))
    }

    pub(in crate::session) fn sifting_driver(
        &mut self,
        scaling: &scale::Scaling,
        settings: policy::SimplexPolicy,
    ) -> SiftingDriver<'_> {
        let primal = self
            .primal
            .get_or_insert_with(|| primal::Primal::new(scaling, settings));
        let sifting = self
            .sifting
            .get_or_insert_with(|| sifting::Sifting::new(scaling, settings));
        SiftingDriver {
            sifting,
            dual: &mut self.dual,
            primal,
        }
    }

    pub(in crate::session) fn grow(&mut self, scaling: &scale::Scaling) {
        if let Some(primal) = &mut self.primal {
            primal.grow(scaling);
        }
        if let Some(sifting) = &mut self.sifting {
            sifting.invalidate(scaling);
        }
    }

    pub(in crate::session) fn invalidate_non_dual(&mut self, scaling: &scale::Scaling) {
        if let Some(primal) = &mut self.primal {
            primal.invalidate_after_mutation(scaling);
        }
        if let Some(sifting) = &mut self.sifting {
            sifting.invalidate(scaling);
        }
    }

    pub(in crate::session) fn preserve_primal_for_objective_replace(
        &mut self,
        scaling: &scale::Scaling,
    ) {
        if let Some(primal) = &mut self.primal {
            primal.prepare_for_objective_replace(scaling);
        }
        if let Some(sifting) = &mut self.sifting {
            sifting.invalidate(scaling);
        }
    }

    pub(in crate::session) fn invalidate_primal_primals_for_box_change(&mut self) {
        if let Some(primal) = &mut self.primal {
            primal.invalidate_primals_for_box_change();
        }
    }

    pub(in crate::session) fn invalidate_primal_from_peer(&mut self) {
        if let Some(primal) = &mut self.primal {
            primal.invalidate_from_peer_engine();
        }
    }

    pub(in crate::session) fn apply_policy(
        &mut self,
        scaling: &scale::Scaling,
        settings: policy::SimplexPolicy,
    ) {
        self.dual.set_perturbation(settings.perturbation.mode);
        self.dual.invalidate_pricing();
        if let Some(primal) = &mut self.primal {
            primal.set_perturbation(settings.perturbation);
            primal.invalidate_after_mutation(scaling);
        }
        if let Some(sifting) = &mut self.sifting {
            sifting.invalidate(scaling);
        }
    }

    pub(in crate::session) fn invalidate_sifting_stage(&mut self) {
        if let Some(sifting) = &mut self.sifting {
            sifting.invalidate_stage();
        }
    }

    pub(crate) fn effective_engine(&self, engine: session::ActiveEngine) -> session::ActiveEngine {
        match engine {
            session::ActiveEngine::Dual => session::ActiveEngine::Dual,
            session::ActiveEngine::Primal => session::ActiveEngine::Primal,
            session::ActiveEngine::Sifting => self.sifting.as_ref().map_or(
                session::ActiveEngine::Primal,
                sifting::Sifting::terminal_family,
            ),
        }
    }

    pub(in crate::session) fn last_solve_baseline_scale(
        &self,
        last_engine: session::ActiveEngine,
    ) -> f64 {
        if last_engine == session::ActiveEngine::Sifting {
            self.sifting
                .as_ref()
                .map_or(1.0, sifting::Sifting::baseline_scale)
        } else {
            1.0
        }
    }

    pub(in crate::session) fn vertex_confirmation(
        &self,
        effective: session::ActiveEngine,
    ) -> solve::solution::VertexConfirmation {
        match effective {
            session::ActiveEngine::Dual => self.dual.vertex_confirmation(),
            session::ActiveEngine::Primal | session::ActiveEngine::Sifting => {
                self.primal.as_ref().map_or(
                    solve::solution::VertexConfirmation::Confirmed,
                    primal::Primal::vertex_confirmation,
                )
            }
        }
    }

    pub(in crate::session) fn held(
        &self,
        effective: session::ActiveEngine,
        binding: cert::Binding,
    ) -> Option<value::Value> {
        match effective {
            session::ActiveEngine::Dual => self.dual.held(binding),
            session::ActiveEngine::Primal | session::ActiveEngine::Sifting => {
                self.primal.as_ref().and_then(|primal| primal.held(binding))
            }
        }
    }

    pub(in crate::session) fn flush_touched(
        &mut self,
        effective: session::ActiveEngine,
        basis: &mut shared_basis::Basis,
        clock: &mut clock::DetClock,
    ) {
        match effective {
            session::ActiveEngine::Dual => self.dual.flush_touched_to_clock(basis, clock),
            session::ActiveEngine::Primal | session::ActiveEngine::Sifting => {
                if let Some(primal) = &mut self.primal {
                    primal.flush_touched_to_clock(basis, clock);
                }
            }
        }
    }

    pub(in crate::session) fn tally_into(
        &mut self,
        basis: &mut shared_basis::Basis,
        counters: &mut counter::Counters,
        diagnostics: &mut counter_diag::Diagnostics,
    ) {
        counters.touched.absorb(self.dual.take_touched(basis));
        let dual_diag = self.dual.take_diagnostics(basis);
        counters
            .touched
            .absorb(counter::Touched::diagnosed(&dual_diag));
        diagnostics.absorb(&dual_diag);

        if let Some(primal) = &mut self.primal {
            counters.touched.absorb(primal.take_touched(basis));
            let primal_diag = primal.take_diagnostics(basis);
            counters
                .touched
                .absorb(counter::Touched::diagnosed(&primal_diag));
            diagnostics.absorb(&primal_diag);
        }
    }

    pub(crate) fn primal_footprint(&self) -> u64 {
        self.primal.as_ref().map_or(0, primal::Primal::footprint)
    }

    pub(in crate::session) fn capture_primal_hold(&self) -> Option<primal::HeldPrimal> {
        self.primal.as_ref().map(primal::Primal::capture_hold)
    }

    pub(in crate::session) fn overwrite_primal_hold(&self, slot: &mut Option<primal::HeldPrimal>) {
        match (&self.primal, slot) {
            (Some(primal), Some(held)) => primal.overwrite_hold(held),
            (Some(primal), slot @ None) => *slot = Some(primal.capture_hold()),
            (None, slot) => *slot = None,
        }
    }

    pub(in crate::session) fn resume_from(
        &mut self,
        scaling: &scale::Scaling,
        settings: policy::SimplexPolicy,
        dual_held: &dual::HeldDual,
        primal_held: Option<&primal::HeldPrimal>,
    ) {
        self.dual.resume_hold(dual_held);
        match primal_held {
            Some(held) => {
                self.primal_mut(scaling, settings).resume_hold(held);
                if let Some(sifting) = &mut self.sifting {
                    sifting.invalidate(scaling);
                }
            }
            None => {
                self.primal = None;
                self.sifting = None;
            }
        }
    }

    pub(in crate::session) fn clone_primal(&self) -> Option<primal::Primal> {
        self.primal.clone()
    }

    pub(in crate::session) fn carry_from(
        &mut self,
        old: &EngineBank,
        scaling: &scale::Scaling,
        settings: policy::SimplexPolicy,
    ) {
        self.dual.carry(&old.dual);
        if let Some(old_primal) = &old.primal {
            self.primal_mut(scaling, settings).carry(old_primal);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::EngineBank;
    use crate::{primal, sifting};

    impl EngineBank {
        pub(crate) fn primal(&self) -> Option<&primal::Primal> {
            self.primal.as_ref()
        }

        pub(crate) fn sifting(&self) -> Option<&sifting::Sifting> {
            self.sifting.as_ref()
        }
    }
}
