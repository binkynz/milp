//! Uniform peer-engine execution contract and lazy per-session engine ownership.
//!
//! Isolating the common `SimplexEngine` control surface behind [`EngineCtx`] lets [`crate::session::driver::SolveDriver`]
//! execute Dual, Primal, and Column Sifting (and future interior-point/crossover engines) through
//! one monomorphized verification and clock-settlement loop, while [`EngineBank`] allocates Primal
//! and Sifting engine state lazily on first dispatch so Dual and MIP child-node solves pay zero
//! allocation or invalidation cost for unused engines.

mod impls;

use std::sync::atomic::AtomicBool;

use milp_core::clock;
use milp_exact::value;

pub(in crate::session) use self::impls::SiftingDriver;
use crate::basis::{self as shared_basis, unscaled};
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

    fn hold_bound(&mut self, held: Option<unscaled::Held>);

    fn check(
        &mut self,
        ctx: &mut EngineCtx<'_>,
    ) -> Result<unscaled::Ruling, session::InvariantError>;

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

/// Lazy owner of per-algorithm state under [`session::Session`], allocating Primal and Column
/// Sifting engines only on first dispatch.
#[derive(Debug)]
pub(crate) struct EngineBank {
    dual: Box<dual::Dual>,
    pub(super) primal: Option<Box<primal::Primal>>,
    sifting: Option<Box<sifting::Sifting>>,
}

impl EngineBank {
    pub(crate) fn new(scaling: &scale::Scaling, settings: policy::SimplexPolicy) -> EngineBank {
        EngineBank {
            dual: Box::new(dual::Dual::new(scaling, settings)),
            primal: None,
            sifting: None,
        }
    }

    pub(in crate::session) fn from_parts(
        dual: Box<dual::Dual>,
        primal: Option<Box<primal::Primal>>,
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
            .get_or_insert_with(|| Box::new(primal::Primal::new(scaling, settings)))
    }

    pub(in crate::session) fn sifting_driver(
        &mut self,
        scaling: &scale::Scaling,
        settings: policy::SimplexPolicy,
    ) -> SiftingDriver<'_> {
        let primal = self
            .primal
            .get_or_insert_with(|| Box::new(primal::Primal::new(scaling, settings)));
        let sifting = self
            .sifting
            .get_or_insert_with(|| Box::new(sifting::Sifting::new(scaling, settings)));
        SiftingDriver::new(sifting, &mut self.dual, primal)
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
            session::ActiveEngine::Sifting => self.sifting.as_deref().map_or(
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
                .as_deref()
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
                self.primal.as_deref().map_or(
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
        self.primal.as_deref().map_or(0, primal::Primal::footprint)
    }

    pub(in crate::session) fn capture_primal_hold(&self) -> Option<primal::HeldPrimal> {
        self.primal.as_deref().map(primal::Primal::capture_hold)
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

    pub(in crate::session) fn clone_dual(&self) -> Box<dual::Dual> {
        self.dual.clone()
    }

    pub(in crate::session) fn clone_primal(&self) -> Option<Box<primal::Primal>> {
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
            self.primal.as_deref()
        }

        pub(crate) fn sifting(&self) -> Option<&sifting::Sifting> {
            self.sifting.as_deref()
        }
    }
}
