//! Uniform peer-engine execution contract and lazy per-session engine ownership.
//!
//! Isolating the common `SimplexEngine` control surface behind [`EngineCtx`] lets [`crate::session::driver::SolveDriver`]
//! execute Dual, Primal, and Column Sifting (and future interior-point/crossover engines) through
//! one monomorphized verification and clock-settlement loop, while [`EngineBank`] allocates Primal
//! and Sifting engine state lazily on first dispatch so Dual and MIP child-node solves pay zero
//! allocation or invalidation cost for unused engines.

pub(super) mod impls;

use milp_core::clock;
use milp_exact::value;

use crate::basis::{self as shared_basis, lifecycle, sharpness, unscaled, verification};
use crate::cert;
use crate::counter::{self, diagnostics as counter_diag};
use crate::dual::{self, iteration};
use crate::session::driver;
use crate::{model, policy, primal, scale, session, sifting, slot, solve, state};

/// Per-run budget and cutoff parameters supplied uniformly to every simplex engine.
#[derive(Clone, Copy, Debug)]
pub(super) struct EngineRequest {
    pub(super) pivots: solve::Pivots,
    pub(super) cutoff: Option<i64>,
}

/// Shared basis, iterate, model, counter, cancellation, and clock handles borrowed for one run.
pub(super) struct EngineCtx<'a> {
    pub(super) model: &'a model::Model,
    pub(super) scaling: &'a scale::Scaling,
    pub(super) state: &'a mut state::State,
    pub(super) basis: &'a mut shared_basis::Basis,
    pub(super) accepted: &'a mut Option<Box<driver::accepted::Accepted>>,
    pub(super) counters: &'a mut counter::Counters,
    pub(super) cancel: Option<&'a clock::CancelToken>,
    pub(super) clock: &'a mut clock::DetClock,
}

/// Unified control-plane interface implemented by every solver engine under [`session::Session`].
pub(super) trait SimplexEngine {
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

    fn lifecycle(&self) -> &lifecycle::Lifecycle;

    fn lifecycle_mut(&mut self) -> &mut lifecycle::Lifecycle;

    fn check(
        &mut self,
        ctx: &mut EngineCtx<'_>,
    ) -> Result<unscaled::Ruling, session::InvariantError>;

    fn unconfirmed(
        &mut self,
        ctx: &mut EngineCtx<'_>,
    ) -> Result<verification::Settlement, session::InvariantError>;

    fn retry(
        &mut self,
        ctx: &mut EngineCtx<'_>,
        exponent: i32,
        cutoff: Option<i64>,
    ) -> Result<dual::StartOutcome, session::InvariantError>;

    /// Goes on from the current basis under the tolerance [`shared_basis::Basis::sharpen`] took.
    fn sharpen(
        &mut self,
        ctx: &mut EngineCtx<'_>,
        doubt: sharpness::Doubt,
    ) -> Result<dual::StartOutcome, session::InvariantError>;

    fn uncertified(
        &mut self,
        ctx: &mut EngineCtx<'_>,
        position: slot::Position,
    ) -> Result<Option<solve::Cause>, session::InvariantError>;
}

/// A change to what the engines share, by what it leaves of the standing each keeps between runs.
#[derive(Clone, Copy, Debug)]
pub(crate) enum StateChange<'a> {
    /// Rows were appended. The dual has taken them up already.
    RowsGrown { scaling: &'a scale::Scaling },
    /// Another basis was loaded, or the trail was unwound. The dual has taken it up already.
    BasisReplaced { scaling: &'a scale::Scaling },
    /// Another objective is active. The primal keeps its edge weights where `primal_preserved`
    /// says that it ran last and that its basis is still factored and primal feasible.
    ObjectiveReplaced {
        scaling: &'a scale::Scaling,
        primal_preserved: bool,
    },
    /// The box of a column or the range of a row changed, or rows were switched on or off.
    BoxChanged,
    /// `from` takes over the iterate. It moves `x_B` and takes up the recorded moves, neither of
    /// which the dual's list of infeasible rows or the primal's seeded weights hear of.
    PeerMoved { from: session::ActiveEngine },
    /// An accepted iterate was put back behind the back of every engine.
    IterateRestored,
    /// The sifting run cannot go on from its working set.
    SiftingStageEnded,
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

    pub(super) fn from_parts(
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

    pub(super) fn primal_mut(
        &mut self,
        scaling: &scale::Scaling,
        settings: policy::SimplexPolicy,
    ) -> &mut primal::Primal {
        self.primal
            .get_or_insert_with(|| Box::new(primal::Primal::new(scaling, settings)))
    }

    pub(super) fn sifting_driver(
        &mut self,
        scaling: &scale::Scaling,
        settings: policy::SimplexPolicy,
    ) -> impls::SiftingDriver<'_> {
        let primal = self
            .primal
            .get_or_insert_with(|| Box::new(primal::Primal::new(scaling, settings)));
        let sifting = self
            .sifting
            .get_or_insert_with(|| Box::new(sifting::Sifting::new(scaling, settings)));
        impls::SiftingDriver::new(sifting, &mut self.dual, primal)
    }

    /// Has every engine drop what `change` makes stale of the standing it keeps between runs.
    /// Engines that never ran have none.
    pub(crate) fn apply_change(&mut self, change: StateChange<'_>) {
        let EngineBank {
            dual,
            primal,
            sifting,
        } = self;
        let (primal, sifting) = (primal.as_deref_mut(), sifting.as_deref_mut());
        match change {
            StateChange::RowsGrown { scaling } => {
                if let Some(primal) = primal {
                    primal.grow(scaling);
                }
                if let Some(sifting) = sifting {
                    sifting.invalidate(scaling);
                }
            }
            StateChange::BasisReplaced { scaling }
            | StateChange::ObjectiveReplaced {
                scaling,
                primal_preserved: false,
            } => {
                if let Some(primal) = primal {
                    primal.invalidate_after_mutation(scaling);
                }
                if let Some(sifting) = sifting {
                    sifting.invalidate(scaling);
                }
            }
            StateChange::ObjectiveReplaced {
                scaling,
                primal_preserved: true,
            } => {
                if let Some(primal) = primal {
                    primal.prepare_for_objective_replace(scaling);
                }
                if let Some(sifting) = sifting {
                    sifting.invalidate(scaling);
                }
            }
            StateChange::BoxChanged => {
                if let Some(primal) = primal {
                    primal.invalidate_primals_for_box_change();
                }
            }
            StateChange::PeerMoved { from } => {
                if from != session::ActiveEngine::Dual {
                    dual.invalidate_pricing();
                }
                if from != session::ActiveEngine::Primal
                    && let Some(primal) = primal
                {
                    primal.invalidate_from_peer_engine();
                }
            }
            StateChange::IterateRestored => {
                dual.invalidate_pricing();
                if let Some(primal) = primal {
                    primal.invalidate_from_peer_engine();
                }
                if let Some(sifting) = sifting {
                    sifting.invalidate_stage();
                }
            }
            StateChange::SiftingStageEnded => {
                if let Some(sifting) = sifting {
                    sifting.invalidate_stage();
                }
            }
        }
    }

    pub(super) fn apply_policy(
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

    pub(super) fn last_solve_baseline_scale(&self, last_engine: session::ActiveEngine) -> f64 {
        if last_engine == session::ActiveEngine::Sifting {
            self.sifting
                .as_deref()
                .map_or(1.0, sifting::Sifting::baseline_scale)
        } else {
            1.0
        }
    }

    /// Has every engine take its standing afresh from an iterate put back behind its back, whose
    /// vertex `effective` reports as `confirmation`. Fails if that engine never ran.
    pub(super) fn stand_restored(
        &mut self,
        effective: session::ActiveEngine,
        confirmation: solve::solution::VertexConfirmation,
    ) -> Result<(), session::InvariantError> {
        self.dual.mark_unweighed();
        self.apply_change(StateChange::IterateRestored);
        let lifecycle = match effective {
            session::ActiveEngine::Dual => self.dual.lifecycle_mut(),
            session::ActiveEngine::Primal | session::ActiveEngine::Sifting => self
                .primal
                .as_deref_mut()
                .ok_or(session::InvariantError {
                    at: &"engine::stand_restored",
                })?
                .lifecycle_mut(),
        };
        lifecycle.vertex_confirmation = confirmation;
        Ok(())
    }

    // Where the verification of `effective` stands; none for an engine that never ran.
    fn lifecycle(&self, effective: session::ActiveEngine) -> Option<&lifecycle::Lifecycle> {
        match effective {
            session::ActiveEngine::Dual => Some(self.dual.lifecycle()),
            session::ActiveEngine::Primal | session::ActiveEngine::Sifting => {
                self.primal.as_deref().map(primal::Primal::lifecycle)
            }
        }
    }

    pub(super) fn vertex_confirmation(
        &self,
        effective: session::ActiveEngine,
    ) -> solve::solution::VertexConfirmation {
        self.lifecycle(effective).map_or(
            solve::solution::VertexConfirmation::Confirmed,
            |lifecycle| lifecycle.vertex_confirmation,
        )
    }

    pub(super) fn held(
        &self,
        effective: session::ActiveEngine,
        binding: cert::Binding,
    ) -> Option<value::Value> {
        self.lifecycle(effective)?.held(binding)
    }

    pub(super) fn flush_touched(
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

    pub(super) fn tally_into(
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

    /// The entries a copy of the engines `dispatch` may run writes.
    pub(super) fn footprint(&self, dispatch: policy::DispatchPolicy) -> u64 {
        dispatched_footprint(dispatch, self.dual.footprint(), self.primal_footprint())
    }

    pub(super) fn capture_primal_hold(&self) -> Option<primal::HeldPrimal> {
        self.primal.as_deref().map(primal::Primal::capture_hold)
    }

    pub(super) fn overwrite_primal_hold(&self, slot: &mut Option<primal::HeldPrimal>) {
        match (&self.primal, slot) {
            (Some(primal), Some(held)) => primal.overwrite_hold(held),
            (Some(primal), slot @ None) => *slot = Some(primal.capture_hold()),
            (None, slot) => *slot = None,
        }
    }

    pub(super) fn resume_from(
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

    pub(super) fn clone_dual(&self) -> Box<dual::Dual> {
        self.dual.clone()
    }

    pub(super) fn clone_primal(&self) -> Option<Box<primal::Primal>> {
        self.primal.clone()
    }

    pub(super) fn carry_from(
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

/// The footprint of the engines `dispatch` may run, out of the `dual`'s and the `primal`'s.
pub(super) fn dispatched_footprint(
    dispatch: policy::DispatchPolicy,
    dual: u64,
    primal: u64,
) -> u64 {
    match (dispatch.method, dispatch.warm_method) {
        (policy::Method::Dual, _)
        | (policy::Method::Auto, policy::WarmMethod::PreferDualOnWarm) => dual,
        (policy::Method::Primal, _) => primal,
        (policy::Method::Sifting | policy::Method::Auto, _) => dual.saturating_add(primal),
    }
}

#[cfg(test)]
mod tests {
    use crate::model::{builder, fixture};
    use crate::solve::solution;
    use crate::{policy, primal, scale, session, sifting};

    impl super::EngineBank {
        pub(crate) fn primal(&self) -> Option<&primal::Primal> {
            self.primal.as_deref()
        }

        pub(crate) fn sifting(&self) -> Option<&sifting::Sifting> {
            self.sifting.as_deref()
        }
    }

    #[test]
    fn an_optimum_of_an_engine_that_never_ran_is_not_put_back() {
        let (builder, _) = builder::Builder::new()
            .objective(fixture::terms([]))
            .unwrap();
        let scaling = scale::Scaling::new(&builder.build());
        let settings = policy::SimplexPolicy::default();
        let mut bank = super::EngineBank::new(&scaling, settings);
        let doubted = solution::VertexConfirmation::Doubted;

        bank.stand_restored(session::ActiveEngine::Dual, doubted)
            .unwrap();
        for engine in [
            session::ActiveEngine::Primal,
            session::ActiveEngine::Sifting,
        ] {
            assert!(bank.stand_restored(engine, doubted).is_err());
        }
        bank.primal_mut(&scaling, settings);
        for engine in [
            session::ActiveEngine::Primal,
            session::ActiveEngine::Sifting,
        ] {
            bank.stand_restored(engine, doubted).unwrap();
            assert_eq!(bank.vertex_confirmation(engine), doubted);
        }
    }

    #[test]
    fn no_change_sets_up_an_engine_that_never_ran() {
        let (builder, _) = builder::Builder::new()
            .objective(fixture::terms([]))
            .unwrap();
        let scaling = &scale::Scaling::new(&builder.build());
        let mut bank = super::EngineBank::new(scaling, policy::SimplexPolicy::default());

        for change in [
            super::StateChange::RowsGrown { scaling },
            super::StateChange::BasisReplaced { scaling },
            super::StateChange::ObjectiveReplaced {
                scaling,
                primal_preserved: true,
            },
            super::StateChange::ObjectiveReplaced {
                scaling,
                primal_preserved: false,
            },
            super::StateChange::BoxChanged,
            super::StateChange::PeerMoved {
                from: session::ActiveEngine::Sifting,
            },
            super::StateChange::IterateRestored,
            super::StateChange::SiftingStageEnded,
        ] {
            bank.apply_change(change);
            assert!(bank.primal().is_none() && bank.sifting().is_none());
        }
    }

    #[test]
    fn a_copy_counts_the_engines_its_dispatch_may_run() {
        let count = |method, warm_method| {
            let dispatch = policy::DispatchPolicy {
                method,
                warm_method,
                ..policy::SimplexPolicy::default().dispatch
            };
            super::dispatched_footprint(dispatch, 2, 3)
        };
        for warm in [
            policy::WarmMethod::PreferDualOnWarm,
            policy::WarmMethod::Strict,
        ] {
            assert_eq!(count(policy::Method::Dual, warm), 2);
            assert_eq!(count(policy::Method::Primal, warm), 3);
            assert_eq!(count(policy::Method::Sifting, warm), 5);
        }
        assert_eq!(
            count(policy::Method::Auto, policy::WarmMethod::PreferDualOnWarm),
            2
        );
        assert_eq!(count(policy::Method::Auto, policy::WarmMethod::Strict), 5);
    }
}
