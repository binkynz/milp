//! Stateful dual simplex [`Engine`], settings, basis/trail state, cuts, tolerances, and crossover.
//!
//! Assemble the stateful dual simplex Engine around its model, scaling, iterate, dual solver, proofs, history, and deterministic counters, because keeping lifecycle state and cross-cutting accessors in one root module lets private submodules share invariants cleanly.

pub mod basis;
pub mod crossover;
pub mod cut;
pub mod hold;
pub mod rebuilt;
pub mod settings;
pub mod tolerance;
pub mod trail;

mod bound;
mod checkpoint;
mod modify;
mod root;
mod rowset;
mod run;
mod solve;

use std::sync::Arc;

use crate::bound::{certificate, proof};
use crate::counter::{self, diagnostics as counter_diag};
use crate::model::{self, row};
use crate::{dual, scale, slot, state};

/// Indicates that an internal engine invariant was violated.
///
/// Numerical trouble is never reported as an invariant error (it surfaces as
/// [`crate::solve::Outcome::Unsolved`]). After an operation fails with an invariant error,
/// the engine's iterate is unspecified; call [`Engine::renew`] to restore a sound state.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("internal invariant broken at {at}")]
pub struct InvariantError {
    pub(crate) at: &'static str,
}

impl InvariantError {
    /// Returns the static location label where the violated invariant was detected.
    pub fn at(&self) -> &'static str {
        self.at
    }
}

/// Bounded-variable dual simplex LP engine holding active boxes, basis, factorization, undo trail,
/// hot-start slot, and deterministic work counters.
///
/// Not `Clone`: trail marks, holds, and proof bindings are tied to one engine's identity. Move
/// through a branch-and-bound tree using [`Engine::mark`], [`Engine::tighten`],
/// [`Engine::restrict`], [`Engine::relax`], and [`Engine::undo`], or jump across bases with
/// [`Engine::basis`] / [`Engine::load`] and [`Engine::hold`] / [`Engine::resume`].
#[derive(Debug)]
pub struct Engine {
    spec: Spec,
    state: state::State,
    dual: dual::Dual,
    proofs: Proofs,
    history: History,
    stats: Stats,
    tableau_workspace: Option<dual::workspace::Workspace>,
}

/// Failure while rebuilding an engine without deactivated or dropped rows via [`Engine::rebuild`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum RebuildError {
    /// A row listed in `drop` does not exist in the engine's model.
    #[error("{0} is not in the model")]
    UnknownRow(row::Id),
    /// An internal engine invariant failed while compacting the basis.
    #[error(transparent)]
    Invariant(#[from] InvariantError),
}

/// Failure while restoring an engine to a sound state after an error via [`Engine::renew`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum RenewError {
    /// The supplied trail mark was stale or came from another engine.
    #[error(transparent)]
    Trail(#[from] trail::Error),
    /// The supplied basis snapshot was incompatible with the engine's model.
    #[error(transparent)]
    Basis(#[from] basis::Error),
    /// An internal engine invariant failed while renewing the engine.
    #[error(transparent)]
    Invariant(#[from] InvariantError),
}

impl Engine {
    /// Creates a new dual simplex engine over `model` with `settings`, starting from the slack
    /// basis or a lower-triangular crash basis according to `settings.dual.crash`.
    pub fn new(model: Arc<model::Model>, settings: settings::Settings) -> Engine {
        Engine::over(
            Problem::new(
                model,
                settings.dual.scaling,
                settings.tolerances.equilibration,
            ),
            settings,
        )
    }

    /// Returns the model currently solved by this engine (the built model plus any appended cuts).
    pub fn model(&self) -> &model::Model {
        self.spec.problem.model()
    }

    /// Returns the identifier of the currently active minimization objective.
    pub fn active_objective(&self) -> model::objective::Id {
        self.state.costs().objective()
    }

    /// Returns `true` when the engine is standing at a verified optimal basis and no state
    /// mutation has occurred since.
    pub fn is_optimal(&self) -> bool {
        self.dual.optimum() == dual::Optimum::Factored
    }

    /// Returns `true` if `row` is currently deactivated on this engine.
    pub fn row_deactivated(&self, row: row::Id) -> bool {
        self.state.rows().deactivated(slot::Row::from(row))
    }

    /// Returns a snapshot of the engine's deterministic work and event [`counter::Counters`].
    ///
    /// Reflects any overflow, unbounded bound, or correction work already triggered by reading an
    /// optimum's [`solution::View::safe`](crate::solve::solution::View::safe).
    pub fn counters(&self) -> counter::Counters {
        let mut counters = self.stats.counters;
        if let Some((reading, effort)) = self.proofs.proof.uncounted() {
            counters.read(reading);
            counters.corrected(effort);
        }
        counters
    }

    /// Returns a snapshot of the engine's non-steering [`counter_diag::Diagnostics`].
    pub fn diagnostics(&self) -> counter_diag::Diagnostics {
        let mut diagnostics = self.stats.diagnostics;
        diagnostics.absorb(&self.proofs.proof.tallied());
        diagnostics.trace.path = self.stats.diagnostics.trace.path;
        diagnostics
    }

    /// Captures an opaque [`crossover::EngineSnapshot`] of the engine's adaptive crossover
    /// selectors (solve traversal routes, pricing mode, and CHUZR regime).
    pub fn crossover_snapshot(&self) -> crossover::EngineSnapshot {
        self.dual.crossover_snapshot()
    }

    /// Restores the engine's adaptive crossover selectors from `snapshot`.
    ///
    /// Preserves the target engine's model, dimensions, settings, basis, and bounds while
    /// transferring the saved arms, phases, hold backoffs, and EWMA statistics across lexicographic
    /// levels or rebuilds.
    pub fn restore_crossover(&mut self, snapshot: &crossover::EngineSnapshot) {
        self.dual.restore_crossover(snapshot);
    }

    pub(crate) fn state(&self) -> &state::State {
        &self.state
    }

    pub(crate) fn dual(&self) -> &dual::Dual {
        &self.dual
    }

    #[cfg(test)]
    pub(crate) fn dual_mut(&mut self) -> &mut dual::Dual {
        &mut self.dual
    }

    pub(crate) fn scaling(&self) -> &scale::Scaling {
        self.spec.problem.scaling()
    }

    pub(crate) fn proof(&self) -> &proof::Proof {
        &self.proofs.proof
    }

    pub(crate) fn binding(&self) -> certificate::Binding {
        certificate::Binding::new(self.history.trail.mark(), self.history.version)
    }

    // What the tableau view solves with and charges its work to.
    pub(crate) fn tableau_parts(
        &mut self,
    ) -> Result<
        (
            &scale::Scaling,
            &state::State,
            &mut dual::Dual,
            &mut counter::Counters,
            &mut dual::workspace::Workspace,
        ),
        InvariantError,
    > {
        let workspace = self.tableau_workspace.as_mut().ok_or(InvariantError {
            at: "engine::tableau_parts",
        })?;
        Ok((
            self.spec.problem.scaling(),
            &self.state,
            &mut self.dual,
            &mut self.stats.counters,
            workspace,
        ))
    }

    pub(crate) fn prepare_tableau_workspace(&mut self) {
        let scaling = self.spec.problem.scaling();
        match self.tableau_workspace.as_mut() {
            Some(ws) => ws.prepare_tableau(scaling),
            None => {
                self.tableau_workspace = Some(dual::workspace::Workspace::tableau_for(scaling));
            }
        }
    }

    pub(crate) fn tableau_workspace(&self) -> Option<&dual::workspace::Workspace> {
        self.tableau_workspace.as_ref()
    }

    // Initial basis on creation, chosen from settings.
    fn over(problem: Problem, settings: settings::Settings) -> Engine {
        let (model, scaling) = (problem.model(), problem.scaling());
        let state = match settings.dual.crash {
            settings::Crash::Off => state::State::slack(model, scaling),
            settings::Crash::Triangular => state::State::crash(model, scaling),
            settings::Crash::Auto => state::State::crash_auto(model, scaling),
        };
        let mut dual = dual::Dual::new(scaling, settings);
        if state.partition().has_structurals(model.columns()) {
            dual.mark_unweighed();
            dual.mark_crashed();
        }

        Engine::assembled(problem, state, dual, settings)
    }

    // Fresh engine on the all-logical slack basis (for rebuild/repair paths).
    fn from_slack(problem: Problem, settings: settings::Settings) -> Engine {
        let (model, scaling) = (problem.model(), problem.scaling());
        let state = state::State::slack(model, scaling);
        let dual = dual::Dual::new(scaling, settings);

        Engine::assembled(problem, state, dual, settings)
    }

    // An engine of its own around an iterate and a dual: a new identity, an empty trail, no
    // proof, hot start, continuation or counters yet.
    fn assembled(
        problem: Problem,
        state: state::State,
        dual: dual::Dual,
        settings: settings::Settings,
    ) -> Engine {
        let model = problem.model();
        let identity = slot::Identity::fresh();

        Engine {
            proofs: Proofs {
                proof: proof::Proof::new(model.rows(), model.columns()),
                root: root::Root::default(),
            },
            spec: Spec { problem, settings },
            state,
            dual,
            history: History {
                trail: trail::Trail::new(identity),
                hot: hold::Slot::new(),
                continuation: run::Continuation::Fresh,
                version: row::Version::new(identity),
            },
            stats: Stats::default(),
            tableau_workspace: None,
        }
    }

    // Moves the work the solves and factorisations did into the counters, and what they measured
    // into the diagnostics, with the factorisations' and updates' entries among it counted in the
    // counters too.
    pub(super) fn tally(&mut self) {
        self.stats.counters.touched.absorb(self.dual.take_touched());
        let mut upkeep = counter::Touched::default();
        upkeep.linear.price = self.state.take_upkeep();
        self.stats.counters.touched.absorb(upkeep);
        let diagnostics = self.dual.take_diagnostics();
        self.stats
            .counters
            .touched
            .absorb(counter::Touched::diagnosed(&diagnostics));
        self.stats.diagnostics.absorb(&diagnostics);
    }

    #[cfg(test)]
    fn continuation(&self) -> run::Continuation {
        self.history.continuation
    }
}

// Model, scaling, and configured solver settings.
#[derive(Debug)]
struct Spec {
    problem: Problem,
    settings: settings::Settings,
}

// Exact safe-bound/certificate state and cached interior dual point for root shifts.
#[derive(Debug)]
struct Proofs {
    proof: proof::Proof,
    // The interior dual point the root request shifts toward, kept for its objective.
    root: root::Root,
}

// Undo trail, hot-start slot, chunked continuation, and row-set version.
#[derive(Debug)]
struct History {
    trail: trail::Trail,
    hot: hold::Slot,
    continuation: run::Continuation,
    version: row::Version,
}

// Deterministic work counters and floating-point diagnostic measurements.
#[derive(Debug, Default)]
struct Stats {
    counters: counter::Counters,
    diagnostics: counter_diag::Diagnostics,
}

// The model as this engine solves it, with the scaled copies of its matrix, which change
// together when a cut is appended. The engine's copy of the model is copied on its first cut,
// so the caller's stays as built.
#[derive(Debug)]
struct Problem {
    model: Arc<model::Model>,
    scaling: scale::Scaling,
    mode: settings::Scaling,
}

impl Problem {
    fn new(
        model: Arc<model::Model>,
        mode: settings::Scaling,
        equilibration: tolerance::Equilibration,
    ) -> Problem {
        let scaling = match mode {
            settings::Scaling::BoxRow => scale::Scaling::new(&model),
            settings::Scaling::Equilibrated => {
                scale::Scaling::equilibrated_with(&model, equilibration)
            }
        };
        Problem {
            model,
            scaling,
            mode,
        }
    }

    fn with_scaling(
        model: Arc<model::Model>,
        scaling: scale::Scaling,
        mode: settings::Scaling,
    ) -> Problem {
        Problem {
            model,
            scaling,
            mode,
        }
    }

    fn model(&self) -> &model::Model {
        &self.model
    }

    fn scaling(&self) -> &scale::Scaling {
        &self.scaling
    }

    // The scaling grows with the row rather than being built again: it is the scaling `new`
    // would build over the grown model.
    fn append(&mut self, checked: cut::Checked) -> row::Id {
        let row = Arc::make_mut(&mut self.model).append(checked);
        self.scaling.append(&self.model);
        debug_assert!(
            self.mode != settings::Scaling::BoxRow
                || self.scaling == scale::Scaling::new(&self.model)
        );
        row
    }

    // A batch's rows, the scaling grown by them at once: each row's exponent reads only its own
    // coefficients and the column exponents, which only the column boxes set, so it is the
    // scaling the rows appended one by one would end at.
    fn extend(&mut self, accepted: cut::Accepted) -> Vec<row::Id> {
        let rows = Arc::make_mut(&mut self.model).extend(accepted.into_rows());
        self.scaling.append(&self.model);
        debug_assert!(
            self.mode != settings::Scaling::BoxRow
                || self.scaling == scale::Scaling::new(&self.model)
        );
        rows
    }

    fn replace_objective(
        &mut self,
        objective: crate::model::objective::Id,
        entries: model::Entries,
    ) -> bool {
        Arc::make_mut(&mut self.model).replace_objective(objective, entries)
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_asked_batch;
#[cfg(test)]
mod tests_carried;
#[cfg(test)]
mod tests_cut;
#[cfg(test)]
mod tests_faults;
#[cfg(test)]
mod tests_kept;
#[cfg(test)]
mod tests_rebuilt;
#[cfg(test)]
mod tests_warm;
#[cfg(test)]
mod tests_whole_weights;

#[cfg(test)]
mod invariant_tests {
    use crate::engine;

    #[test]
    fn invariant_error_reports_static_site_and_size() {
        let err = engine::InvariantError {
            at: "simplex::test::site",
        };

        assert_eq!(err.at(), "simplex::test::site");
        assert_eq!(
            err.to_string(),
            "internal invariant broken at simplex::test::site"
        );
        assert_eq!(size_of::<engine::InvariantError>(), 2 * size_of::<usize>());
    }
}
