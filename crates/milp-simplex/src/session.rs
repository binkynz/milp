//! Stateful dual simplex [`Session`], settings, basis/trail state, cuts, tolerances, and crossover.
//!
//! Assemble the stateful dual simplex Engine around its model, scaling, iterate, dual solver, proofs, history, and deterministic counters, because keeping lifecycle state and cross-cutting accessors in one root module lets private submodules share invariants cleanly.

pub mod basis;
pub mod solve;
#[cfg(test)]
#[path = "session/tests.rs"]
mod suite;

use std::sync::Arc;

use milp_core::clock;

use crate::basis::{self as shared_basis, workspace};
use crate::bound::proof;
use crate::cert as certificate;
use crate::counter::{self, diagnostics as counter_diag};
use crate::dual;
use crate::index::Key as _;
use crate::model::{self, row};
use crate::primal::{self, phase as primal_phase};
use crate::session::basis::{crossover, hold};
use crate::session::rowset::cut;
use crate::session::solve::{root, run};
use crate::{policy, scale, slot, state};

/// Which simplex engine (`Dual` or `Primal`) executes or most recently executed a solve.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ActiveEngine {
    #[default]
    Dual,
    Primal,
}

impl ActiveEngine {
    #[inline]
    pub(crate) const fn other(self) -> ActiveEngine {
        match self {
            ActiveEngine::Dual => ActiveEngine::Primal,
            ActiveEngine::Primal => ActiveEngine::Dual,
        }
    }
}

/// Indicates that an internal engine invariant was violated.
///
/// Numerical trouble is never reported as an invariant error (it surfaces as
/// [`crate::solve::Outcome::Unsolved`]). After an operation fails with an invariant error,
/// the engine's iterate is unspecified; call [`Session::renew`] to restore a sound state.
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
/// through a branch-and-bound tree using [`Session::mark`], [`Session::tighten`],
/// [`Session::restrict`], [`Session::relax`], and [`Session::undo`], or jump across bases with
/// [`Session::basis`] / [`Session::load`] and [`Session::hold`] / [`Session::resume`].
#[derive(Debug)]
pub struct Session {
    spec: Spec,
    state: state::State,
    basis: shared_basis::Basis,
    dual: dual::Dual,
    primal: primal::Primal,
    last_engine: ActiveEngine,
    proofs: Proofs,
    history: History,
    stats: Stats,
    tableau_workspace: Option<workspace::Workspace>,
}

/// Failure while rebuilding an engine without deactivated or dropped rows via [`Session::rebuild`].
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

/// Failure while restoring an engine to a sound state after an error via [`Session::renew`].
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

impl Session {
    /// Creates a new dual simplex engine over `model` with `settings`, starting from the slack
    /// basis or a lower-triangular crash basis according to `settings.crash`.
    pub fn new(model: Arc<model::Model>, settings: policy::SimplexPolicy) -> Session {
        Session::over(
            Problem::new(model, settings.scaling.mode, settings.scaling.equilibration),
            settings,
        )
    }

    /// Returns the active [`policy::SimplexPolicy`] configuration for this session.
    pub fn policy(&self) -> policy::SimplexPolicy {
        self.spec.settings
    }

    /// Returns the model currently solved by this session (the built model plus any appended cuts).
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
        self.last_optimum() == dual::Optimum::Factored
    }

    /// Updates the configured simplex algorithm [`policy::Method`] for subsequent solves on this
    /// session.
    ///
    /// When switching a fresh untouched session (zero solves, unfactored basis, fresh continuation)
    /// to [`policy::Method::Primal`], repositions non-steered finite nonbasic variables closer to
    /// `0` for an efficient Phase I start.
    pub fn set_method(&mut self, method: policy::Method) {
        self.spec.settings.method = method;
        if method == policy::Method::Primal
            && self.stats.counters.solves == 0
            && self.history.continuation == run::Continuation::Fresh
            && self.basis.inverse().status() == shared_basis::inverse::Status::Unfactored
        {
            self.state
                .reposition_for_primal_cold(self.spec.problem.model());
        }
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

    /// Records on `clock` the copies a hold, resume, load or renewal owes, which the next solve
    /// would otherwise pay.
    pub fn settle_copies(&mut self, clock: &mut clock::DetClock) {
        self.dual.settle_copied(clock);
        self.primal.settle_copied(clock);
    }

    /// Captures an opaque [`crossover::CrossoverSnapshot`] of the engine's adaptive crossover
    /// selectors (solve traversal routes, pricing mode, and CHUZR regime).
    pub fn crossover_snapshot(&self) -> crossover::CrossoverSnapshot {
        crossover::CrossoverSnapshot::new(
            self.basis.inverse().route_snapshot(),
            self.dual.pricing_crossover(),
        )
    }

    /// Restores the engine's adaptive crossover selectors from `snapshot`.
    ///
    /// Preserves the target engine's model, dimensions, settings, basis, and bounds while
    /// transferring the saved arms, phases, hold backoffs, and EWMA statistics across lexicographic
    /// levels or rebuilds.
    pub fn restore_crossover(&mut self, snapshot: &crossover::CrossoverSnapshot) {
        self.basis.inverse_mut().restore_route(snapshot.route());
        self.dual.restore_pricing_crossover(snapshot.pricing());
    }

    pub(crate) fn state(&self) -> &state::State {
        &self.state
    }

    #[cfg(test)]
    pub(crate) fn shared_basis(&self) -> &shared_basis::Basis {
        &self.basis
    }

    #[cfg(test)]
    pub(crate) fn shared_basis_mut(&mut self) -> &mut shared_basis::Basis {
        &mut self.basis
    }

    pub(crate) fn dual(&self) -> &dual::Dual {
        &self.dual
    }

    pub(crate) fn last_engine(&self) -> ActiveEngine {
        self.last_engine
    }

    pub(crate) fn last_optimum(&self) -> dual::Optimum {
        match self.last_engine {
            ActiveEngine::Dual => self.dual.optimum(),
            ActiveEngine::Primal => self.primal.optimum(),
        }
    }

    pub(crate) fn last_vertex_confirmation(&self) -> crate::solve::solution::VertexConfirmation {
        match self.last_engine {
            ActiveEngine::Dual => self.dual.vertex_confirmation(),
            ActiveEngine::Primal => self.primal.vertex_confirmation(),
        }
    }

    pub(crate) fn last_held(
        &self,
        binding: certificate::Binding,
    ) -> Option<milp_exact::value::Value> {
        match self.last_engine {
            ActiveEngine::Dual => self.dual.held(binding),
            ActiveEngine::Primal => self.primal.held(binding),
        }
    }

    pub(crate) fn conclude_all(&mut self, optimum: dual::Optimum) {
        self.dual.conclude(optimum);
        self.primal.conclude(optimum);
    }

    #[cfg(test)]
    pub(crate) fn dual_mut(&mut self) -> &mut dual::Dual {
        &mut self.dual
    }

    pub(crate) fn select_engine(
        &self,
        clock: &mut clock::DetClock,
    ) -> Result<ActiveEngine, InvariantError> {
        match self.spec.settings.method {
            policy::Method::Dual => Ok(ActiveEngine::Dual),
            policy::Method::Primal => Ok(ActiveEngine::Primal),
            policy::Method::Auto => {
                if self.history.continuation == run::Continuation::Continuing {
                    return Ok(self.last_engine);
                }
                let model = self.spec.problem.model();
                let rows = model.rows();
                let cols = model.columns();
                let vars = self.state.partition().vars();
                let tolerances = self.basis.tolerances();
                let primal_tol = tolerances.numerical.feasibility.primal;
                let dual_tol = tolerances.numerical.feasibility.dual;

                if self.basis.inverse().status() == shared_basis::inverse::Status::Factored {
                    let allowance = crate::state::domain::Allowance::Loose(primal_tol);
                    let mut primal_infeas: u64 = u64::from(self.state.moved().has_nonbasics());
                    for r_slot in 0..rows {
                        let pos = crate::index::Key::from_slot(r_slot);
                        let basic = self.state.partition().basic_at(pos)?;
                        if primal_phase::classify_variable(model, &self.state, basic, allowance)?
                            != primal_phase::ViolateState::Feasible
                        {
                            primal_infeas = primal_infeas.saturating_add(1);
                        }
                    }
                    let mut dual_infeas: u64 = 0;
                    let sides = self.state.partition().side_slice();
                    let reduced = self.state.price().reduced_slice();
                    let domain = self.state.domain();
                    let (fixed, fixed_count) = domain.fixed_bitmap();
                    let primals = self.state.primal().values();
                    for v_slot in 0..vars {
                        let side = sides.get(v_slot as usize).copied().unwrap_or(0);
                        if side == 0 {
                            continue;
                        }
                        if fixed_count > 0 && fixed.contains(v_slot) {
                            continue;
                        }
                        let var = slot::Var::from_slot(v_slot);
                        let d = reduced.get(v_slot as usize).copied().unwrap_or(0.0);
                        let x = primals.get(v_slot as usize).copied().unwrap_or(0.0);
                        let viol = if domain.is_free_interior(var, x) {
                            d.abs()
                        } else {
                            -f64::from(side) * d
                        };
                        if !d.is_finite() || viol > dual_tol {
                            dual_infeas = dual_infeas.saturating_add(1);
                        }
                    }
                    clock.record(
                        clock::CounterFamily::Scan,
                        u64::from(rows).saturating_add(u64::from(vars)),
                    );

                    if primal_infeas == 0 && dual_infeas > 0 {
                        return Ok(ActiveEngine::Primal);
                    }
                    if dual_infeas == 0 && primal_infeas > 0 {
                        return Ok(ActiveEngine::Dual);
                    }
                    if primal_infeas == 0 && dual_infeas == 0 {
                        return Ok(self.last_engine);
                    }
                    if self.spec.settings.warm_method == policy::WarmMethod::PreferDualOnWarm
                        && self.stats.counters.solves > 0
                    {
                        return Ok(ActiveEngine::Dual);
                    }
                    let rows_f = f64::from(rows) + 1.0;
                    let cols_f = f64::from(cols) + 1.0;
                    let s_dual = (1.0 + dual_infeas as f64) * (1.0 + rows_f / cols_f);
                    let s_primal = (1.0 + primal_infeas as f64) * (1.0 + cols_f / rows_f);
                    return Ok(if s_primal < s_dual {
                        ActiveEngine::Primal
                    } else {
                        ActiveEngine::Dual
                    });
                }

                // Cold or freshly loaded unfactored basis: evaluate continuous structural + initial score.
                let mut init_primal: u64 = 0;
                for r_slot in 0..rows {
                    let row_id = crate::index::Key::from_slot(r_slot);
                    let var = slot::Var::from_slot(cols.saturating_add(r_slot));
                    if self.state.partition().is_basic(var).unwrap_or(false)
                        && let Some(range) = model.ranges().get(row_id)
                    {
                        let bounds = range.bounds();
                        let st = range.steering();
                        if (!st.lower.is_steering() && bounds.lower() > 0)
                            || (!st.upper.is_steering() && bounds.upper() < 0)
                        {
                            init_primal = init_primal.saturating_add(1);
                        }
                    }
                }
                let mut init_dual: u64 = 0;
                let sides = self.state.partition().side_slice();
                for c_slot in 0..cols {
                    let side = sides.get(c_slot as usize).copied().unwrap_or(1);
                    if side == 0 {
                        continue;
                    }
                    let var = slot::Var::from_slot(c_slot);
                    let cost = self.state.costs().working(var).unwrap_or(0.0);
                    let steering = model.steering_of(var);
                    let viol = if steering.lower.is_steering() && steering.upper.is_steering() {
                        cost.abs()
                    } else {
                        -f64::from(side) * cost
                    };
                    if viol > dual_tol {
                        init_dual = init_dual.saturating_add(1);
                    }
                }
                clock.record(
                    clock::CounterFamily::Scan,
                    u64::from(rows).saturating_add(u64::from(cols)),
                );
                if self.spec.settings.warm_method == policy::WarmMethod::PreferDualOnWarm
                    && self.stats.counters.solves > 0
                {
                    return Ok(ActiveEngine::Dual);
                }
                let rows_f = f64::from(rows) + 1.0;
                let cols_f = f64::from(cols) + 1.0;
                let s_dual = (1.0 + init_dual as f64) * (1.0 + rows_f / cols_f);
                let s_primal = (1.0 + init_primal as f64) * (1.0 + cols_f / rows_f);
                Ok(if s_primal < s_dual {
                    ActiveEngine::Primal
                } else {
                    ActiveEngine::Dual
                })
            }
        }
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
            &mut shared_basis::Basis,
            &mut counter::Counters,
            &mut workspace::Workspace,
        ),
        InvariantError,
    > {
        let workspace = self.tableau_workspace.as_mut().ok_or(InvariantError {
            at: "engine::tableau_parts",
        })?;
        Ok((
            self.spec.problem.scaling(),
            &self.state,
            &mut self.basis,
            &mut self.stats.counters,
            workspace,
        ))
    }

    pub(crate) fn prepare_tableau_workspace(&mut self) {
        let scaling = self.spec.problem.scaling();
        match self.tableau_workspace.as_mut() {
            Some(ws) => ws.prepare_tableau(scaling),
            None => {
                self.tableau_workspace = Some(workspace::Workspace::tableau_for(scaling));
            }
        }
    }

    pub(crate) fn tableau_workspace(&self) -> Option<&workspace::Workspace> {
        self.tableau_workspace.as_ref()
    }

    // Initial basis on creation, chosen from settings.
    fn over(problem: Problem, settings: policy::SimplexPolicy) -> Session {
        let (model, scaling) = (problem.model(), problem.scaling());
        let mut state = match settings.crash {
            policy::Crash::Off => state::State::slack(model, scaling),
            policy::Crash::Triangular => state::State::crash(model, scaling),
            policy::Crash::Auto => state::State::crash_auto(model, scaling),
        };
        if settings.method == policy::Method::Primal {
            state.reposition_for_primal_cold(model);
        }
        let basis = shared_basis::Basis::new(scaling, settings);
        let mut dual = dual::Dual::new(scaling, settings);
        let mut primal = primal::Primal::new(scaling, settings);
        if state.partition().has_structurals(model.columns()) {
            dual.mark_unweighed();
            dual.mark_crashed();
            primal.mark_crashed();
        }

        Session::assembled(
            problem,
            state,
            basis,
            (dual, primal),
            (settings, ActiveEngine::default()),
        )
    }

    // Fresh engine on the all-logical slack basis (for rebuild/repair paths).
    fn from_slack(problem: Problem, settings: policy::SimplexPolicy) -> Session {
        let (model, scaling) = (problem.model(), problem.scaling());
        let mut state = state::State::slack(model, scaling);
        if settings.method == policy::Method::Primal {
            state.reposition_for_primal_cold(model);
        }
        let basis = shared_basis::Basis::new(scaling, settings);
        let dual = dual::Dual::new(scaling, settings);
        let primal = primal::Primal::new(scaling, settings);

        Session::assembled(
            problem,
            state,
            basis,
            (dual, primal),
            (settings, ActiveEngine::default()),
        )
    }

    // An engine of its own around an iterate, dual, and primal: a new identity, an empty trail,
    // no proof, hot start, continuation or counters yet.
    pub(in crate::session) fn assembled(
        problem: Problem,
        state: state::State,
        basis: shared_basis::Basis,
        (dual, primal): (dual::Dual, primal::Primal),
        (settings, last_engine): (policy::SimplexPolicy, ActiveEngine),
    ) -> Session {
        let model = problem.model();
        let identity = slot::Identity::fresh();

        Session {
            proofs: Proofs {
                proof: proof::Proof::new(model.rows(), model.columns()),
                root: root::Root::default(),
            },
            spec: Spec { problem, settings },
            state,
            basis,
            dual,
            primal,
            last_engine,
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
        self.stats
            .counters
            .touched
            .absorb(self.dual.take_touched(&mut self.basis));
        self.stats
            .counters
            .touched
            .absorb(self.primal.take_touched(&mut self.basis));
        let mut upkeep = counter::Touched::default();
        upkeep.linear.price = self.state.take_upkeep();
        self.stats.counters.touched.absorb(upkeep);
        let dual_diag = self.dual.take_diagnostics(&mut self.basis);
        self.stats
            .counters
            .touched
            .absorb(counter::Touched::diagnosed(&dual_diag));
        self.stats.diagnostics.absorb(&dual_diag);
        let primal_diag = self.primal.take_diagnostics(&mut self.basis);
        self.stats
            .counters
            .touched
            .absorb(counter::Touched::diagnosed(&primal_diag));
        self.stats.diagnostics.absorb(&primal_diag);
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
    settings: policy::SimplexPolicy,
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
    mode: policy::Scaling,
}

impl Problem {
    fn new(
        model: Arc<model::Model>,
        mode: policy::Scaling,
        equilibration: policy::Equilibration,
    ) -> Problem {
        let scaling = match mode {
            policy::Scaling::BoxRow => scale::Scaling::new(&model),
            policy::Scaling::Equilibrated => {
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
        mode: policy::Scaling,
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
            self.mode != policy::Scaling::BoxRow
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
            self.mode != policy::Scaling::BoxRow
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

/// Appending rows with basic logicals, row deactivation, and session compaction.
pub mod rowset {
    use crate::bound::proof;
    use crate::model::{column, row, term};
    use crate::session::{self, basis, basis::rebuilt, solve::run};
    use crate::{dual, slot};

    impl super::Session {
        /// Appends one global cut row (`terms ∈ range`) valid across the entire search, advancing the
        /// row-set version and invalidating any held hot start.
        ///
        /// Not trailed: [`Engine::undo`](session::Session::undo) never removes appended rows, and
        /// existing marks stay valid. Validated before mutating state; fails with [`cut::Error`]
        /// without changing the engine.
        pub fn append_row(
            &mut self,
            terms: term::Terms,
            range: row::Range,
        ) -> Result<row::Id, cut::Error> {
            let checked = cut::Checked::new(self.spec.problem.model(), &terms, range)?;

            Ok(self.append_checked(checked)?)
        }

        /// Appends a batch of global cut rows in order with a single refactorization, charging work
        /// and advancing the row-set version according to `charge`.
        ///
        /// Every row is validated before mutating state; fails with [`cut::BatchError::Refused`]
        /// naming the first rejected row without changing the engine. An empty iterator is a no-op.
        pub fn append_rows(
            &mut self,
            rows: impl IntoIterator<Item = (term::Terms, row::Range)>,
            charge: cut::Charge,
        ) -> Result<Vec<row::Id>, cut::BatchError> {
            let accepted = cut::Accepted::new(self.spec.problem.model(), rows)?;
            if accepted.is_empty() {
                return Ok(Vec::new());
            }
            if charge == cut::Charge::Rows && self.spec.problem.model().rows() == 0 {
                return accepted
                    .into_rows()
                    .into_iter()
                    .map(|checked| Ok(self.append_checked(checked)?))
                    .collect();
            }
            let bounds: Vec<column::Bounds> = accepted.bounds().collect();
            let nonzeros = accepted.nonzeros();
            let count = u32::try_from(accepted.len()).map_err(|_| session::InvariantError {
                at: "engine::append_rows",
            })?;
            self.history.continuation = run::Continuation::Fresh;
            self.conclude_all(dual::Optimum::Lost);
            let ids = self.spec.problem.extend(accepted);
            let (model, scaling) = (self.spec.problem.model(), self.spec.problem.scaling());

            let logicals: Vec<(column::Bounds, f64, f64)> = ids
                .iter()
                .zip(bounds)
                .map(|(&row, bounds)| {
                    let row = slot::Row::from(row);
                    let strict = scaling
                        .logical_of(row)
                        .map_or(1.0, |var| scaling.strict(var));
                    (bounds, scaling.factor(row).unwrap_or(1.0), strict)
                })
                .collect();
            self.state.extend(&logicals, scaling, charge)?;
            self.proofs.proof.forget(&mut self.stats.counters);
            self.proofs.proof = proof::Proof::new(model.rows(), model.columns());
            self.history.hot.forget();
            self.history.version = match charge {
                cut::Charge::Batch => self.history.version.following(),
                cut::Charge::Rows => {
                    (0..count).fold(self.history.version, |version, _| version.following())
                }
            };
            self.dual.extend(
                &mut self.basis,
                &mut self.state,
                scaling,
                &mut self.stats.counters,
                (count, nonzeros),
                charge,
            )?;
            self.primal.grow(scaling);
            self.tally();
            Ok(ids)
        }

        /// Deactivates `rows` by freeing their logical bounds to their implied activity ranges and
        /// skipping them during pricing, without removing them from the model.
        ///
        /// Not trailed. Advances [`Engine::version`](session::Session::version) only when at least one
        /// row changes state. Fails with [`row::DeactivationError::UnknownRow`] or
        /// [`row::DeactivationError::Unrepresentable`] (without mutating the engine) if a row's
        /// activity range exceeds [`column::Bounds::LIMIT`].
        pub fn deactivate(
            &mut self,
            rows: &[row::Id],
        ) -> Result<row::Version, row::DeactivationError> {
            let (model, scaling) = (self.spec.problem.model(), self.spec.problem.scaling());

            if self.state.deactivate(model, scaling, rows)? {
                self.reshaped();
            }
            Ok(self.history.version)
        }

        /// Restores the active ranges of previously deactivated `rows` (including any box changes
        /// unwound by [`Engine::undo`](session::Session::undo) in the meantime).
        ///
        /// Not trailed. Advances [`Engine::version`](session::Session::version) only when at least one
        /// row changes state. Fails with [`row::DeactivationError::UnknownRow`] if any row is unknown.
        pub fn reactivate(
            &mut self,
            rows: &[row::Id],
        ) -> Result<row::Version, row::DeactivationError> {
            let (model, scaling) = (self.spec.problem.model(), self.spec.problem.scaling());

            if self.state.reactivate(model, scaling, rows)? {
                self.reshaped();
            }
            Ok(self.history.version)
        }

        /// Builds a compacted engine containing only active rows not listed in `drop`, returning the
        /// new engine, row [`crate::model::row::Renumbering`], and basis start status.
        ///
        /// Carries the basis (repairing dropped nonbasic logicals when possible) and optionally
        /// preserves pricing weights per `weights`. Fails with
        /// [`RebuildError::UnknownRow`](session::RebuildError::UnknownRow) if any row in `drop` is
        /// unknown.
        pub fn rebuild(
            &self,
            drop: &[row::Id],
            weights: basis::Weights,
        ) -> Result<rebuilt::Rebuilt, session::RebuildError> {
            rebuilt::Rebuilt::of(self, drop, weights)
        }

        // A checked row appended: the model and the state grow by it and its new logical is basic,
        // its refactorisation and weight owed to the next solve.
        fn append_checked(
            &mut self,
            checked: cut::Checked,
        ) -> Result<row::Id, session::InvariantError> {
            let bounds = checked.bounds();
            self.history.continuation = run::Continuation::Fresh;
            self.conclude_all(dual::Optimum::Lost);
            let row = self.spec.problem.append(checked);
            let (model, scaling) = (self.spec.problem.model(), self.spec.problem.scaling());

            let strict = scaling
                .logical_of(slot::Row::from(row))
                .map_or(1.0, |var| scaling.strict(var));
            self.state.append(
                bounds,
                scaling.factor(slot::Row::from(row)).unwrap_or(1.0),
                strict,
                scaling,
            )?;
            self.proofs.proof.forget(&mut self.stats.counters);
            self.proofs.proof = proof::Proof::new(model.rows(), model.columns());
            self.history.hot.forget();
            self.history.version = self.history.version.following();
            self.dual.append(
                &mut self.basis,
                &mut self.state,
                scaling,
                &mut self.stats.counters,
            )?;
            self.primal.grow(scaling);
            self.tally();
            Ok(row)
        }

        // After rows were deactivated or reactivated: the boxes changed under any continuation,
        // tableau, held start or settled optimum, and the row set has a new version.
        fn reshaped(&mut self) {
            self.history.continuation = run::Continuation::Fresh;
            self.conclude_all(dual::Optimum::Lost);
            self.proofs.proof.forget(&mut self.stats.counters);
            self.proofs.proof.unbind();
            self.history.hot.forget();
            self.history.version = self.history.version.following();
        }
    }

    /// Global cut appending errors and batch accounting modes.
    pub mod cut {
        use super::cut;
        use crate::index::Key as _;
        use crate::model::{
            self,
            builder::{self, activity},
            column, row, term,
        };
        use crate::slot;

        /// Controls how [`crate::session::Session::append_rows`] charges deterministic work counters and
        /// advances the row-set version.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Charge {
            /// Charge the batch as one refactorization, one weight pass over the new positions, and one
            /// advance of the row-set version.
            Batch,
            /// Refactorize once while recording the same work debt, refactorization counts, scans, and
            /// row-set version advances as appending each row individually with
            /// [`crate::session::Session::append_row`].
            Rows,
        }

        /// Errors returned when appending a cut row via [`crate::session::Session::append_row`].
        #[non_exhaustive]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
        pub enum Error {
            /// A cut term referenced a column identifier not present in the model.
            #[error("{0} is not in the model")]
            UnknownColumn(column::Id),
            /// The cut's requested range does not intersect its activity range over built column boxes.
            #[error(
                "range {range:?} cannot meet the row's activity range [{activity_lower}, {activity_upper}]"
            )]
            UnreachableRange {
                /// The requested row range.
                range: row::Range,
                /// Minimum attainable row activity over built column bounds.
                activity_lower: i128,
                /// Maximum attainable row activity over built column bounds.
                activity_upper: i128,
            },
            /// The cut's clipped range exceeds [`column::Bounds::LIMIT`].
            #[error(
                "range {range:?} clipped to the row's activity range [{activity_lower}, {activity_upper}] is beyond the model's magnitude limit"
            )]
            RowNotRepresentable {
                /// The requested row range.
                range: row::Range,
                /// Minimum attainable row activity over built column bounds.
                activity_lower: i128,
                /// Maximum attainable row activity over built column bounds.
                activity_upper: i128,
            },
            /// Appending the cut would exceed a model dimension or nonzero limit.
            #[error("too many {quantity:?}")]
            TooMany {
                /// The exceeded model dimension.
                quantity: builder::Quantity,
            },
            /// An internal engine invariant failed while appending the cut.
            #[error(transparent)]
            Invariant(#[from] crate::session::InvariantError),
        }

        // A cut goes through the builder's own row checks; the errors only a whole model can raise
        // cannot come from them.
        impl From<builder::Error> for Error {
            fn from(error: builder::Error) -> Error {
                match error {
                    builder::Error::UnknownColumn { column } => Error::UnknownColumn(column),
                    builder::Error::UnreachableRange {
                        range,
                        activity_lower,
                        activity_upper,
                    } => Error::UnreachableRange {
                        range,
                        activity_lower,
                        activity_upper,
                    },
                    builder::Error::RowNotRepresentable {
                        range,
                        activity_lower,
                        activity_upper,
                    } => Error::RowNotRepresentable {
                        range,
                        activity_lower,
                        activity_upper,
                    },
                    builder::Error::TooMany { quantity } => Error::TooMany { quantity },
                    builder::Error::NoObjective => Error::Invariant(super::super::InvariantError {
                        at: "cut from builder",
                    }),
                }
            }
        }

        /// Errors returned by [`crate::session::Session::append_rows`].
        ///
        /// Every row in the batch is validated before mutating the engine; a [`BatchError::Refused`]
        /// leaves the engine untouched.
        #[non_exhaustive]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
        pub enum BatchError {
            /// A row in the batch failed validation before any cut was applied.
            #[error("row {at} of the batch: {error}")]
            Refused {
                /// Zero-based index of the first rejected row in the input batch.
                at: usize,
                /// Why that row was rejected.
                error: Error,
            },
            /// An internal engine invariant failed while applying the validated batch.
            #[error(transparent)]
            Invariant(#[from] crate::session::InvariantError),
        }

        // A batch of rows each checked as `Builder::row` checks one, against the model with the
        // batch's earlier rows already in it, so the limits hold once every row is added. Every row is
        // checked before any is appended.
        #[derive(Clone, Debug, PartialEq, Eq)]
        pub(crate) struct Accepted {
            rows: Vec<Checked>,
        }

        impl Accepted {
            pub(crate) fn new(
                model: &model::Model,
                rows: impl IntoIterator<Item = (term::Terms, row::Range)>,
            ) -> Result<Accepted, cut::BatchError> {
                let mut added = vec![0_u32; model.columns() as usize];
                let mut nonzeros = model.nonzeros();
                let mut accepted = Vec::new();

                for (at, (terms, range)) in rows.into_iter().enumerate() {
                    let count = u32::try_from(accepted.len())
                        .ok()
                        .and_then(|count| model.rows().checked_add(count))
                        .unwrap_or(u32::MAX);
                    let appearances = |var: slot::Var| {
                        let extra = added.get(var.slot()).copied().unwrap_or(0);
                        model.appearances(var).saturating_add(extra)
                    };
                    let checked =
                        Checked::extending(model, &terms, range, count, nonzeros, appearances)
                            .map_err(|error| cut::BatchError::Refused { at, error })?;

                    let entries = checked.entries().as_slice();
                    nonzeros =
                        nonzeros.saturating_add(u64::try_from(entries.len()).unwrap_or(u64::MAX));
                    for &(var, _) in entries {
                        if let Some(count) = added.get_mut(var.slot()) {
                            *count = count.saturating_add(1);
                        }
                    }
                    accepted.push(checked);
                }
                Ok(Accepted { rows: accepted })
            }

            pub(crate) fn is_empty(&self) -> bool {
                self.rows.is_empty()
            }

            pub(crate) fn len(&self) -> usize {
                self.rows.len()
            }

            // The batch's entries, every row's together.
            pub(crate) fn nonzeros(&self) -> u64 {
                self.rows
                    .iter()
                    .map(|row| u64::try_from(row.entries().as_slice().len()).unwrap_or(u64::MAX))
                    .fold(0, u64::saturating_add)
            }

            // Each row's logical box, in order.
            pub(crate) fn bounds(&self) -> impl Iterator<Item = column::Bounds> + '_ {
                self.rows.iter().map(Checked::bounds)
            }

            pub(crate) fn into_rows(self) -> Vec<Checked> {
                self.rows
            }
        }

        // A row that passed the checks `Builder::row` makes, against the model it will extend: its
        // columns exist, the limits hold once it is added, and its range is clipped to its activity
        // range over the model's boxes, so it is valid whatever the current bounds are.
        #[derive(Clone, Debug, PartialEq, Eq)]
        pub(crate) struct Checked {
            range: row::Clipped,
            entries: model::Entries,
        }

        impl Checked {
            pub(crate) fn new(
                model: &model::Model,
                terms: &term::Terms,
                range: row::Range,
            ) -> Result<Checked, cut::Error> {
                let limits = builder::Limits::STANDARD;
                limits.row(model.rows())?;
                let line =
                    activity::Line::resolve((model.boxes(), model.column_steering()), terms)?;
                limits.nonzeros(model.nonzeros(), line.entries().len())?;
                for &(var, _) in line.entries().as_slice() {
                    limits.column_nonzeros(model.appearances(var))?;
                }
                let range = line.activity().clip(range)?;

                Ok(Checked {
                    range,
                    entries: line.into_entries(),
                })
            }

            // The same checks against the model with earlier rows of a batch added to it: `rows` rows,
            // `nonzeros` nonzeros, and `appearances` of each column.
            pub(crate) fn extending(
                model: &model::Model,
                terms: &term::Terms,
                range: row::Range,
                rows: u32,
                nonzeros: u64,
                appearances: impl Fn(slot::Var) -> u32,
            ) -> Result<Checked, cut::Error> {
                let limits = builder::Limits::STANDARD;
                limits.row(rows)?;
                let line =
                    activity::Line::resolve((model.boxes(), model.column_steering()), terms)?;
                limits.nonzeros(nonzeros, line.entries().len())?;
                for &(var, _) in line.entries().as_slice() {
                    limits.column_nonzeros(appearances(var))?;
                }
                let range = line.activity().clip(range)?;

                Ok(Checked {
                    range,
                    entries: line.into_entries(),
                })
            }

            pub(crate) fn entries(&self) -> &model::Entries {
                &self.entries
            }

            // The box of the new row's logical.
            pub(crate) fn bounds(&self) -> column::Bounds {
                self.range.bounds()
            }

            pub(crate) fn into_parts(self) -> (row::Clipped, model::Entries) {
                (self.range, self.entries)
            }
        }
    }
}

#[cfg(test)]
mod invariant_tests {
    use crate::session;

    #[test]
    fn invariant_error_reports_static_site_and_size() {
        let err = session::InvariantError {
            at: "simplex::test::site",
        };

        assert_eq!(err.at(), "simplex::test::site");
        assert_eq!(
            err.to_string(),
            "internal invariant broken at simplex::test::site"
        );
        assert_eq!(size_of::<session::InvariantError>(), 2 * size_of::<usize>());
    }
}

/// Save and restore basis snapshots, a single hot-start slot, and post-error engine renewal, because branch-and-bound tree navigation needs basis jumps, factor reuse, and sound recovery without losing engine identity or trail marks.
mod checkpoint {
    use crate::basis as shared_basis;
    use crate::bound::proof;
    use crate::session::basis::{self, hold};
    use crate::session::solve::run;
    use crate::session::{self, trail};
    use crate::{dual, state};

    impl session::Session {
        /// Captures a 2-bit-per-variable [`basis::Snapshot`] of the current basis, optionally
        /// keeping dual steepest-edge weights according to `weights`.
        pub fn basis(&self, weights: basis::Weights) -> basis::Snapshot {
            let weights = match self.last_engine {
                super::ActiveEngine::Dual => weights,
                super::ActiveEngine::Primal => basis::Weights::Drop,
            };
            basis::Snapshot::capture(
                self.model(),
                self.state.partition(),
                self.dual.pricing(),
                weights,
            )
        }

        /// Installs `snapshot` as the engine's basis and rebuilds its LU factorization (charging the
        /// work, and the entries the restore writes, to the next solve).
        ///
        /// Fails with [`basis::Error::Foreign`] if the snapshot belongs to an unrelated model lineage,
        /// or [`basis::Error::Rows`] if it has more rows than this engine.
        pub fn load(&mut self, snapshot: &basis::Snapshot) -> Result<(), basis::Error> {
            let partition = snapshot.partition(self.spec.problem.model())?;

            self.history.continuation = run::Continuation::Fresh;
            self.conclude_all(dual::Optimum::Lost);
            self.state.placement().restore(partition)?;
            self.dual.load(
                &mut self.basis,
                &mut self.state,
                self.spec.problem.scaling(),
                &mut self.stats.counters,
                snapshot.weights(),
            )?;
            self.primal
                .invalidate_after_mutation(self.spec.problem.scaling());
            // The restore rewrote the partition, the nonbasic values and activity, and x; the load
            // reset the pricing's weights.
            let common = [
                self.state.partition().footprint(),
                self.state.nonbasic().footprint(),
                self.state.primal().footprint(),
            ]
            .into_iter()
            .fold(0, u64::saturating_add);
            let restored = match self.spec.settings.method {
                crate::policy::Method::Dual => {
                    common.saturating_add(self.dual.pricing().footprint())
                }
                crate::policy::Method::Primal => common.saturating_add(self.primal.footprint()),
                crate::policy::Method::Auto => common
                    .saturating_add(self.dual.pricing().footprint())
                    .saturating_add(self.primal.footprint()),
            };
            self.owe_copied_for_method(restored);
            self.tally();
            Ok(())
        }

        /// Restores the engine to a sound state after an error (such as [`solve::Error`](crate::solve::Error)),
        /// keeping only caller-set boxes, ranges, deactivated rows, and active objective, unwinding to
        /// `mark`, and loading `snapshot`.
        ///
        /// Preserves engine identity, trail marks at or before `mark`, row-set version, model,
        /// settings, counters, and diagnostics while invalidating any held hot start. Fails with
        /// [`RenewError`](session::RenewError) if `mark` or `snapshot` is invalid.
        pub fn renew(
            &mut self,
            mark: trail::Mark,
            snapshot: &basis::Snapshot,
        ) -> Result<(), session::RenewError> {
            self.tally();
            let (model, scaling) = (self.spec.problem.model(), self.spec.problem.scaling());
            let state = state::State::renewed(model, scaling, &self.state)?;

            self.proofs.proof.forget(&mut self.stats.counters);
            let path = self.stats.diagnostics.trace.path;
            self.stats.diagnostics.absorb(&self.proofs.proof.tallied());
            self.stats.diagnostics.trace.path = path;
            self.state = state;
            self.basis = shared_basis::Basis::new(scaling, self.spec.settings);
            self.dual = dual::Dual::new(scaling, self.spec.settings);
            self.primal = crate::primal::Primal::new(scaling, self.spec.settings);
            self.last_engine = super::ActiveEngine::default();
            self.proofs.proof = proof::Proof::new(model.rows(), model.columns());
            self.history.hot.forget();
            self.history.continuation = run::Continuation::Fresh;
            // The renewed iterate and the fresh basis were built entry by entry, owed with the
            // load's own restore to the next solve.
            let common = self
                .state
                .footprint()
                .saturating_add(self.basis.footprint());
            let built = match self.spec.settings.method {
                crate::policy::Method::Dual => common.saturating_add(self.dual.footprint()),
                crate::policy::Method::Primal => common.saturating_add(self.primal.footprint()),
                crate::policy::Method::Auto => common
                    .saturating_add(self.dual.footprint())
                    .saturating_add(self.primal.footprint()),
            };
            self.owe_copied_for_method(built);
            self.undo(mark)?;
            self.load(snapshot)?;
            Ok(())
        }

        fn owe_copied_for_method(&mut self, copied: u64) {
            match self.spec.settings.method {
                crate::policy::Method::Dual => self.dual.owe_copied(copied),
                crate::policy::Method::Primal => self.primal.owe_copied(copied),
                crate::policy::Method::Auto => {
                    self.dual.owe_copied(copied);
                    self.primal.owe_copied(copied);
                }
            }
        }

        /// Entries a [`Self::hold`] of the current state copies.
        pub fn hold_footprint(&self) -> u64 {
            let common = self
                .state
                .footprint()
                .saturating_add(self.basis.footprint());
            match self.spec.settings.method {
                crate::policy::Method::Dual => common.saturating_add(self.dual.footprint()),
                crate::policy::Method::Primal => common.saturating_add(self.primal.footprint()),
                crate::policy::Method::Auto => common
                    .saturating_add(self.dual.footprint())
                    .saturating_add(self.primal.footprint()),
            }
        }

        /// Entries a [`Self::resume`] to a hold of the current state copies.
        pub fn resume_footprint(&self) -> u64 {
            let common = self
                .state
                .resumed_footprint(&self.state)
                .saturating_add(self.basis.footprint());
            match self.spec.settings.method {
                crate::policy::Method::Dual => common.saturating_add(self.dual.footprint()),
                crate::policy::Method::Primal => common.saturating_add(self.primal.footprint()),
                crate::policy::Method::Auto => common
                    .saturating_add(self.dual.footprint())
                    .saturating_add(self.primal.footprint()),
            }
        }

        /// Saves the current basis, factorization, pricing weights, and state into the engine's single
        /// hot-start slot, invalidating any earlier [`hold::Hold`].
        ///
        /// The entries the save copies are charged to the next solve.
        pub fn hold(&mut self) -> hold::Hold {
            let copied = self.hold_footprint();
            let hold = self.history.hot.hold(
                self.history.trail.mark(),
                &self.state,
                &self.basis,
                &self.dual,
                &self.primal,
                self.last_engine,
            );
            self.owe_copied_for_method(copied);
            hold
        }

        /// Restores the state saved in `hold`, avoiding refactorization when returning to a held node.
        ///
        /// Fails with [`hold::Error::Foreign`] if `hold` came from another engine, or
        /// [`hold::Error::Stale`] if the hold was overwritten or cleared (by another hold,
        /// [`Engine::renew`](session::Session::renew), or a row-set change) or if the engine's trail is
        /// not currently standing at the hold's mark.
        pub fn resume(&mut self, hold: &hold::Hold) -> Result<(), hold::Error> {
            let saved = self.history.hot.resume(*hold, &self.history.trail)?;

            self.history.continuation = run::Continuation::Fresh;
            let common = self
                .state
                .resumed_footprint(saved.state())
                .saturating_add(saved.basis().footprint());
            let copied = match self.spec.settings.method {
                crate::policy::Method::Dual => common.saturating_add(saved.dual().footprint()),
                crate::policy::Method::Primal => common.saturating_add(saved.primal().footprint()),
                crate::policy::Method::Auto => common
                    .saturating_add(saved.dual().footprint())
                    .saturating_add(saved.primal().footprint()),
            };
            self.state.resume(saved.state())?;
            self.basis.resume(saved.basis());
            self.dual.resume(saved.dual());
            self.primal.resume(saved.primal());
            self.last_engine = saved.last_engine();
            self.owe_copied_for_method(copied);
            Ok(())
        }
    }
}

/// Trailed bound tightening, relaxation, and objective switching with dual warm-start repair.
///
/// # References
///
/// - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.
/// - Christian Schulte (1999). Comparing trailing and copying for constraint programming. In Proc. ICLP '99, MIT Press, pp. 275-289.
mod modify {
    use crate::basis::inverse;
    use crate::model::{self, column, objective, row, term};
    use crate::policy;
    use crate::session::{self, solve::run, trail};
    use crate::{bound, dual, slot};

    impl session::Session {
        /// Returns the currently active finite [`column::Bounds`] of `target`, or `None` if `target`
        /// is out of range.
        pub fn bounds(&self, target: bound::Target) -> Option<column::Bounds> {
            let var = self.var(target).ok()?;

            self.state.domain().bounds(var).ok()
        }

        /// Captures a copyable [`trail::Mark`] at the current position of the undo trail.
        pub fn mark(&self) -> trail::Mark {
            self.history.trail.mark()
        }

        /// Returns the engine's current row-set [`row::Version`].
        pub fn version(&self) -> row::Version {
            self.history.version
        }

        /// Tightens one side of a structural `column`'s box in place and records the change on the
        /// undo trail.
        ///
        /// Returns [`bound::Tightened::Empty`] without modifying the engine if `value` crosses the
        /// opposite bound. Fails with [`bound::Error::UnknownColumn`] if `column` is unknown or
        /// [`bound::Error::Widens`] if `value` would widen the current bound.
        pub fn tighten(
            &mut self,
            column: column::Id,
            side: bound::Side,
            value: i64,
        ) -> Result<bound::Tightened, bound::Error> {
            self.narrow(bound::Target::Column(column), side, value)
        }

        /// Restricts one side of a constraint `row`'s range in place and records the change on the
        /// undo trail.
        ///
        /// Commonly used to hold a completed lexicographic objective level at its proven bound.
        /// Fails with [`bound::Error::UnknownRow`], [`bound::Error::Deactivated`], or
        /// [`bound::Error::Widens`].
        pub fn restrict(
            &mut self,
            row: row::Id,
            side: bound::Side,
            value: i64,
        ) -> Result<bound::Tightened, bound::Error> {
            self.narrow(bound::Target::Row(row), side, value)
        }

        /// Relaxes one side of a column box or row range back toward (and never beyond) the model's
        /// built bound, recording the change on the undo trail.
        ///
        /// Fails with [`bound::Error::UnknownColumn`], [`bound::Error::UnknownRow`],
        /// [`bound::Error::Deactivated`], [`bound::Error::Narrows`], or
        /// [`bound::Error::BeyondModel`].
        pub fn relax(
            &mut self,
            target: bound::Target,
            side: bound::Side,
            value: i64,
        ) -> Result<bound::Relaxed, bound::Error> {
            let var = self.open(target)?;
            let model = self.model().bounds(var).ok_or(session::InvariantError {
                at: "engine::relax",
            })?;
            let current = self.state.domain().bounds(var)?;

            match column::relax_bounds(current, side, value, model)? {
                Some(next) => {
                    self.change(var, current, next)?;
                    Ok(bound::Relaxed::Applied)
                }
                None => Ok(bound::Relaxed::Unchanged),
            }
        }

        /// Switches the active minimization objective in place while keeping the current basis,
        /// recording the change on the undo trail.
        ///
        /// Re-activating the already active objective is a no-op that preserves optimal views and
        /// pushes no trail entry. Fails with [`objective::Error::Unknown`] if `objective` is out of
        /// range.
        pub fn activate(&mut self, objective: objective::Id) -> Result<(), objective::Error> {
            if objective.get() >= self.model().objectives() {
                return Err(objective::Error::Unknown(objective));
            }

            let previous = self.state.costs().objective();
            if objective == previous {
                return Ok(());
            }

            self.adopt(objective)?;
            self.history
                .trail
                .push(trail::Entry::Objective { previous });
            Ok(())
        }

        /// Replaces the active objective's coefficients in place while keeping the current basis,
        /// LU factorization, and steepest-edge weights warm.
        ///
        /// Not trailed; advances [`Engine::version`](session::Session::version) and invalidates any
        /// held hot start or prior proof bindings. Fails without mutating state if any column in
        /// `terms` does not belong to the model.
        pub fn replace_objective(&mut self, terms: term::Terms) -> Result<(), objective::Error> {
            let obj_id = self.state.costs().objective();
            let ncols = self.spec.problem.model().columns();
            let mut entries = Vec::with_capacity(terms.len());
            for (col, coeff) in terms.iter() {
                if col.get() >= ncols {
                    return Err(objective::Error::UnknownColumn(col));
                }
                entries.push((slot::Var::from(col), coeff.get()));
            }
            let entries = model::Entries::new(entries);

            let was_optimal = self.is_optimal();
            self.history.continuation = run::Continuation::Fresh;
            self.conclude_all(dual::Optimum::Lost);
            self.history.hot.forget();
            self.proofs.proof.forget(&mut self.stats.counters);
            self.history.version = self.history.version.following();

            if !self.spec.problem.replace_objective(obj_id, entries)
                || !self.state.activate(
                    self.spec.problem.model(),
                    self.spec.problem.scaling(),
                    obj_id,
                )
            {
                return Err(objective::Error::Unknown(obj_id));
            }
            let keep_primal_feasibility = self.spec.settings.method == policy::Method::Primal
                || (self.spec.settings.method == policy::Method::Auto && was_optimal);
            if keep_primal_feasibility {
                self.basis.distrust();
                if self.basis.inverse().status() == inverse::Status::Factored {
                    let _ = self
                        .basis
                        .recompute_duals(&mut self.state, self.spec.problem.scaling())?;
                }
            } else {
                self.dual.reprice(
                    &mut self.basis,
                    &mut self.state,
                    self.spec.problem.scaling(),
                )?;
            }
            self.primal
                .invalidate_after_mutation(self.spec.problem.scaling());
            self.tally();
            Ok(())
        }

        /// Unwinds every trailed bound, range, and objective change made since `mark` while keeping
        /// the current basis for warm re-solving.
        ///
        /// Fails with [`trail::Error::Stale`] or [`trail::Error::Foreign`] if `mark` is invalid.
        pub fn undo(&mut self, mark: trail::Mark) -> Result<(), trail::Error> {
            self.conclude_all(dual::Optimum::Lost);
            if !self.history.trail.at(mark) {
                self.history.continuation = run::Continuation::Fresh;
            }
            let method = self.spec.settings.method;
            let (problem, state, basis, dual, primal) = (
                &self.spec.problem,
                &mut self.state,
                &mut self.basis,
                &mut self.dual,
                &mut self.primal,
            );

            self.history.trail.unwind(mark, |entry| match entry {
                trail::Entry::Box { var, previous } => {
                    state.unwind_box(var, previous, problem.scaling())
                }
                trail::Entry::Objective { previous } => {
                    if !state.activate(problem.model(), problem.scaling(), previous) {
                        return Err(super::InvariantError {
                            at: "engine::undo objective",
                        });
                    }
                    if method == policy::Method::Primal {
                        basis.distrust();
                        if basis.inverse().status() == inverse::Status::Factored {
                            let _ = basis.recompute_duals(state, problem.scaling())?;
                        }
                        Ok(())
                    } else {
                        dual.reprice(basis, state, problem.scaling())
                    }
                }
            })?;
            primal.invalidate_after_mutation(problem.scaling());
            self.tally();
            Ok(())
        }

        /// Updates the perturbation [`policy::Raise`] rule for subsequent solves and any
        /// engines rebuilt from this one.
        ///
        /// Setting the already-active rule is a no-op; changing it resets any budget-stopped
        /// continuation to fresh.
        pub fn set_raise(&mut self, raise: policy::Raise) {
            if self.spec.settings.perturbation.raise == raise {
                return;
            }

            self.spec.settings = policy::SimplexPolicy {
                perturbation: policy::PerturbationPolicy {
                    raise,
                    ..self.spec.settings.perturbation
                },
                ..self.spec.settings
            };
            self.dual.set_raise(raise);
            self.primal.set_raise(raise);
            self.history.continuation = run::Continuation::Fresh;
        }

        fn var(&self, target: bound::Target) -> Result<slot::Var, bound::Error> {
            target.var(self.spec.problem.model(), self.spec.problem.scaling())
        }

        // A box that may change: a deactivated row's range stays as it is until it is reactivated.
        fn open(&self, target: bound::Target) -> Result<slot::Var, bound::Error> {
            let var = self.var(target)?;

            match target {
                bound::Target::Row(row) if self.state.rows().saved(var).is_some() => {
                    Err(bound::Error::Deactivated(row))
                }
                _ => Ok(var),
            }
        }

        fn narrow(
            &mut self,
            target: bound::Target,
            side: bound::Side,
            value: i64,
        ) -> Result<bound::Tightened, bound::Error> {
            let var = self.open(target)?;
            let current = self.state.domain().bounds(var)?;

            Ok(match column::tighten_bounds(current, side, value)? {
                bound::Tightening::Narrowed(next) => {
                    self.change(var, current, next)?;
                    bound::Tightened::Applied
                }
                bound::Tightening::Unchanged => bound::Tightened::Unchanged,
                bound::Tightening::Empty => bound::Tightened::Empty,
            })
        }

        fn change(
            &mut self,
            var: slot::Var,
            previous: column::Bounds,
            next: column::Bounds,
        ) -> Result<(), bound::Error> {
            self.history.continuation = run::Continuation::Fresh;
            self.conclude_all(dual::Optimum::Lost);
            self.state
                .placement()
                .reshape(var, next, self.spec.problem.scaling())?;
            self.history.trail.push(trail::Entry::Box { var, previous });
            Ok(())
        }

        // The new objective's costs, with y and d recomputed and every nonbasic moved to the side
        // its d_j selects (unless keeping primal feasibility for Primal / Auto).
        fn adopt(&mut self, objective: objective::Id) -> Result<(), objective::Error> {
            let was_optimal = self.is_optimal();
            self.history.continuation = run::Continuation::Fresh;
            self.conclude_all(dual::Optimum::Lost);
            if !self.state.activate(
                self.spec.problem.model(),
                self.spec.problem.scaling(),
                objective,
            ) {
                return Err(objective::Error::Unknown(objective));
            }

            let keep_primal_feasibility = self.spec.settings.method == policy::Method::Primal
                || (self.spec.settings.method == policy::Method::Auto && was_optimal);
            if keep_primal_feasibility {
                self.basis.distrust();
                if self.basis.inverse().status() == inverse::Status::Factored {
                    let _ = self
                        .basis
                        .recompute_duals(&mut self.state, self.spec.problem.scaling())?;
                }
            } else {
                self.dual.reprice(
                    &mut self.basis,
                    &mut self.state,
                    self.spec.problem.scaling(),
                )?;
            }
            self.primal
                .invalidate_after_mutation(self.spec.problem.scaling());
            self.tally();
            Ok(())
        }
    }
}

/// Undo trail marks and trail-unwinding errors.
///
/// Record bound and objective changes on a trail with never-reused stamps, so a popped sibling's mark goes stale instead of aliasing.
pub mod trail {
    use crate::model::{column, objective};
    use crate::slot;

    /// Errors returned when unwinding or referencing an engine's undo trail.
    #[non_exhaustive]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
    pub enum Error {
        /// The mark refers to a branch that has already been undone.
        #[error("{mark:?} names a branch that has been undone")]
        Stale {
            /// The stale mark.
            mark: Mark,
        },
        /// The mark was created by a different [`crate::session::Session`].
        #[error("{mark:?} was made by another engine")]
        Foreign {
            /// The foreign mark.
            mark: Mark,
        },
        /// An internal engine invariant failed while unwinding the trail.
        #[error(transparent)]
        Invariant(#[from] crate::session::InvariantError),
    }

    /// A copyable handle to a point in one [`crate::session::Session`]'s undo trail.
    ///
    /// Remains valid across any number of [`crate::session::Session::undo`] calls to itself or
    /// descendants, and permanently becomes stale once any entry beneath it is undone.
    #[must_use]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct Mark {
        engine: slot::Identity,
        top: Option<Top>,
    }

    impl Mark {
        fn new(engine: slot::Identity, top: Option<Top>) -> Mark {
            Mark { engine, top }
        }

        fn engine(self) -> slot::Identity {
            self.engine
        }

        // The newest entry the mark covers; None at the root.
        fn top(self) -> Option<Top> {
            self.top
        }
    }

    // The changes made since the root, newest last, each with the previous value that undoes it.
    // Every push draws a stamp never drawn before, so a mark names one exact history: it stays
    // valid through any number of undos to it or below it, and goes stale once the entry it ends at
    // is popped, even if the trail later regrows past its length.
    #[derive(Clone, Debug, PartialEq)]
    pub(crate) struct Trail {
        engine: slot::Identity,
        entries: Vec<Stamped>,
        next: Stamp,
    }

    // One change on the trail, holding what undoing it restores.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Entry {
        Box {
            var: slot::Var,
            previous: column::Bounds,
        },
        Objective {
            previous: objective::Id,
        },
    }

    impl Trail {
        pub(crate) fn new(engine: slot::Identity) -> Trail {
            Trail {
                engine,
                entries: Vec::new(),
                next: Stamp::FIRST,
            }
        }

        pub(crate) fn mark(&self) -> Mark {
            let top = self.entries.len().checked_sub(1).and_then(|index| {
                self.entries
                    .get(index)
                    .map(|stamped| Top::new(index, stamped.stamp()))
            });

            Mark::new(self.engine, top)
        }

        pub(crate) fn push(&mut self, entry: Entry) {
            self.entries.push(Stamped::new(entry, self.next));
            self.next = self.next.following();
        }

        // Hands `undo` the entries above the mark, newest first, and removes each only once it is
        // undone: an entry that fails stays on the trail with everything below it.
        pub(crate) fn unwind(
            &mut self,
            mark: Mark,
            mut undo: impl FnMut(Entry) -> Result<(), super::InvariantError>,
        ) -> Result<(), Error> {
            let length = self.length(mark)?;

            while let Some(newest) = self
                .entries
                .last()
                .copied()
                .filter(|_| self.entries.len() > length)
            {
                undo(newest.entry())?;
                self.entries.pop();
            }
            Ok(())
        }

        pub(crate) fn engine(&self) -> slot::Identity {
            self.engine
        }

        // The entries pushed since the mark, oldest first.
        pub(crate) fn since(&self, mark: Mark) -> Result<impl Iterator<Item = Entry> + '_, Error> {
            let length = self.length(mark)?;

            Ok(self
                .entries
                .iter()
                .skip(length)
                .map(|stamped| stamped.entry()))
        }

        pub(crate) fn owns(&self, mark: Mark) -> bool {
            mark.engine() == self.engine
        }

        // True when nothing has been pushed since the mark, or everything since has been undone.
        pub(crate) fn at(&self, mark: Mark) -> bool {
            self.length(mark) == Ok(self.entries.len())
        }

        fn length(&self, mark: Mark) -> Result<usize, Error> {
            if !self.owns(mark) {
                return Err(Error::Foreign { mark });
            }

            match mark.top() {
                None => Ok(0),
                Some(top) => self
                    .entries
                    .get(top.index())
                    .filter(|stamped| stamped.stamp() == top.stamp())
                    .map(|_| top.index().saturating_add(1))
                    .ok_or(Error::Stale { mark }),
            }
        }
    }

    // Drawn once per push and never reused; a u64 does not run out in practice.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    struct Stamp(u64);

    impl Stamp {
        const FIRST: Stamp = Stamp(1);

        fn following(self) -> Stamp {
            Stamp(self.0.saturating_add(1))
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Stamped {
        entry: Entry,
        stamp: Stamp,
    }

    impl Stamped {
        fn new(entry: Entry, stamp: Stamp) -> Stamped {
            Stamped { entry, stamp }
        }

        fn entry(self) -> Entry {
            self.entry
        }

        fn stamp(self) -> Stamp {
            self.stamp
        }
    }

    // The newest entry under a mark: where it sits and the stamp it was pushed with.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    struct Top {
        index: usize,
        stamp: Stamp,
    }

    impl Top {
        fn new(index: usize, stamp: Stamp) -> Top {
            Top { index, stamp }
        }

        fn index(self) -> usize {
            self.index
        }

        fn stamp(self) -> Stamp {
            self.stamp
        }
    }

    #[cfg(test)]
    mod tests {
        use crate::index::Key as _;
        use crate::model::column;
        use crate::session::trail;
        use crate::slot;

        fn entry(slot: u32) -> trail::Entry {
            trail::Entry::Box {
                var: slot::Var::from_slot(slot),
                previous: column::Bounds::new(0, i64::from(slot)).unwrap(),
            }
        }

        fn unwind(
            trail: &mut trail::Trail,
            mark: trail::Mark,
        ) -> Result<Vec<trail::Entry>, trail::Error> {
            let mut undone = Vec::new();
            trail.unwind(mark, |entry| {
                undone.push(entry);
                Ok(())
            })?;
            Ok(undone)
        }

        #[test]
        fn undoing_to_the_same_ancestor_twice_succeeds_and_returns_the_newest_entry_first() {
            let mut trail = trail::Trail::new(slot::Identity::fresh());
            let root = trail.mark();
            trail.push(entry(1));
            let ancestor = trail.mark();
            trail.push(entry(2));
            trail.push(entry(3));

            assert_eq!(
                unwind(&mut trail, ancestor).unwrap(),
                vec![entry(3), entry(2)]
            );
            assert!(trail.at(ancestor));

            trail.push(entry(4));
            assert_eq!(unwind(&mut trail, ancestor).unwrap().len(), 1);
            assert_eq!(unwind(&mut trail, ancestor).unwrap().len(), 0);
            assert_eq!(unwind(&mut trail, root).unwrap().len(), 1);
            assert!(trail.at(root));
        }

        #[test]
        fn an_entry_that_fails_to_undo_stays_on_the_trail_with_everything_below_it() {
            let mut trail = trail::Trail::new(slot::Identity::fresh());
            let root = trail.mark();
            trail.push(entry(1));
            trail.push(entry(2));
            trail.push(entry(3));

            let failing = trail.unwind(root, |entry| {
                if entry == self::entry(2) {
                    Err(super::super::InvariantError { at: "test" })
                } else {
                    Ok(())
                }
            });

            assert!(matches!(failing, Err(trail::Error::Invariant(_))));
            assert_eq!(unwind(&mut trail, root).unwrap(), vec![entry(2), entry(1)]);
        }

        #[test]
        fn a_sibling_mark_goes_stale_once_its_branch_is_popped_and_the_trail_regrows_to_its_length()
        {
            let mut trail = trail::Trail::new(slot::Identity::fresh());
            let root = trail.mark();
            trail.push(entry(1));
            let sibling = trail.mark();

            unwind(&mut trail, root).unwrap();
            trail.push(entry(2));

            assert!(matches!(
                unwind(&mut trail, sibling),
                Err(trail::Error::Stale { mark }) if mark == sibling
            ));
            assert!(!trail.at(sibling));
            assert_eq!(unwind(&mut trail, root).unwrap().len(), 1);
        }

        #[test]
        fn a_mark_beyond_the_trail_is_stale() {
            let mut trail = trail::Trail::new(slot::Identity::fresh());
            let root = trail.mark();
            trail.push(entry(1));
            let deeper = trail.mark();

            unwind(&mut trail, root).unwrap();

            assert!(matches!(
                unwind(&mut trail, deeper),
                Err(trail::Error::Stale { .. })
            ));
        }

        #[test]
        fn a_mark_from_another_trail_is_foreign_even_at_the_same_point() {
            let mine = trail::Trail::new(slot::Identity::fresh());
            let mut theirs = trail::Trail::new(slot::Identity::fresh());

            assert!(matches!(
                unwind(&mut theirs, mine.mark()),
                Err(trail::Error::Foreign { .. })
            ));
            assert!(!theirs.at(mine.mark()));
            assert!(!theirs.owns(mine.mark()));
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Arc;

    use milp_core::clock;

    use crate::model::{builder, column, fixture, row};
    use crate::solve;
    use crate::{policy, session};

    pub(super) const BUDGET: solve::Budget = solve::Budget::new(solve::Pivots::new(1_000));

    pub(super) fn request(cutoff: Option<i64>) -> solve::Request {
        solve::Request {
            budget: BUDGET,
            cutoff,
            bound: solve::Bound::Each,
        }
    }

    // x0 + x1 ≥ 2 forces both unit columns to 1, and then x0 + x1 − x2 ≤ 0 needs x2 ≥ 2 from a column
    // of width 1. Each row is reachable alone, so only the LP finds the infeasibility: once the first
    // row is satisfied the second is 2 above its bound with candidates of total width 1, and the
    // ratio test passes every breakpoint with the slope still positive.
    fn contradictory() -> session::Session {
        let mut builder = builder::Builder::new();
        let [first, second, third]: [column::Id; 3] =
            std::array::from_fn(|_| builder.column(fixture::bounds(0, 1)).unwrap());
        builder
            .row(
                fixture::terms([(first, 1), (second, 1)]),
                row::Range::AtLeast(2),
            )
            .unwrap();
        builder
            .row(
                fixture::terms([(first, 1), (second, 1), (third, -1)]),
                row::Range::AtMost(0),
            )
            .unwrap();
        let (builder, _) = builder
            .objective(fixture::terms([(first, 1), (second, 1), (third, 1)]))
            .unwrap();

        session::Session::new(Arc::new(builder.build()), policy::SimplexPolicy::default())
    }

    // Five unit columns, at least three chosen, at costs 1 to 5: the optimum is 6.
    pub(super) fn choose_three() -> session::Session {
        let mut builder = builder::Builder::new();
        let columns: Vec<column::Id> = (0..5)
            .map(|_| builder.column(fixture::bounds(0, 1)).unwrap())
            .collect();
        builder
            .row(
                fixture::terms(columns.iter().map(|&column| (column, 1))),
                row::Range::AtLeast(3),
            )
            .unwrap();
        let (builder, _) = builder
            .objective(fixture::terms(columns.iter().copied().zip(1..)))
            .unwrap();

        session::Session::new(Arc::new(builder.build()), policy::SimplexPolicy::default())
    }

    #[test]
    fn a_ray_whose_candidates_are_narrower_than_the_infeasibility_is_certified() {
        let mut engine = contradictory();

        let outcome = engine.solve(request(None)).unwrap();

        let solve::Outcome::Infeasible(farkas) = outcome else {
            panic!("{outcome:?}");
        };
        assert_eq!(farkas.margin().sign(), std::cmp::Ordering::Greater);
        assert!(!farkas.multipliers().is_empty());
        assert_eq!(
            (engine.counters().pivots, engine.counters().proofs.rays),
            (1, 1)
        );
        assert_eq!(engine.counters().proofs.certificates, 1);
        assert_eq!(engine.counters().proofs.certificate_failures, 0);
    }

    // `columns` unit columns, at least half chosen, at costs 1 upward.
    fn choose_half(columns: u32) -> session::Session {
        let mut builder = builder::Builder::new();
        let ids: Vec<column::Id> = (0..columns)
            .map(|_| builder.column(fixture::bounds(0, 1)).unwrap())
            .collect();
        builder
            .row(
                fixture::terms(ids.iter().map(|&column| (column, 1))),
                row::Range::AtLeast(i64::from(columns / 2)),
            )
            .unwrap();
        let (builder, _) = builder
            .objective(fixture::terms(ids.iter().copied().zip(1..)))
            .unwrap();

        session::Session::new(Arc::new(builder.build()), policy::SimplexPolicy::default())
    }

    #[test]
    fn a_hold_and_a_resume_charge_the_entries_they_copy_to_the_next_solve() {
        let mut held_before = 0;
        for columns in [4_u32, 40, 400] {
            let mut engine = choose_half(columns);
            let mut clock =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let outcome = engine
                .solve_with_clock(request(None), None, &mut clock)
                .unwrap();
            assert!(matches!(outcome, solve::Outcome::Optimal(_)), "{columns}");

            let held = engine
                .state
                .footprint()
                .saturating_add(engine.basis.footprint())
                .saturating_add(engine.dual.footprint());
            let resumed = engine
                .state
                .resumed_footprint(&engine.state)
                .saturating_add(engine.basis.footprint())
                .saturating_add(engine.dual.footprint());
            let hold = engine.hold();
            engine.resume(&hold).unwrap();
            assert!(held > held_before, "{columns}: {held} after {held_before}");
            held_before = held;

            let before = clock.family_count(clock::CounterFamily::Engine);
            let outcome = engine
                .solve_with_clock(request(None), None, &mut clock)
                .unwrap();
            assert!(matches!(outcome, solve::Outcome::Optimal(_)), "{columns}");
            let charged = clock
                .family_count(clock::CounterFamily::Engine)
                .saturating_sub(before);
            assert!(
                charged >= held.saturating_add(resumed),
                "{columns}: {charged} < {held} + {resumed}"
            );
        }
    }

    #[test]
    fn a_cutoff_at_or_above_the_optimum_never_prunes() {
        for cutoff in [6, 7, i64::MAX] {
            let mut engine = choose_three();

            match engine.solve(request(Some(cutoff))).unwrap() {
                solve::Outcome::Optimal(view) => assert_eq!(view.objective(), 6.0),
                other => panic!("{cutoff}: {other:?}"),
            }
        }
    }
}
