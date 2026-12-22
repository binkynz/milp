//! Stateful simplex [`Session`], settings, basis/trail state, cuts, tolerances, and crossover.
//!
//! Assemble the stateful simplex [`Session`] around its model, scaling, iterate, solver engines, proofs, history, and deterministic counters, because keeping lifecycle state and cross-cutting accessors in one root module lets private submodules share invariants cleanly.

pub(crate) mod auto;
mod checkpoint;
pub mod crossover;
pub(crate) mod driver;
mod engine;
pub mod hold;
mod modify;
pub mod race;
pub mod rebuilt;
mod root;
pub mod rowset;
pub mod snapshot;
pub mod solve;
#[cfg(test)]
#[path = "session/tests.rs"]
mod suite;
pub mod trail;

pub use modify::{MethodGuard, PolishBackup, PolishBasisSource};

use std::sync::Arc;

use milp_core::clock;
use milp_core::index::Key as _;

use crate::basis::{self as shared_basis, workspace};
use crate::bound::proof;
use crate::cert as certificate;
use crate::counter::{self, diagnostics as counter_diag};
use crate::model::{self, column, row};
use crate::{dual, policy, primal, scale, slot, state};

/// Which simplex engine (`Dual`, `Primal`, or `Sifting`) executes or most recently executed a solve.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ActiveEngine {
    #[default]
    Dual,
    Primal,
    Sifting,
}

impl ActiveEngine {
    #[inline]
    pub(crate) const fn other(self) -> ActiveEngine {
        match self {
            ActiveEngine::Dual => ActiveEngine::Primal,
            ActiveEngine::Primal | ActiveEngine::Sifting => ActiveEngine::Dual,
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
    engines: engine::EngineBank,
    last_engine: ActiveEngine,
    proofs: Proofs,
    history: History,
    stats: Stats,
    lanes: race::Lanes,
    tableau_workspace: Option<Box<workspace::Workspace>>,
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
    Basis(#[from] snapshot::Error),
    /// An internal engine invariant failed while renewing the engine.
    #[error(transparent)]
    Invariant(#[from] InvariantError),
}

impl Session {
    /// Creates a new dual simplex engine over `model` with `settings`, starting from the slack
    /// basis or a lower-triangular crash basis according to `settings.dispatch.crash`.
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
        self.last_optimum() == shared_basis::Optimum::Factored
    }

    /// Updates the configured simplex algorithm [`policy::Method`] for subsequent solves on this
    /// session.
    ///
    /// When switching a fresh untouched session (zero solves, unfactored basis, fresh continuation)
    /// to [`policy::Method::Primal`], repositions non-steered finite nonbasic variables closer to
    /// `0` for an efficient Phase I start.
    pub fn set_method(&mut self, method: policy::Method) -> Result<(), InvariantError> {
        if let Some(err) = self.history.init_fault {
            return Err(err);
        }
        if matches!(method, policy::Method::Primal | policy::Method::Sifting)
            && self.stats.counters.solves == 0
            && self.history.continuation == driver::Continuation::Fresh
            && self.basis.inverse().status() == shared_basis::inverse::Status::Unfactored
            && let Err(err) = self
                .state
                .reposition_for_primal_cold(self.spec.problem.model())
        {
            self.history.init_fault = Some(err);
            return Err(err);
        }
        self.spec.settings.dispatch.method = method;
        Ok(())
    }

    /// Returns the deterministic pricing-baseline multiplier (`>= 1.0`) projecting a sifted
    /// solve's reduced work onto an equivalent full-matrix resolve cost baseline (`1.0` when direct).
    #[must_use]
    pub fn last_solve_baseline_scale(&self) -> f64 {
        self.engines.last_solve_baseline_scale(self.last_engine)
    }

    /// Returns `true` if `row` is currently deactivated on this engine.
    pub fn row_deactivated(&self, row: row::Id) -> bool {
        self.state.rows().deactivated(slot::Row::from(row))
    }

    /// Iterates over the currently basic structural column identifiers in basis-position order.
    pub fn basic_columns(&self) -> impl Iterator<Item = column::Id> + '_ {
        let model = self.spec.problem.model();
        let structurals = model.columns();
        self.state
            .partition()
            .basic_slice()
            .iter()
            .filter_map(move |&var| {
                let slot = u32::try_from(var.slot()).ok()?;
                (slot < structurals)
                    .then(|| model.column_id(slot))
                    .flatten()
            })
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
        let mut diagnostics = *self.stats.diagnostics;
        diagnostics.absorb(&self.proofs.proof.tallied());
        diagnostics.trace.path = self.stats.diagnostics.trace.path;
        diagnostics
    }

    // Runs `update`, which absorbs diagnostics whose trace is not this engine's last solve, and
    // puts the path digest back.
    fn preserve_trace_path<T>(&mut self, update: impl FnOnce(&mut Session) -> T) -> T {
        let path = self.stats.diagnostics.trace.path;
        let updated = update(self);
        self.stats.diagnostics.trace.path = path;
        updated
    }

    /// Records on `clock` the copies a hold, resume, load or renewal owes, which the next solve
    /// would otherwise pay.
    pub fn settle_copies(&mut self, clock: &mut clock::DetClock) {
        self.basis.settle_copied(clock);
    }

    /// Returns unsettled copied-entry work currently owed by this session's basis.
    #[must_use]
    pub fn pending_copies(&self) -> u64 {
        self.basis.pending_copied()
    }

    /// Captures an opaque [`crossover::CrossoverSnapshot`] of the engine's adaptive crossover
    /// selectors (solve traversal routes, pricing mode, and CHUZR regime).
    pub fn crossover_snapshot(&self) -> crossover::CrossoverSnapshot {
        crossover::CrossoverSnapshot::new(
            self.basis.inverse().route_snapshot(),
            self.engines.dual().pricing_crossover(),
        )
    }

    /// Restores the engine's adaptive crossover selectors from `snapshot`.
    ///
    /// Preserves the target engine's model, dimensions, settings, basis, and bounds while
    /// transferring the saved arms, phases, hold backoffs, and EWMA statistics across lexicographic
    /// levels or rebuilds.
    pub fn restore_crossover(&mut self, snapshot: &crossover::CrossoverSnapshot) {
        self.basis.inverse_mut().restore_route(snapshot.route());
        self.engines
            .dual_mut()
            .restore_pricing_crossover(snapshot.pricing());
    }

    pub(crate) fn state(&self) -> &state::State {
        &self.state
    }

    pub(crate) fn dual(&self) -> &dual::Dual {
        self.engines.dual()
    }

    pub(crate) fn last_engine(&self) -> ActiveEngine {
        self.last_engine
    }

    pub(crate) fn effective_last_engine(&self) -> ActiveEngine {
        self.engines.effective_engine(self.last_engine)
    }

    pub(crate) fn last_optimum(&self) -> shared_basis::Optimum {
        self.history.optimum
    }

    pub(crate) fn last_vertex_confirmation(&self) -> crate::solve::solution::VertexConfirmation {
        self.engines
            .vertex_confirmation(self.effective_last_engine())
    }

    pub(crate) fn last_held(
        &self,
        binding: certificate::Binding,
    ) -> Option<milp_exact::value::Value> {
        self.engines.held(self.effective_last_engine(), binding)
    }

    pub(crate) fn conclude(&mut self, optimum: shared_basis::Optimum) {
        self.history.optimum = optimum;
        if optimum == shared_basis::Optimum::Lost {
            self.engines.invalidate_sifting_stage();
        }
    }

    pub(crate) fn flush_effective_touched(&mut self, clock: &mut clock::DetClock) {
        let effective = self.effective_last_engine();
        self.engines
            .flush_touched(effective, &mut self.basis, clock);
    }

    pub(crate) fn select_engine(
        &self,
        clock: &mut clock::DetClock,
    ) -> Result<ActiveEngine, InvariantError> {
        let warmth = if self.stats.counters.solves > 0 || self.history.warm_loaded {
            auto::BasisWarmth::Warm
        } else {
            auto::BasisWarmth::Cold
        };
        auto::select_engine(
            self.spec.problem.model(),
            &self.state,
            &self.basis,
            &self.spec.settings,
            (
                self.history.continuation,
                self.last_engine,
                self.effective_last_engine(),
                warmth,
            ),
            clock,
        )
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
                self.tableau_workspace = Some(Box::new(workspace::Workspace::tableau_for(scaling)));
            }
        }
    }

    pub(crate) fn tableau_workspace(&self) -> Option<&workspace::Workspace> {
        self.tableau_workspace.as_deref()
    }

    // Initial basis on creation, chosen from settings.
    fn over(problem: Problem, settings: policy::SimplexPolicy) -> Session {
        let (model, scaling) = (problem.model(), problem.scaling());
        let mut init_fault: Option<InvariantError> = None;
        let mut state = match settings.dispatch.crash {
            policy::Crash::Off => state::State::slack(model, scaling),
            policy::Crash::Triangular => match state::State::try_crash(model, scaling) {
                Ok(st) => st,
                Err(err) => {
                    init_fault = Some(err);
                    state::State::slack(model, scaling)
                }
            },
            policy::Crash::Auto => match state::State::try_crash_auto(model, scaling) {
                Ok(st) => st,
                Err(err) => {
                    init_fault = Some(err);
                    state::State::slack(model, scaling)
                }
            },
        };
        if init_fault.is_none()
            && settings.dispatch.method == policy::Method::Primal
            && let Err(err) = state.reposition_for_primal_cold(model)
        {
            init_fault = Some(err);
            state = state::State::slack(model, scaling);
        }
        let mut basis = shared_basis::Basis::new(scaling, settings);
        let mut dual = Box::new(dual::Dual::new(scaling, settings));
        if state.partition().has_structurals(model.columns()) {
            dual.mark_unweighed();
            basis.mark_crashed();
        }

        let mut session = Session::assembled(
            problem,
            state,
            basis,
            (dual, None),
            (settings, ActiveEngine::default()),
        );
        session.history.init_fault = init_fault;
        session
    }

    // Fresh engine on the all-logical slack basis (for rebuild/repair paths).
    fn from_slack(
        problem: Problem,
        settings: policy::SimplexPolicy,
    ) -> Result<Session, InvariantError> {
        let (model, scaling) = (problem.model(), problem.scaling());
        let mut state = state::State::slack(model, scaling);
        if settings.dispatch.method == policy::Method::Primal {
            state.reposition_for_primal_cold(model)?;
        }
        let basis = shared_basis::Basis::new(scaling, settings);
        let dual = Box::new(dual::Dual::new(scaling, settings));

        Ok(Session::assembled(
            problem,
            state,
            basis,
            (dual, None),
            (settings, ActiveEngine::default()),
        ))
    }

    // An engine of its own around an iterate and engine bank: a new identity, an empty trail,
    // no proof, hot start, continuation or counters yet.
    fn assembled(
        problem: Problem,
        state: state::State,
        basis: shared_basis::Basis,
        (dual, primal): (Box<dual::Dual>, Option<Box<primal::Primal>>),
        (settings, last_engine): (policy::SimplexPolicy, ActiveEngine),
    ) -> Session {
        let identity = slot::Identity::fresh();
        let engines = engine::EngineBank::from_parts(dual, primal);

        Session {
            proofs: Proofs {
                proof: Box::new(proof::Proof::new()),
                root: root::Root::default(),
            },
            spec: Spec { problem, settings },
            state,
            basis,
            engines,
            last_engine,
            history: History {
                trail: trail::Trail::new(identity),
                hot: hold::Slot::new(),
                continuation: driver::Continuation::Fresh,
                optimum: shared_basis::Optimum::Lost,
                warm_loaded: false,
                version: row::Version::new(identity),
                init_fault: None,
            },
            stats: Stats::default(),
            lanes: race::Lanes::default(),
            tableau_workspace: None,
        }
    }

    // Moves the work the solves and factorisations did into the counters, and what they measured
    // into the diagnostics, with the factorisations' and updates' entries among it counted in the
    // counters too.
    pub(super) fn tally(&mut self) {
        self.engines.tally_into(
            &mut self.basis,
            &mut self.stats.counters,
            &mut self.stats.diagnostics,
        );
        let mut upkeep = counter::Touched::default();
        upkeep.linear.price = self.state.take_upkeep();
        self.stats.counters.touched.absorb(upkeep);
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
    proof: Box<proof::Proof>,
    // The interior dual point the root request shifts toward, kept for its objective.
    root: root::Root,
}

// Undo trail, hot-start slot, chunked continuation, ending status, and row-set version.
#[derive(Debug)]
struct History {
    trail: trail::Trail,
    hot: hold::Slot,
    continuation: driver::Continuation,
    optimum: shared_basis::Optimum,
    warm_loaded: bool,
    version: row::Version,
    init_fault: Option<InvariantError>,
}

// Deterministic work counters and floating-point diagnostic measurements.
#[derive(Debug, Default)]
struct Stats {
    counters: counter::Counters,
    diagnostics: Box<counter_diag::Diagnostics>,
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
    fn append(&mut self, checked: rowset::Checked) -> row::Id {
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
    fn extend(&mut self, accepted: rowset::Accepted) -> Vec<row::Id> {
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

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Arc;

    use milp_core::clock;

    use crate::basis as shared_basis;
    use crate::model::{builder, column, fixture, row};
    use crate::solve;
    use crate::{policy, session};

    impl session::Session {
        pub(crate) fn shared_basis(&self) -> &shared_basis::Basis {
            &self.basis
        }

        pub(crate) fn shared_basis_mut(&mut self) -> &mut shared_basis::Basis {
            &mut self.basis
        }

        pub(super) fn continuation(&self) -> super::driver::Continuation {
            self.history.continuation
        }
    }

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
                .saturating_add(engine.engines.dual().footprint());
            let resumed = engine
                .state
                .resumed_footprint(&engine.state)
                .saturating_add(engine.basis.footprint())
                .saturating_add(engine.engines.dual().footprint());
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
                solve::Outcome::Optimal(view) => assert_eq!(view.objective().unwrap(), 6.0),
                other => panic!("{cutoff}: {other:?}"),
            }
        }
    }
}
