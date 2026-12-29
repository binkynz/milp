//! Rank-5 session orchestration: [`LpOutcome`], [`ProbeCheckpoint`], [`TableauView`],
//! persistent warm-starting [`Session`], deterministic dispatch, recovery, and concurrency.

mod active_problem;
mod certify;
mod certify_basis;
mod concurrent;
mod dispatch;
mod presolve_run;
mod recovery;
mod recovery_diag;
#[cfg(test)]
mod tests;
mod view;
mod warm;

use milp_core::clock::Work;
use milp_core::domain::{BoundSide, Endpoint, Interval};
use milp_core::exec::Execution;

use self::active_problem::ActiveProblem;
use self::certify::{CertResolution, certify_phase_outcome};
use self::dispatch::{LpProfile, SimplexEngine, SolvePlan};
use self::recovery::{ProblemFrame, RecoveryRunner, RecoveryStart, RecoveryTrigger, run_engine};
use self::view::sense_oriented_dual_bound;
pub use self::view::{
    LpOutcome, LpRowSource, LpStats, ProbeBound, ProbeCheckpoint, ProbeScratch, TableauView,
};
use self::warm::WarmEngine;
use crate::engine::barrier::{BarrierOutcome, solve_barrier};
use crate::engine::basis::BasisSnapshot;
use crate::engine::crossover::{CrossoverCleanup, CrossoverOutcome, crossover_from_barrier};
use crate::engine::lp::{Model, TrailMark, WorkingView};
use crate::engine::simplex::{PhaseOutcome, SimplexWorkspace, SolveContext};
use crate::engine::types::{
    CutId, EngineKind, Error, LpCol, LpRow, Policy, PresolveMode, RunControl, Stage,
};

/// Input specification for one incrementally appended cut row (`(bounds, entries)`).
pub type RowSpec<'a> = (Interval<i64>, &'a [(LpCol, i64)]);

/// Persistent warm-start LP solver session owning an `ActiveProblem`, encapsulated
/// `WarmEngine`, reusable scratch workspace, and immutable [`Policy`].
#[derive(Debug)]
pub struct Session {
    problem: ActiveProblem,
    warm: WarmEngine,
    ws: SimplexWorkspace,
    policy: Policy,
    last_stats: LpStats,
}

impl Session {
    /// Constructs a cold session for `model` under `policy`.
    /// # Errors
    /// Returns [`Error`] if scaling, materialization, or state allocation fails.
    pub fn new(model: Model, policy: Policy) -> Result<Self, Error> {
        let problem = ActiveProblem::new(model, &policy)?;
        let warm = WarmEngine::logical(WorkingView::from_model(problem.base_model()), &policy)?;
        Ok(Self {
            problem,
            warm,
            ws: SimplexWorkspace::new(),
            policy,
            last_stats: LpStats::default(),
        })
    }

    /// Constructs a metered cold session for `model`, charging setup work to `control`.
    pub(super) fn new_metered(
        model: Model,
        policy: Policy,
        control: &mut RunControl<'_>,
    ) -> Result<Self, Error> {
        let problem = ActiveProblem::new_metered(model, &policy, control)?;
        let warm = WarmEngine::logical(WorkingView::from_model(problem.base_model()), &policy)?;
        Ok(Self {
            problem,
            warm,
            ws: SimplexWorkspace::new(),
            policy,
            last_stats: LpStats::default(),
        })
    }

    /// Forks this session in O(1) matrix cost by sharing `Arc<SharedLpCore>` and cloning only
    /// lightweight mutable state and edge weights.
    #[must_use]
    pub fn fork(&self) -> Self {
        Self {
            problem: self.problem.fork(),
            warm: self.warm.clone(),
            ws: SimplexWorkspace::new(),
            policy: self.policy,
            last_stats: LpStats::default(),
        }
    }

    /// Deterministic statistics recorded by the most recent [`Self::solve`] or
    /// [`Self::solve_with_workspace`] call.
    #[must_use]
    pub const fn last_stats(&self) -> LpStats {
        self.last_stats
    }

    /// Replaces the objective coefficients in the session overlay without altering the base model.
    /// Invalidates cached dual iterates and edge weights when changed.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] or [`Error::InvalidModel`].
    pub fn set_objective_override(&mut self, costs: &[i64]) -> Result<(), Error> {
        if self.problem.set_obj_override(costs)? {
            self.warm.invalidate_weights();
        }
        Ok(())
    }

    /// Clears any active objective override, reverting to the base model's objective.
    pub fn clear_objective_override(&mut self) {
        if self.problem.clear_obj_override() {
            self.warm.invalidate_weights();
        }
    }

    /// Currently materialized active cut rows mapped to their [`CutId`]s.
    #[must_use]
    pub fn active_cuts(&self) -> Vec<(LpRow, CutId)> {
        self.problem.active_cuts()
    }

    /// Immutable base LP model.
    #[must_use]
    pub fn model(&self) -> &Model {
        self.problem.base_model()
    }

    /// Solver policy backing this session.
    #[must_use]
    pub const fn policy(&self) -> &Policy {
        &self.policy
    }

    /// Number of currently active appended cut rows.
    #[must_use]
    pub const fn active_cut_count(&self) -> usize {
        self.problem.active_cut_count()
    }

    /// Captures a reversible backtrack mark for bound tightenings.
    #[must_use]
    pub const fn mark(&self) -> TrailMark {
        self.problem.mark()
    }

    /// Reverts all bound tightenings recorded after `mark`.
    pub fn undo(&mut self, mark: TrailMark) {
        self.problem.undo(mark);
    }

    /// Tightens one bound side of structural variable `col`, returning `Ok(true)` if changed.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] or [`Error::InvalidBound`].
    pub fn tighten_col(
        &mut self,
        col: LpCol,
        side: BoundSide,
        bound: Endpoint<i64>,
    ) -> Result<bool, Error> {
        self.problem.tighten_col(col, side, bound)
    }

    /// Tightens one bound side of base constraint row `row`, returning `Ok(true)` if changed.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::Capacity`], or [`Error::InvalidBound`].
    pub fn tighten_row(
        &mut self,
        row: LpRow,
        side: BoundSide,
        bound: Endpoint<i64>,
    ) -> Result<bool, Error> {
        self.problem.tighten_row(row, side, bound)
    }

    /// Appends a validated integer cut row enforced on subsequent solves and probes.
    /// # Errors
    /// Returns [`Error::InvalidBound`], [`Error::InvalidModel`], [`Error::DimensionMismatch`], or
    /// [`Error::Capacity`].
    pub fn add_row(
        &mut self,
        bounds: Interval<i64>,
        entries: &[(LpCol, i64)],
    ) -> Result<CutId, Error> {
        self.problem.add_row(bounds, entries)
    }

    /// Deactivates cut row `id`, returning `Ok(true)` if it transitioned to inactive.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] if `id` does not exist.
    pub fn deactivate_row(&mut self, id: CutId) -> Result<bool, Error> {
        self.problem.deactivate_row(id)
    }

    /// Compacts inactive cut rows without recycling [`CutId`]s and returns surviving `(id, id)`
    /// pairs.
    pub fn compact_rows(&mut self) -> Vec<(CutId, CutId)> {
        self.problem.compact_rows()
    }

    /// Appends a batch of validated integer cut rows, deferring materialization until next solve.
    /// # Errors
    /// Returns [`Error::InvalidBound`], [`Error::InvalidModel`], [`Error::DimensionMismatch`], or
    /// [`Error::Capacity`].
    pub fn add_rows(&mut self, rows: &[RowSpec<'_>]) -> Result<Vec<CutId>, Error> {
        self.problem.add_rows(rows)
    }

    /// Deactivates a batch of cut rows, returning the count that transitioned to inactive.
    /// # Errors
    /// Returns [`Error::UnknownCut`] if any `id` does not exist.
    pub fn deactivate_rows(&mut self, ids: &[CutId]) -> Result<usize, Error> {
        self.problem.deactivate_rows(ids)
    }

    /// Captures a cloneable snapshot of the active basis partition.
    #[must_use]
    pub fn basis_snapshot(&self) -> BasisSnapshot {
        self.warm.basis_snapshot()
    }

    /// Restores `snapshot` into the session basis atomically, sanitizing statuses and invalidating
    /// cached LU factors and edge weights.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] if `snapshot` does not match the active dimensions.
    pub fn restore_basis(&mut self, snapshot: &BasisSnapshot) -> Result<(), Error> {
        self.problem
            .ensure_materialized(&mut self.warm, &self.policy)?;
        let model = self.problem.active_core().model();
        if snapshot.row_count() != model.row_count()
            || snapshot.col_status().len() != model.col_count()
        {
            return Err(Error::DimensionMismatch);
        }
        self.warm
            .restore_basis(self.problem.active_lp(), snapshot, &self.policy)
    }

    /// Read-only view of the active basis, partition statuses, tableau rows, and iterates.
    #[must_use]
    pub fn tableau_view(&self) -> TableauView<'_> {
        TableauView {
            core: self.problem.active_core(),
            lp: self.problem.active_lp(),
            state: self.warm.engine(),
            policy: &self.policy,
            base_rows: self.problem.base_model().row_count(),
            active_cuts: self.problem.materialized_cuts(),
        }
    }

    /// Executes a single-pass warm dual simplex probe (no concurrency, no recovery ladder),
    /// always restoring the pre-probe basis factor, iterate, and weights before returning.
    /// # Errors
    /// Propagates non-recoverable structural errors.
    pub fn probe_dual(&mut self, control: &mut RunControl<'_>) -> Result<LpOutcome, Error> {
        let mut scratch = ProbeScratch::new();
        self.probe_dual_exact(&mut scratch, control)
    }

    /// Reusable-scratch certified dual simplex probe restoring pre-probe state on return.
    /// # Errors
    /// Propagates non-recoverable structural errors.
    pub fn probe_dual_exact(
        &mut self,
        scratch: &mut ProbeScratch,
        control: &mut RunControl<'_>,
    ) -> Result<LpOutcome, Error> {
        self.problem
            .ensure_materialized(&mut self.warm, &self.policy)?;
        let trail = self.save_probe_state(scratch);
        let outcome = self.run_probe_dual_inner(scratch, control);
        self.restore_probe_state(scratch, trail);
        outcome
    }

    /// Fast single-pass warm dual simplex probe returning an uncertified dual bound without
    /// rational certification, restoring pre-probe state via `scratch` on return.
    /// # Errors
    /// Propagates non-recoverable structural errors.
    pub fn probe_dual_bound(
        &mut self,
        scratch: &mut ProbeScratch,
        control: &mut RunControl<'_>,
    ) -> Result<ProbeBound, Error> {
        self.problem
            .ensure_materialized(&mut self.warm, &self.policy)?;
        let trail = self.save_probe_state(scratch);
        let res = (|| -> Result<ProbeBound, Error> {
            let ext_bounds = self.problem.active_bounds_overlay()?;
            let core = self.problem.active_core();
            let view = WorkingView::from_parts(
                core.model(),
                ext_bounds.as_ref(),
                self.problem.obj_override(),
            );
            let ctx = SolveContext::new(self.problem.active_lp(), view, &self.policy)
                .with_cost_exp(core.scaling().cost_exp());
            let phase = self.warm.run_dual(ctx, &mut scratch.ws, control)?;
            let bound = match phase {
                PhaseOutcome::Solved(()) => ProbeBound::DualBound(sense_oriented_dual_bound(
                    self.problem.active_lp(),
                    self.warm.engine(),
                    view.sense(),
                    core.scaling().cost_exp(),
                )),
                PhaseOutcome::PrimalInfeasible { .. } => ProbeBound::Infeasible,
                PhaseOutcome::DualInfeasible { .. } => ProbeBound::DualInfeasible,
                PhaseOutcome::Stopped(kind) => ProbeBound::Stopped(kind),
                PhaseOutcome::Breakdown(stage) => return Err(Error::NumericalFailure { stage }),
            };
            #[cfg(feature = "tracing")]
            tracing::debug!(?bound, "probe_dual_bound complete");
            Ok(bound)
        })();
        self.restore_probe_state(scratch, trail);
        res
    }

    fn save_probe_state(&self, scratch: &mut ProbeScratch) -> TrailMark {
        match &mut scratch.saved_basis {
            Some(dst) => dst.clone_from(self.warm.basis()),
            None => scratch.saved_basis = Some(self.warm.basis().clone()),
        }
        match &mut scratch.saved_iterate {
            Some(dst) => dst.clone_from(self.warm.iterate()),
            None => scratch.saved_iterate = Some(self.warm.iterate().clone()),
        }
        match &mut scratch.saved_dual_weights {
            Some(dst) => dst.clone_from(self.warm.dual_weights()),
            None => scratch.saved_dual_weights = Some(self.warm.clone_dual_weights()),
        }
        self.problem.mark()
    }

    fn restore_probe_state(&mut self, scratch: &mut ProbeScratch, trail: TrailMark) {
        if let (Some(basis), Some(iterate), Some(weights)) = (
            scratch.saved_basis.take(),
            scratch.saved_iterate.take(),
            scratch.saved_dual_weights.take(),
        ) {
            self.warm.restore_probe(basis, iterate, weights);
        }
        self.problem.undo(trail);
    }

    fn run_probe_dual_inner(
        &mut self,
        scratch: &mut ProbeScratch,
        control: &mut RunControl<'_>,
    ) -> Result<LpOutcome, Error> {
        let ext_bounds = self.problem.active_bounds_overlay()?;
        let core = self.problem.active_core();
        let view = WorkingView::from_parts(
            core.model(),
            ext_bounds.as_ref(),
            self.problem.obj_override(),
        );
        let ctx = SolveContext::new(self.problem.active_lp(), view, &self.policy)
            .with_cost_exp(core.scaling().cost_exp());
        let phase = self.warm.run_dual(ctx, &mut scratch.ws, control)?;
        match certify_phase_outcome(view, core.scaling(), self.warm.engine(), phase, control)? {
            CertResolution::Done(out) => Ok(out),
            CertResolution::DualInfeasibleUncertified => Ok(LpOutcome::DualInfeasible),
            CertResolution::OptimalCertFailed => match control.stop_reason() {
                Some(kind) => Ok(LpOutcome::stopped(
                    kind,
                    None,
                    core.scaling()
                        .unscale_primal_vec(&self.warm.engine().iterate.primal),
                )),
                None => Err(Error::NumericalFailure {
                    stage: Stage::Certification,
                }),
            },
            CertResolution::ExactOverflow => Err(Error::ExactOverflow),
            CertResolution::Breakdown(stage) => Err(Error::NumericalFailure { stage }),
        }
    }

    /// Solves the active LP (including active bound tightenings and cut rows) deterministically
    /// on the original model representation (preserving [`TableauView`] and warm-basis contracts).
    /// # Errors
    /// Propagates non-recoverable errors or [`Error::NumericalFailure`] when recovery exhausts.
    pub fn solve(
        &mut self,
        exec: &Execution,
        control: &mut RunControl<'_>,
    ) -> Result<LpOutcome, Error> {
        let iters_before = control.tallies().iterations;
        let work_before = control.tallies().work.get();
        let outcome = self.solve_unpresolved(exec, control)?;
        self.last_stats = LpStats {
            engine: self.last_stats.engine,
            iterations: control.tallies().iterations.saturating_sub(iters_before),
            work: Work::new(control.tallies().work.get().saturating_sub(work_before)),
        };
        #[cfg(feature = "tracing")]
        tracing::debug!(
            engine = ?self.last_stats.engine,
            iterations = self.last_stats.iterations,
            work = self.last_stats.work.get(),
            "session solve complete"
        );
        Ok(outcome)
    }

    /// Solves the active LP reusing caller-owned workspace `ws` to avoid per-session scratch
    /// allocations.
    /// # Errors
    /// Propagates non-recoverable errors or [`Error::NumericalFailure`] when recovery exhausts.
    pub fn solve_with_workspace(
        &mut self,
        exec: &Execution,
        ws: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<LpOutcome, Error> {
        std::mem::swap(&mut self.ws, ws);
        let res = self.solve(exec, control);
        std::mem::swap(&mut self.ws, ws);
        res
    }

    fn profile(&self) -> LpProfile {
        let model = self.problem.active_core().model();
        LpProfile {
            rows: model.row_count(),
            cols: model.var_count(),
            nnz: model.nnz(),
            warm_primal_feasible: self
                .warm
                .warm_primal_hint(self.problem.active_lp(), self.policy.primal_tol()),
            has_cuts: self.problem.active_cut_count() > 0,
        }
    }

    pub(super) fn solve_unpresolved(
        &mut self,
        exec: &Execution,
        control: &mut RunControl<'_>,
    ) -> Result<LpOutcome, Error> {
        self.problem
            .ensure_materialized(&mut self.warm, &self.policy)?;
        match dispatch::plan(self.profile(), &self.policy, exec.workers()) {
            SolvePlan::Single(engine) => {
                self.last_stats.engine = Some(match engine {
                    SimplexEngine::Primal => EngineKind::Primal,
                    SimplexEngine::Dual => EngineKind::Dual,
                });
                self.solve_single(engine, control)
            }
            SolvePlan::Barrier => {
                self.last_stats.engine = None;
                self.solve_with_barrier(control)
            }
            SolvePlan::Concurrent => {
                self.last_stats.engine = None;
                concurrent::solve_concurrent(self, exec, control)
            }
        }
    }

    fn solve_single(
        &mut self,
        engine: SimplexEngine,
        control: &mut RunControl<'_>,
    ) -> Result<LpOutcome, Error> {
        if let Err(err) =
            self.warm
                .maybe_apply_crash(engine, self.problem.active_lp(), &self.policy, control)
        {
            if let Error::LimitReached(kind) = err {
                return Ok(LpOutcome::stopped(kind, None, None));
            }
            return Err(err);
        }
        let ext_bounds = self.problem.active_bounds_overlay()?;
        let core = self.problem.active_core();
        let view = WorkingView::from_parts(
            core.model(),
            ext_bounds.as_ref(),
            self.problem.obj_override(),
        );
        let ctx = SolveContext::new(self.problem.active_lp(), view, &self.policy)
            .with_cost_exp(core.scaling().cost_exp());
        let phase = run_engine(engine, ctx, &mut self.warm, &mut self.ws, control)?;
        let frame = ProblemFrame {
            ctx,
            scaling: core.scaling(),
        };
        match certify_phase_outcome(view, core.scaling(), self.warm.engine(), phase, control)? {
            CertResolution::Done(outcome) => Ok(outcome),
            CertResolution::ExactOverflow => Err(Error::ExactOverflow),
            CertResolution::OptimalCertFailed => {
                RecoveryRunner::new(frame, &mut self.warm, &mut self.ws, control).run(
                    RecoveryStart {
                        engine,
                        trigger: RecoveryTrigger::OptimalCertFailed,
                    },
                )
            }
            CertResolution::DualInfeasibleUncertified => {
                RecoveryRunner::new(frame, &mut self.warm, &mut self.ws, control).run(
                    RecoveryStart {
                        engine,
                        trigger: RecoveryTrigger::DualInfeasibleUncertified,
                    },
                )
            }
            CertResolution::Breakdown(stage) => {
                RecoveryRunner::new(frame, &mut self.warm, &mut self.ws, control).run(
                    RecoveryStart {
                        engine,
                        trigger: RecoveryTrigger::Breakdown(stage),
                    },
                )
            }
        }
    }

    /// Runs `solve_barrier -> crossover -> cleanup simplex -> certify_phase_outcome`, falling back
    /// cleanly to dual simplex on breakdown or uncertified outcomes.
    fn solve_with_barrier(&mut self, control: &mut RunControl<'_>) -> Result<LpOutcome, Error> {
        let barrier_outcome = solve_barrier(self.problem.active_lp(), &self.policy, control)?;
        match barrier_outcome {
            BarrierOutcome::Solved(point) => {
                let ext_bounds = self.problem.active_bounds_overlay()?;
                let core = self.problem.active_core();
                let view = WorkingView::from_parts(
                    core.model(),
                    ext_bounds.as_ref(),
                    self.problem.obj_override(),
                );
                let ctx = SolveContext::new(self.problem.active_lp(), view, &self.policy)
                    .with_cost_exp(core.scaling().cost_exp());
                let (state, xover) = crossover_from_barrier(ctx, &point, &mut self.ws, control)?;
                match xover {
                    CrossoverOutcome::Ready(cleanup) => {
                        self.warm.install_engine(state);
                        let engine = match cleanup {
                            CrossoverCleanup::Primal => SimplexEngine::Primal,
                            CrossoverCleanup::Dual => SimplexEngine::Dual,
                        };
                        self.solve_single(engine, control)
                    }
                    CrossoverOutcome::Stopped(kind) => Ok(LpOutcome::stopped(kind, None, None)),
                    CrossoverOutcome::Breakdown(_) => {
                        self.solve_single(SimplexEngine::Dual, control)
                    }
                }
            }
            BarrierOutcome::PrimalInfeasible { ray_hint } => self
                .certify_barrier_or_fallback(PhaseOutcome::PrimalInfeasible { ray_hint }, control),
            BarrierOutcome::DualInfeasible { ray_hint } => {
                self.certify_barrier_or_fallback(PhaseOutcome::DualInfeasible { ray_hint }, control)
            }
            BarrierOutcome::Stopped(kind) => Ok(LpOutcome::stopped(kind, None, None)),
            BarrierOutcome::Breakdown(_) => self.solve_single(SimplexEngine::Dual, control),
        }
    }

    fn certify_barrier_or_fallback(
        &mut self,
        phase: PhaseOutcome,
        control: &mut RunControl<'_>,
    ) -> Result<LpOutcome, Error> {
        let ext_bounds = self.problem.active_bounds_overlay()?;
        let core = self.problem.active_core();
        let view = WorkingView::from_parts(
            core.model(),
            ext_bounds.as_ref(),
            self.problem.obj_override(),
        );
        match certify_phase_outcome(view, core.scaling(), self.warm.engine(), phase, control)? {
            CertResolution::Done(outcome) => Ok(outcome),
            CertResolution::ExactOverflow => Err(Error::ExactOverflow),
            CertResolution::OptimalCertFailed
            | CertResolution::DualInfeasibleUncertified
            | CertResolution::Breakdown(_) => self.solve_single(SimplexEngine::Dual, control),
        }
    }
}

/// Convenience one-shot LP solver running presolve when enabled by [`Policy::presolve`] and
/// falling back cleanly to solving the original model when postsolve certification fails.
/// # Errors
/// Returns [`Error`] on invalid model, overflow, or unrecoverable solver failure.
pub fn solve(
    model: &Model,
    policy: &Policy,
    exec: &Execution,
    control: &mut RunControl<'_>,
) -> Result<LpOutcome, Error> {
    if matches!(policy.presolve(), PresolveMode::Standard)
        && let Some(outcome) = presolve_run::solve_with_presolve(model, policy, exec, control)?
    {
        return Ok(outcome);
    }
    let mut session = match Session::new_metered(model.clone(), *policy, control) {
        Ok(s) => s,
        Err(Error::LimitReached(kind)) => return Ok(LpOutcome::stopped(kind, None, None)),
        Err(err) => return Err(err),
    };
    session.solve_unpresolved(exec, control)
}
