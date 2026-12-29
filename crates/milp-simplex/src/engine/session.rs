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

use milp_core::domain::{BoundSide, Endpoint, Interval};
use milp_core::exec::Execution;

use self::active_problem::ActiveProblem;
use self::certify::{CertResolution, certify_phase_outcome};
use self::dispatch::{LpProfile, SimplexEngine, SolvePlan};
use self::recovery::{ProblemFrame, RecoveryRunner, RecoveryStart, RecoveryTrigger, run_engine};
pub use self::view::{LpOutcome, ProbeCheckpoint, TableauView};
use self::warm::WarmEngine;
use crate::engine::barrier::{BarrierOutcome, solve_barrier};
use crate::engine::basis::BasisSnapshot;
use crate::engine::crossover::{CrossoverCleanup, CrossoverOutcome, crossover_from_barrier};
use crate::engine::lp::{Model, TrailMark, WorkingView};
use crate::engine::simplex::{PhaseOutcome, SimplexWorkspace, SolveContext};
use crate::engine::types::{CutId, Error, LpCol, LpRow, Policy, PresolveMode, RunControl, Stage};

/// Persistent warm-start LP solver session owning an `ActiveProblem`, encapsulated
/// `WarmEngine`, reusable scratch workspace, and immutable [`Policy`].
#[derive(Debug)]
pub struct Session {
    problem: ActiveProblem,
    warm: WarmEngine,
    ws: SimplexWorkspace,
    policy: Policy,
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
        }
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
        }
    }

    /// Executes a single-pass warm dual simplex probe (no concurrency, no recovery ladder),
    /// always restoring the pre-probe basis factor, iterate, and weights before returning.
    /// # Errors
    /// Propagates non-recoverable structural errors.
    pub fn probe_dual(&mut self, control: &mut RunControl<'_>) -> Result<LpOutcome, Error> {
        self.problem
            .ensure_materialized(&mut self.warm, &self.policy)?;
        let saved_basis = self.warm.basis().clone();
        let checkpoint = ProbeCheckpoint {
            partition: saved_basis.snapshot(),
            iterate: self.warm.iterate().clone(),
            dual_weights: self.warm.clone_dual_weights(),
            trail: self.problem.mark(),
        };
        let outcome = self.run_probe_dual_inner(control);
        self.warm
            .restore_probe(saved_basis, checkpoint.iterate, checkpoint.dual_weights);
        self.problem.undo(checkpoint.trail);
        outcome
    }

    fn run_probe_dual_inner(&mut self, control: &mut RunControl<'_>) -> Result<LpOutcome, Error> {
        let ext_bounds = self.problem.active_bounds_overlay()?;
        let core = self.problem.active_core();
        let view = WorkingView::from_parts(
            core.model(),
            ext_bounds.as_ref(),
            self.problem.obj_override(),
        );
        let ctx = SolveContext::new(self.problem.active_lp(), view, &self.policy)
            .with_cost_exp(core.scaling().cost_exp());
        let phase = self.warm.run_dual(ctx, &mut self.ws, control)?;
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
        self.solve_unpresolved(exec, control)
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
            SolvePlan::Single(engine) => self.solve_single(engine, control),
            SolvePlan::Barrier => self.solve_with_barrier(control),
            SolvePlan::Concurrent => concurrent::solve_concurrent(self, exec, control),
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
