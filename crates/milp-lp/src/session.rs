//! Rank-6 session orchestration: [`LpOutcome`], [`ExecutedEngine`], [`TableauView`],
//! persistent warm-starting [`Session`], deterministic dispatch, recovery, and concurrency.

mod active_problem;
mod certify;
mod concurrent;
mod presolve_run;
mod recovery;
#[cfg(test)]
mod tests;
mod view;
mod warm;

use milp_core::clock::{RunControl, Work};
use milp_core::coord::{CutId, LpCol, LpRow};
use milp_core::domain::{BoundSide, Endpoint, Interval};
use milp_core::exec::Execution;
use milp_exact::dyadic::mul_pow2;

use self::active_problem::ActiveProblem;
use self::certify::{CertResolution, Certifier};
use self::concurrent::{LpProfile, SimplexEngine, SolvePlan, StartHint};
use self::presolve_run::PresolveRunner;
use self::recovery::{ProblemFrame, RecoveryRunner, RecoveryStart, RecoveryTrigger};
use self::view::sense_oriented_dual_bound;
pub use self::view::{
    ExecutedEngine, LpOutcome, LpRowSource, LpStats, ProbeBound, ProbeScratch, TableauView,
};
use crate::barrier::{BarrierOutcome, BarrierPoint};
use crate::basis::BasisSnapshot;
use crate::cert::CertValue;
use crate::crossover::{Crossover, CrossoverCleanup};
use crate::error::{Error, Stage};
use crate::lp::{Col, CutRow, Model, Position, TrailMark};
use crate::policy::{Policy, PresolveMode};
use crate::simplex::{PhaseOutcome, SimplexWorkspace, SolveContext};

/// Persistent warm-start LP solver session owning an `ActiveProblem` (including its
/// dimension-locked materialized state and warm-start engine), reusable scratch workspace, and
/// immutable [`Policy`].
#[derive(Debug)]
pub struct Session {
    problem: ActiveProblem,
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
        Ok(Self {
            problem,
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
        Ok(Self {
            problem,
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
    /// Eagerly patches scaled costs and invalidates cached edge weights when changed.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] or [`Error::InvalidModel`].
    pub fn set_objective_override(&mut self, costs: &[i64]) -> Result<(), Error> {
        if self.problem.set_obj_override(costs)? {
            self.problem.warm_mut().invalidate_weights();
        }
        Ok(())
    }

    /// Clears any active objective override, reverting eagerly to the base model's objective.
    pub fn clear_objective_override(&mut self) {
        if self.problem.clear_obj_override() {
            self.problem.warm_mut().invalidate_weights();
        }
    }

    /// Live active cut rows mapped to their [`CutId`]s (always matching [`Self::active_cut_count`]).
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

    /// Reverts all bound tightenings after `mark` (eagerly patching scaled bounds when clean).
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
    /// Returns [`Error::UnknownCut`] if `id` does not exist.
    pub fn deactivate_row(&mut self, id: CutId) -> Result<bool, Error> {
        self.problem.deactivate_row(id)
    }

    /// Compacts inactive cut rows without recycling [`CutId`]s and returns the number removed.
    pub fn compact_rows(&mut self) -> usize {
        self.problem.compact_rows()
    }

    /// Atomically validates and appends a batch of integer cut rows, deferring materialization
    /// until the next solve, probe, or view call.
    /// # Errors
    /// Returns [`Error::InvalidBound`], [`Error::InvalidModel`], [`Error::DimensionMismatch`], or
    /// [`Error::Capacity`].
    pub fn add_rows(&mut self, rows: &[CutRow<'_>]) -> Result<Vec<CutId>, Error> {
        self.problem.add_rows(rows)
    }

    /// Atomically validates and deactivates a batch of cut rows, returning the count that
    /// transitioned to inactive.
    /// # Errors
    /// Returns [`Error::UnknownCut`] if any `id` does not exist.
    pub fn deactivate_rows(&mut self, ids: &[CutId]) -> Result<usize, Error> {
        self.problem.deactivate_rows(ids)
    }

    /// Materializes pending cut updates and captures a cloneable snapshot of the active basis
    /// partition.
    /// # Errors
    /// Returns [`Error`] if pending cut materialization fails.
    pub fn basis_snapshot(&mut self) -> Result<BasisSnapshot, Error> {
        self.problem.ensure_materialized(&self.policy)?;
        Ok(self.problem.warm().basis_snapshot())
    }

    /// Restores `snapshot` into the session basis atomically, sanitizing statuses and invalidating
    /// cached LU factors and edge weights.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] if `snapshot` does not match the active dimensions.
    pub fn restore_basis(&mut self, snapshot: &BasisSnapshot) -> Result<(), Error> {
        self.problem.ensure_materialized(&self.policy)?;
        let model = self.problem.active_core().model();
        if snapshot.row_count() != model.row_count()
            || snapshot.col_status().len() != model.col_count()
        {
            return Err(Error::DimensionMismatch);
        }
        let lp = self.problem.active_lp().clone();
        self.problem
            .warm_mut()
            .restore_basis(&lp, snapshot, &self.policy)
    }

    /// Materializes pending cut updates and returns a read-only view of the active basis,
    /// partition statuses, exact tableau rows, and iterates.
    /// # Errors
    /// Returns [`Error`] if pending cut materialization fails.
    pub fn tableau_view(&mut self) -> Result<TableauView<'_>, Error> {
        self.problem.ensure_materialized(&self.policy)?;
        Ok(TableauView {
            core: self.problem.active_core(),
            state: self.problem.warm().engine(),
            base_rows: self.problem.base_model().row_count(),
            active_cuts: self.problem.materialized_cuts(),
        })
    }

    /// Extracts the unscaled nonbasic tableau row `(B^{-1} A_N)[pos, :]` into internal reusable
    /// scratch storage (zero per-call `Vec<Col>` allocation).
    /// # Errors
    /// Returns [`Error::NumericalFailure`], [`Error::DimensionMismatch`], [`Error::Capacity`], or
    /// [`Error::LimitReached`].
    pub fn extract_tableau_row(
        &mut self,
        pos: Position,
        control: &mut RunControl<'_>,
    ) -> Result<&[(Col, f64)], Error> {
        self.problem.ensure_materialized(&self.policy)?;
        let lp = self.problem.active_lp();
        let scaling = self.problem.active_core().scaling();
        let basis = self.problem.warm().basis();
        basis.extract_tableau_row(
            lp,
            pos,
            &self.policy,
            &mut self.ws.work_row,
            &mut self.ws.solve,
            control,
        )?;
        self.ws.tab_out.clear();
        let touched = self.ws.work_row.touched();
        self.ws.tab_out.reserve(touched.len());
        if scaling.limit() == 0 {
            for &col in touched {
                let val = self.ws.work_row.get(col).ok_or(Error::DimensionMismatch)?;
                self.ws.tab_out.push((col, val));
            }
        } else {
            let basic_col = basis
                .partition()
                .basic_col(pos)
                .ok_or(Error::DimensionMismatch)?;
            let basic_exp = scaling.primal_scale_exp(basic_col)?;
            for &col in touched {
                let val = self.ws.work_row.get(col).ok_or(Error::DimensionMismatch)?;
                let col_exp = scaling.primal_scale_exp(col)?;
                self.ws
                    .tab_out
                    .push((col, mul_pow2(val, basic_exp - col_exp)));
            }
        }
        Ok(&self.ws.tab_out)
    }

    /// Materializes pending cut updates and computes the exact nonbasic tableau row
    /// `(B^{-1} A_N)[pos, :]` over [`CertValue`].
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::SingularBasis`], [`Error::ExactOverflow`], or
    /// [`Error::LimitReached`].
    pub fn extract_exact_tableau_row(
        &mut self,
        pos: Position,
        control: &mut RunControl<'_>,
    ) -> Result<Vec<(Col, CertValue)>, Error> {
        self.tableau_view()?.extract_exact_tableau_row(pos, control)
    }

    /// Executes a single-pass warm dual simplex probe (no concurrency, no recovery ladder),
    /// always restoring the pre-probe basis factor, iterate, weights, and cold-basis flag before
    /// returning.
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
        self.problem.ensure_materialized(&self.policy)?;
        let trail = self.save_probe_state(scratch);
        let outcome = self.run_probe_dual_inner(scratch, control);
        self.restore_probe_state(scratch, trail);
        outcome
    }

    /// Fast single-pass warm dual simplex probe returning an uncertified finite dual bound
    /// (including objective offset) without rational certification, restoring pre-probe state via
    /// `scratch` on return.
    /// # Errors
    /// Propagates non-recoverable structural errors.
    pub fn probe_dual_bound(
        &mut self,
        scratch: &mut ProbeScratch,
        control: &mut RunControl<'_>,
    ) -> Result<ProbeBound, Error> {
        self.problem.ensure_materialized(&self.policy)?;
        let trail = self.save_probe_state(scratch);
        let res = (|| -> Result<ProbeBound, Error> {
            let (core, lp, view, warm) = self.problem.split_solve();
            let ctx = SolveContext::new(lp, view, &self.policy)
                .with_cost_exp(core.scaling().signed_cost_exp());
            let phase = warm.run_dual(ctx, &mut scratch.ws, control)?;
            let bound = match phase {
                PhaseOutcome::Solved(()) => ProbeBound::DualBound(sense_oriented_dual_bound(
                    lp,
                    warm.engine(),
                    view,
                    core.scaling().cost_exp(),
                )?),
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
        match &mut scratch.saved {
            Some(dst) => dst.clone_from_warm(self.problem.warm()),
            None => scratch.saved = Some(self.problem.snapshot_warm()),
        }
        self.problem.mark()
    }

    fn restore_probe_state(&mut self, scratch: &mut ProbeScratch, trail: TrailMark) {
        if let Some(saved) = scratch.saved.as_mut() {
            self.problem.swap_probe_warm(saved);
        }
        self.problem.undo(trail);
    }

    fn run_probe_dual_inner(
        &mut self,
        scratch: &mut ProbeScratch,
        control: &mut RunControl<'_>,
    ) -> Result<LpOutcome, Error> {
        let (core, lp, view, warm) = self.problem.split_solve();
        let ctx = SolveContext::new(lp, view, &self.policy)
            .with_cost_exp(core.scaling().signed_cost_exp());
        let phase = warm.run_dual(ctx, &mut scratch.ws, control)?;
        match Certifier::new(view, core.scaling(), warm.engine()).certify(phase, control)? {
            CertResolution::Done(out) => Ok(out),
            CertResolution::OptimalCertFailed | CertResolution::DualInfeasibleUncertified => {
                match control.stop_reason() {
                    Some(kind) => Ok(LpOutcome::stopped(
                        kind,
                        None,
                        core.scaling()
                            .unscale_primal_vec(warm.engine().iterate.primal()),
                    )),
                    None => Err(Error::NumericalFailure {
                        stage: Stage::Certification,
                    }),
                }
            }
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
        let start_hint = match self
            .problem
            .warm()
            .warm_primal_hint(self.problem.active_lp(), self.policy.primal_tol())
        {
            None => StartHint::Cold,
            Some(true) => StartHint::WarmPrimalFeasible,
            Some(false) => StartHint::WarmPrimalInfeasible,
        };
        LpProfile {
            rows: model.row_count(),
            cols: model.var_count(),
            nnz: model.nnz(),
            start_hint,
            has_cuts: self.problem.active_cut_count() > 0,
        }
    }

    pub(super) fn solve_unpresolved(
        &mut self,
        exec: &Execution,
        control: &mut RunControl<'_>,
    ) -> Result<LpOutcome, Error> {
        self.problem.ensure_materialized(&self.policy)?;
        match self::concurrent::SolvePlan::select(self.profile(), &self.policy, exec.workers()) {
            SolvePlan::Single(engine) => {
                self.last_stats.engine = Some(match engine {
                    SimplexEngine::Primal => ExecutedEngine::Primal,
                    SimplexEngine::Dual => ExecutedEngine::Dual,
                });
                self.solve_single(engine, control)
            }
            SolvePlan::Barrier => {
                self.last_stats.engine = Some(ExecutedEngine::Barrier);
                self.solve_with_barrier(control)
            }
            SolvePlan::Concurrent => {
                self.last_stats.engine = None;
                concurrent::WorkerReport::solve_concurrent(self, exec, control)
            }
        }
    }

    fn solve_single(
        &mut self,
        engine: SimplexEngine,
        control: &mut RunControl<'_>,
    ) -> Result<LpOutcome, Error> {
        let (core, lp, view, warm) = self.problem.split_solve();
        if let Err(err) = warm.maybe_apply_crash(engine, lp, &self.policy, control) {
            if let Error::LimitReached(kind) = err {
                return Ok(LpOutcome::stopped(kind, None, None));
            }
            return Err(err);
        }
        let ctx = SolveContext::new(lp, view, &self.policy)
            .with_cost_exp(core.scaling().signed_cost_exp());
        let phase = warm.run(engine, ctx, &mut self.ws, control)?;
        let frame = ProblemFrame {
            ctx,
            scaling: core.scaling(),
        };
        match Certifier::new(view, core.scaling(), warm.engine()).certify(phase, control)? {
            CertResolution::Done(outcome) => Ok(outcome),
            CertResolution::ExactOverflow => Err(Error::ExactOverflow),
            CertResolution::OptimalCertFailed => {
                RecoveryRunner::new(frame, warm, &mut self.ws, control).run(RecoveryStart {
                    engine,
                    trigger: RecoveryTrigger::OptimalCertFailed,
                })
            }
            CertResolution::DualInfeasibleUncertified => {
                RecoveryRunner::new(frame, warm, &mut self.ws, control).run(RecoveryStart {
                    engine,
                    trigger: RecoveryTrigger::DualInfeasibleUncertified,
                })
            }
            CertResolution::Breakdown(stage) => {
                RecoveryRunner::new(frame, warm, &mut self.ws, control).run(RecoveryStart {
                    engine,
                    trigger: RecoveryTrigger::Breakdown(stage),
                })
            }
        }
    }

    /// Runs `BarrierPoint::solve -> crossover -> cleanup simplex -> Certifier::certify`, falling back
    /// cleanly to dual simplex on breakdown or uncertified outcomes.
    fn solve_with_barrier(&mut self, control: &mut RunControl<'_>) -> Result<LpOutcome, Error> {
        let barrier_outcome = BarrierPoint::solve(self.problem.active_lp(), &self.policy, control)?;
        match barrier_outcome {
            BarrierOutcome::Solved(point) => {
                let core = self.problem.active_core();
                let view = self.problem.working_view();
                let ctx = SolveContext::new(self.problem.active_lp(), view, &self.policy)
                    .with_cost_exp(core.scaling().signed_cost_exp());
                let (state, xover) = Crossover::from_barrier(ctx, &point, &mut self.ws, control)?;
                match xover {
                    crate::lp::EngineOutcome::Solved(cleanup) => {
                        self.problem.warm_mut().install_engine(state);
                        let (engine, tag) = match cleanup {
                            CrossoverCleanup::Primal => {
                                (SimplexEngine::Primal, ExecutedEngine::Primal)
                            }
                            CrossoverCleanup::Dual => (SimplexEngine::Dual, ExecutedEngine::Dual),
                        };
                        self.last_stats.engine = Some(tag);
                        self.solve_single(engine, control)
                    }
                    crate::lp::EngineOutcome::Stopped(kind) => {
                        self.last_stats.engine = Some(ExecutedEngine::Barrier);
                        Ok(LpOutcome::stopped(kind, None, None))
                    }
                    crate::lp::EngineOutcome::Breakdown(_)
                    | crate::lp::EngineOutcome::PrimalInfeasible { .. }
                    | crate::lp::EngineOutcome::DualInfeasible { .. } => {
                        self.last_stats.engine = Some(ExecutedEngine::Dual);
                        self.solve_single(SimplexEngine::Dual, control)
                    }
                }
            }
            BarrierOutcome::PrimalInfeasible { ray_hint } => self
                .certify_barrier_or_fallback(PhaseOutcome::PrimalInfeasible { ray_hint }, control),
            BarrierOutcome::DualInfeasible { ray_hint } => {
                self.certify_barrier_or_fallback(PhaseOutcome::DualInfeasible { ray_hint }, control)
            }
            BarrierOutcome::Stopped(kind) => {
                self.last_stats.engine = Some(ExecutedEngine::Barrier);
                Ok(LpOutcome::stopped(kind, None, None))
            }
            BarrierOutcome::Breakdown(_) => {
                self.last_stats.engine = Some(ExecutedEngine::Dual);
                self.solve_single(SimplexEngine::Dual, control)
            }
        }
    }

    fn certify_barrier_or_fallback(
        &mut self,
        phase: PhaseOutcome,
        control: &mut RunControl<'_>,
    ) -> Result<LpOutcome, Error> {
        let core = self.problem.active_core();
        let view = self.problem.working_view();
        match Certifier::new(view, core.scaling(), self.problem.warm().engine())
            .certify(phase, control)?
        {
            CertResolution::Done(outcome) => {
                self.last_stats.engine = Some(ExecutedEngine::Barrier);
                Ok(outcome)
            }
            CertResolution::ExactOverflow => Err(Error::ExactOverflow),
            CertResolution::OptimalCertFailed
            | CertResolution::DualInfeasibleUncertified
            | CertResolution::Breakdown(_) => {
                self.last_stats.engine = Some(ExecutedEngine::Dual);
                self.solve_single(SimplexEngine::Dual, control)
            }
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
        && let Some(outcome) = PresolveRunner::new(model, policy, exec).run(control)?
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
