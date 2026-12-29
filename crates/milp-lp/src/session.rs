//! Rank-7 persistent warm-start LP session facade: [`Session`], [`TableauView`], [`LpStats`],
//! [`LpRowSource`], [`ProbeBound`], and [`ProbeScratch`].
//!
//! Strictly acyclic internal DAG: `view -> active -> session`.

mod active;
#[cfg(test)]
mod tests;
mod view;

use milp_core::clock::{RunControl, Work};
use milp_core::coord::{CutId, LpCol, LpRow};
use milp_core::domain::{BoundSide, Endpoint, Interval};
use milp_core::exec::Execution;
use milp_exact::dyadic::mul_pow2;

use self::active::ActiveProblem;
pub use self::view::{LpRowSource, LpStats, ProbeBound, ProbeScratch, TableauView};
use crate::basis::BasisSnapshot;
use crate::cert::{CertValue, LpOutcome};
use crate::certify::{CertResolution, Certifier};
use crate::error::{Error, Stage};
use crate::lp::{Col, CutRow, Model, Position, TrailMark};
use crate::policy::Policy;
use crate::simplex::{PhaseOutcome, SimplexWorkspace, SolveContext};

/// Persistent warm-start LP solver session owning an `ActiveProblem` (including its
/// dimension-locked materialized state and warm-start engine), reusable scratch workspace,
/// tableau-row output buffer, and immutable [`Policy`].
#[derive(Debug)]
pub struct Session {
    problem: ActiveProblem,
    ws: SimplexWorkspace,
    tab_out: Vec<(Col, f64)>,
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
            tab_out: Vec::new(),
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
            tab_out: Vec::new(),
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
    /// Atomically validates and patches scaled costs, invalidating cached edge weights on change.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::InvalidModel`], or
    /// [`Error::NumericalFailure`].
    pub fn set_objective_override(&mut self, costs: &[i64]) -> Result<(), Error> {
        let _ = self.problem.set_obj_override(costs)?;
        Ok(())
    }

    /// Clears any active objective override, reverting eagerly to the base model's objective.
    pub fn clear_objective_override(&mut self) {
        let _ = self.problem.clear_obj_override();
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
        self.problem.restore_basis(snapshot, &self.policy)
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
        self.tab_out.clear();
        let touched = self.ws.work_row.touched();
        self.tab_out.reserve(touched.len());
        if scaling.limit() == 0 {
            for &col in touched {
                let val = self.ws.work_row.get(col).ok_or(Error::DimensionMismatch)?;
                self.tab_out.push((col, val));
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
                self.tab_out.push((col, mul_pow2(val, basic_exp - col_exp)));
            }
        }
        Ok(&self.tab_out)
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
        self.save_probe_state(scratch);
        let outcome = self.run_probe_dual_inner(scratch, control);
        self.restore_probe_state(scratch);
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
        self.save_probe_state(scratch);
        let res = (|| -> Result<ProbeBound, Error> {
            let (core, lp, view, warm) = self.problem.split_solve();
            let ctx = SolveContext::new(lp, view, &self.policy)
                .with_cost_exp(core.scaling().signed_cost_exp());
            let phase = warm.run_dual(ctx, &mut scratch.ws, control)?;
            let bound = match phase {
                PhaseOutcome::Solved(()) => {
                    ProbeBound::from_solved(lp, warm.engine(), view, core.scaling().cost_exp())?
                }
                PhaseOutcome::PrimalInfeasible { .. } => ProbeBound::Infeasible,
                PhaseOutcome::DualInfeasible { .. } => ProbeBound::DualInfeasible,
                PhaseOutcome::Stopped(kind) => ProbeBound::Stopped(kind),
                PhaseOutcome::Breakdown(stage) => return Err(Error::NumericalFailure { stage }),
            };
            #[cfg(feature = "tracing")]
            tracing::debug!(?bound, "probe_dual_bound complete");
            Ok(bound)
        })();
        self.restore_probe_state(scratch);
        res
    }

    fn save_probe_state(&self, scratch: &mut ProbeScratch) {
        match &mut scratch.saved {
            Some(dst) => dst.clone_from_warm(self.problem.warm()),
            None => scratch.saved = Some(self.problem.snapshot_warm()),
        }
    }

    fn restore_probe_state(&mut self, scratch: &mut ProbeScratch) {
        if let Some(saved) = scratch.saved.as_mut() {
            self.problem.swap_probe_warm(saved);
        }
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
        match Certifier::new(view, core.scaling(), warm.cert_input()).certify(phase, control)? {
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
        let solved = self
            .problem
            .solve(&mut self.ws, &self.policy, exec, control)?;
        self.last_stats = LpStats {
            engine: Some(solved.engine),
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
        Ok(solved.outcome)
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
}
