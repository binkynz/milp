//! Rank-5 session orchestration: [`LpOutcome`], [`ProbeCheckpoint`], [`TableauView`],
//! persistent warm-starting [`Session`], deterministic dispatch, recovery, and concurrency.

mod barrier_run;
mod certify;
mod certify_basis;
mod concurrent;
mod dispatch;
mod overlay;
mod presolve_run;
mod recovery;
#[cfg(test)]
mod tests;
mod view;

use std::sync::Arc;

use milp_core::domain::{BoundSide, Endpoint, Interval};
use milp_core::exec::Execution;
use milp_core::index::IndexVec;

use self::certify::{CertResolution, certify_phase_outcome};
use self::dispatch::{LpProfile, SimplexEngine, SolvePlan};
use self::recovery::{RecoveryStart, RecoveryTrigger, WarmState, recover_warm, run_engine};
pub use self::view::{LpOutcome, ProbeCheckpoint, TableauView};
use crate::basis::BasisSnapshot;
use crate::lp::{LpDeltas, Model, ScaledLp, SharedLpCore, TrailMark, WorkingView};
use crate::simplex::{EdgeWeightEngine, EngineState, SimplexWorkspace, SolveContext};
use crate::types::{
    Col, CutId, Error, LpCol, LpRow, Policy, Position, RunControl, Stage, logical_col,
    structural_col,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DirtyState {
    Clean,
    Rescale,
    RebuildCuts,
}

impl DirtyState {
    const fn mark_rescale(&mut self) {
        if matches!(self, Self::Clean) {
            *self = Self::Rescale;
        }
    }

    const fn mark_cuts_dirty(&mut self) {
        *self = Self::RebuildCuts;
    }
}

/// Persistent warm-start LP solver session owning an immutable base core, mutable bound/cut
/// deltas, basis factorization, edge weights, and reusable scratch workspace.
#[derive(Debug)]
pub struct Session {
    core: Arc<SharedLpCore>,
    active_core: Arc<SharedLpCore>,
    active_lp: Arc<ScaledLp>,
    deltas: LpDeltas,
    materialized_cuts: Vec<Option<CutId>>,
    state: EngineState,
    dual_weights: EdgeWeightEngine<Position>,
    primal_weights: EdgeWeightEngine<Col>,
    ws: SimplexWorkspace,
    policy: Policy,
    dirty: DirtyState,
}

impl Session {
    /// Constructs a cold session for `model` under `policy`.
    /// # Errors
    /// Returns [`Error`] if scaling, materialization, or state allocation fails.
    pub fn new(model: Model, policy: Policy) -> Result<Self, Error> {
        let core = SharedLpCore::new(model, &policy)?;
        let active_lp = Arc::new(core.scaled().clone());
        let deltas = LpDeltas::from_model(core.model())?;
        let state = EngineState::logical(WorkingView::from_model(core.model()), &policy)?;
        let col_u32 =
            u32::try_from(core.model().col_count()).map_err(|_| Error::DimensionMismatch)?;
        let dual_weights = EdgeWeightEngine::new(
            policy.pricing(),
            core.model().row_count(),
            col_u32,
            policy.min_edge_weight(),
        )?;
        let primal_weights = EdgeWeightEngine::new(
            policy.pricing(),
            core.model().col_count(),
            col_u32,
            policy.min_edge_weight(),
        )?;
        Ok(Self {
            active_core: Arc::clone(&core),
            core,
            active_lp,
            deltas,
            materialized_cuts: Vec::new(),
            state,
            dual_weights,
            primal_weights,
            ws: SimplexWorkspace::new(),
            policy,
            dirty: DirtyState::Clean,
        })
    }

    /// Forks this session in O(1) matrix cost by sharing `Arc<SharedLpCore>` and cloning only
    /// lightweight mutable state and edge weights.
    #[must_use]
    pub fn fork(&self) -> Self {
        Self {
            core: Arc::clone(&self.core),
            active_core: Arc::clone(&self.active_core),
            active_lp: Arc::clone(&self.active_lp),
            deltas: self.deltas.clone(),
            materialized_cuts: self.materialized_cuts.clone(),
            state: self.state.clone(),
            dual_weights: self.dual_weights.clone(),
            primal_weights: self.primal_weights.clone(),
            ws: SimplexWorkspace::new(),
            policy: self.policy,
            dirty: self.dirty,
        }
    }

    /// Immutable base LP model.
    #[must_use]
    pub fn model(&self) -> &Model {
        self.core.model()
    }

    /// Solver policy backing this session.
    #[must_use]
    pub const fn policy(&self) -> &Policy {
        &self.policy
    }

    /// Number of currently active appended cut rows.
    #[must_use]
    pub const fn active_cut_count(&self) -> usize {
        self.deltas.cuts.active_count()
    }

    /// Captures a reversible backtrack mark for bound tightenings.
    #[must_use]
    pub const fn mark(&self) -> TrailMark {
        self.deltas.bounds.mark()
    }

    /// Reverts all bound tightenings recorded after `mark`.
    pub fn undo(&mut self, mark: TrailMark) {
        if self.deltas.bounds.mark() != mark {
            self.deltas.bounds.undo(mark);
            self.dirty.mark_rescale();
        }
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
        let base = self
            .core
            .model()
            .var_bounds(col)
            .ok_or(Error::DimensionMismatch)?;
        let changed = self
            .deltas
            .bounds
            .tighten(structural_col(col), side, bound, base)?;
        if changed {
            self.dirty.mark_rescale();
        }
        Ok(changed)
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
        let base = self
            .core
            .model()
            .row_bounds(row)
            .ok_or(Error::DimensionMismatch)?;
        let col = logical_col(self.core.model().var_count(), row)?;
        let changed = self.deltas.bounds.tighten(col, side, bound, base)?;
        if changed {
            self.dirty.mark_rescale();
        }
        Ok(changed)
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
        let id = self.deltas.cuts.add_row(bounds, entries)?;
        self.dirty.mark_cuts_dirty();
        Ok(id)
    }

    /// Deactivates cut row `id`, returning `Ok(true)` if it transitioned to inactive.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] if `id` does not exist.
    pub fn deactivate_row(&mut self, id: CutId) -> Result<bool, Error> {
        let changed = self.deltas.cuts.deactivate_row(id)?;
        if changed {
            self.dirty.mark_cuts_dirty();
        }
        Ok(changed)
    }

    /// Compacts inactive cut rows and returns the `(old_id, new_id)` remap for survivors.
    pub fn compact_rows(&mut self) -> Vec<(CutId, CutId)> {
        let remap = self.deltas.cuts.compact();
        for slot in &mut self.materialized_cuts {
            if let Some(id) = *slot {
                *slot = remap
                    .binary_search_by_key(&id, |&(old, _)| old)
                    .ok()
                    .and_then(|idx| remap.get(idx))
                    .map(|&(_, next)| next);
            }
        }
        remap
    }

    /// Captures a cloneable snapshot of the active basis partition.
    #[must_use]
    pub fn basis_snapshot(&self) -> BasisSnapshot {
        self.state.basis.snapshot()
    }

    /// Restores `snapshot` into the session basis atomically, invalidating cached LU factors.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] if `snapshot` does not match the active dimensions.
    pub fn restore_basis(&mut self, snapshot: &BasisSnapshot) -> Result<(), Error> {
        self.ensure_materialized()?;
        let model = self.active_core.model();
        if snapshot.row_count() != model.row_count()
            || snapshot.col_status().len() != model.col_count()
        {
            return Err(Error::DimensionMismatch);
        }
        let mut partition = crate::basis::Partition::from_snapshot(snapshot)?;
        overlay::sanitize_partition(&mut partition, &self.active_lp)?;
        let mut next_iterate = self.state.iterate.clone();
        next_iterate.sync_all_nonbasic(&self.active_lp, &partition)?;
        self.state.basis = crate::basis::Basis::from_partition(partition, &self.policy);
        self.state.iterate = next_iterate;
        Ok(())
    }

    /// Read-only view of the active basis, partition statuses, tableau rows, and iterates.
    #[must_use]
    pub fn tableau_view(&self) -> TableauView<'_> {
        TableauView {
            core: &self.active_core,
            lp: &self.active_lp,
            state: &self.state,
            policy: &self.policy,
        }
    }

    /// Executes a single-pass warm dual simplex probe (no concurrency, no recovery ladder),
    /// always restoring the pre-probe basis factor, iterate, and weights before returning.
    /// # Errors
    /// Propagates non-recoverable structural errors.
    pub fn probe_dual(&mut self, control: &mut RunControl<'_>) -> Result<LpOutcome, Error> {
        self.ensure_materialized()?;
        let saved_basis = self.state.basis.clone();
        let checkpoint = ProbeCheckpoint {
            partition: saved_basis.snapshot(),
            iterate: self.state.iterate.clone(),
            dual_weights: self.dual_weights.clone(),
            trail: self.deltas.bounds.mark(),
        };
        let outcome = self.run_probe_dual_inner(control);
        self.restore_probe_checkpoint(saved_basis, checkpoint);
        outcome
    }

    fn run_probe_dual_inner(&mut self, control: &mut RunControl<'_>) -> Result<LpOutcome, Error> {
        let ext_bounds = self.active_bounds_overlay()?;
        let view = WorkingView::from_parts(
            self.active_core.model(),
            ext_bounds.as_ref(),
            self.deltas.obj_override.as_ref().map(IndexVec::as_slice),
        );
        let ctx = SolveContext::new(&self.active_lp, view, &self.policy)
            .with_cost_exp(self.active_core.scaling().cost_exp());
        let phase = crate::simplex::solve_dual(
            ctx,
            &mut self.state,
            &mut self.dual_weights,
            &mut self.ws,
            control,
        )?;
        match certify_phase_outcome(
            view,
            self.active_core.scaling(),
            &self.state,
            phase,
            control,
        )? {
            CertResolution::Done(out) => Ok(out),
            CertResolution::DualInfeasibleUncertified => Ok(LpOutcome::DualInfeasible),
            CertResolution::OptimalCertFailed => match control.stop_reason() {
                Some(kind) => Ok(LpOutcome::Stopped {
                    kind,
                    dual_bound: None,
                    primal: certify::unscale_primal_vec(
                        view,
                        self.active_core.scaling(),
                        &self.state,
                    ),
                }),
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
        let model = self.active_core.model();
        LpProfile {
            rows: model.row_count(),
            cols: model.var_count(),
            nnz: model.nnz(),
            warm_primal_feasible: self.warm_primal_hint(),
            has_cuts: self.deltas.cuts.active_count() > 0,
        }
    }

    pub(super) fn solve_unpresolved(
        &mut self,
        exec: &Execution,
        control: &mut RunControl<'_>,
    ) -> Result<LpOutcome, Error> {
        self.ensure_materialized()?;
        match dispatch::plan(self.profile(), &self.policy, exec.workers()) {
            SolvePlan::Single(engine) => self.solve_single(engine, control),
            SolvePlan::Barrier => barrier_run::solve_with_barrier(self, control),
            SolvePlan::Concurrent => concurrent::solve_concurrent(self, exec, control),
        }
    }

    fn solve_single(
        &mut self,
        engine: SimplexEngine,
        control: &mut RunControl<'_>,
    ) -> Result<LpOutcome, Error> {
        let ext_bounds = self.active_bounds_overlay()?;
        let view = WorkingView::from_parts(
            self.active_core.model(),
            ext_bounds.as_ref(),
            self.deltas.obj_override.as_ref().map(IndexVec::as_slice),
        );
        let ctx = SolveContext::new(&self.active_lp, view, &self.policy)
            .with_cost_exp(self.active_core.scaling().cost_exp());
        let mut warm = WarmState {
            state: &mut self.state,
            dual_weights: &mut self.dual_weights,
            primal_weights: &mut self.primal_weights,
        };
        let phase = run_engine(engine, ctx, &mut warm, &mut self.ws, control)?;
        match certify_phase_outcome(view, self.active_core.scaling(), warm.state, phase, control)? {
            CertResolution::Done(outcome) => Ok(outcome),
            CertResolution::ExactOverflow => Err(Error::ExactOverflow),
            CertResolution::OptimalCertFailed => recover_warm(
                ctx,
                self.active_core.scaling(),
                RecoveryStart {
                    engine,
                    trigger: RecoveryTrigger::OptimalCertFailed,
                },
                &mut warm,
                &mut self.ws,
                control,
            ),
            CertResolution::DualInfeasibleUncertified => recover_warm(
                ctx,
                self.active_core.scaling(),
                RecoveryStart {
                    engine,
                    trigger: RecoveryTrigger::DualInfeasibleUncertified,
                },
                &mut warm,
                &mut self.ws,
                control,
            ),
            CertResolution::Breakdown(stage) => recover_warm(
                ctx,
                self.active_core.scaling(),
                RecoveryStart {
                    engine,
                    trigger: RecoveryTrigger::Breakdown(stage),
                },
                &mut warm,
                &mut self.ws,
                control,
            ),
        }
    }

    fn restore_probe_checkpoint(
        &mut self,
        saved_basis: crate::basis::Basis,
        checkpoint: ProbeCheckpoint,
    ) {
        self.state.basis = saved_basis;
        self.state.iterate = checkpoint.iterate;
        self.dual_weights = checkpoint.dual_weights;
        self.undo(checkpoint.trail);
    }

    fn warm_primal_hint(&self) -> Option<bool> {
        if !self.state.basis.has_factor() {
            return None;
        }
        let bounds = self.active_lp.bounds().as_slice();
        let primal = self.state.iterate.primal.as_slice();
        if bounds.len() != primal.len() {
            return None;
        }
        let tol = self.policy.primal_tol();
        for (&range, &x) in bounds.iter().zip(primal) {
            if !x.is_finite() {
                return Some(false);
            }
            if range.is_lower_finite() && (range.lower() - x).total_cmp(&tol).is_gt() {
                return Some(false);
            }
            if range.is_upper_finite() && (x - range.upper()).total_cmp(&tol).is_gt() {
                return Some(false);
            }
        }
        Some(true)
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
    if matches!(policy.presolve(), crate::types::PresolveMode::Standard)
        && let Some(outcome) = presolve_run::solve_with_presolve(model, policy, exec, control)?
    {
        return Ok(outcome);
    }
    let mut session = Session::new(model.clone(), *policy)?;
    session.solve_unpresolved(exec, control)
}
