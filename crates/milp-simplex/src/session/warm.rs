//! Encapsulated warm-start simplex state enforcing synchronized status sanitization and
//! edge-weight invalidation across every basis/bound transition.

use super::dispatch::SimplexEngine;
use crate::basis::{
    Basis, BasisSnapshot, CrashMode, FactorPrecision, Partition, build_crash_basis_metered,
};
use crate::lp::{ScaledLp, Scaling, WorkingView};
use crate::simplex::{
    EdgeWeightEngine, EngineState, Iterate, PhaseOutcome, SimplexWorkspace, SolveContext,
    solve_dual, solve_primal,
};
use crate::types::{Col, Error, Policy, Position, RunControl};

/// Single-owner warm-start engine bundle hiding `EngineState` and both edge-weight engines so
/// basis/bound transitions can never leave stale nonbasic statuses or stale edge weights behind.
#[derive(Clone, Debug)]
pub(super) struct WarmEngine {
    engine: EngineState,
    dual_weights: EdgeWeightEngine<Position>,
    primal_weights: EdgeWeightEngine<Col>,
    cold_basis: bool,
}

impl WarmEngine {
    /// Initializes an all-logical warm state for `view` under `policy`.
    pub(super) fn logical(view: WorkingView<'_>, policy: &Policy) -> Result<Self, Error> {
        let model = view.model();
        let engine = EngineState::logical(view, policy)?;
        let (dual_weights, primal_weights) =
            fresh_weights(model.row_count(), model.col_count(), policy)?;
        Ok(Self {
            engine,
            dual_weights,
            primal_weights,
            cold_basis: true,
        })
    }

    /// Wraps `basis` with freshly zeroed iterate and fresh uninitialized edge weights.
    pub(super) fn from_basis(basis: Basis, policy: &Policy) -> Result<Self, Error> {
        let rows = basis.partition().row_count();
        let cols = basis.partition().col_count();
        let engine = EngineState::from_basis(basis)?;
        let (dual_weights, primal_weights) = fresh_weights(rows, cols, policy)?;
        Ok(Self {
            engine,
            dual_weights,
            primal_weights,
            cold_basis: false,
        })
    }

    /// Builds and installs a deterministic crash basis once on cold logical simplex starts.
    pub(super) fn maybe_apply_crash(
        &mut self,
        engine: SimplexEngine,
        lp: &ScaledLp,
        policy: &Policy,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        if !self.cold_basis {
            return Ok(());
        }
        self.cold_basis = false;
        let mode = match engine {
            SimplexEngine::Dual => CrashMode::Dual,
            SimplexEngine::Primal => CrashMode::Primal,
        };
        let partition = build_crash_basis_metered(lp, mode, control)?;
        self.engine.basis = Basis::from_partition(partition, policy);
        self.invalidate_weights();
        Ok(())
    }

    /// Read-only access to the underlying basis and scaled iterate.
    pub(super) const fn engine(&self) -> &EngineState {
        &self.engine
    }

    /// Read-only access to the active basis and LU factorization.
    pub(super) const fn basis(&self) -> &Basis {
        &self.engine.basis
    }

    /// Clones a lightweight snapshot of the active basis partition.
    pub(super) fn basis_snapshot(&self) -> BasisSnapshot {
        self.engine.basis.snapshot()
    }

    /// Read-only access to the scaled primal, dual, and reduced-cost iterate vectors.
    pub(super) const fn iterate(&self) -> &Iterate {
        &self.engine.iterate
    }

    /// Mutable access to the scaled iterate vectors (for scaling transformations).
    pub(super) const fn iterate_mut(&mut self) -> &mut Iterate {
        &mut self.engine.iterate
    }

    /// Read-only clone of dual weights for [`super::ProbeCheckpoint`].
    pub(super) fn clone_dual_weights(&self) -> EdgeWeightEngine<Position> {
        self.dual_weights.clone()
    }

    /// Restores a probe checkpoint (basis, iterate, and dual weights) atomically.
    pub(super) fn restore_probe(
        &mut self,
        basis: Basis,
        iterate: Iterate,
        dual_weights: EdgeWeightEngine<Position>,
    ) {
        self.engine.basis = basis;
        self.engine.iterate = iterate;
        self.dual_weights = dual_weights;
        self.cold_basis = false;
    }

    /// Sanitizes every nonbasic status in `self.engine.basis` against `lp`.
    pub(super) fn sync_bounds(&mut self, lp: &ScaledLp) -> Result<(), Error> {
        sanitize_basis_statuses(&mut self.engine.basis, lp)
    }

    /// Restores `snapshot`, sanitizes nonbasic statuses against `lp`, synchronizes nonbasic
    /// primal values, and unconditionally invalidates both edge-weight engines.
    pub(super) fn restore_basis(
        &mut self,
        lp: &ScaledLp,
        snapshot: &BasisSnapshot,
        policy: &Policy,
    ) -> Result<(), Error> {
        let mut partition = Partition::from_snapshot(snapshot)?;
        sanitize_partition(&mut partition, lp)?;
        let mut next_iterate = self.engine.iterate.clone();
        next_iterate.sync_all_nonbasic(lp, &partition)?;
        self.engine.basis = Basis::from_partition(partition, policy);
        self.engine.iterate = next_iterate;
        self.cold_basis = false;
        self.invalidate_weights();
        Ok(())
    }

    /// Rebuilds basis, iterate, and fresh weight engines after cut-row topology changes.
    pub(super) fn reset_from_partition(
        &mut self,
        partition: Partition,
        var_count: usize,
        new_rows: usize,
        policy: &Policy,
    ) -> Result<(), Error> {
        let new_cols = var_count.saturating_add(new_rows);
        self.engine.basis = Basis::from_partition(partition, policy);
        self.engine.iterate = Iterate::new(var_count, new_rows)?;
        let (dw, pw) = fresh_weights(new_rows, new_cols, policy)?;
        self.dual_weights = dw;
        self.primal_weights = pw;
        self.cold_basis = false;
        Ok(())
    }

    /// Installs a freshly produced engine state (e.g., from crossover) and unconditionally
    /// invalidates both edge-weight engines.
    pub(super) fn install_engine(&mut self, engine: EngineState) {
        self.engine = engine;
        self.cold_basis = false;
        self.invalidate_weights();
    }

    /// Replaces the entire warm engine state (used for cold alternate and concurrent winners).
    pub(super) fn replace_with(&mut self, other: Self) {
        *self = other;
    }

    /// Drops the cached LU factor and rebuilds the basis from its snapshot using `policy` while
    /// preserving the active [`FactorPrecision`].
    pub(super) fn reset_factor_with_policy(&mut self, policy: &Policy) -> Result<(), Error> {
        let snap = self.engine.basis.snapshot();
        let prev_precision = self.engine.basis.precision();
        let mut next_basis = Basis::from_partition(Partition::from_snapshot(&snap)?, policy);
        next_basis.set_precision(prev_precision);
        self.engine.basis = next_basis;
        Ok(())
    }

    /// Configures the factorization precision tier on the active basis.
    pub(super) fn set_precision(&mut self, precision: FactorPrecision) {
        self.engine.basis.set_precision(precision);
    }

    /// Installs a polished warm engine back into scaled space, sanitizing statuses and
    /// invalidating/transferring edge weights consistently.
    pub(super) fn install_polished(
        &mut self,
        polished: Self,
        scaling: &Scaling,
        ctx: SolveContext<'_>,
        ws: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        if scaling.limit() == 0 {
            *self = polished;
            return Ok(());
        }
        let model = ctx.view.model();
        let polished_snap = polished.engine.basis.snapshot();
        self.engine.basis.restore_snapshot(&polished_snap)?;
        sanitize_basis_statuses(&mut self.engine.basis, ctx.lp)?;
        self.invalidate_weights();
        polished.engine.iterate.rescale_into(
            scaling,
            model.var_count(),
            model.row_count(),
            true,
            &mut self.engine.iterate,
        )?;
        if !control.is_stopped()
            && let Err(err @ Error::Invariant(_)) = self
                .engine
                .basis
                .refactorize_with(ctx.lp, ctx.policy, &mut ws.lu, control)
        {
            return Err(err);
        }
        Ok(())
    }

    /// Marks both dual and primal edge-weight engines uninitialized.
    pub(super) const fn invalidate_weights(&mut self) {
        self.dual_weights.invalidate();
        self.primal_weights.invalidate();
    }

    /// Runs dual simplex preserving warm dual edge weights.
    pub(super) fn run_dual(
        &mut self,
        ctx: SolveContext<'_>,
        ws: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<PhaseOutcome, Error> {
        solve_dual(ctx, &mut self.engine, &mut self.dual_weights, ws, control)
    }

    /// Runs primal simplex preserving warm primal edge weights.
    pub(super) fn run_primal(
        &mut self,
        ctx: SolveContext<'_>,
        ws: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<PhaseOutcome, Error> {
        solve_primal(ctx, &mut self.engine, &mut self.primal_weights, ws, control)
    }

    /// Lightweight primal-feasibility hint for engine dispatch when a factor is already loaded.
    pub(super) fn warm_primal_hint(&self, lp: &ScaledLp, primal_tol: f64) -> Option<bool> {
        if !self.engine.basis.has_factor() {
            return None;
        }
        let bounds = lp.bounds().as_slice();
        let primal = self.engine.iterate.primal.as_slice();
        if bounds.len() != primal.len() {
            return None;
        }
        for (&range, &x) in bounds.iter().zip(primal) {
            if !x.is_finite() {
                return Some(false);
            }
            if range.is_lower_finite() && (range.lower() - x).total_cmp(&primal_tol).is_gt() {
                return Some(false);
            }
            if range.is_upper_finite() && (x - range.upper()).total_cmp(&primal_tol).is_gt() {
                return Some(false);
            }
        }
        Some(true)
    }
}

fn fresh_weights(
    row_count: usize,
    col_count: usize,
    policy: &Policy,
) -> Result<(EdgeWeightEngine<Position>, EdgeWeightEngine<Col>), Error> {
    let col_u32 = crate::types::checked_u32(col_count, milp_core::index::TableKind::Columns)?;
    let floor = policy.min_edge_weight_checked();
    Ok((
        EdgeWeightEngine::new(policy.pricing(), row_count, col_u32, floor)?,
        EdgeWeightEngine::new(policy.pricing(), col_count, col_u32, floor)?,
    ))
}

pub(super) fn sanitize_partition(partition: &mut Partition, lp: &ScaledLp) -> Result<(), Error> {
    for (idx, &range) in lp.bounds().as_slice().iter().enumerate() {
        let col = Col::new(crate::types::checked_u32(
            idx,
            milp_core::index::TableKind::Columns,
        )?);
        if let Some(status) = partition.status(col)
            && status.is_nonbasic()
        {
            let next = status.sanitize_nonbasic(range);
            if next != status {
                partition.set_nonbasic_status(col, next)?;
            }
        }
    }
    Ok(())
}

fn sanitize_basis_statuses(basis: &mut Basis, lp: &ScaledLp) -> Result<(), Error> {
    for (idx, &range) in lp.bounds().as_slice().iter().enumerate() {
        let col = Col::new(crate::types::checked_u32(
            idx,
            milp_core::index::TableKind::Columns,
        )?);
        if let Some(status) = basis.partition().status(col)
            && status.is_nonbasic()
        {
            let next = status.sanitize_nonbasic(range);
            if next != status {
                basis.set_nonbasic_status(col, next)?;
            }
        }
    }
    Ok(())
}
