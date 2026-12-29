//! Encapsulated warm-start simplex state enforcing synchronized status sanitization and
//! edge-weight invalidation across every basis/bound transition.

use milp_core::clock::RunControl;
use milp_core::index::TableKind;

use super::dispatch::{SimplexEngine, StartHint};
use crate::basis::{
    Basis, BasisSnapshot, CrashMode, FactorPrecision, Partition, build_crash_basis_metered,
};
use crate::certify::CertInput;
use crate::error::Error;
use crate::lp::{Col, Position, ScaledLp, Scaling, WorkingView};
use crate::policy::Policy;
use crate::simplex::{
    DseSwitch, EdgeWeightEngine, EngineState, Iterate, PhaseOutcome, ScaleDir, SimplexWorkspace,
    SolveContext,
};

/// Reusable warm-start snapshot exchanged via [`std::mem::swap`] inside `ProbeScratch`
/// so heap capacities stay permanently warm and `cold_basis` is preserved across probes.
#[derive(Clone, Debug)]
pub(crate) struct WarmSnapshot {
    basis: Basis,
    iterate: Iterate,
    dual_weights: EdgeWeightEngine<Position, DseSwitch>,
    cold_basis: bool,
}

impl WarmSnapshot {
    /// Captures a clone of `warm` reusing all existing capacities in `self`.
    pub(crate) fn clone_from_warm(&mut self, warm: &WarmEngine) {
        self.basis.clone_from(&warm.engine.basis);
        self.iterate.clone_from(&warm.engine.iterate);
        self.dual_weights.clone_from(&warm.dual_weights);
        self.cold_basis = warm.cold_basis;
    }

    /// Whether the captured warm engine was still on an un-crashed cold logical basis.
    #[cfg(test)]
    pub(crate) const fn cold_basis(&self) -> bool {
        self.cold_basis
    }

    /// Whether the captured basis currently holds a materialized LU factor.
    #[cfg(test)]
    pub(crate) const fn has_factor(&self) -> bool {
        self.basis.has_factor()
    }
}

/// Single-owner warm-start engine bundle hiding `EngineState` and both edge-weight engines so
/// basis/bound transitions can never leave stale nonbasic statuses or stale edge weights behind.
#[derive(Clone, Debug)]
pub(crate) struct WarmEngine {
    engine: EngineState,
    dual_weights: EdgeWeightEngine<Position, DseSwitch>,
    primal_weights: EdgeWeightEngine<Col>,
    cold_basis: bool,
}

impl WarmEngine {
    /// Initializes an all-logical warm state for `view` under `policy`.
    pub(crate) fn logical(view: WorkingView<'_>, policy: &Policy) -> Result<Self, Error> {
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
        self.engine.basis = Basis::from_partition(partition);
        self.invalidate_weights();
        Ok(())
    }

    /// Returns whether this engine is still on an un-crashed cold logical basis.
    #[cfg(test)]
    pub(crate) const fn is_cold_basis(&self) -> bool {
        self.cold_basis
    }

    /// Read-only access to dual edge weights for unit tests.
    #[cfg(test)]
    pub(crate) const fn dual_weights(&self) -> &EdgeWeightEngine<Position, DseSwitch> {
        &self.dual_weights
    }

    /// Read-only access to the underlying basis and scaled iterate.
    pub(crate) const fn engine(&self) -> &EngineState {
        &self.engine
    }

    /// Borrows the certification input view (partition, scaled primal, scaled dual).
    #[must_use]
    pub(crate) const fn cert_input(&self) -> CertInput<'_> {
        CertInput {
            partition: self.engine.basis.partition(),
            primal: self.engine.iterate.primal(),
            dual: self.engine.iterate.dual(),
        }
    }

    /// Read-only access to the active basis and LU factorization.
    pub(crate) const fn basis(&self) -> &Basis {
        &self.engine.basis
    }

    /// Clones a lightweight snapshot of the active basis partition.
    pub(crate) fn basis_snapshot(&self) -> BasisSnapshot {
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

    /// Allocates a [`WarmSnapshot`] capturing this engine's basis, iterate, dual weights, and
    /// `cold_basis` flag.
    pub(crate) fn snapshot_warm(&self) -> WarmSnapshot {
        WarmSnapshot {
            basis: self.engine.basis.clone(),
            iterate: self.engine.iterate.clone(),
            dual_weights: self.dual_weights.clone(),
            cold_basis: self.cold_basis,
        }
    }

    /// Exchanges active basis, iterate, dual weights, and `cold_basis` flag with `snap` via
    /// [`std::mem::swap`] so all heap allocations remain permanently warm.
    pub(crate) fn swap_snapshot(&mut self, snap: &mut WarmSnapshot) {
        std::mem::swap(&mut self.engine.basis, &mut snap.basis);
        std::mem::swap(&mut self.engine.iterate, &mut snap.iterate);
        std::mem::swap(&mut self.dual_weights, &mut snap.dual_weights);
        std::mem::swap(&mut self.cold_basis, &mut snap.cold_basis);
    }

    /// Sanitizes a single nonbasic column's status against `lp` in `O(1)`.
    pub(crate) fn sanitize_col(&mut self, col: Col, lp: &ScaledLp) -> Result<(), Error> {
        let range = lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;
        self.engine.basis.sanitize_col_status(col, range)
    }

    /// Sanitizes every nonbasic status in `self.engine.basis` against `lp`.
    pub(crate) fn sync_bounds(&mut self, lp: &ScaledLp) -> Result<(), Error> {
        self.engine.basis.sanitize_nonbasic_statuses(lp)
    }

    /// Restores `snapshot`, sanitizes nonbasic statuses against `lp`, synchronizes nonbasic
    /// primal values, and unconditionally invalidates both edge-weight engines.
    pub(crate) fn restore_basis(
        &mut self,
        lp: &ScaledLp,
        snapshot: &BasisSnapshot,
    ) -> Result<(), Error> {
        let mut partition = Partition::from_snapshot(snapshot);
        partition.sanitize_nonbasic_statuses(lp)?;
        let mut next_iterate = self.engine.iterate.clone();
        next_iterate.sync_all_nonbasic(lp, &partition)?;
        self.engine.basis = Basis::from_partition(partition);
        self.engine.iterate = next_iterate;
        self.cold_basis = false;
        self.invalidate_weights();
        Ok(())
    }

    /// Constructs a fresh warm engine for `partition` after cut-row topology changes without
    /// mutating any existing state until the caller commits the atomic swap.
    pub(crate) fn from_partition_migrated(
        partition: Partition,
        var_count: usize,
        new_rows: usize,
        policy: &Policy,
    ) -> Result<Self, Error> {
        let new_cols = var_count.saturating_add(new_rows);
        let basis = Basis::from_partition(partition);
        let iterate = Iterate::new(var_count, new_rows)?;
        let (dual_weights, primal_weights) = fresh_weights(new_rows, new_cols, policy)?;
        Ok(Self {
            engine: EngineState { basis, iterate },
            dual_weights,
            primal_weights,
            cold_basis: false,
        })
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

    /// Drops the cached LU factor and rebuilds the basis from its snapshot while preserving the
    /// active [`FactorPrecision`].
    pub(super) fn reset_factor(&mut self) {
        let snap = self.engine.basis.snapshot();
        let prev_precision = self.engine.basis.precision();
        let mut next_basis = Basis::from_partition(Partition::from_snapshot(&snap));
        next_basis.set_precision(prev_precision);
        self.engine.basis = next_basis;
    }

    /// Configures the factorization precision tier on the active basis.
    pub(super) fn set_precision(&mut self, precision: FactorPrecision) {
        self.engine.basis.set_precision(precision);
    }

    /// Installs a polished warm engine back into scaled space, sanitizing statuses and
    /// invalidating/transferring edge weights consistently.
    ///
    /// Propagates every non-recoverable error (`Invariant`, `Capacity`, `DimensionMismatch`,
    /// `Invalid*`, `ExactOverflow`) from `refactorize_with`; only leaves the basis unfactored on
    /// `SingularBasis`, `NumericalFailure`, or `LimitReached`.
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
        self.engine.basis.restore_snapshot(&polished_snap);
        self.engine.basis.sanitize_nonbasic_statuses(ctx.lp)?;
        self.invalidate_weights();
        polished.engine.iterate.rescale_into(
            scaling,
            model.var_count(),
            model.row_count(),
            ScaleDir::ToScaled,
            &mut self.engine.iterate,
        )?;
        if !control.is_stopped() {
            match self
                .engine
                .basis
                .refactorize_with(ctx.lp, ctx.policy, &mut ws.lu, control)
            {
                Ok(())
                | Err(
                    Error::SingularBasis | Error::NumericalFailure { .. } | Error::LimitReached(_),
                ) => {}
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }

    /// Marks both dual and primal edge-weight engines uninitialized.
    pub(crate) const fn invalidate_weights(&mut self) {
        self.dual_weights.invalidate();
        self.primal_weights.invalidate();
    }

    /// Runs dual simplex preserving warm dual edge weights.
    pub(crate) fn run_dual(
        &mut self,
        ctx: SolveContext<'_>,
        ws: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<PhaseOutcome, Error> {
        self.engine
            .solve_dual(ctx, &mut self.dual_weights, ws, control)
    }

    /// Runs primal simplex preserving warm primal edge weights.
    pub(super) fn run_primal(
        &mut self,
        ctx: SolveContext<'_>,
        ws: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<PhaseOutcome, Error> {
        self.engine
            .solve_primal(ctx, &mut self.primal_weights, ws, control)
    }

    /// Dispatches to primal or dual simplex preserving warm edge weights.
    pub(super) fn run(
        &mut self,
        engine: SimplexEngine,
        ctx: SolveContext<'_>,
        ws: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<PhaseOutcome, Error> {
        match engine {
            SimplexEngine::Dual => self.run_dual(ctx, ws, control),
            SimplexEngine::Primal => self.run_primal(ctx, ws, control),
        }
    }

    /// Classifies warm-start state for engine dispatch:
    /// - un-crashed logical basis -> [`StartHint::Cold`],
    /// - unfactored restored or cut-migrated warm basis -> [`StartHint::WarmPrimalInfeasible`],
    /// - factored basis -> primal feasibility check against `primal_tol`.
    #[must_use]
    pub(crate) fn start_hint(&self, lp: &ScaledLp, primal_tol: f64) -> StartHint {
        if self.cold_basis {
            return StartHint::Cold;
        }
        if !self.engine.basis.has_factor() {
            return StartHint::WarmPrimalInfeasible;
        }
        let bounds = lp.bounds().as_slice();
        let primal = self.engine.iterate.primal().as_slice();
        if bounds.len() != primal.len() {
            return StartHint::WarmPrimalInfeasible;
        }
        for (&range, &x) in bounds.iter().zip(primal) {
            if !x.is_finite() {
                return StartHint::WarmPrimalInfeasible;
            }
            if range.is_lower_finite() && (range.lower() - x).total_cmp(&primal_tol).is_gt() {
                return StartHint::WarmPrimalInfeasible;
            }
            if range.is_upper_finite() && (x - range.upper()).total_cmp(&primal_tol).is_gt() {
                return StartHint::WarmPrimalInfeasible;
            }
        }
        StartHint::WarmPrimalFeasible
    }
}

fn fresh_weights(
    row_count: usize,
    col_count: usize,
    policy: &Policy,
) -> Result<(EdgeWeightEngine<Position, DseSwitch>, EdgeWeightEngine<Col>), Error> {
    let col_u32 = TableKind::Columns.check_u32(col_count)?;
    let floor =
        milp_core::units::PositiveFiniteF64::new(policy.min_edge_weight()).map_err(|_| {
            crate::error::Error::InvalidPolicy(crate::error::PolicyError::InvalidMinEdgeWeight)
        })?;
    Ok((
        EdgeWeightEngine::new(policy.pricing(), row_count, col_u32, floor)?,
        EdgeWeightEngine::new(policy.pricing(), col_count, col_u32, floor)?,
    ))
}
