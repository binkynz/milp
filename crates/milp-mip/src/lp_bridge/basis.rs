//! Compact simplex basis snapshots, crossover snapshots, and settled auxiliary
//! LP result carriers used for race-free basis synchronization.

use thiserror::Error;

use milp_core::problem;
use milp_exact::value;
use milp_simplex::bound;
use milp_simplex::model as simplex_model;
use milp_simplex::session::{self as simplex_session, basis as simplex_basis};

use crate::lp_bridge::direct;
use crate::policy;

/// Errors raised when capturing or restoring simplex basis state.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum BridgeBasisError {
    /// Underlying simplex session rejected the basis snapshot or crossover state.
    #[error("failed to apply basis snapshot onto simplex session: {error}")]
    RestoreFailed {
        /// Underlying basis validation error.
        #[from]
        error: simplex_basis::Error,
    },
}

/// Simplex partition status of a MIP column or constraint logical variable.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BasisStatus {
    /// Column or logical variable belongs to the active simplex basis.
    Basic,
    /// Nonbasic variable resting at its lower bound.
    Lower,
    /// Nonbasic variable resting at its upper bound.
    Upper,
}

impl BasisStatus {
    /// Returns `true` when this status indicates membership in the active basis.
    #[must_use]
    pub const fn is_basic(self) -> bool {
        matches!(self, Self::Basic)
    }

    pub(crate) const fn from_simplex(status: simplex_basis::Status) -> Self {
        match status {
            simplex_basis::Status::Basic => Self::Basic,
            simplex_basis::Status::Lower => Self::Lower,
            simplex_basis::Status::Upper => Self::Upper,
        }
    }
}

/// Opaque handle identifying a dynamic row appended to an [`crate::lp_bridge::session::LpSession`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DynamicRowId(simplex_model::row::Id);

impl DynamicRowId {
    /// Returns the raw zero-based simplex row slot index for deterministic ordering.
    #[must_use]
    pub fn raw_slot(self) -> u32 {
        self.0.get()
    }

    pub(crate) const fn from_simplex(id: simplex_model::row::Id) -> Self {
        Self(id)
    }
}

/// Compact basis partition and optional crossover pricing snapshot.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct BasisState {
    /// Dense 2-bit-per-variable basis partition and optional steepest-edge weights.
    pub snapshot: simplex_basis::Snapshot,
    /// Optional crossover perturbation snapshot matching the settled solve.
    pub crossover: Option<simplex_basis::crossover::CrossoverSnapshot>,
}

impl BasisState {
    /// Captures the current basis and crossover snapshot from `session`.
    #[must_use]
    pub fn capture(session: &simplex_session::Session, keep_weights: policy::Switch) -> Self {
        let weights = match keep_weights {
            policy::Switch::On => simplex_basis::Weights::Keep,
            policy::Switch::Off => simplex_basis::Weights::Drop,
        };

        Self {
            snapshot: session.basis(weights),
            crossover: Some(session.crossover_snapshot()),
        }
    }

    /// Restores the captured basis (and optional crossover snapshot) onto `session`.
    pub fn apply(&self, session: &mut simplex_session::Session) -> Result<(), BridgeBasisError> {
        session.load(&self.snapshot)?;
        if let Some(cross) = &self.crossover {
            session.restore_crossover(cross);
        }

        Ok(())
    }

    /// Returns basis column and row counts `(columns, rows)`.
    #[must_use]
    pub fn footprint(&self) -> (u32, u32) {
        self.snapshot.footprint()
    }

    /// Returns domain-owned [`BasisStatus`] for canonical MIP `col` in `lowered`.
    #[must_use]
    pub fn column_basis_status(
        &self,
        lowered: &direct::LoweredModel,
        col: problem::column::Id,
    ) -> Option<BasisStatus> {
        let sid = lowered.col_map.get(col.slot())?;

        self.snapshot.status(*sid).map(BasisStatus::from_simplex)
    }

    /// Returns domain-owned [`BasisStatus`] for canonical linear row `row_slot` in `lowered`.
    #[must_use]
    pub fn linear_row_basis_status(
        &self,
        lowered: &direct::LoweredModel,
        row_slot: usize,
    ) -> Option<BasisStatus> {
        let rid = (*lowered.linear_row_map.get(row_slot)?)?;

        self.snapshot.row_status(rid).map(BasisStatus::from_simplex)
    }

    /// Returns basis status of `col` in the snapshot, if present.
    #[must_use]
    pub fn column_status(&self, col: simplex_model::column::Id) -> Option<simplex_basis::Status> {
        self.snapshot.status(col)
    }

    /// Returns basis status of `row` in the snapshot, if present.
    #[must_use]
    pub fn row_status(&self, row: simplex_model::row::Id) -> Option<simplex_basis::Status> {
        self.snapshot.row_status(row)
    }

    pub(crate) const fn from_snapshot_only(snapshot: simplex_basis::Snapshot) -> Self {
        Self {
            snapshot,
            crossover: None,
        }
    }
}

/// Terminal dual outcome carried by a settled auxiliary LP solve.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub enum SettledOutcome {
    /// Auxiliary LP reached an exact primal/dual optimum.
    Optimal {
        /// Exact safe dual lower bound, when reconstructed.
        safe_bound: Option<bound::Safe>,
        /// Floating-point primal objective summary for steering comparisons.
        objective_approx: f64,
        /// Column primal values in canonical index order `(slot, value)`.
        primal_values: Vec<(u32, f64)>,
    },
    /// Auxiliary LP proved exact dual infeasibility via verified Farkas margin.
    Infeasible {
        /// Exact positive infeasibility margin.
        margin: value::Value,
    },
    /// Auxiliary LP proved an exact cutoff exceedence.
    Cutoff {
        /// Exact safe cutoff lower bound.
        bound: bound::Safe,
    },
}

/// Settled auxiliary LP outcome paired with its basis snapshot so primary
/// synchronization never drops a proved auxiliary LP settlement.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct AuxSettlement {
    /// Proven terminal outcome from the auxiliary relaxation solve.
    pub outcome: SettledOutcome,
    /// Captured basis state enabling warm synchronization on primary workers.
    pub basis: BasisState,
    /// Deterministic sub-ticks expended settling the auxiliary worker.
    pub work_sub_ticks: u64,
}

impl AuxSettlement {
    /// Creates an [`AuxSettlement`] binding a settled outcome and basis state.
    #[must_use]
    pub const fn new(outcome: SettledOutcome, basis: BasisState, work_sub_ticks: u64) -> Self {
        Self {
            outcome,
            basis,
            work_sub_ticks,
        }
    }

    /// Always returns `true`, confirming this settlement carries a definitive
    /// proven relaxation result (`Optimal`, `Infeasible`, or `Cutoff`).
    #[must_use]
    pub const fn is_settled(&self) -> bool {
        true
    }
}
