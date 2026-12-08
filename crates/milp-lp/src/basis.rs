//! Opaque basis snapshots, basis status enums, pricing weight retention policies, and crossover
//! selector snapshots.
//!
//! Encapsulates dual simplex basis and crossover state behind [`Send`] + [`Sync`] opaque types so
//! callers can save, transfer, and warm-start bases across search nodes and lexicographic levels
//! without exposing any underlying simplex engine types.

use std::sync::Arc;

use thiserror::Error;

use milp_core::invariant as core_invariant;
use milp_simplex::engine::{basis as simplex_basis, crossover};
use milp_simplex::model::{column as simplex_column, row as simplex_row};

/// Partition status of a structural variable or constraint logical in a simplex basis.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VarBasisStatus {
    /// Variable is basic in the current basis matrix.
    Basic,
    /// Variable is nonbasic at its lower bound.
    Lower,
    /// Variable is nonbasic at its upper bound.
    Upper,
}

impl VarBasisStatus {
    pub(crate) const fn from_simplex(status: simplex_basis::Status) -> Self {
        match status {
            simplex_basis::Status::Basic => Self::Basic,
            simplex_basis::Status::Lower => Self::Lower,
            simplex_basis::Status::Upper => Self::Upper,
        }
    }

    #[cfg(test)]
    pub(crate) const fn to_simplex(self) -> simplex_basis::Status {
        match self {
            Self::Basic => simplex_basis::Status::Basic,
            Self::Lower => simplex_basis::Status::Lower,
            Self::Upper => simplex_basis::Status::Upper,
        }
    }
}

/// Policy controlling whether dual steepest-edge pricing weights are retained in a
/// [`BasisSnapshot`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WeightRetention {
    /// Retain estimated steepest-edge weights alongside 2-bit basis statuses.
    Keep,
    /// Store 2-bit basis statuses only and discard pricing weights.
    Discard,
}

impl WeightRetention {
    pub(crate) const fn to_simplex(self) -> simplex_basis::Weights {
        match self {
            Self::Keep => simplex_basis::Weights::Keep,
            Self::Discard => simplex_basis::Weights::Drop,
        }
    }
}

/// Opaque, compact, thread-safe snapshot of a simplex basis and optional pricing weights.
///
/// Can be captured from [`crate::solver::LpSolver`] or [`crate::node::NodeLp`] and restored to
/// warm-start the same model or an extension with appended cutting planes.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct BasisSnapshot {
    inner: Arc<simplex_basis::Snapshot>,
}

impl BasisSnapshot {
    /// Returns `(statuses_count, weights_count)` stored inside this snapshot.
    #[must_use]
    pub fn footprint(&self) -> (u32, u32) {
        self.inner.footprint()
    }

    pub(crate) fn col_status(&self, id: simplex_column::Id) -> Option<VarBasisStatus> {
        self.inner.status(id).map(VarBasisStatus::from_simplex)
    }

    pub(crate) fn row_status(&self, id: simplex_row::Id) -> Option<VarBasisStatus> {
        self.inner.row_status(id).map(VarBasisStatus::from_simplex)
    }

    /// Returns `true` if `self` and `other` share the same underlying snapshot allocation.
    #[must_use]
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    pub(crate) fn from_simplex(snapshot: simplex_basis::Snapshot) -> Self {
        Self {
            inner: Arc::new(snapshot),
        }
    }

    pub(crate) fn as_simplex(&self) -> &simplex_basis::Snapshot {
        &self.inner
    }
}

pub(crate) trait AdaptColumnDefaults {
    fn col_is_fixed(&self, col_slot: usize) -> bool;
    fn nonbasic_col(&self, col_slot: usize) -> simplex_basis::Status;
    fn nonbasic_row(&self, row_slot: usize) -> simplex_basis::Status;
}

pub(crate) fn build_adapted_statuses(
    snapshot: &BasisSnapshot,
    ncols: usize,
    nrows: usize,
    defaults: &impl AdaptColumnDefaults,
) -> Result<Vec<simplex_basis::Status>, BasisError> {
    if usize::try_from(snapshot.as_simplex().columns()).ok() != Some(ncols) {
        return Err(BasisError::Foreign);
    }
    let total = ncols.checked_add(nrows).ok_or_else(|| {
        BasisError::Invariant(core_invariant::Error::new(&"milp_lp::basis::adapt_total"))
    })?;
    let mut statuses = Vec::with_capacity(total);
    statuses.resize(ncols, simplex_basis::Status::Lower);
    statuses.resize(total, simplex_basis::Status::Basic);

    for slot in 0..ncols {
        let Some(eng_col_u32) = u32::try_from(slot).ok() else {
            break;
        };
        if let Some(entry) = statuses.get_mut(slot) {
            *entry = snapshot
                .as_simplex()
                .column_status_at(eng_col_u32)
                .unwrap_or_else(|| defaults.nonbasic_col(slot));
        }
    }

    let copy_rows = nrows.min(usize::try_from(snapshot.as_simplex().base_rows()).unwrap_or(nrows));
    for r_slot in 0..copy_rows {
        let Some(eng_row_u32) = u32::try_from(r_slot).ok() else {
            break;
        };
        if let Some(status) = snapshot.as_simplex().row_status_at(eng_row_u32)
            && let Some(idx) = ncols.checked_add(r_slot)
            && let Some(entry) = statuses.get_mut(idx)
        {
            *entry = status;
        }
    }

    let basic_count = statuses
        .iter()
        .filter(|&&status| status == simplex_basis::Status::Basic)
        .count();

    if basic_count > nrows {
        let mut excess = basic_count.saturating_sub(nrows);
        for slot in 0..ncols {
            if excess == 0 {
                break;
            }
            if defaults.col_is_fixed(slot)
                && let Some(entry) = statuses.get_mut(slot)
                && *entry == simplex_basis::Status::Basic
            {
                *entry = defaults.nonbasic_col(slot);
                excess = excess.saturating_sub(1);
            }
        }
        for slot in 0..ncols {
            if excess == 0 {
                break;
            }
            if let Some(entry) = statuses.get_mut(slot)
                && *entry == simplex_basis::Status::Basic
            {
                *entry = defaults.nonbasic_col(slot);
                excess = excess.saturating_sub(1);
            }
        }
        for r_slot in 0..nrows {
            if excess == 0 {
                break;
            }
            if let Some(idx) = ncols.checked_add(r_slot)
                && let Some(entry) = statuses.get_mut(idx)
                && *entry == simplex_basis::Status::Basic
            {
                *entry = defaults.nonbasic_row(r_slot);
                excess = excess.saturating_sub(1);
            }
        }
    } else if basic_count < nrows {
        let mut deficit = nrows.saturating_sub(basic_count);
        for entry in statuses.iter_mut().skip(ncols) {
            if deficit == 0 {
                break;
            }
            if *entry != simplex_basis::Status::Basic {
                *entry = simplex_basis::Status::Basic;
                deficit = deficit.saturating_sub(1);
            }
        }
        for entry in statuses.iter_mut().take(ncols) {
            if deficit == 0 {
                break;
            }
            if *entry != simplex_basis::Status::Basic {
                *entry = simplex_basis::Status::Basic;
                deficit = deficit.saturating_sub(1);
            }
        }
    }

    Ok(statuses)
}

/// Opaque, copyable, thread-safe snapshot of adaptive simplex crossover selectors.
///
/// Preserves learned factor traversal routes, pricing regime, and ratio-test selectors across
/// lexicographic objective levels or engine rebuilds.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrossoverSnapshot {
    inner: crossover::EngineSnapshot,
}

impl CrossoverSnapshot {
    pub(crate) const fn from_simplex(snapshot: crossover::EngineSnapshot) -> Self {
        Self { inner: snapshot }
    }

    pub(crate) const fn as_simplex(&self) -> &crossover::EngineSnapshot {
        &self.inner
    }
}

/// Errors returned when validating or loading a [`BasisSnapshot`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum BasisError {
    /// Snapshot came from an unrelated model or a branch with incompatible appended rows.
    #[error("basis snapshot belongs to an unrelated model or conflicting row set")]
    Foreign,
    /// Snapshot contains more rows than the target solver currently has.
    #[error("basis snapshot covers {snapshot} rows, more than solver's {engine}")]
    TooManyRows {
        /// Row count stored in the snapshot.
        snapshot: u32,
        /// Row count currently active in the solver.
        engine: u32,
    },
    /// Supplied status count did not equal `columns + rows`.
    #[error("{given} statuses supplied for a model with {model} variables")]
    StatusLengthMismatch {
        /// Number of statuses provided.
        given: u64,
        /// Expected number of variables (`columns + rows`).
        model: u64,
    },
    /// Number of basic statuses did not equal the model's row count.
    #[error("{basic} basic statuses supplied for a model with {rows} rows")]
    BasicCountMismatch {
        /// Number of basic statuses provided.
        basic: u64,
        /// Required basic count (`rows`).
        rows: u32,
    },
    /// Supplied weight slice length did not equal the model's row count.
    #[error("{given} weights supplied for a model with {rows} rows")]
    WeightLengthMismatch {
        /// Number of weights provided.
        given: u64,
        /// Required weight count (`rows`).
        rows: u32,
    },
    /// A supplied pricing weight was non-finite or out of range.
    #[error("pricing weight at index {index} is out of valid range")]
    InvalidWeight {
        /// Zero-based index of the invalid weight.
        index: u64,
    },
    /// An internal solver invariant failed while restoring the basis.
    #[error(transparent)]
    Invariant(#[from] core_invariant::Error),
}

impl BasisError {
    pub(crate) fn from_simplex(err: simplex_basis::Error) -> Self {
        match err {
            simplex_basis::Error::Foreign => Self::Foreign,
            simplex_basis::Error::Rows { snapshot, engine } => {
                Self::TooManyRows { snapshot, engine }
            }
            simplex_basis::Error::Statuses { given, model } => {
                Self::StatusLengthMismatch { given, model }
            }
            simplex_basis::Error::Basics { basic, rows } => {
                Self::BasicCountMismatch { basic, rows }
            }
            simplex_basis::Error::Weights { given, rows } => {
                Self::WeightLengthMismatch { given, rows }
            }
            simplex_basis::Error::Weight { at } => Self::InvalidWeight { index: at },
            simplex_basis::Error::Invariant(_) => {
                Self::Invariant(core_invariant::Error::new(&"milp_lp::basis::load"))
            }
            _ => Self::Invariant(core_invariant::Error::new(&"milp_lp::basis::unknown")),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::basis;

    const fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn basis_types_are_send_and_sync_and_round_trip() {
        assert_send_sync::<basis::BasisSnapshot>();
        assert_send_sync::<basis::CrossoverSnapshot>();
        assert_send_sync::<basis::VarBasisStatus>();
        assert_send_sync::<basis::WeightRetention>();
        assert_send_sync::<basis::BasisError>();

        for status in [
            basis::VarBasisStatus::Basic,
            basis::VarBasisStatus::Lower,
            basis::VarBasisStatus::Upper,
        ] {
            assert_eq!(
                basis::VarBasisStatus::from_simplex(status.to_simplex()),
                status
            );
        }
    }
}
