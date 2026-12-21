//! Grouped basis-cache, dynamic-cut, base-row-origin, and diagnostic state owned by
//! [`session::LpSession`].

use std::collections::BTreeMap;

use milp_simplex::{model as simplex_model, solve};

use crate::lp_bridge::{session, session_exact, verify};

/// Active dynamic cutting-plane storage paired with its simplex-row lookup index.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct DynamicCutTable {
    pub(super) cuts: Vec<session::DynamicCutRow>,
    pub(super) index: BTreeMap<simplex_model::row::Id, usize>,
}

/// Cached basis snapshots, monotonic basis/structure epochs, and pending presolve warm state.
#[derive(Default)]
pub(super) struct BasisCacheState {
    pub(super) loaded_basis: Option<session::LoadedBasisCache>,
    pub(super) held_basis: Option<session::LoadedBasisCache>,
    pub(super) basis_epoch: session::BasisEpoch,
    pub(super) structure_epoch: session::StructureEpoch,
    pub(super) held_basis_epoch: session::BasisEpoch,
    pub(super) presolve_warm_state: session::PresolveWarmState,
}

/// Tracks whether base linear rows match the lowered model (with a lazily built row-origin table
/// for Farkas ray lifting) or have been tightened since the last compaction.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) enum BaseRowOriginMode {
    /// Base rows are unmodified; the row-origin lookup table has not been built yet.
    #[default]
    UnrestrictedUnbuilt,
    /// Base rows are unmodified with a lazily populated row-origin lookup table.
    Unrestricted(Vec<Option<session::BaseRowOrigin>>),
    /// At least one base linear row was restricted, disabling Farkas ray lifting until compaction.
    Restricted,
}

impl BaseRowOriginMode {
    pub(super) const fn is_restricted(&self) -> bool {
        matches!(self, Self::Restricted)
    }

    pub(super) fn set_restricted(&mut self) {
        *self = Self::Restricted;
    }

    pub(super) fn clear_restricted(&mut self) {
        if matches!(self, Self::Restricted) {
            *self = Self::UnrestrictedUnbuilt;
        }
    }
}

/// Per-solve exact artifacts, confirmation status, pivot/scale telemetry, and owed capture work.
pub(super) struct LastSolveDiagnostics {
    pub(super) reduced_costs: Option<verify::RawReducedCostBundle>,
    pub(super) farkas_ray: Option<session_exact::FarkasRay>,
    pub(super) vertex_confirmation: solve::solution::VertexConfirmation,
    /// Dual simplex pivots executed during the latest [`session::LpSession::solve`] call.
    pub(super) solve_pivots: u64,
    /// Presolved LP sifting baseline multiplier captured for the next primary polish solve.
    pub(super) presolve_baseline_scale: f64,
    /// Full-matrix resolve baseline multiplier (`>= 1.0`) projecting a fast sifted solve.
    pub(super) solve_baseline_scale: f64,
    /// Entries basis captures and engine rebuilds touched since the last solve, recorded on that
    /// solve's clock.
    pub(super) unrecorded_captures: u64,
}

impl Default for LastSolveDiagnostics {
    fn default() -> Self {
        Self {
            reduced_costs: None,
            farkas_ray: None,
            vertex_confirmation: solve::solution::VertexConfirmation::Confirmed,
            solve_pivots: 0,
            presolve_baseline_scale: 1.0,
            solve_baseline_scale: 1.0,
            unrecorded_captures: 0,
        }
    }
}
