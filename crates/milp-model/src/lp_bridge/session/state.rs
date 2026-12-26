//! Grouped basis-cache, dynamic-cut, base-row-origin, and diagnostic state owned by
//! [`session::LpSession`].

use milp_simplex::{model as simplex_model, solve};

use super::exact;
use crate::lp_bridge::{session, verify};

/// Active dynamic cutting-plane storage with reusable mapping and deactivation scratch buffers.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct DynamicCutTable {
    pub(super) cuts: Vec<session::DynamicCutRow>,
    pub(super) mapped_scratch: Vec<(simplex_model::column::Id, i64)>,
    pub(super) row_id_scratch: Vec<simplex_model::row::Id>,
}

impl DynamicCutTable {
    /// Looks up the slot of dynamic cut `rid` in `cuts`, which is maintained in strictly
    /// ascending simplex [`simplex_model::row::Id`] order. Uses an `O(1)` dense-offset probe
    /// before falling back to binary search.
    #[inline]
    pub(super) fn index_of(&self, rid: simplex_model::row::Id) -> Option<usize> {
        let first = self.cuts.first()?.row.get();
        let last = self.cuts.last()?.row.get();
        let target = rid.get();
        if target < first || target > last {
            return None;
        }
        let est = usize::try_from(target - first).ok()?;
        if let Some(entry) = self.cuts.get(est)
            && entry.row == rid
        {
            return Some(est);
        }
        self.cuts.binary_search_by_key(&rid, |entry| entry.row).ok()
    }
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

/// What happened to the relaxation, deciding which cached solve state stops being true.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum InvalidateReason {
    /// Only the last solve's proofs lapse: a new solve begins, or no row was named to drop.
    ProofsStale,
    /// The objective or the starting basis is about to change.
    Repositioned,
    /// Column or base-row bounds changed.
    BoundsChanged,
    /// A solve ended without an optimal basis.
    Unsettled,
    /// Another basis was loaded, or a failed solve left an unknown one.
    BasisReplaced,
    /// Dynamic rows were appended.
    RowsAppended,
    /// Dynamic rows were deactivated without renumbering.
    RowsDeactivated,
    /// The engine was rebuilt over the surviving, renumbered rows.
    RowsCompacted,
    /// The engine was rebuilt over the lowered model's own rows.
    EngineReplaced,
    /// A strict re-solve handed the engine back; its proofs still stand.
    PolishFinished,
}

impl session::LpSession {
    /// Drops every piece of cached solve state that `reason` makes untrue.
    pub(super) fn invalidate_solve_state(&mut self, reason: InvalidateReason) {
        use InvalidateReason as Reason;

        let rows_changed = matches!(
            reason,
            Reason::RowsAppended | Reason::RowsDeactivated | Reason::RowsCompacted
        );
        let engine_changed = matches!(reason, Reason::EngineReplaced | Reason::PolishFinished);

        if reason != Reason::PolishFinished {
            self.diag.farkas_ray = None;
            self.diag.vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        }
        if !matches!(
            reason,
            Reason::ProofsStale
                | Reason::Repositioned
                | Reason::RowsAppended
                | Reason::PolishFinished
        ) {
            self.diag.reduced_costs = None;
        }
        if !matches!(reason, Reason::ProofsStale | Reason::PolishFinished) {
            self.discard_pending_presolve_warm();
        }
        if rows_changed
            || engine_changed
            || matches!(reason, Reason::Unsettled | Reason::BasisReplaced)
        {
            self.basis.loaded_basis = None;
        }
        if rows_changed || engine_changed {
            self.basis.held_basis = None;
        }
        if engine_changed || matches!(reason, Reason::BasisReplaced | Reason::RowsCompacted) {
            self.basis.basis_epoch.advance();
        }
        if rows_changed {
            self.basis.structure_epoch.advance();
        }
    }
}

/// Per-solve exact artifacts, confirmation status, pivot/scale telemetry, and owed capture work.
pub(super) struct LastSolveDiagnostics {
    pub(super) reduced_costs: Option<verify::RawReducedCostBundle>,
    pub(super) farkas_ray: Option<exact::FarkasRay>,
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

#[cfg(test)]
mod tests {
    use milp_core::problem::builder;
    use milp_exact::value;

    use super::{InvalidateReason as Reason, exact, session, verify};
    use crate::lp_bridge::basis;
    use crate::policy;

    /// What survives a reason, in the order: Farkas ray, reduced costs, loaded basis, held basis,
    /// basis epoch, structure epoch.
    fn kept_after(reason: Reason) -> [bool; 6] {
        let mut b = builder::Builder::new();
        let _ = b.add_binary().unwrap();
        let prob = b.build().unwrap();
        let mut lp =
            session::LpSession::from_problem(&prob, policy::LpBridgePolicy::default()).unwrap();
        let _ = lp.capture_basis(basis::CaptureWeights::Include);
        lp.basis.held_basis = lp.basis.loaded_basis.clone();
        lp.diag.farkas_ray = Some(exact::FarkasRay {
            entries: Vec::new(),
        });
        lp.diag.reduced_costs = Some(verify::RawReducedCostBundle {
            lp_bound: value::Value::ZERO,
            entries: Vec::new(),
        });
        let epochs = (lp.basis.basis_epoch, lp.basis.structure_epoch);

        lp.invalidate_solve_state(reason);

        [
            lp.diag.farkas_ray.is_some(),
            lp.diag.reduced_costs.is_some(),
            lp.basis.loaded_basis.is_some(),
            lp.basis.held_basis.is_some(),
            lp.basis.basis_epoch == epochs.0,
            lp.basis.structure_epoch == epochs.1,
        ]
    }

    #[test]
    fn each_reason_drops_exactly_the_state_it_makes_untrue() {
        for (reason, kept) in [
            (Reason::ProofsStale, [false, true, true, true, true, true]),
            (Reason::Repositioned, [false, true, true, true, true, true]),
            (
                Reason::BoundsChanged,
                [false, false, true, true, true, true],
            ),
            (Reason::Unsettled, [false, false, false, true, true, true]),
            (
                Reason::BasisReplaced,
                [false, false, false, true, false, true],
            ),
            (
                Reason::RowsAppended,
                [false, true, false, false, true, false],
            ),
            (
                Reason::RowsDeactivated,
                [false, false, false, false, true, false],
            ),
            (
                Reason::RowsCompacted,
                [false, false, false, false, false, false],
            ),
            (
                Reason::EngineReplaced,
                [false, false, false, false, false, true],
            ),
            (
                Reason::PolishFinished,
                [true, true, false, false, false, true],
            ),
        ] {
            assert_eq!(kept_after(reason), kept, "{reason:?}");
        }
    }
}
