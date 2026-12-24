//! Exact rational basis vertex reconstruction, exact dual polishing, Farkas ray extraction,
//! and direct sparse linear system helpers for [`session::LpSession`].

use num_traits::Zero as _;

use milp_core::{clock, domain, problem};
use milp_exact::linear;
pub use milp_lp::dyadic::DyadicMultiplier;
use milp_lp::reconstruct as lp_reconstruct;
use milp_simplex::model::row;
use milp_simplex::{bound, cert};

use super::state;
use crate::lp_bridge::{session, verify};

mod dual;
mod primal;

/// Origin of a live simplex row: a base linear row, a cardinality row, or an active dynamic cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RowSource {
    Linear(u32),
    Card(u32),
    Dynamic(u32),
}

/// Origin of one row contributing to an extracted exact Farkas ray.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FarkasRowOrigin {
    /// Model linear constraint index.
    LinearRow(usize),
    /// Model cardinality constraint index.
    CardinalityRow(usize),
    /// Global cutting plane added to the working LP.
    GlobalCut {
        /// Original-column sparse terms `(col, coeff)`.
        terms: Vec<(problem::column::Id, i64)>,
        /// Exact activity bounds for the cut row.
        range: domain::Range,
    },
    /// Node-local row active only in the current subtree.
    NodeLocal {
        /// Original-column sparse terms `(col, coeff)`.
        terms: Vec<(problem::column::Id, i64)>,
        /// Exact activity bounds for the local row.
        range: domain::Range,
    },
}

/// Single row multiplier entry within a [`FarkasRay`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FarkasRayEntry {
    /// Source row corresponding to this multiplier.
    pub origin: FarkasRowOrigin,
    /// Exact dyadic multiplier assigned to the row.
    pub multiplier: DyadicMultiplier,
}

/// Exact Farkas infeasibility ray represented as sparse row multiplier entries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FarkasRay {
    /// Sparse list of row origins paired with their exact multipliers.
    pub entries: Vec<FarkasRayEntry>,
}

/// Exact dual proof that every point of the working LP costs strictly more than the cutoff its
/// solve was given, returned by [`session::LpSession::cutoff_proof`].
///
/// Holds for the column boxes, rows and active objective `c` (as minimized, without offset) the
/// solve ran on. In the sign convention of a [`FarkasRay`], [`CutoffProof::rows`] with multiplier
/// `−1` on `c·x ≤ cutoff` prove those boxes infeasible. As in a ray, a multiplier on a side its row
/// leaves open rests on the row's activity over the built column boxes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CutoffProof {
    rows: Vec<FarkasRayEntry>,
    objective_slot: usize,
    cutoff: i64,
    safe_bound: bound::Safe,
}

impl CutoffProof {
    /// Row multipliers with their origins; empty when the column boxes alone prove the cutoff.
    #[must_use]
    pub fn rows(&self) -> &[FarkasRayEntry] {
        &self.rows
    }

    /// Level slot of the minimized objective the proof bounds.
    #[must_use]
    pub const fn objective_slot(&self) -> usize {
        self.objective_slot
    }

    /// Cutoff [`CutoffProof::safe_bound`] strictly exceeds.
    #[must_use]
    pub const fn cutoff(&self) -> i64 {
        self.cutoff
    }

    /// Exact lower bound the multipliers prove.
    pub const fn safe_bound(&self) -> bound::Safe {
        self.safe_bound
    }
}

/// Computes deterministic work operations charged for a scaled exact linear solve.
pub(crate) fn scaled_solve_ops(
    markowitz_ops: u64,
    common_den: &num_bigint::BigInt,
    base_ops: u64,
) -> u64 {
    let lift_steps = (common_den.bits() / 60).max(1);
    markowitz_ops.max(lift_steps.saturating_mul(base_ops))
}

/// Charges a failed or aborted exact basis linear solve to [`clock::CounterFamily::Factorisation`].
pub(crate) fn record_factorisation_failure(
    clock: &mut clock::DetClock,
    limit: linear::Limit,
    base_ops: u64,
) {
    let failed_ops = match limit {
        linear::Limit::Steps(cap) => base_ops.min(cap).max(1),
        linear::Limit::Unlimited | _ => base_ops,
    };
    clock.record(clock::CounterFamily::Factorisation, failed_ops);
}

/// Solves a square [`lp_reconstruct::DirectLinearSystem`] and charges its outcome to `clock`.
pub(crate) fn solve_square_linear_metered(
    system: &lp_reconstruct::DirectLinearSystem,
    unknowns: usize,
    base_ops: u64,
    limit: linear::Limit,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<(Vec<num_bigint::BigInt>, num_bigint::BigInt)> {
    let Some(solved) = system.solve(unknowns, linear::DixonPolicy::AlwaysFirst, limit, cancel)
    else {
        record_factorisation_failure(clock, limit, base_ops);
        return None;
    };
    let (nums, den) = solved.solution;
    clock.record(
        clock::CounterFamily::Factorisation,
        scaled_solve_ops(solved.markowitz_ops, &den, base_ops),
    );
    if den.is_zero() || nums.len() != unknowns {
        return None;
    }

    Some((nums, den))
}

impl session::LpSession {
    fn row_sources(&self, num_rows: usize) -> Vec<Option<RowSource>> {
        let mut sources: Vec<Option<RowSource>> = vec![None; num_rows];
        for (slot, maybe_rid) in self.lowered.linear_row_map.iter().enumerate() {
            if let Some(rid) = maybe_rid
                && let Ok(r_idx) = usize::try_from(rid.get())
                && let Ok(slot_u32) = u32::try_from(slot)
                && let Some(dst) = sources.get_mut(r_idx)
            {
                *dst = Some(RowSource::Linear(slot_u32));
            }
        }
        for (slot, maybe_rid) in self.lowered.card_row_map.iter().enumerate() {
            if let Some(rid) = maybe_rid
                && let Ok(r_idx) = usize::try_from(rid.get())
                && let Ok(slot_u32) = u32::try_from(slot)
                && let Some(dst) = sources.get_mut(r_idx)
            {
                *dst = Some(RowSource::Card(slot_u32));
            }
        }
        for (d_idx, entry) in self.cuts.cuts.iter().enumerate() {
            if entry.active
                && let Ok(r_idx) = usize::try_from(entry.row.get())
                && let Ok(d_u32) = u32::try_from(d_idx)
                && let Some(dst) = sources.get_mut(r_idx)
            {
                *dst = Some(RowSource::Dynamic(d_u32));
            }
        }

        sources
    }

    pub(super) fn build_farkas_ray(&mut self, farkas: &cert::Farkas) -> Option<FarkasRay> {
        let entries = self.lift_multipliers(farkas.multipliers())?;

        (!entries.is_empty()).then_some(FarkasRay { entries })
    }

    /// Returns the exact dual proof behind the latest [`Self::solve`] that ended in
    /// [`session::LpOutcome::Cutoff`], built on demand and charging no work.
    ///
    /// Returns `Ok(None)` if the latest solve ended otherwise, if the session no longer stands at
    /// its boxes, objective and rows, if a hold was resumed since, if a base linear row was
    /// restricted, or if the bound rests on multipliers that are not dyadic.
    pub fn cutoff_proof(&mut self) -> Result<Option<CutoffProof>, session::SessionError> {
        let Some(cutoff) = self.simplex.cutoff_certificate() else {
            return Ok(None);
        };
        verify::verify_cutoff(&self.simplex, &cutoff)?;
        let objective_slot = self
            .active_objective_slot()
            .ok_or(session::SessionError::InvalidObjective { slot: None })?;

        Ok(self
            .lift_multipliers(cutoff.multipliers())
            .map(|rows| CutoffProof {
                rows,
                objective_slot,
                cutoff: cutoff.cutoff(),
                safe_bound: cutoff.safe_bound(),
            }))
    }

    /// Names the model row, cardinality or cut behind each multiplier; `None` when a base row was
    /// restricted or a multiplier has no compact form.
    fn lift_multipliers(
        &mut self,
        mults: &[(row::Id, bound::Multiplier)],
    ) -> Option<Vec<FarkasRayEntry>> {
        if self.row_origins.is_restricted() {
            return None;
        }
        if matches!(
            self.row_origins,
            state::BaseRowOriginMode::UnrestrictedUnbuilt
        ) {
            let base_count = usize::try_from(self.lowered.simplex_model.rows()).unwrap_or(0);
            let mut origins = vec![None; base_count];
            for (slot, maybe_rid) in self.lowered.linear_row_map.iter().enumerate() {
                if let Some(rid) = maybe_rid
                    && let Ok(idx) = usize::try_from(rid.get())
                    && let Some(dst) = origins.get_mut(idx)
                {
                    *dst = Some(session::BaseRowOrigin::Linear(slot));
                }
            }
            for (slot, maybe_rid) in self.lowered.card_row_map.iter().enumerate() {
                if let Some(rid) = maybe_rid
                    && let Ok(idx) = usize::try_from(rid.get())
                    && let Some(dst) = origins.get_mut(idx)
                {
                    *dst = Some(session::BaseRowOrigin::Card(slot));
                }
            }
            self.row_origins = state::BaseRowOriginMode::Unrestricted(origins);
        }
        let state::BaseRowOriginMode::Unrestricted(ref origins) = self.row_origins else {
            return None;
        };
        let mut entries = Vec::with_capacity(mults.len());
        for &(rid, mult) in mults {
            if mult.numerator() == 0 {
                continue;
            }
            let multiplier = DyadicMultiplier::from_simplex(mult)?;
            let origin = if let Ok(idx) = usize::try_from(rid.get())
                && let Some(Some(base)) = origins.get(idx)
            {
                match *base {
                    session::BaseRowOrigin::Linear(slot) => FarkasRowOrigin::LinearRow(slot),
                    session::BaseRowOrigin::Card(slot) => FarkasRowOrigin::CardinalityRow(slot),
                }
            } else {
                let d_idx = self.cuts.index_of(rid)?;
                let cut = self.cuts.cuts.get(d_idx).filter(|entry| entry.active)?;
                match cut.scope {
                    session::DynamicCutScope::Global => FarkasRowOrigin::GlobalCut {
                        terms: cut.terms.clone(),
                        range: cut.range,
                    },
                    session::DynamicCutScope::NodeLocal => FarkasRowOrigin::NodeLocal {
                        terms: cut.terms.clone(),
                        range: cut.range,
                    },
                }
            };
            entries.push(FarkasRayEntry { origin, multiplier });
        }

        Some(entries)
    }
}

#[cfg(test)]
mod tests;
