//! Exact rational basis vertex reconstruction, exact dual polishing, Farkas ray extraction,
//! and direct sparse linear system helpers for [`session::LpSession`].

use num_traits::Zero as _;

use milp_core::{clock, domain, problem};
use milp_exact::linear;
pub use milp_lp::dyadic::DyadicMultiplier;
use milp_lp::reconstruct as lp_reconstruct;
use milp_simplex::cert;

use super::state;
use crate::lp_bridge::session;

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
        if self.row_origins.is_restricted() {
            return None;
        }
        let mults = farkas.multipliers();
        if mults.is_empty() {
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
                let &d_idx = self.cuts.index.get(&rid)?;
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

        (!entries.is_empty()).then_some(FarkasRay { entries })
    }
}

#[cfg(test)]
mod tests;
