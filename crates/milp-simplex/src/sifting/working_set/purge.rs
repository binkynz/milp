//! Round-snapshot capture and stale-column tenure purging for [`super::WorkingSet`].

use milp_core::index::Key as _;

use crate::session::snapshot;
use crate::state::{self, partition};
use crate::{policy, slot};

/// Minimum nonbasic reduced-cost violation ratio required to trigger tenure aging (`* dual_tol`).
const PURGE_SLACK_MULTIPLIER: f64 = 1_000.0;

struct PurgeProbe {
    side: i8,
    protect: bool,
    reduced: f64,
}

impl super::WorkingSet {
    /// Captures pre-round statuses for active structural columns (`O(|W_k|)`), returning work
    /// units consumed.
    pub(crate) fn capture_round_snapshot(&mut self, partition: &partition::Partition) -> u64 {
        self.round_snapshot.clear();
        self.round_snapshot.reserve(self.active_struct.len());
        for &var in &self.active_struct {
            if let Ok(status) = partition.status(var) {
                self.round_snapshot
                    .push((var, snapshot::Status::from(status)));
            }
        }
        u64::try_from(self.active_struct.len()).unwrap_or(u64::MAX)
    }

    /// Captures pre-round statuses for active structural columns from Dual subproblem status tracking,
    /// returning work units consumed.
    pub(crate) fn capture_dual_sub_snapshot(
        &mut self,
        parent_statuses: &[snapshot::Status],
    ) -> u64 {
        self.round_snapshot.clear();
        self.round_snapshot.reserve(self.active_struct.len());
        for &var in &self.active_struct {
            if let Some(&status) = parent_statuses.get(var.slot()) {
                self.round_snapshot.push((var, status));
            }
        }
        u64::try_from(self.active_struct.len()).unwrap_or(u64::MAX)
    }

    /// Ages inactive unpromising nonbasic columns and evicts stale ones cleanly with hysteresis,
    /// returning `(purged_count, scan_ops)`. Never evicts basics, moved interiors, or columns with
    /// small reduced costs.
    pub(crate) fn purge_stale(
        &mut self,
        state: &state::State,
        policy: &policy::SiftingPolicy,
        (primal_tol, dual_tol): (f64, f64),
        round: u32,
    ) -> (u32, u64) {
        let partition = state.partition();
        let domain = state.domain();
        let sides = partition.side_slice();
        let reduced = state.price().reduced_slice();
        let primals = state.primal().values();
        let tol = primal_tol.max(1e-12);

        self.purge_with_probe(policy, dual_tol, round, None, |var, prev_status| {
            let slot = var.slot();
            let cur_p_status = partition.status(var).ok();
            let cur_status = cur_p_status.map(snapshot::Status::from);
            let side = sides.get(slot).copied().unwrap_or(0);
            let moved = cur_status != prev_status;
            let x = primals.get(slot).copied().unwrap_or(0.0);
            let is_interior = domain.is_free_interior(var, x);
            let at_rest = cur_p_status
                .and_then(|st| domain.rest(var, st).ok().flatten())
                .is_some_and(|rest| (x - rest).abs() <= tol * (1.0 + rest.abs()))
                || (is_interior && x == 0.0);
            PurgeProbe {
                side,
                protect: moved || !at_rest || is_interior,
                reduced: reduced.get(slot).copied().unwrap_or(0.0),
            }
        })
    }

    /// Dual-subproblem variant of [`super::WorkingSet::purge_stale`] reading converged subproblem
    /// statuses from `parent_statuses` and collecting purged structural columns directly into
    /// `purged_out`, returning `(purged_count, scan_ops)`.
    pub(crate) fn purge_stale_dual_sub(
        &mut self,
        state: &state::State,
        parent_statuses: &[snapshot::Status],
        policy: &policy::SiftingPolicy,
        dual_tol: f64,
        round: u32,
        purged_out: &mut Vec<slot::Var>,
    ) -> (u32, u64) {
        purged_out.clear();
        let reduced = state.price().reduced_slice();

        self.purge_with_probe(
            policy,
            dual_tol,
            round,
            Some(purged_out),
            |var, prev_status| {
                let slot = var.slot();
                let cur_status = parent_statuses.get(slot).copied();
                let side = match cur_status {
                    Some(snapshot::Status::Lower) => 1_i8,
                    Some(snapshot::Status::Upper) => -1_i8,
                    Some(snapshot::Status::Basic) | None => 0_i8,
                };
                PurgeProbe {
                    side,
                    protect: cur_status != prev_status,
                    reduced: reduced.get(slot).copied().unwrap_or(0.0),
                }
            },
        )
    }

    fn purge_with_probe(
        &mut self,
        policy: &policy::SiftingPolicy,
        dual_tol: f64,
        round: u32,
        mut purged_out: Option<&mut Vec<slot::Var>>,
        probe: impl Fn(slot::Var, Option<snapshot::Status>) -> PurgeProbe,
    ) -> (u32, u64) {
        let min_keep = (self.rows as usize)
            .saturating_mul(policy.seed_multiplier.max(1) as usize)
            .min(self.structurals as usize);
        let tenure = u16::try_from(policy.purge_tenure.max(1)).unwrap_or(u16::MAX);
        let slack_threshold = -(dual_tol * PURGE_SLACK_MULTIPLIER).max(1e-5);
        let mut purged = 0_u32;
        let mut remaining = self.active_struct.len();
        let ops = u64::try_from(remaining).unwrap_or(u64::MAX);
        let mut active = std::mem::take(&mut self.active_struct);
        let mut snap = self.round_snapshot.as_slice();
        let admitted_round = &self.admitted_round;
        let stale_rounds = &mut self.stale_rounds;
        let mask = &mut self.mask;
        let col_nnz = &self.col_nnz;
        let active_nnz = &mut self.active_nnz;
        let prev_round = round.saturating_sub(1);

        active.retain(|&var| {
            let slot = var.slot();
            while let Some((&(sv, _), rest)) = snap.split_first() {
                if sv < var {
                    snap = rest;
                } else {
                    break;
                }
            }
            let prev_status = snap
                .first()
                .filter(|&&(sv, _)| sv == var)
                .map(|&(_, st)| st);
            let admitted_recently = admitted_round
                .get(slot)
                .copied()
                .is_some_and(|r| r >= prev_round);
            let cand = probe(var, prev_status);
            let keep_active = if cand.side == 0 || admitted_recently || cand.protect {
                true
            } else {
                -f64::from(cand.side) * cand.reduced >= slack_threshold
            };
            if keep_active {
                if let Some(age) = stale_rounds.get_mut(slot) {
                    *age = 0;
                }
                return true;
            }

            if let Some(age) = stale_rounds.get_mut(slot) {
                let updated = age.saturating_add(1);
                if updated >= tenure && remaining > min_keep {
                    *age = 0;
                } else {
                    *age = updated;
                    return true;
                }
            } else {
                return true;
            }
            if let Some(bit) = mask.get_mut(slot)
                && *bit
            {
                *bit = false;
                let nnz = u64::from(col_nnz.get(slot).copied().unwrap_or(0));
                *active_nnz = active_nnz.saturating_sub(nnz);
            }
            remaining = remaining.saturating_sub(1);
            purged = purged.saturating_add(1);
            if let Some(out) = purged_out.as_deref_mut() {
                out.push(var);
            }
            false
        });

        self.active_struct = active;
        self.round_snapshot.clear();
        (purged, ops)
    }
}
