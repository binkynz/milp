//! Dynamic cutting-plane deactivation and compaction for [`session::LpSession`].

use std::collections::BTreeSet;
use std::sync::Arc;

use milp_core::util;
use milp_simplex::{model as simplex_model, session as simplex_session};

use crate::lp_bridge::session::state::InvalidateReason;
use crate::lp_bridge::{basis, fault, session};

impl session::LpSession {
    /// Deactivates the specified dynamic cutting planes in place (including interior rows),
    /// compacting inactive dynamic rows once they reach a proportional fraction of base model
    /// rows (or immediately when `milp-simplex` reports `DeactivationError::Unrepresentable`).
    ///
    /// Compaction rebuilds the underlying simplex session at [`crate::lp_bridge::direct::LoweredModel`]
    /// column and base-row bounds (clearing any [`Self::tighten_column`] or
    /// [`Self::restrict_linear_row`] updates, invalidating prior [`Self::mark`] handles, and
    /// shrinking [`Self::dynamic_cut_mark`] to the surviving cut count), while preserving the
    /// active objective, surviving dynamic cuts, and pool row references. On
    /// [`session::DeactivateOutcome::Compacted`] callers re-apply active node/level bounds.
    pub fn deactivate_dynamic_cuts(
        &mut self,
        ids: &[basis::DynamicRowId],
    ) -> Result<session::DeactivateOutcome, session::SessionError> {
        self.invalidate_solve_state(InvalidateReason::ProofsStale);
        if ids.is_empty() {
            return Ok(session::DeactivateOutcome::InPlace);
        }

        let mut to_deactivate = std::mem::take(&mut self.cuts.row_id_scratch);
        to_deactivate.clear();
        let mut sorted_unique = true;
        let mut prev: Option<simplex_model::row::Id> = None;
        for &id in ids {
            let rid = id.into_simplex();
            if let Some(idx) = self.cuts.index_of(rid)
                && self.cuts.cuts.get(idx).is_some_and(|entry| entry.active)
            {
                if let Some(p) = prev
                    && rid <= p
                {
                    sorted_unique = false;
                }
                prev = Some(rid);
                to_deactivate.push(rid);
            }
        }
        if !sorted_unique {
            to_deactivate.sort_unstable();
            to_deactivate.dedup();
        }
        let res = self.deactivate_and_maybe_compact(&to_deactivate, 0);
        self.cuts.row_id_scratch = to_deactivate;
        res
    }

    /// Deactivates every node-local dynamic cutting plane appended at or after `mark` (preserving
    /// globally valid lazy cuts), compacting inactive dynamic rows once they reach a proportional
    /// fraction of base model rows (or immediately on `DeactivationError::Unrepresentable`).
    ///
    /// Unwind any outer `undo(mark)` box marks pushed after row additions first. When compaction
    /// runs, it rebuilds the underlying simplex session at
    /// [`crate::lp_bridge::direct::LoweredModel`] column and base-row bounds (clearing any
    /// [`Self::tighten_column`] or [`Self::restrict_linear_row`] updates, invalidating prior
    /// [`Self::mark`] handles, and shrinking [`Self::dynamic_cut_mark`] to the surviving cut
    /// count), while preserving the active objective, surviving cuts, and pool row references.
    /// On [`session::DeactivateOutcome::Compacted`] callers re-apply active node/level bounds.
    pub fn deactivate_dynamic_cuts_since(
        &mut self,
        mark: usize,
    ) -> Result<session::DeactivateOutcome, session::SessionError> {
        self.invalidate_solve_state(InvalidateReason::ProofsStale);
        let Some(slice) = self.cuts.cuts.get(mark..) else {
            return Ok(session::DeactivateOutcome::InPlace);
        };
        let mut to_deactivate = std::mem::take(&mut self.cuts.row_id_scratch);
        to_deactivate.clear();
        for entry in slice {
            if entry.active && entry.scope == session::DynamicCutScope::NodeLocal {
                to_deactivate.push(entry.row);
            }
        }
        let res = self.deactivate_and_maybe_compact(&to_deactivate, mark);
        self.cuts.row_id_scratch = to_deactivate;
        res
    }

    fn deactivate_and_maybe_compact(
        &mut self,
        to_deactivate: &[simplex_model::row::Id],
        start_idx: usize,
    ) -> Result<session::DeactivateOutcome, session::SessionError> {
        self.invalidate_solve_state(InvalidateReason::Repositioned);
        if !to_deactivate.is_empty() {
            match self.simplex.deactivate(to_deactivate) {
                Ok(_) => {
                    for &rid in to_deactivate {
                        if let Some(idx) = self.cuts.index_of(rid)
                            && idx >= start_idx
                            && let Some(entry) = self.cuts.cuts.get_mut(idx)
                        {
                            entry.active = false;
                        }
                    }
                    self.invalidate_solve_state(InvalidateReason::RowsDeactivated);
                }
                Err(simplex_model::row::DeactivationError::Unrepresentable { .. }) => {
                    return self.compact_dynamic_cuts(to_deactivate, start_idx);
                }
                Err(simplex_model::row::DeactivationError::Invariant(fault)) => {
                    return Err(fault.into());
                }
                Err(_) => return Err(session::SessionError::CutRejected),
            }
        }

        self.compact_inactive_dynamic_cuts_if_needed()
    }

    fn compact_inactive_dynamic_cuts_if_needed(
        &mut self,
    ) -> Result<session::DeactivateOutcome, session::SessionError> {
        let inactive_count = self.cuts.cuts.iter().filter(|entry| !entry.active).count();
        let compact_threshold = usize::try_from(self.lowered.simplex_model.rows())
            .unwrap_or(0)
            .div_ceil(4)
            .max(16);
        if inactive_count >= compact_threshold {
            return self.compact_dynamic_cuts(&[], self.cuts.cuts.len());
        }

        Ok(session::DeactivateOutcome::InPlace)
    }

    fn compact_dynamic_cuts(
        &mut self,
        extra_drop: &[simplex_model::row::Id],
        drop_start_idx: usize,
    ) -> Result<session::DeactivateOutcome, session::SessionError> {
        let fallback_dropped: Option<BTreeSet<simplex_model::row::Id>> =
            if extra_drop.len() > 16 && !extra_drop.is_sorted() {
                Some(extra_drop.iter().copied().collect())
            } else {
                None
            };
        let is_dropped = |row: simplex_model::row::Id| -> bool {
            if extra_drop.is_empty() {
                false
            } else if extra_drop.len() <= 16 {
                extra_drop.contains(&row)
            } else if let Some(ref set) = fallback_dropped {
                set.contains(&row)
            } else {
                extra_drop.binary_search(&row).is_ok()
            }
        };
        let cut_scan = util::sat_u64(self.cuts.cuts.len());
        let compact_scan = self.simplex.model().nonzeros().saturating_add(cut_scan);

        let kept: Vec<bool> = self
            .cuts
            .cuts
            .iter()
            .enumerate()
            .map(|(idx, entry)| entry.active && !(idx >= drop_start_idx && is_dropped(entry.row)))
            .collect();

        match self
            .simplex
            .rebuild(extra_drop, simplex_session::snapshot::Weights::Keep)
        {
            Ok(rebuilt) => self.adopt_rebuilt(rebuilt, &kept, compact_scan)?,
            Err(_) => self.rebuild_from_lowered(&kept, compact_scan)?,
        }

        Ok(session::DeactivateOutcome::Compacted {
            surviving: self.cuts.cuts.len(),
        })
    }

    /// Swaps in the engine's own compacted session and renumbers the kept cuts.
    fn adopt_rebuilt(
        &mut self,
        rebuilt: simplex_session::rebuilt::Rebuilt,
        kept: &[bool],
        compact_scan: u64,
    ) -> Result<(), session::SessionError> {
        let clear_restricted = rebuilt.start() != simplex_session::rebuilt::Start::Whole;
        let (mut fresh_simplex, renumbering) = rebuilt.into_parts();
        fresh_simplex
            .activate(self.simplex.active_objective())
            .map_err(|error| fault::activation(error, session::SessionError::CutRejected))?;

        for (entry, &keep) in self.cuts.cuts.iter().zip(kept) {
            if keep && renumbering.get(entry.row).is_none() {
                return Err(session::SessionError::CutRejected);
            }
        }

        let mut keeps = kept.iter().copied();
        self.cuts.cuts.retain_mut(|entry| {
            if !keeps.next().unwrap_or(false) {
                return false;
            }
            if let Some(new_row) = renumbering.get(entry.row) {
                entry.row = new_row;
                true
            } else {
                false
            }
        });
        debug_assert!(self.cuts.cuts.windows(2).all(|pair| match pair {
            [a, b] => a.row < b.row,
            _ => true,
        }));

        self.simplex = fresh_simplex;
        if clear_restricted {
            self.row_origins.clear_restricted();
        }
        self.invalidate_solve_state(InvalidateReason::RowsCompacted);
        self.diag.unrecorded_captures = self.diag.unrecorded_captures.saturating_add(compact_scan);
        Ok(())
    }

    /// Reopens the session from its lowered model, appending the kept cuts and adapting the
    /// current basis.
    fn rebuild_from_lowered(
        &mut self,
        kept: &[bool],
        compact_scan: u64,
    ) -> Result<(), session::SessionError> {
        let cut_refs = self.active_dynamic_cut_refs();
        let cut_ref_count = util::sat_u64(cut_refs.len());
        let prior_basis = basis::BasisState::capture(&self.simplex, basis::CaptureWeights::Include)
            .with_cut_refs(cut_refs);
        let capture_cost =
            super::super::warm::capture_entries(&prior_basis).saturating_add(cut_ref_count);

        let mut fresh = Self::from_lowered(Arc::clone(&self.lowered), self.policy);
        fresh.execution = self.execution.clone();
        fresh.basis.basis_epoch = self.basis.basis_epoch;
        fresh.basis.structure_epoch = self.basis.structure_epoch;
        fresh.basis.presolve_warm_state = session::PresolveWarmState::Attempted;
        fresh
            .simplex
            .activate(self.simplex.active_objective())
            .map_err(|error| fault::activation(error, session::SessionError::CutRejected))?;
        fresh.row_origins.clear_restricted();
        fresh.diag.solve_pivots = self.diag.solve_pivots;
        fresh.diag.presolve_baseline_scale = self.diag.presolve_baseline_scale;
        fresh.diag.solve_baseline_scale = self.diag.solve_baseline_scale;

        for (entry, &keep) in self.cuts.cuts.iter().zip(kept) {
            if !keep {
                continue;
            }
            let dyn_id = fresh.append_scoped_integer_row(&entry.terms, entry.range, entry.scope)?;
            if let Some(stamped) = entry.stamped {
                fresh.set_dynamic_cut_ref(dyn_id, stamped);
            }
        }

        fresh.invalidate_solve_state(InvalidateReason::RowsCompacted);
        match fresh.load_basis_or_adapt(&prior_basis) {
            Ok(()) => {}
            Err(session::SessionError::Basis { error }) if error.is_incompatible() => {}
            Err(err) => return Err(err),
        }
        fresh.diag.unrecorded_captures = self
            .diag
            .unrecorded_captures
            .saturating_add(self.simplex.pending_copies())
            .saturating_add(capture_cost)
            .saturating_add(compact_scan);
        *self = fresh;
        Ok(())
    }
}
