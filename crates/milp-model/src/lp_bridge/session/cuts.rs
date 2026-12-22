//! Dynamic cutting-plane insertion, deactivation, and compaction for [`session::LpSession`].

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use milp_core::{domain, problem, row_origin};
use milp_simplex::{bound, model as simplex_model, session as simplex_session, solve};

pub use self::tableau::{LpTableau, LpTableauBasic, LpTableauPosition, LpTableauRowOrigin};
use crate::lp_bridge::{basis, direct, session};

mod tableau;

impl session::LpSession {
    /// Appends an already integer-validated branch-local row into the active relaxation.
    pub fn append_integer_row(
        &mut self,
        terms: &[(problem::column::Id, i64)],
        range: domain::Range,
    ) -> Result<basis::DynamicRowId, session::SessionError> {
        self.append_scoped_integer_row(terms, range, session::DynamicCutScope::NodeLocal)
    }

    /// Appends a globally valid integer row (e.g. a lazy constraint) that persists across
    /// node-local dynamic cut unwinds.
    pub fn append_global_integer_row(
        &mut self,
        terms: &[(problem::column::Id, i64)],
        range: domain::Range,
    ) -> Result<basis::DynamicRowId, session::SessionError> {
        self.append_scoped_integer_row(terms, range, session::DynamicCutScope::Global)
    }

    fn append_scoped_integer_row(
        &mut self,
        terms: &[(problem::column::Id, i64)],
        range: domain::Range,
        scope: session::DynamicCutScope,
    ) -> Result<basis::DynamicRowId, session::SessionError> {
        let mapped = terms
            .iter()
            .map(|&(col, coeff)| {
                let sid = self
                    .lowered
                    .col_map
                    .get(col.slot())
                    .copied()
                    .ok_or(session::SessionError::UnknownColumn { slot: col.slot() })?;
                Ok((sid, coeff))
            })
            .collect::<Result<Vec<_>, session::SessionError>>()?;
        let simplex_terms =
            simplex_model::term::Terms::from_values(mapped).map_err(direct::DirectError::from)?;
        let rid = self
            .simplex
            .append_row(simplex_terms, range)
            .map_err(|_| session::SessionError::CutRejected)?;
        let idx = self.cuts.cuts.len();
        self.cuts.cuts.push(session::DynamicCutRow {
            row: rid,
            active: true,
            scope,
            row_ref: None,
            terms: terms.to_vec(),
            range,
        });
        self.cuts.index.insert(rid, idx);
        self.basis.structure_epoch.advance();
        self.discard_pending_presolve_warm();
        self.basis.loaded_basis = None;
        self.basis.held_basis = None;
        self.diag.farkas_ray = None;
        self.diag.vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;

        Ok(basis::DynamicRowId::from_simplex(rid))
    }

    /// Appends a batch of integer-validated branch-local rows into the active relaxation with
    /// a single workspace expansion and refactorization.
    ///
    /// Returns one slot per entry in `rows`: accepted cuts yield `Some(id)`, while cuts rejected
    /// by simplex rowset checks yield `None`. Column mapping or term validation failures return
    /// `Err` without mutating the session.
    pub fn append_integer_rows(
        &mut self,
        rows: &[(&[(problem::column::Id, i64)], domain::Range)],
    ) -> Result<Vec<Option<basis::DynamicRowId>>, session::SessionError> {
        self.append_scoped_integer_rows(rows, session::DynamicCutScope::NodeLocal)
    }

    /// Appends a batch of globally valid integer rows into the active relaxation with a single
    /// workspace expansion and refactorization.
    pub fn append_global_integer_rows(
        &mut self,
        rows: &[(&[(problem::column::Id, i64)], domain::Range)],
    ) -> Result<Vec<Option<basis::DynamicRowId>>, session::SessionError> {
        self.append_scoped_integer_rows(rows, session::DynamicCutScope::Global)
    }

    fn append_scoped_integer_rows(
        &mut self,
        rows: &[(&[(problem::column::Id, i64)], domain::Range)],
        scope: session::DynamicCutScope,
    ) -> Result<Vec<Option<basis::DynamicRowId>>, session::SessionError> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }

        let mut prepared = Vec::with_capacity(rows.len());
        let mut kept: Vec<(usize, domain::Range)> = Vec::with_capacity(rows.len());
        for (orig_idx, &(terms, range)) in rows.iter().enumerate() {
            let mapped = terms
                .iter()
                .map(|&(col, coeff)| {
                    let sid = self
                        .lowered
                        .col_map
                        .get(col.slot())
                        .copied()
                        .ok_or(session::SessionError::UnknownColumn { slot: col.slot() })?;
                    Ok((sid, coeff))
                })
                .collect::<Result<Vec<_>, session::SessionError>>()?;
            let simplex_terms = simplex_model::term::Terms::from_values(mapped)
                .map_err(direct::DirectError::from)?;
            if !self.is_cut_activity_reachable(terms, range) {
                continue;
            }
            kept.push((orig_idx, range));
            prepared.push((orig_idx, simplex_terms, range));
        }

        let mut out = vec![None; rows.len()];
        if prepared.is_empty() {
            return Ok(out);
        }

        // Fast path: move validated terms directly into simplex without cloning.
        let rids = match self.simplex.append_rows(
            prepared.into_iter().map(|(_, terms, range)| (terms, range)),
            simplex_session::rowset::Charge::Batch,
        ) {
            Ok(ids) => ids,
            Err(simplex_session::rowset::BatchError::Refused { at, .. }) => {
                if at >= kept.len() {
                    return Err(session::SessionError::CutRejected);
                }
                let _ = kept.remove(at);
                loop {
                    if kept.is_empty() {
                        return Ok(out);
                    }
                    let retry_terms = kept
                        .iter()
                        .map(|&(orig_idx, range)| {
                            let terms = rows.get(orig_idx).map_or(&[][..], |&(t, _)| t);
                            let mapped = terms.iter().map(|&(col, coeff)| {
                                let sid = self.lowered.col_map.get(col.slot()).copied().ok_or(
                                    session::SessionError::UnknownColumn { slot: col.slot() },
                                )?;
                                Ok((sid, coeff))
                            });
                            let pairs =
                                mapped.collect::<Result<Vec<_>, session::SessionError>>()?;
                            let simplex_terms = simplex_model::term::Terms::from_values(pairs)
                                .map_err(direct::DirectError::from)?;
                            Ok::<_, session::SessionError>((simplex_terms, range))
                        })
                        .collect::<Result<Vec<_>, session::SessionError>>()?;
                    match self
                        .simplex
                        .append_rows(retry_terms, simplex_session::rowset::Charge::Batch)
                    {
                        Ok(ids) => break ids,
                        Err(simplex_session::rowset::BatchError::Refused { at, .. }) => {
                            if at < kept.len() {
                                let _ = kept.remove(at);
                            } else {
                                return Err(session::SessionError::CutRejected);
                            }
                        }
                        Err(_) => return Err(session::SessionError::CutRejected),
                    }
                }
            }
            Err(_) => return Err(session::SessionError::CutRejected),
        };

        for ((orig_idx, range), rid) in kept.into_iter().zip(rids) {
            let terms = rows.get(orig_idx).map_or(&[][..], |&(terms, _)| terms);
            let idx = self.cuts.cuts.len();
            self.cuts.cuts.push(session::DynamicCutRow {
                row: rid,
                active: true,
                scope,
                row_ref: None,
                terms: terms.to_vec(),
                range,
            });
            self.cuts.index.insert(rid, idx);
            if let Some(slot) = out.get_mut(orig_idx) {
                *slot = Some(basis::DynamicRowId::from_simplex(rid));
            }
        }
        self.basis.structure_epoch.advance();
        self.discard_pending_presolve_warm();
        self.basis.loaded_basis = None;
        self.basis.held_basis = None;
        self.diag.farkas_ray = None;
        self.diag.vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;

        Ok(out)
    }

    /// Associates origin reference `rref` with dynamic cut row `id`.
    pub fn set_dynamic_cut_ref(&mut self, id: basis::DynamicRowId, rref: row_origin::RowRef) {
        let target = id.into_simplex();
        if let Some(&idx) = self.cuts.index.get(&target)
            && let Some(entry) = self.cuts.cuts.get_mut(idx)
        {
            entry.row_ref = Some(rref);
        }
    }

    /// Returns origin references aligned to this session's dynamic row slots
    /// (`base_rows..rows`), yielding `None` for inactive or untagged rows.
    #[must_use]
    pub fn active_dynamic_cut_refs(&self) -> Vec<Option<row_origin::RowRef>> {
        self.cuts
            .cuts
            .iter()
            .map(|entry| if entry.active { entry.row_ref } else { None })
            .collect()
    }

    /// Scales a rational cut cleanly via [`milp_lp::scale::scale_rational_row_outward`] and
    /// appends it to the active relaxation, returning the created [`basis::DynamicRowId`] handle.
    pub fn append_scaled_cut(
        &mut self,
        terms: &[(problem::column::Id, num_rational::BigRational)],
        lower: Option<&num_rational::BigRational>,
        upper: Option<&num_rational::BigRational>,
    ) -> Result<basis::DynamicRowId, session::SessionError> {
        let cap = self.policy.row_scale_max_shift.get();
        let scaled = milp_lp::scale::scale_rational_row_outward(terms, lower, upper, cap)?;

        self.append_integer_row(&scaled.terms, scaled.range)
    }

    /// Returns the number of rows in the underlying simplex basis (`m`).
    #[must_use]
    pub fn basic_row_count(&self) -> usize {
        usize::try_from(self.simplex.model().rows()).unwrap_or(usize::MAX)
    }

    /// Returns `true` once at least one simplex solve has run on this session so its basis
    /// partition corresponds to a real LP iterate rather than an untouched cold slack basis.
    #[must_use]
    pub fn has_settled_basis(&self) -> bool {
        self.simplex.counters().solves > 0
    }

    /// Iterates over currently basic structural MIP column identifiers (`O(m)`).
    pub fn basic_mip_columns(&self) -> impl Iterator<Item = problem::column::Id> + '_ {
        let col_count = self.lowered.col_map.len();
        self.simplex.basic_columns().filter_map(move |sid| {
            let idx = sid.get();
            let slot = usize::try_from(idx).ok()?;
            debug_assert_eq!(self.lowered.col_map.get(slot), Some(&sid));
            (slot < col_count).then(|| problem::column::Id::new(idx))
        })
    }

    /// Returns a checkpoint mark over dynamic cutting planes appended to this session.
    #[must_use]
    pub fn dynamic_cut_mark(&self) -> usize {
        self.cuts.cuts.len()
    }

    /// Deactivates the specified dynamic cutting planes in place (including interior rows),
    /// compacting inactive dynamic rows once they reach a proportional fraction of base model
    /// rows (or immediately when `milp-simplex` reports `DeactivationError::Unrepresentable`).
    ///
    /// Compaction rebuilds the underlying simplex session at [`direct::LoweredModel`] column and base-row
    /// bounds (clearing any [`Self::tighten_column`] or [`Self::restrict_linear_row`] updates,
    /// invalidating prior [`Self::mark`] handles, and shrinking [`Self::dynamic_cut_mark`] to the
    /// surviving cut count), while preserving the active objective, surviving dynamic cuts, and
    /// pool row references. Callers detect compaction via `dynamic_cut_mark() < mark_before` and
    /// re-apply active node/level bounds afterward.
    pub fn deactivate_dynamic_cuts(
        &mut self,
        ids: &[basis::DynamicRowId],
    ) -> Result<(), session::SessionError> {
        self.diag.farkas_ray = None;
        self.diag.vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        if ids.is_empty() {
            return Ok(());
        }

        let to_deactivate: Vec<simplex_model::row::Id> =
            if ids.len().saturating_mul(4) < self.cuts.cuts.len() {
                let mut active_indices: Vec<usize> = ids
                    .iter()
                    .filter_map(|&id| {
                        let rid = id.into_simplex();
                        let &idx = self.cuts.index.get(&rid)?;
                        self.cuts
                            .cuts
                            .get(idx)
                            .filter(|entry| entry.active)
                            .map(|_| idx)
                    })
                    .collect();
                active_indices.sort_unstable();
                active_indices.dedup();
                active_indices
                    .into_iter()
                    .filter_map(|idx| self.cuts.cuts.get(idx).map(|entry| entry.row))
                    .collect()
            } else {
                let requested: BTreeSet<simplex_model::row::Id> =
                    ids.iter().map(|&id| id.into_simplex()).collect();
                self.cuts
                    .cuts
                    .iter()
                    .filter(|entry| entry.active && requested.contains(&entry.row))
                    .map(|entry| entry.row)
                    .collect()
            };
        self.deactivate_and_maybe_compact(&to_deactivate, 0)
    }

    /// Deactivates every node-local dynamic cutting plane appended at or after `mark` (preserving
    /// globally valid lazy cuts), compacting inactive dynamic rows once they reach a proportional
    /// fraction of base model rows (or immediately on `DeactivationError::Unrepresentable`).
    ///
    /// Unwind any outer `undo(mark)` box marks pushed after row additions first. When compaction
    /// runs, it rebuilds the underlying simplex session at [`direct::LoweredModel`] column and base-row
    /// bounds (clearing any [`Self::tighten_column`] or [`Self::restrict_linear_row`] updates,
    /// invalidating prior [`Self::mark`] handles, and shrinking [`Self::dynamic_cut_mark`] to the
    /// surviving cut count), while preserving the active objective, surviving cuts, and pool row
    /// references. Callers detect compaction via `dynamic_cut_mark() < mark_before` and re-apply
    /// active node/level bounds afterward.
    pub fn deactivate_dynamic_cuts_since(
        &mut self,
        mark: usize,
    ) -> Result<(), session::SessionError> {
        self.diag.farkas_ray = None;
        self.diag.vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        let Some(slice) = self.cuts.cuts.get(mark..) else {
            return Ok(());
        };
        let to_deactivate: Vec<simplex_model::row::Id> = slice
            .iter()
            .filter(|entry| entry.active && entry.scope == session::DynamicCutScope::NodeLocal)
            .map(|entry| entry.row)
            .collect();
        self.deactivate_and_maybe_compact(&to_deactivate, mark)
    }

    fn deactivate_and_maybe_compact(
        &mut self,
        to_deactivate: &[simplex_model::row::Id],
        start_idx: usize,
    ) -> Result<(), session::SessionError> {
        self.discard_pending_presolve_warm();
        if !to_deactivate.is_empty() {
            match self.simplex.deactivate(to_deactivate) {
                Ok(_) => {
                    for &rid in to_deactivate {
                        if let Some(&idx) = self.cuts.index.get(&rid)
                            && idx >= start_idx
                            && let Some(entry) = self.cuts.cuts.get_mut(idx)
                        {
                            entry.active = false;
                        }
                    }
                    self.diag.reduced_costs = None;
                    self.basis.structure_epoch.advance();
                    self.basis.loaded_basis = None;
                    self.basis.held_basis = None;
                }
                Err(simplex_model::row::DeactivationError::Unrepresentable { .. }) => {
                    return self.compact_dynamic_cuts(to_deactivate, start_idx);
                }
                Err(_) => return Err(session::SessionError::CutRejected),
            }
        }

        self.compact_inactive_dynamic_cuts_if_needed()
    }

    fn compact_inactive_dynamic_cuts_if_needed(&mut self) -> Result<(), session::SessionError> {
        let inactive_count = self.cuts.cuts.iter().filter(|entry| !entry.active).count();
        let compact_threshold = usize::try_from(self.lowered.simplex_model.rows())
            .unwrap_or(0)
            .div_ceil(4)
            .max(16);
        if inactive_count >= compact_threshold {
            self.compact_dynamic_cuts(&[], self.cuts.cuts.len())?;
        }

        Ok(())
    }

    fn compact_dynamic_cuts(
        &mut self,
        extra_drop: &[simplex_model::row::Id],
        drop_start_idx: usize,
    ) -> Result<(), session::SessionError> {
        self.discard_pending_presolve_warm();
        let active_obj = self.simplex.active_objective();
        let dropped: BTreeSet<simplex_model::row::Id> = extra_drop.iter().copied().collect();
        let cut_scan = u64::try_from(self.cuts.cuts.len()).unwrap_or(u64::MAX);
        let compact_scan = self.simplex.model().nonzeros().saturating_add(cut_scan);

        let is_kept = |idx: usize, entry: &session::DynamicCutRow| {
            entry.active && !(idx >= drop_start_idx && dropped.contains(&entry.row))
        };

        if let Ok(rebuilt) = self
            .simplex
            .rebuild(extra_drop, simplex_session::snapshot::Weights::Keep)
        {
            let clear_restricted = rebuilt.start() != simplex_session::rebuilt::Start::Whole;
            let (mut fresh_simplex, renumbering) = rebuilt.into_parts();
            fresh_simplex
                .activate(active_obj)
                .map_err(|_| session::SessionError::CutRejected)?;

            let mut mapped_rows = Vec::new();
            for (idx, entry) in self.cuts.cuts.iter().enumerate() {
                if is_kept(idx, entry) {
                    let new_row = renumbering
                        .get(entry.row)
                        .ok_or(session::SessionError::CutRejected)?;
                    mapped_rows.push((idx, new_row));
                }
            }

            let mut kept_cuts = Vec::with_capacity(mapped_rows.len());
            let mut map_iter = mapped_rows.into_iter();
            let mut next_map = map_iter.next();
            for (idx, mut entry) in self.cuts.cuts.drain(..).enumerate() {
                if let Some((keep_idx, new_row)) = next_map
                    && idx == keep_idx
                {
                    entry.row = new_row;
                    kept_cuts.push(entry);
                    next_map = map_iter.next();
                }
            }

            let mut new_index = BTreeMap::new();
            for (idx, entry) in kept_cuts.iter().enumerate() {
                new_index.insert(entry.row, idx);
            }

            self.simplex = fresh_simplex;
            self.cuts.cuts = kept_cuts;
            self.cuts.index = new_index;
            if clear_restricted {
                self.row_origins.clear_restricted();
            }
            self.diag.reduced_costs = None;
            self.basis.basis_epoch.advance();
            self.basis.structure_epoch.advance();
            self.basis.loaded_basis = None;
            self.basis.held_basis = None;
            self.diag.unrecorded_captures =
                self.diag.unrecorded_captures.saturating_add(compact_scan);
        } else {
            let cut_refs = self.active_dynamic_cut_refs();
            let cut_ref_count = u64::try_from(cut_refs.len()).unwrap_or(u64::MAX);
            let prior_basis =
                basis::BasisState::capture(&self.simplex, basis::CaptureWeights::Include)
                    .with_cut_refs(cut_refs);
            let capture_cost =
                super::warm::capture_entries(&prior_basis).saturating_add(cut_ref_count);

            let mut fresh = Self::from_lowered(Arc::clone(&self.lowered), self.policy);
            fresh.basis.basis_epoch = self.basis.basis_epoch;
            fresh.basis.structure_epoch = self.basis.structure_epoch;
            fresh.basis.presolve_warm_state = session::PresolveWarmState::Attempted;
            fresh
                .simplex
                .activate(active_obj)
                .map_err(|_| session::SessionError::CutRejected)?;
            fresh.row_origins.clear_restricted();
            fresh.diag.solve_pivots = self.diag.solve_pivots;
            fresh.diag.presolve_baseline_scale = self.diag.presolve_baseline_scale;
            fresh.diag.solve_baseline_scale = self.diag.solve_baseline_scale;

            for (idx, entry) in self.cuts.cuts.iter().enumerate() {
                if is_kept(idx, entry) {
                    let dyn_id =
                        fresh.append_scoped_integer_row(&entry.terms, entry.range, entry.scope)?;
                    if let Some(rref) = entry.row_ref {
                        fresh.set_dynamic_cut_ref(dyn_id, rref);
                    }
                }
            }

            match fresh.load_basis_or_adapt(&prior_basis) {
                Ok(()) => {}
                Err(session::SessionError::Basis { error }) if error.is_incompatible() => {}
                Err(err) => return Err(err),
            }
            fresh.basis.basis_epoch.advance();
            fresh.basis.structure_epoch.advance();
            fresh.diag.unrecorded_captures = self
                .diag
                .unrecorded_captures
                .saturating_add(self.simplex.pending_copies())
                .saturating_add(capture_cost)
                .saturating_add(compact_scan);
            *self = fresh;
        }

        Ok(())
    }

    /// Pre-checks exact row activity reachability against built model bounds so known
    /// unreachable cuts are dropped before calling `append_rows`. Returns `true` (deferring
    /// to simplex validation) whenever arithmetic overflows or a steering side could reach
    /// the requested range.
    fn is_cut_activity_reachable(
        &self,
        terms: &[(problem::column::Id, i64)],
        range: domain::Range,
    ) -> bool {
        let model = self.simplex.model();
        let mut act_lo = 0_i128;
        let mut act_hi = 0_i128;
        let mut steer_lo = false;
        let mut steer_hi = false;
        for &(col, coeff) in terms {
            let (Some(&sid), Some(&bounds)) = (
                self.lowered.col_map.get(col.slot()),
                self.lowered.col_bounds.get(col.slot()),
            ) else {
                return true;
            };
            let st = model
                .steering(bound::Target::Column(sid))
                .unwrap_or(simplex_model::column::Steering::NONE);
            let a = i128::from(coeff);
            let lo = i128::from(bounds.lower());
            let hi = i128::from(bounds.upper());
            let (Some(term_lo), Some(term_hi)) = (
                if a >= 0 {
                    a.checked_mul(lo)
                } else {
                    a.checked_mul(hi)
                },
                if a >= 0 {
                    a.checked_mul(hi)
                } else {
                    a.checked_mul(lo)
                },
            ) else {
                return true;
            };
            let (Some(next_lo), Some(next_hi)) =
                (act_lo.checked_add(term_lo), act_hi.checked_add(term_hi))
            else {
                return true;
            };
            act_lo = next_lo;
            act_hi = next_hi;
            if a > 0 {
                steer_lo |= st.lower.is_steering();
                steer_hi |= st.upper.is_steering();
            } else if a < 0 {
                steer_lo |= st.upper.is_steering();
                steer_hi |= st.lower.is_steering();
            }
        }
        let (own_lo, own_hi) = range.bounds();
        if let Some(req_lo) = own_lo
            && !steer_hi
            && i128::from(req_lo) > act_hi
        {
            return false;
        }
        if let Some(req_hi) = own_hi
            && !steer_lo
            && i128::from(req_hi) < act_lo
        {
            return false;
        }

        true
    }

    /// Number of active dynamic cutting planes appended to this session.
    #[must_use]
    pub fn dynamic_cut_count(&self) -> usize {
        self.cuts.cuts.iter().filter(|entry| entry.active).count()
    }

    /// Returns `(active_rows, active_nnz, scanned_slots)` over dynamic cuts in this session.
    #[must_use]
    pub fn dynamic_cut_footprint(&self) -> (usize, usize, usize) {
        let (rows, nnz) = self
            .cuts
            .cuts
            .iter()
            .filter(|e| e.active)
            .fold((0_usize, 0_usize), |(r, n), e| {
                (r.saturating_add(1), n.saturating_add(e.terms.len()))
            });
        (rows, nnz, self.cuts.cuts.len())
    }

    /// Returns active dynamic cut row statuses directly from the current simplex iterate in
    /// `O(|dynamic_cuts|)` without constructing a full [`LpTableau`].
    #[must_use]
    pub fn dynamic_row_statuses(&self) -> Vec<(basis::DynamicRowId, basis::BasisStatus)> {
        let Some(iter) = self.simplex.iterate() else {
            return Vec::new();
        };

        self.cuts
            .cuts
            .iter()
            .filter(|entry| entry.active)
            .filter_map(|entry| {
                iter.row_status(entry.row).map(|st| {
                    (
                        basis::DynamicRowId::from_simplex(entry.row),
                        basis::BasisStatus::from_simplex(st),
                    )
                })
            })
            .collect()
    }

    /// Returns active dynamic cut row metadata `(row_id, terms, range)` from the current session.
    #[must_use]
    pub fn active_dynamic_cut_rows(&self) -> Vec<session::ActiveDynamicCutRow<'_>> {
        self.cuts
            .cuts
            .iter()
            .filter(|entry| entry.active)
            .map(|entry| session::ActiveDynamicCutRow {
                row_id: basis::DynamicRowId::from_simplex(entry.row),
                terms: entry.terms.as_slice(),
                range: entry.range,
            })
            .collect()
    }
}
