//! Dynamic cutting-plane insertion, deactivation, compaction, and live tableau inspection
//! for [`session::LpSession`].

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use num_rational::BigRational;

use milp_core::{domain, problem, row_origin};
use milp_simplex::{model as simplex_model, session as simplex_session, solve};

use crate::lp_bridge::{basis, direct, row_scale, session};

/// Origin of a tableau row mapped back to canonical MIP problem or dynamic rows.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LpTableauRowOrigin {
    /// Original model constraint (`Linear` or `Cardinality`).
    Problem(problem::constraint::Id),
    /// Appended dynamic cutting-plane row in this [`session::LpSession`].
    Dynamic(basis::DynamicRowId),
}

/// Basic variable identity read from an optimal basis header.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LpTableauBasic {
    /// Structural MIP column.
    Column(problem::column::Id),
    /// Original model constraint logical slack/surplus variable.
    ProblemRow(problem::constraint::Id),
}

/// Opaque basis position handle bound to one [`LpTableau`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LpTableauPosition<'e>(solve::tableau::Position<'e>);

impl LpTableauPosition<'_> {
    /// Returns the deterministic basis row slot index.
    #[must_use]
    pub fn slot(&self) -> u32 {
        self.0.get()
    }
}

/// Scoped bridge view of an active simplex basis tableau hiding `milp_simplex` types.
pub struct LpTableau<'e> {
    tab: solve::tableau::Tableau<'e>,
    s_col_to_mip: Vec<Option<problem::column::Id>>,
    s_row_to_origin: Vec<Option<(simplex_model::row::Id, LpTableauRowOrigin)>>,
    col_statuses: Vec<Option<basis::BasisStatus>>,
    constraint_row_statuses: Vec<Option<basis::BasisStatus>>,
    dynamic_row_statuses: Vec<(basis::DynamicRowId, basis::BasisStatus)>,
}

impl<'e> LpTableau<'e> {
    /// Returns cached basis statuses indexed by canonical MIP column slot.
    #[must_use]
    pub fn col_statuses(&self) -> &[Option<basis::BasisStatus>] {
        &self.col_statuses
    }

    /// Returns cached basis statuses indexed by canonical constraint identifier slot.
    #[must_use]
    pub fn constraint_row_statuses(&self) -> &[Option<basis::BasisStatus>] {
        &self.constraint_row_statuses
    }

    /// Returns cached dynamic cut row statuses paired with their [`basis::DynamicRowId`].
    #[must_use]
    pub fn dynamic_row_statuses(&self) -> &[(basis::DynamicRowId, basis::BasisStatus)] {
        &self.dynamic_row_statuses
    }

    /// Returns basis header entries mapped back to canonical columns and problem rows.
    #[must_use]
    pub fn header(&self) -> Vec<(LpTableauPosition<'e>, Option<LpTableauBasic>)> {
        self.tab
            .header()
            .into_iter()
            .map(|(pos, basic)| {
                let mapped = match basic {
                    solve::tableau::Basic::Column(sc) => self
                        .s_col_to_mip
                        .get(usize::try_from(sc.get()).unwrap_or(usize::MAX))
                        .copied()
                        .flatten()
                        .map(LpTableauBasic::Column),
                    solve::tableau::Basic::Logical(sr) => self
                        .s_row_to_origin
                        .get(usize::try_from(sr.get()).unwrap_or(usize::MAX))
                        .copied()
                        .flatten()
                        .and_then(|(_, orig)| match orig {
                            LpTableauRowOrigin::Problem(cid) => {
                                Some(LpTableauBasic::ProblemRow(cid))
                            }
                            LpTableauRowOrigin::Dynamic(_) => None,
                        }),
                };
                (LpTableauPosition(pos), mapped)
            })
            .collect()
    }

    /// Returns the dual steepest-edge weight of `pos`, when available.
    #[must_use]
    pub fn edge_weight(&self, pos: &LpTableauPosition<'e>) -> Option<f64> {
        self.tab.edge_weight(&pos.0)
    }

    /// Computes one `B^{-1}` row for `pos`, returning mapped `(origin, rho)` nonzeros.
    pub fn inverse_row(
        &mut self,
        pos: &LpTableauPosition<'e>,
    ) -> Option<Vec<(LpTableauRowOrigin, f64)>> {
        let mut raw = Vec::new();
        self.tab.inverse_row(&pos.0, &mut raw).ok()?;
        let out = raw
            .into_iter()
            .filter_map(|(sr, rho)| {
                self.s_row_to_origin
                    .get(usize::try_from(sr.get()).unwrap_or(usize::MAX))
                    .copied()
                    .flatten()
                    .map(|(_, orig)| (orig, rho))
            })
            .collect();

        Some(out)
    }
}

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
        let idx = self.dynamic_cuts.len();
        self.dynamic_cuts.push(session::DynamicCutRow {
            row: rid,
            active: true,
            scope,
            row_ref: None,
            terms: terms.to_vec(),
            range,
        });
        self.dynamic_cut_index.insert(rid, idx);
        self.structure_epoch.advance();
        self.discard_pending_presolve_warm();
        self.loaded_basis = None;
        self.held_basis = None;
        self.last_farkas_ray = None;
        self.last_vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;

        Ok(basis::DynamicRowId::from_simplex(rid))
    }

    /// Appends a batch of integer-validated branch-local rows into the active relaxation with
    /// a single workspace expansion and refactorization.
    ///
    /// Returns one slot per entry in `rows`: accepted cuts yield `Some(id)`, while cuts rejected
    /// by simplex rowset checks yield `None`. Column mapping or term validation failures return
    /// `Err` without mutating the session.
    pub(crate) fn append_integer_rows(
        &mut self,
        rows: &[(&[(problem::column::Id, i64)], domain::Range)],
    ) -> Result<Vec<Option<basis::DynamicRowId>>, session::SessionError> {
        self.append_scoped_integer_rows(rows, session::DynamicCutScope::NodeLocal)
    }

    /// Appends a batch of globally valid integer rows into the active relaxation with a single
    /// workspace expansion and refactorization.
    pub(crate) fn append_global_integer_rows(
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
            prepared.push((orig_idx, simplex_terms, range));
        }

        let mut out = vec![None; rows.len()];
        let rids = loop {
            if prepared.is_empty() {
                return Ok(out);
            }
            match self.simplex.append_rows(
                prepared
                    .iter()
                    .map(|(_, terms, range)| (terms.clone(), *range)),
                simplex_session::rowset::Charge::Batch,
            ) {
                Ok(ids) => break ids,
                Err(simplex_session::rowset::BatchError::Refused { at, .. }) => {
                    if at < prepared.len() {
                        let _ = prepared.remove(at);
                    } else {
                        return Err(session::SessionError::CutRejected);
                    }
                }
                Err(_) => return Err(session::SessionError::CutRejected),
            }
        };

        for ((orig_idx, _, range), rid) in prepared.into_iter().zip(rids) {
            let terms = rows.get(orig_idx).map_or(&[][..], |&(terms, _)| terms);
            let idx = self.dynamic_cuts.len();
            self.dynamic_cuts.push(session::DynamicCutRow {
                row: rid,
                active: true,
                scope,
                row_ref: None,
                terms: terms.to_vec(),
                range,
            });
            self.dynamic_cut_index.insert(rid, idx);
            if let Some(slot) = out.get_mut(orig_idx) {
                *slot = Some(basis::DynamicRowId::from_simplex(rid));
            }
        }
        self.structure_epoch.advance();
        self.discard_pending_presolve_warm();
        self.loaded_basis = None;
        self.held_basis = None;
        self.last_farkas_ray = None;
        self.last_vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;

        Ok(out)
    }

    /// Associates origin reference `rref` with dynamic cut row `id`.
    pub(crate) fn set_dynamic_cut_ref(
        &mut self,
        id: basis::DynamicRowId,
        rref: row_origin::RowRef,
    ) {
        let target = id.into_simplex();
        if let Some(&idx) = self.dynamic_cut_index.get(&target)
            && let Some(entry) = self.dynamic_cuts.get_mut(idx)
        {
            entry.row_ref = Some(rref);
        }
    }

    /// Returns origin references aligned to this session's dynamic row slots
    /// (`base_rows..rows`), yielding `None` for inactive or untagged rows.
    #[must_use]
    pub(crate) fn active_dynamic_cut_refs(&self) -> Vec<Option<row_origin::RowRef>> {
        self.dynamic_cuts
            .iter()
            .map(|entry| if entry.active { entry.row_ref } else { None })
            .collect()
    }

    /// Scales a rational cut cleanly via [`row_scale::scale_rational_row`] and
    /// appends it to the active relaxation, returning the created [`basis::DynamicRowId`] handle.
    pub fn append_scaled_cut(
        &mut self,
        terms: &[(problem::column::Id, BigRational)],
        lower: Option<&BigRational>,
        upper: Option<&BigRational>,
    ) -> Result<basis::DynamicRowId, session::SessionError> {
        let scaled =
            row_scale::scale_rational_row(terms, lower, upper, self.policy.row_scale_max_shift)?;

        self.append_integer_row(&scaled.terms, scaled.range)
    }

    /// Extracts floating-point dual multipliers for canonical linear rows in model order.
    pub(crate) fn row_duals(&mut self, prob: &problem::Problem) -> Option<Vec<f64>> {
        let tab = self.simplex.tableau()?;
        let mut linear_idx = 0_usize;
        let mut duals = Vec::with_capacity(self.lowered.linear_row_map.len());
        for (_, con) in prob.constraints().iter() {
            if matches!(con.kind(), problem::constraint::ConstraintKind::Linear(_)) {
                let dual = self
                    .lowered
                    .linear_row_map
                    .get(linear_idx)
                    .copied()
                    .flatten()
                    .and_then(|sr| tab.dual(sr))
                    .filter(|v| v.is_finite())
                    .unwrap_or(0.0);
                duals.push(dual);
                linear_idx = linear_idx.saturating_add(1);
            }
        }

        Some(duals)
    }

    /// Captures a read/inverse-row tableau view over the current settled basis, mapping all
    /// simplex IDs cleanly back to canonical MIP problem and dynamic cut identifiers.
    pub fn tableau(&mut self, prob: &problem::Problem) -> Option<LpTableau<'_>> {
        let num_s_cols = usize::try_from(self.lowered.simplex_model.columns()).unwrap_or(0);
        let num_s_rows = usize::try_from(self.simplex.model().rows()).unwrap_or(0);

        let mut s_col_to_mip = vec![None; num_s_cols];
        for (col_id, _) in prob.columns().iter() {
            if let Some(&sc) = self.lowered.col_map.get(col_id.slot())
                && let Some(dst) =
                    s_col_to_mip.get_mut(usize::try_from(sc.get()).unwrap_or(usize::MAX))
            {
                *dst = Some(col_id);
            }
        }

        let mut s_row_to_origin = vec![None; num_s_rows];
        let mut linear_idx = 0_usize;
        let mut card_idx = 0_usize;
        for (cid, con) in prob.constraints().iter() {
            match con.kind() {
                problem::constraint::ConstraintKind::Linear(_) => {
                    if let Some(Some(sr)) = self.lowered.linear_row_map.get(linear_idx).copied()
                        && let Some(dst) =
                            s_row_to_origin.get_mut(usize::try_from(sr.get()).unwrap_or(usize::MAX))
                    {
                        *dst = Some((sr, LpTableauRowOrigin::Problem(cid)));
                    }
                    linear_idx = linear_idx.saturating_add(1);
                }
                problem::constraint::ConstraintKind::Cardinality(_) => {
                    if let Some(Some(sr)) = self.lowered.card_row_map.get(card_idx).copied()
                        && let Some(dst) =
                            s_row_to_origin.get_mut(usize::try_from(sr.get()).unwrap_or(usize::MAX))
                    {
                        *dst = Some((sr, LpTableauRowOrigin::Problem(cid)));
                    }
                    card_idx = card_idx.saturating_add(1);
                }
                _ => {}
            }
        }
        for entry in &self.dynamic_cuts {
            if !entry.active {
                continue;
            }
            let sr = entry.row;
            if let Some(dst) =
                s_row_to_origin.get_mut(usize::try_from(sr.get()).unwrap_or(usize::MAX))
            {
                *dst = Some((
                    sr,
                    LpTableauRowOrigin::Dynamic(basis::DynamicRowId::from_simplex(sr)),
                ));
            }
        }

        let col_map = &self.lowered.col_map;
        let tab = self.simplex.tableau()?;
        let mut col_statuses = vec![None; prob.columns().len()];
        for (slot, dst) in col_statuses.iter_mut().enumerate() {
            *dst = col_map
                .get(slot)
                .and_then(|&sc| tab.status(sc))
                .map(basis::BasisStatus::from_simplex);
        }

        let mut constraint_row_statuses = vec![None; prob.constraints().len()];
        let mut dynamic_row_statuses = Vec::new();
        for (sr, orig) in s_row_to_origin.iter().flatten().copied() {
            match orig {
                LpTableauRowOrigin::Problem(cid) => {
                    if let Some(dst) = constraint_row_statuses.get_mut(cid.slot()) {
                        *dst = tab.row_status(sr).map(basis::BasisStatus::from_simplex);
                    }
                }
                LpTableauRowOrigin::Dynamic(dyn_id) => {
                    if let Some(st) = tab.row_status(sr) {
                        dynamic_row_statuses.push((dyn_id, basis::BasisStatus::from_simplex(st)));
                    }
                }
            }
        }

        Some(LpTableau {
            tab,
            s_col_to_mip,
            s_row_to_origin,
            col_statuses,
            constraint_row_statuses,
            dynamic_row_statuses,
        })
    }

    /// Returns the number of rows in the underlying simplex basis (`m`).
    #[must_use]
    pub(crate) fn basic_row_count(&self) -> usize {
        usize::try_from(self.simplex.model().rows()).unwrap_or(usize::MAX)
    }

    /// Returns `true` once at least one simplex solve has run on this session so its basis
    /// partition corresponds to a real LP iterate rather than an untouched cold slack basis.
    #[must_use]
    pub(crate) fn has_settled_basis(&self) -> bool {
        self.simplex.counters().solves > 0
    }

    /// Iterates over currently basic structural MIP column identifiers (`O(m)`).
    pub(crate) fn basic_mip_columns(&self) -> impl Iterator<Item = problem::column::Id> + '_ {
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
        self.dynamic_cuts.len()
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
    pub(crate) fn deactivate_dynamic_cuts(
        &mut self,
        ids: &[basis::DynamicRowId],
    ) -> Result<(), session::SessionError> {
        self.last_farkas_ray = None;
        self.last_vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        if ids.is_empty() {
            return Ok(());
        }

        let requested: BTreeSet<simplex_model::row::Id> =
            ids.iter().map(|&id| id.into_simplex()).collect();
        let to_deactivate: Vec<simplex_model::row::Id> = self
            .dynamic_cuts
            .iter()
            .filter(|entry| entry.active && requested.contains(&entry.row))
            .map(|entry| entry.row)
            .collect();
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
        self.last_farkas_ray = None;
        self.last_vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        let Some(slice) = self.dynamic_cuts.get(mark..) else {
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
                    let dropped: BTreeSet<simplex_model::row::Id> =
                        to_deactivate.iter().copied().collect();
                    if let Some(slice) = self.dynamic_cuts.get_mut(start_idx..) {
                        for entry in slice {
                            if dropped.contains(&entry.row) {
                                entry.active = false;
                            }
                        }
                    }
                    self.last_reduced_costs = None;
                    self.structure_epoch.advance();
                    self.loaded_basis = None;
                    self.held_basis = None;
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
        let inactive_count = self
            .dynamic_cuts
            .iter()
            .filter(|entry| !entry.active)
            .count();
        let compact_threshold = usize::try_from(self.lowered.simplex_model.rows())
            .unwrap_or(0)
            .div_ceil(4)
            .max(16);
        if inactive_count >= compact_threshold {
            self.compact_dynamic_cuts(&[], self.dynamic_cuts.len())?;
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
        let cut_scan = u64::try_from(self.dynamic_cuts.len()).unwrap_or(u64::MAX);
        let compact_scan = self.simplex.model().nonzeros().saturating_add(cut_scan);

        let is_kept = |idx: usize, entry: &session::DynamicCutRow| {
            entry.active && !(idx >= drop_start_idx && dropped.contains(&entry.row))
        };

        if let Ok(rebuilt) = self
            .simplex
            .rebuild(extra_drop, simplex_session::snapshot::Weights::Keep)
        {
            let (mut fresh_simplex, renumbering) = rebuilt.into_parts();
            fresh_simplex
                .activate(active_obj)
                .map_err(|_| session::SessionError::CutRejected)?;

            let mut kept_cuts = Vec::new();
            for (idx, entry) in self.dynamic_cuts.iter().enumerate() {
                if is_kept(idx, entry) {
                    let new_row = renumbering
                        .get(entry.row)
                        .ok_or(session::SessionError::CutRejected)?;
                    let mut cloned = entry.clone();
                    cloned.row = new_row;
                    kept_cuts.push(cloned);
                }
            }

            let mut new_index = BTreeMap::new();
            for (idx, entry) in kept_cuts.iter().enumerate() {
                new_index.insert(entry.row, idx);
            }

            self.simplex = fresh_simplex;
            self.dynamic_cuts = kept_cuts;
            self.dynamic_cut_index = new_index;
            self.restricted_base_rows = false;
            self.last_reduced_costs = None;
            self.basis_epoch.advance();
            self.structure_epoch.advance();
            self.loaded_basis = None;
            self.held_basis = None;
            self.unrecorded_captures = self.unrecorded_captures.saturating_add(compact_scan);
        } else {
            let cut_refs = self.active_dynamic_cut_refs();
            let cut_ref_count = u64::try_from(cut_refs.len()).unwrap_or(u64::MAX);
            let prior_basis =
                basis::BasisState::capture(&self.simplex, basis::CaptureWeights::Include)
                    .with_cut_refs(cut_refs);
            let capture_cost =
                super::session_warm::capture_entries(&prior_basis).saturating_add(cut_ref_count);

            let mut fresh = Self::from_lowered(Arc::clone(&self.lowered), self.policy);
            fresh
                .simplex
                .activate(active_obj)
                .map_err(|_| session::SessionError::CutRejected)?;
            fresh.restricted_base_rows = false;
            fresh.last_solve_pivots = self.last_solve_pivots;
            fresh.last_presolve_baseline_scale = self.last_presolve_baseline_scale;
            fresh.last_solve_baseline_scale = self.last_solve_baseline_scale;

            for (idx, entry) in self.dynamic_cuts.iter().enumerate() {
                if is_kept(idx, entry) {
                    let dyn_id =
                        fresh.append_scoped_integer_row(&entry.terms, entry.range, entry.scope)?;
                    if let Some(rref) = entry.row_ref {
                        fresh.set_dynamic_cut_ref(dyn_id, rref);
                    }
                }
            }

            let _ = fresh.load_basis_or_adapt(&prior_basis);
            fresh.unrecorded_captures = self
                .unrecorded_captures
                .saturating_add(self.simplex.pending_copies())
                .saturating_add(capture_cost)
                .saturating_add(compact_scan);
            *self = fresh;
        }

        Ok(())
    }

    /// Number of active dynamic cutting planes appended to this session.
    #[must_use]
    pub fn dynamic_cut_count(&self) -> usize {
        self.dynamic_cuts
            .iter()
            .filter(|entry| entry.active)
            .count()
    }

    /// Returns `(active_rows, active_nnz, scanned_slots)` over dynamic cuts in this session.
    #[must_use]
    pub(crate) fn dynamic_cut_footprint(&self) -> (usize, usize, usize) {
        let mut active_rows = 0_usize;
        let mut active_nnz = 0_usize;
        for entry in &self.dynamic_cuts {
            if entry.active {
                active_rows = active_rows.saturating_add(1);
                active_nnz = active_nnz.saturating_add(entry.terms.len());
            }
        }
        (active_rows, active_nnz, self.dynamic_cuts.len())
    }

    /// Returns active dynamic cut row statuses directly from the current simplex iterate in
    /// `O(|dynamic_cuts|)` without constructing a full [`LpTableau`].
    #[must_use]
    pub(crate) fn dynamic_row_statuses(&self) -> Vec<(basis::DynamicRowId, basis::BasisStatus)> {
        let Some(iter) = self.simplex.iterate() else {
            return Vec::new();
        };

        self.dynamic_cuts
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
    pub(crate) fn active_dynamic_cut_rows(&self) -> Vec<session::ActiveDynamicCutRow<'_>> {
        self.dynamic_cuts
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
