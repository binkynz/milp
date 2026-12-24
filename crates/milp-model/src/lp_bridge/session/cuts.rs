//! Dynamic cutting-plane insertion, deactivation, and compaction for [`session::LpSession`].

use milp_core::{domain, problem, row_origin};
use milp_simplex::{bound, model as simplex_model, session as simplex_session, solve};

pub use self::tableau::{LpTableau, LpTableauBasic, LpTableauPosition, LpTableauRowOrigin};
use crate::lp_bridge::{basis, direct, fault, session};

mod compact;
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
        map_terms_into(&self.lowered.col_map, terms, &mut self.cuts.mapped_scratch)?;
        let simplex_terms =
            simplex_model::term::Terms::from_values(self.cuts.mapped_scratch.iter().copied())
                .map_err(direct::DirectError::from)?;
        let rid = self
            .simplex
            .append_row(simplex_terms, range)
            .map_err(fault::cut_append)?;
        debug_assert!(self.cuts.cuts.last().is_none_or(|last| last.row < rid));
        self.cuts.cuts.push(session::DynamicCutRow {
            row: rid,
            active: true,
            scope,
            row_ref: None,
            terms: terms.to_vec(),
            range,
        });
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
        let model = self.simplex.model();
        let col_map = &self.lowered.col_map;
        let col_bounds = &self.lowered.col_bounds;
        let mapped = &mut self.cuts.mapped_scratch;
        for (orig_idx, &(terms, range)) in rows.iter().enumerate() {
            let reachable =
                map_terms_and_check_reachability(model, col_map, col_bounds, terms, range, mapped)?;
            let simplex_terms = simplex_model::term::Terms::from_values(mapped.iter().copied())
                .map_err(direct::DirectError::from)?;
            if !reachable {
                continue;
            }
            kept.push((orig_idx, range));
            prepared.push((simplex_terms, range));
        }

        let mut out = vec![None; rows.len()];
        if prepared.is_empty() {
            return Ok(out);
        }

        // Fast path: move validated terms directly into simplex without cloning.
        let rids = match self
            .simplex
            .append_rows(prepared, simplex_session::rowset::Charge::Batch)
        {
            Ok(ids) => ids,
            Err(simplex_session::rowset::BatchError::Refused { at, error }) => {
                if let simplex_session::rowset::Error::Invariant(fault) = error {
                    return Err(fault.into());
                }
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
                            map_terms_into(
                                &self.lowered.col_map,
                                terms,
                                &mut self.cuts.mapped_scratch,
                            )?;
                            let simplex_terms = simplex_model::term::Terms::from_values(
                                self.cuts.mapped_scratch.iter().copied(),
                            )
                            .map_err(direct::DirectError::from)?;
                            Ok::<_, session::SessionError>((simplex_terms, range))
                        })
                        .collect::<Result<Vec<_>, session::SessionError>>()?;
                    match self
                        .simplex
                        .append_rows(retry_terms, simplex_session::rowset::Charge::Batch)
                    {
                        Ok(ids) => break ids,
                        Err(simplex_session::rowset::BatchError::Refused { at, error }) => {
                            if let simplex_session::rowset::Error::Invariant(fault) = error {
                                return Err(fault.into());
                            }
                            if at < kept.len() {
                                let _ = kept.remove(at);
                            } else {
                                return Err(session::SessionError::CutRejected);
                            }
                        }
                        Err(error) => return Err(fault::cut_batch(error)),
                    }
                }
            }
            Err(error) => return Err(fault::cut_batch(error)),
        };

        self.cuts.cuts.reserve(kept.len());
        for ((orig_idx, range), rid) in kept.into_iter().zip(rids) {
            let terms = rows.get(orig_idx).map_or(&[][..], |&(terms, _)| terms);
            debug_assert!(self.cuts.cuts.last().is_none_or(|last| last.row < rid));
            self.cuts.cuts.push(session::DynamicCutRow {
                row: rid,
                active: true,
                scope,
                row_ref: None,
                terms: terms.to_vec(),
                range,
            });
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
        if let Some(idx) = self.cuts.index_of(target)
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

    /// Returns active dynamic cut row metadata `(row_id, row_ref, terms, range)` from the current session.
    #[must_use]
    pub fn active_dynamic_cut_rows(&self) -> Vec<session::ActiveDynamicCutRow<'_>> {
        self.cuts
            .cuts
            .iter()
            .filter(|entry| entry.active)
            .map(|entry| session::ActiveDynamicCutRow {
                row_id: basis::DynamicRowId::from_simplex(entry.row),
                row_ref: entry.row_ref,
                terms: entry.terms.as_slice(),
                range: entry.range,
            })
            .collect()
    }
}

fn map_terms_into(
    col_map: &[simplex_model::column::Id],
    terms: &[(problem::column::Id, i64)],
    out: &mut Vec<(simplex_model::column::Id, i64)>,
) -> Result<(), session::SessionError> {
    out.clear();
    out.reserve(terms.len());
    for &(col, coeff) in terms {
        let sid = col_map
            .get(col.slot())
            .copied()
            .ok_or(session::SessionError::UnknownColumn { slot: col.slot() })?;
        out.push((sid, coeff));
    }
    Ok(())
}

/// Maps MIP column terms into `out` while checking exact row activity reachability against
/// built model bounds in a single pass. Returns `Ok(true)` (deferring to simplex validation)
/// whenever arithmetic overflows, bounds are unavailable, or a steering side could reach `range`.
fn map_terms_and_check_reachability(
    model: &simplex_model::Model,
    col_map: &[simplex_model::column::Id],
    col_bounds: &[domain::Bounds],
    terms: &[(problem::column::Id, i64)],
    range: domain::Range,
    out: &mut Vec<(simplex_model::column::Id, i64)>,
) -> Result<bool, session::SessionError> {
    out.clear();
    out.reserve(terms.len());
    let mut act_lo = 0_i128;
    let mut act_hi = 0_i128;
    let mut steer_lo = false;
    let mut steer_hi = false;
    let mut reach_deferred = false;

    for &(col, coeff) in terms {
        let slot = col.slot();
        let sid = col_map
            .get(slot)
            .copied()
            .ok_or(session::SessionError::UnknownColumn { slot })?;
        out.push((sid, coeff));
        if reach_deferred {
            continue;
        }
        let Some(&bounds) = col_bounds.get(slot) else {
            reach_deferred = true;
            continue;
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
            reach_deferred = true;
            continue;
        };
        let (Some(next_lo), Some(next_hi)) =
            (act_lo.checked_add(term_lo), act_hi.checked_add(term_hi))
        else {
            reach_deferred = true;
            continue;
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

    if reach_deferred {
        return Ok(true);
    }
    let (own_lo, own_hi) = range.bounds();
    if let Some(req_lo) = own_lo
        && !steer_hi
        && i128::from(req_lo) > act_hi
    {
        return Ok(false);
    }
    if let Some(req_hi) = own_hi
        && !steer_lo
        && i128::from(req_hi) < act_lo
    {
        return Ok(false);
    }

    Ok(true)
}
