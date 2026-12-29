//! Cut-row materialization, active bound overlays, and warm partition migration for [`Session`].

use std::sync::Arc;

use milp_core::domain::{Endpoint, Interval};
use milp_core::index::IndexVec;

use super::{DirtyState, Session};
use crate::basis::{Basis, BasisSnapshot, Partition, Status};
use crate::lp::{BoundOverlay, Model, ScaledLp, SharedLpCore, WorkingView};
use crate::simplex::{EdgeWeightEngine, Iterate};
use crate::types::{
    Coeff, Col, ColumnKind, CutId, Error, LpRow, Position, classify_col, logical_col,
    structural_col,
};

impl Session {
    pub(super) fn active_bounds_overlay(&self) -> Result<Option<BoundOverlay>, Error> {
        if self.deltas.bounds.is_empty() {
            return Ok(None);
        }
        let base_model = self.core.model();
        let active_model = self.active_core.model();
        if active_model.row_count() == base_model.row_count() {
            return Ok(Some(self.deltas.bounds.clone()));
        }
        let mut ext = BoundOverlay::from_model(active_model)?;
        let base_view = WorkingView::from_model(base_model);
        let var_count = base_model.var_count();
        for lp_col in base_model.all_var_bounds().keys() {
            let col = structural_col(lp_col);
            if let Some(iv) = self.deltas.bounds.get(col) {
                let base_iv = base_view.col_bounds(col).ok_or(Error::DimensionMismatch)?;
                let _ = ext.tighten_interval(col, to_i64_interval(iv)?, base_iv)?;
            }
        }
        for lp_row in base_model.all_row_bounds().keys() {
            let col = logical_col(var_count, lp_row)?;
            if let Some(iv) = self.deltas.bounds.get(col) {
                let base_iv = base_view.col_bounds(col).ok_or(Error::DimensionMismatch)?;
                let _ = ext.tighten_interval(col, to_i64_interval(iv)?, base_iv)?;
            }
        }
        Ok(Some(ext))
    }

    pub(super) fn ensure_materialized(&mut self) -> Result<(), Error> {
        if self.dirty == DirtyState::RebuildCuts {
            self.rebuild_active_core()?;
            self.dirty = DirtyState::Rescale;
        }
        if self.dirty == DirtyState::Rescale {
            let ext_bounds = self.active_bounds_overlay()?;
            let view = WorkingView::from_parts(
                self.active_core.model(),
                ext_bounds.as_ref(),
                self.deltas.obj_override.as_ref().map(IndexVec::as_slice),
            );
            if ext_bounds.is_none() && self.deltas.obj_override.is_none() {
                self.active_lp = Arc::new(self.active_core.scaled().clone());
            } else {
                let scaled = ScaledLp::materialize(view, self.active_core.scaling())?;
                self.active_lp = Arc::new(scaled);
            }
            sanitize_basis_statuses(&mut self.state.basis, &self.active_lp)?;
            self.dirty = DirtyState::Clean;
        }
        Ok(())
    }

    fn rebuild_active_core(&mut self) -> Result<(), Error> {
        let base = self.core.model();
        let old_snap = self.state.basis.snapshot();
        let old_row_count = self.active_core.model().row_count();
        let var_count = base.var_count();
        let base_rows = base.row_count();
        let mut next_cuts = Vec::new();

        let next_core = if self.deltas.cuts.active_count() == 0 {
            Arc::clone(&self.core)
        } else {
            let mut builder = Model::builder().with_sense(base.sense());
            builder.set_obj_offset(base.obj_offset().get())?;
            for col in base.all_var_bounds().keys() {
                let iv = base.var_bounds(col).ok_or(Error::DimensionMismatch)?;
                let obj = base.obj_coeff(col).ok_or(Error::DimensionMismatch)?.get();
                let _ = builder.add_var(to_i64_interval(iv)?, obj)?;
            }
            for row in base.all_row_bounds().keys() {
                let iv = base.row_bounds(row).ok_or(Error::DimensionMismatch)?;
                let (cols, coeffs) = base.row(row).ok_or(Error::DimensionMismatch)?;
                let entries: Vec<_> = cols
                    .iter()
                    .zip(coeffs)
                    .map(|(&c, &v)| (c, v.get()))
                    .collect();
                let _ = builder.add_row_with_entries(to_i64_interval(iv)?, &entries)?;
            }
            for cut in self.deltas.cuts.active_rows() {
                let entries: Vec<_> = cut
                    .cols()
                    .iter()
                    .zip(cut.coeffs())
                    .map(|(&c, &v)| (c, v.get()))
                    .collect();
                let _ = builder.add_row_with_entries(to_i64_interval(cut.bounds())?, &entries)?;
                next_cuts.push(Some(cut.id()));
            }
            let ext_model = builder.build()?;
            SharedLpCore::new(ext_model, &self.policy)?
        };
        let old_cuts = std::mem::replace(&mut self.materialized_cuts, next_cuts);
        self.active_core = next_core;

        let new_rows = self.active_core.model().row_count();
        let new_cols = self.active_core.model().col_count();
        if old_row_count != new_rows || old_cuts != self.materialized_cuts {
            let next_part = migrate_partition(
                self.active_core.model(),
                &old_snap,
                var_count,
                base_rows,
                &old_cuts,
                &self.materialized_cuts,
            )?;
            self.state.basis = Basis::from_partition(next_part, &self.policy);
            self.state.iterate = Iterate::new(var_count, new_rows)?;
            let col_u32 = u32::try_from(new_cols).map_err(|_| Error::DimensionMismatch)?;
            self.dual_weights = EdgeWeightEngine::new(
                self.policy.pricing(),
                new_rows,
                col_u32,
                self.policy.min_edge_weight(),
            )?;
            self.primal_weights = EdgeWeightEngine::new(
                self.policy.pricing(),
                new_cols,
                col_u32,
                self.policy.min_edge_weight(),
            )?;
        }
        Ok(())
    }
}

pub(super) fn to_i64_interval(iv: Interval<Coeff>) -> Result<Interval<i64>, Error> {
    let lo = match *iv.lower() {
        Endpoint::Unbounded => Endpoint::Unbounded,
        Endpoint::Finite(v) => Endpoint::Finite(v.get()),
    };
    let hi = match *iv.upper() {
        Endpoint::Unbounded => Endpoint::Unbounded,
        Endpoint::Finite(v) => Endpoint::Finite(v.get()),
    };
    Interval::new(lo, hi).map_err(|_| Error::InvalidBound("inverted interval"))
}

pub(super) fn sanitize_partition(partition: &mut Partition, lp: &ScaledLp) -> Result<(), Error> {
    for (idx, &range) in lp.bounds().as_slice().iter().enumerate() {
        let col = Col::new(u32::try_from(idx).map_err(|_| Error::DimensionMismatch)?);
        if let Some(status) = partition.status(col)
            && status.is_nonbasic()
        {
            let next = status.sanitize_nonbasic(range);
            if next != status {
                partition.set_nonbasic_status(col, next)?;
            }
        }
    }
    Ok(())
}

fn sanitize_basis_statuses(basis: &mut Basis, lp: &ScaledLp) -> Result<(), Error> {
    for (idx, &range) in lp.bounds().as_slice().iter().enumerate() {
        let col = Col::new(u32::try_from(idx).map_err(|_| Error::DimensionMismatch)?);
        if let Some(status) = basis.partition().status(col)
            && status.is_nonbasic()
        {
            let next = status.sanitize_nonbasic(range);
            if next != status {
                basis.set_nonbasic_status(col, next)?;
            }
        }
    }
    Ok(())
}

fn sanitize_interval(status: Status, iv: Interval<Coeff>) -> Status {
    match (status, iv.lower().as_finite(), iv.upper().as_finite()) {
        (_, Some(lo), Some(hi)) if lo == hi => Status::Fixed,
        (Status::AtUpper, _, Some(_)) | (_, None, Some(_)) => Status::AtUpper,
        (_, Some(_), _) => Status::AtLower,
        (_, None, None) => Status::Free,
    }
}

/// Migrates a warm basis partition across appended/deactivated cut rows.
///
/// New cut rows keep their logical slack basic so warm dual re-solve preserves the full base
/// basis verbatim; surviving nonbasic base/cut logical slots absorb previously basic structural
/// columns in canonical order.
fn migrate_partition(
    new_model: &Model,
    old_snap: &BasisSnapshot,
    var_count: usize,
    base_rows: usize,
    old_cuts: &[Option<CutId>],
    new_cuts: &[Option<CutId>],
) -> Result<Partition, Error> {
    let new_rows = new_model.row_count();
    let old_rows = old_snap.row_count();
    let mut part = Partition::logical_with_bounds(
        new_model.all_var_bounds().iter().map(|(_, &iv)| iv),
        var_count,
        new_rows,
    )?;

    // Preserve structural & base-row nonbasic statuses; record vacated logical slots.
    let mut free_slots: Vec<(Position, Status)> = Vec::new();
    for lp_col in new_model.all_var_bounds().keys() {
        let col = structural_col(lp_col);
        if let Some(status) = old_snap.col_status().get(col).copied()
            && status.is_nonbasic()
        {
            let bounds = new_model
                .var_bounds(lp_col)
                .ok_or(Error::DimensionMismatch)?;
            part.set_nonbasic_status(col, sanitize_interval(status, bounds))?;
        }
    }
    for row in new_model.all_row_bounds().keys().take(base_rows) {
        let col = logical_col(var_count, row)?;
        if let Some(status) = old_snap.col_status().get(col).copied()
            && status.is_nonbasic()
            && let Some(pos) = part.position_of(col)
        {
            let bounds = new_model.row_bounds(row).ok_or(Error::DimensionMismatch)?;
            free_slots.push((pos, sanitize_interval(status, bounds)));
        }
    }
    for (offset, &cut_slot) in new_cuts.iter().enumerate() {
        let Some(cut_id) = cut_slot else {
            continue;
        };
        let Some(old_offset) = old_cuts.iter().position(|&id| id == Some(cut_id)) else {
            continue;
        };
        let old_row = LpRow::new(
            u32::try_from(base_rows.saturating_add(old_offset))
                .map_err(|_| Error::DimensionMismatch)?,
        );
        let old_col = logical_col(var_count, old_row)?;
        if let Some(status) = old_snap.col_status().get(old_col).copied()
            && status.is_nonbasic()
        {
            let new_row = LpRow::new(
                u32::try_from(base_rows.saturating_add(offset))
                    .map_err(|_| Error::DimensionMismatch)?,
            );
            let new_col = logical_col(var_count, new_row)?;
            if let Some(pos) = part.position_of(new_col) {
                let bounds = new_model
                    .row_bounds(new_row)
                    .ok_or(Error::DimensionMismatch)?;
                free_slots.push((pos, sanitize_interval(status, bounds)));
            }
        }
    }

    // Re-insert previously basic structural columns into vacated logical slots.
    let mut slot_iter = free_slots.into_iter();
    for (_, &old_col) in old_snap.basic_cols().iter() {
        if let Some(ColumnKind::Structural(lp_col)) = classify_col(var_count, old_rows, old_col)
            && let Some((pos, leaving_status)) = slot_iter.next()
        {
            let _ = part.swap(pos, structural_col(lp_col), leaving_status)?;
        }
    }
    Ok(part)
}
