//! [`ActiveProblem`] owner bundling base/active cores, bound/cut deltas, monotonic cut tracking,
//! materialization, and warm partition migration.

use std::sync::Arc;

use milp_core::domain::{BoundSide, Endpoint, Interval};
use milp_core::index::{CapacityError, IndexVec, TableKind};

use super::warm::WarmEngine;
use crate::engine::basis::{BasisSnapshot, Partition};
use crate::engine::lp::{
    BoundOverlay, LpDeltas, Model, ScaledLp, SharedLpCore, TrailMark, WorkingView,
};
use crate::engine::types::{
    Coeff, ColumnKind, CutId, Error, LpCol, LpRow, Policy, RunControl, checked_u32, classify_col,
    logical_col, structural_col,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DirtyState {
    Clean,
    Rescale,
    RebuildCuts,
}

impl DirtyState {
    const fn mark_rescale(&mut self) {
        if matches!(self, Self::Clean) {
            *self = Self::Rescale;
        }
    }

    const fn mark_cuts_dirty(&mut self) {
        *self = Self::RebuildCuts;
    }
}

/// Active LP state separating immutable `Arc`-shared model cores from mutable bound/cut deltas.
#[derive(Debug)]
pub(super) struct ActiveProblem {
    core: Arc<SharedLpCore>,
    active_core: Arc<SharedLpCore>,
    active_lp: Arc<ScaledLp>,
    deltas: LpDeltas,
    materialized_cuts: Vec<Option<CutId>>,
    dirty: DirtyState,
}

impl ActiveProblem {
    pub(super) fn new(model: Model, policy: &Policy) -> Result<Self, Error> {
        let core = SharedLpCore::new(model, policy)?;
        let active_lp = Arc::new(core.scaled().clone());
        let deltas = LpDeltas::from_model(core.model())?;
        Ok(Self {
            active_core: Arc::clone(&core),
            core,
            active_lp,
            deltas,
            materialized_cuts: Vec::new(),
            dirty: DirtyState::Clean,
        })
    }

    pub(super) fn new_metered(
        model: Model,
        policy: &Policy,
        control: &mut RunControl<'_>,
    ) -> Result<Self, Error> {
        let core = SharedLpCore::new_metered(model, policy, control)?;
        let active_lp = Arc::new(core.scaled().clone());
        let deltas = LpDeltas::from_model(core.model())?;
        Ok(Self {
            active_core: Arc::clone(&core),
            core,
            active_lp,
            deltas,
            materialized_cuts: Vec::new(),
            dirty: DirtyState::Clean,
        })
    }

    pub(super) fn fork(&self) -> Self {
        Self {
            core: Arc::clone(&self.core),
            active_core: Arc::clone(&self.active_core),
            active_lp: Arc::clone(&self.active_lp),
            deltas: self.deltas.clone(),
            materialized_cuts: self.materialized_cuts.clone(),
            dirty: self.dirty,
        }
    }

    pub(super) fn base_model(&self) -> &Model {
        self.core.model()
    }

    pub(super) fn active_core(&self) -> &SharedLpCore {
        &self.active_core
    }

    pub(super) fn active_lp(&self) -> &ScaledLp {
        &self.active_lp
    }

    pub(super) const fn active_cut_count(&self) -> usize {
        self.deltas.cuts.active_count()
    }

    pub(super) fn materialized_cuts(&self) -> &[Option<CutId>] {
        &self.materialized_cuts
    }

    pub(super) fn active_cuts(&self) -> Vec<(LpRow, CutId)> {
        let base_rows = self.core.model().row_count();
        self.materialized_cuts
            .iter()
            .enumerate()
            .filter_map(|(offset, &cut)| {
                let row_idx = u32::try_from(base_rows.saturating_add(offset)).ok()?;
                Some((LpRow::new(row_idx), cut?))
            })
            .collect()
    }

    pub(super) fn set_obj_override(&mut self, costs: &[i64]) -> Result<bool, Error> {
        let changed = self
            .deltas
            .set_obj_override_slice(self.core.model(), costs)?;
        if changed {
            self.dirty.mark_rescale();
        }
        Ok(changed)
    }

    pub(super) fn clear_obj_override(&mut self) -> bool {
        let changed = self.deltas.clear_obj_override();
        if changed {
            self.dirty.mark_rescale();
        }
        changed
    }

    pub(super) fn obj_override(&self) -> Option<&[Coeff]> {
        self.deltas.obj_override.as_ref().map(IndexVec::as_slice)
    }

    pub(super) const fn mark(&self) -> TrailMark {
        self.deltas.bounds.mark()
    }

    pub(super) fn undo(&mut self, mark: TrailMark) {
        if self.deltas.bounds.mark() != mark {
            self.deltas.bounds.undo(mark);
            self.dirty.mark_rescale();
        }
    }

    pub(super) fn tighten_col(
        &mut self,
        col: LpCol,
        side: BoundSide,
        bound: Endpoint<i64>,
    ) -> Result<bool, Error> {
        let base = self
            .core
            .model()
            .var_bounds(col)
            .ok_or(Error::DimensionMismatch)?;
        let changed = self
            .deltas
            .bounds
            .tighten(structural_col(col), side, bound, base)?;
        if changed {
            self.dirty.mark_rescale();
        }
        Ok(changed)
    }

    pub(super) fn tighten_row(
        &mut self,
        row: LpRow,
        side: BoundSide,
        bound: Endpoint<i64>,
    ) -> Result<bool, Error> {
        let base = self
            .core
            .model()
            .row_bounds(row)
            .ok_or(Error::DimensionMismatch)?;
        let col = logical_col(self.core.model().var_count(), row)?;
        let changed = self.deltas.bounds.tighten(col, side, bound, base)?;
        if changed {
            self.dirty.mark_rescale();
        }
        Ok(changed)
    }

    pub(super) fn add_row(
        &mut self,
        bounds: Interval<i64>,
        entries: &[(LpCol, i64)],
    ) -> Result<CutId, Error> {
        let id = self.deltas.cuts.add_row(bounds, entries)?;
        self.dirty.mark_cuts_dirty();
        Ok(id)
    }

    pub(super) fn deactivate_row(&mut self, id: CutId) -> Result<bool, Error> {
        let changed = self.deltas.cuts.deactivate_row(id)?;
        if changed {
            self.dirty.mark_cuts_dirty();
        }
        Ok(changed)
    }

    /// Compacts inactive cuts without recycling [`CutId`]s (surviving IDs stay invariant).
    pub(super) fn compact_rows(&mut self) -> Vec<(CutId, CutId)> {
        self.deltas.cuts.compact()
    }

    pub(super) fn add_rows(&mut self, rows: &[super::RowSpec<'_>]) -> Result<Vec<CutId>, Error> {
        let mut ids = Vec::with_capacity(rows.len());
        for &(bounds, entries) in rows {
            ids.push(self.deltas.cuts.add_row(bounds, entries)?);
        }
        if !ids.is_empty() {
            self.dirty.mark_cuts_dirty();
        }
        Ok(ids)
    }

    pub(super) fn deactivate_rows(&mut self, ids: &[CutId]) -> Result<usize, Error> {
        let mut changed_count = 0_usize;
        for &id in ids {
            if self.deltas.cuts.deactivate_row(id)? {
                changed_count = changed_count.saturating_add(1);
            }
        }
        if changed_count > 0 {
            self.dirty.mark_cuts_dirty();
        }
        Ok(changed_count)
    }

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
                let _ = ext.tighten_coeff_interval(col, iv, base_iv)?;
            }
        }
        for lp_row in base_model.all_row_bounds().keys() {
            let col = logical_col(var_count, lp_row)?;
            if let Some(iv) = self.deltas.bounds.get(col) {
                let base_iv = base_view.col_bounds(col).ok_or(Error::DimensionMismatch)?;
                let _ = ext.tighten_coeff_interval(col, iv, base_iv)?;
            }
        }
        Ok(Some(ext))
    }

    pub(super) fn ensure_materialized(
        &mut self,
        warm: &mut WarmEngine,
        policy: &Policy,
    ) -> Result<(), Error> {
        if self.dirty == DirtyState::RebuildCuts {
            self.rebuild_active_core(warm, policy)?;
            self.dirty = DirtyState::Rescale;
        }
        if self.dirty == DirtyState::Rescale {
            let ext_bounds = self.active_bounds_overlay()?;
            let view = WorkingView::from_parts(
                self.active_core.model(),
                ext_bounds.as_ref(),
                self.obj_override(),
            );
            if ext_bounds.is_none() && self.deltas.obj_override.is_none() {
                self.active_lp = Arc::new(self.active_core.scaled().clone());
            } else {
                let scaled = ScaledLp::materialize(view, self.active_core.scaling())?;
                self.active_lp = Arc::new(scaled);
            }
            warm.sync_bounds(&self.active_lp)?;
            self.dirty = DirtyState::Clean;
        }
        Ok(())
    }

    fn rebuild_active_core(&mut self, warm: &mut WarmEngine, policy: &Policy) -> Result<(), Error> {
        let base = self.core.model();
        let old_snap = warm.basis_snapshot();
        let old_row_count = self.active_core.model().row_count();
        let var_count = base.var_count();
        let base_rows = base.row_count();
        let mut next_cuts = Vec::new();

        let next_core = if self.deltas.cuts.active_count() == 0 {
            Arc::clone(&self.core)
        } else {
            let mut builder = Model::builder().with_sense(base.sense());
            builder.set_obj_offset_coeff(base.obj_offset());
            for col in base.all_var_bounds().keys() {
                let iv = base.var_bounds(col).ok_or(Error::DimensionMismatch)?;
                let obj = base.obj_coeff(col).ok_or(Error::DimensionMismatch)?;
                let _ = builder.add_var_coeff(iv, obj)?;
            }
            for row in base.all_row_bounds().keys() {
                let iv = base.row_bounds(row).ok_or(Error::DimensionMismatch)?;
                let (cols, coeffs) = base.row(row).ok_or(Error::DimensionMismatch)?;
                let entries: Vec<_> = cols.iter().zip(coeffs).map(|(&c, &v)| (c, v)).collect();
                let _ = builder.add_row_entries_coeff(iv, &entries)?;
            }
            for cut in self.deltas.cuts.active_rows() {
                let entries: Vec<_> = cut
                    .cols()
                    .iter()
                    .zip(cut.coeffs())
                    .map(|(&c, &v)| (c, v))
                    .collect();
                let _ = builder.add_row_entries_coeff(cut.bounds(), &entries)?;
                next_cuts.push(Some(cut.id()));
            }
            let ext_model = builder.build()?;
            self.core.with_extended_model(ext_model, base_rows)?
        };
        let old_cuts = std::mem::replace(&mut self.materialized_cuts, next_cuts);
        self.active_core = next_core;

        let new_rows = self.active_core.model().row_count();
        if old_row_count != new_rows || old_cuts != self.materialized_cuts {
            let next_part = migrate_partition(
                self.active_core.model(),
                &old_snap,
                var_count,
                base_rows,
                &old_cuts,
                &self.materialized_cuts,
            )?;
            warm.reset_from_partition(next_part, var_count, new_rows, policy)?;
        }
        Ok(())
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
    let mut proj = crate::engine::basis::BasisProjector::new(
        new_model.all_var_bounds().iter().map(|(_, &iv)| iv),
        var_count,
        new_rows,
        old_snap,
    )?;
    for lp_col in new_model.all_var_bounds().keys() {
        let bounds = new_model
            .var_bounds(lp_col)
            .ok_or(Error::DimensionMismatch)?;
        proj.copy_nonbasic_var(lp_col, lp_col, bounds)?;
    }
    for row in new_model.all_row_bounds().keys().take(base_rows) {
        let bounds = new_model.row_bounds(row).ok_or(Error::DimensionMismatch)?;
        proj.record_vacated_row(logical_col(var_count, row)?, row, bounds)?;
    }
    for (offset, &cut_slot) in new_cuts.iter().enumerate() {
        let Some(cut_id) = cut_slot else {
            continue;
        };
        let Some(old_offset) = old_cuts.iter().position(|&id| id == Some(cut_id)) else {
            continue;
        };
        let old_row_idx = base_rows.checked_add(old_offset).ok_or_else(|| {
            Error::Capacity(CapacityError::u32_overflow(TableKind::Rows, usize::MAX))
        })?;
        let old_row = LpRow::new(checked_u32(old_row_idx, TableKind::Rows)?);
        let new_row_idx = base_rows.checked_add(offset).ok_or_else(|| {
            Error::Capacity(CapacityError::u32_overflow(TableKind::Rows, usize::MAX))
        })?;
        let new_row = LpRow::new(checked_u32(new_row_idx, TableKind::Rows)?);
        let bounds = new_model
            .row_bounds(new_row)
            .ok_or(Error::DimensionMismatch)?;
        proj.record_vacated_row(logical_col(var_count, old_row)?, new_row, bounds)?;
    }
    let basic_targets =
        old_snap.basic_cols().iter().filter_map(|(_, &old_col)| {
            match classify_col(var_count, old_rows, old_col) {
                Some(ColumnKind::Structural(lp_col)) => Some(lp_col),
                Some(ColumnKind::Logical(_)) | None => None,
            }
        });
    proj.finish(basic_targets)
}
