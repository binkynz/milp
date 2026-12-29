//! [`ActiveProblem`] owner bundling base model core, mutable bound/cut deltas, and one
//! dimension-locked [`MaterializedState`] (active core, scaled LP, materialized cut IDs, and
//! warm-start engine) updated atomically on cut rebuilds and eagerly in `O(1)`/`O(Δ)` on bound
//! and objective edits.

use std::sync::Arc;

use milp_core::clock::RunControl;
use milp_core::coord::{CutId, LpCol, LpRow};
use milp_core::domain::{BoundSide, Coeff, Endpoint, Interval, ObjSense};
use milp_core::exec::Execution;
use milp_core::index::{CapacityError, TableKind};
use milp_core::units::FiniteF64;

use crate::basis::{BasisSnapshot, Partition};
use crate::engine::{
    ActiveRefs, Driver, FrozenProblem, SolveEnv, SolveOutcome, WarmEngine, WarmSnapshot,
};
use crate::error::{Error, Stage};
use crate::lp::{
    Col, ColumnKind, CutRow, LpDeltas, Model, ScaledLp, SharedLpCore, TrailMark, WorkingView,
};
use crate::policy::Policy;
use crate::simplex::SimplexWorkspace;

/// Dimension-locked materialized LP state swapped as a single atomic unit on cut rebuilds.
#[derive(Debug)]
struct MaterializedState {
    active_core: Arc<SharedLpCore>,
    scaled_lp: Arc<ScaledLp>,
    materialized_cuts: Vec<CutId>,
    warm: WarmEngine,
}

impl MaterializedState {
    fn fork(&self) -> Self {
        Self {
            active_core: Arc::clone(&self.active_core),
            scaled_lp: Arc::clone(&self.scaled_lp),
            materialized_cuts: self.materialized_cuts.clone(),
            warm: self.warm.clone(),
        }
    }
}

/// Active LP state separating immutable `Arc`-shared model cores from mutable bound/cut deltas
/// and one dimension-locked [`MaterializedState`].
#[derive(Debug)]
pub(super) struct ActiveProblem {
    core: Arc<SharedLpCore>,
    deltas: LpDeltas,
    cuts_dirty: bool,
    mat: MaterializedState,
}

impl ActiveProblem {
    pub(super) fn new(model: Model, policy: &Policy) -> Result<Self, Error> {
        let core = SharedLpCore::new(model, policy)?;
        let scaled_lp = core.scaled_arc();
        let deltas = LpDeltas::from_model(core.model())?;
        let warm = WarmEngine::logical(WorkingView::from_model(core.model()), policy)?;
        Ok(Self {
            mat: MaterializedState {
                active_core: Arc::clone(&core),
                scaled_lp,
                materialized_cuts: Vec::new(),
                warm,
            },
            core,
            deltas,
            cuts_dirty: false,
        })
    }

    pub(super) fn fork(&self) -> Self {
        Self {
            core: Arc::clone(&self.core),
            deltas: self.deltas.clone(),
            cuts_dirty: self.cuts_dirty,
            mat: self.mat.fork(),
        }
    }

    pub(super) fn base_model(&self) -> &Model {
        self.core.model()
    }

    pub(super) fn active_core(&self) -> &SharedLpCore {
        &self.mat.active_core
    }

    pub(super) fn active_lp(&self) -> &ScaledLp {
        &self.mat.scaled_lp
    }

    pub(super) const fn warm(&self) -> &WarmEngine {
        &self.mat.warm
    }

    pub(super) fn snapshot_warm(&self) -> WarmSnapshot {
        self.mat.warm.snapshot_warm()
    }

    pub(super) fn swap_probe_warm(&mut self, snap: &mut WarmSnapshot) {
        self.mat.warm.swap_snapshot(snap);
    }

    pub(super) fn split_solve(
        &mut self,
    ) -> (&SharedLpCore, &ScaledLp, WorkingView<'_>, &mut WarmEngine) {
        let view = WorkingView::from_parts(
            self.mat.active_core.model(),
            (!self.deltas.bounds().is_empty()).then_some(self.deltas.bounds()),
            self.deltas.obj_override(),
        );
        (
            &self.mat.active_core,
            &self.mat.scaled_lp,
            view,
            &mut self.mat.warm,
        )
    }

    /// Materializes pending cuts and dispatches to `engine::Driver::solve`, constructing an
    /// immutable [`FrozenProblem`] lazily only when concurrent execution is chosen.
    pub(super) fn solve(
        &mut self,
        ws: &mut SimplexWorkspace,
        policy: &Policy,
        exec: &Execution,
        control: &mut RunControl<'_>,
    ) -> Result<SolveOutcome, Error> {
        self.ensure_materialized(policy)?;
        let has_cuts = self.deltas.cuts().active_count() > 0;
        let deltas = &self.deltas;
        let active_core = &self.mat.active_core;
        let scaled_lp = &self.mat.scaled_lp;
        let warm = &mut self.mat.warm;
        let view = WorkingView::from_parts(
            active_core.model(),
            (!deltas.bounds().is_empty()).then_some(deltas.bounds()),
            deltas.obj_override(),
        );
        let refs = ActiveRefs {
            core: active_core,
            lp: scaled_lp,
            view,
            has_cuts,
        };
        let freeze = || {
            let bounds = (!deltas.bounds().is_empty()).then(|| Arc::new(deltas.bounds().clone()));
            let obj_override = deltas.obj_override().map(Arc::from);
            FrozenProblem::from_parts(
                Arc::clone(active_core),
                Arc::clone(scaled_lp),
                bounds,
                obj_override,
                has_cuts,
            )
        };
        Driver::solve(refs, freeze, warm, ws, SolveEnv { policy, exec }, control)
    }

    /// Restores `snapshot` atomically with zero `ScaledLp` cloning, invalidating cached LU
    /// factors and edge weights.
    pub(super) fn restore_basis(
        &mut self,
        snapshot: &BasisSnapshot,
        policy: &Policy,
    ) -> Result<(), Error> {
        self.ensure_materialized(policy)?;
        let model = self.mat.active_core.model();
        if snapshot.row_count() != model.row_count()
            || snapshot.col_status().len() != model.col_count()
        {
            return Err(Error::DimensionMismatch);
        }
        self.mat.warm.restore_basis(&self.mat.scaled_lp, snapshot)
    }

    pub(super) const fn active_cut_count(&self) -> usize {
        self.deltas.cuts().active_count()
    }

    pub(super) fn materialized_cuts(&self) -> &[CutId] {
        &self.mat.materialized_cuts
    }

    /// Live active cut rows mapped to their [`CutId`]s, always matching [`Self::active_cut_count`].
    pub(super) fn active_cuts(&self) -> Vec<(LpRow, CutId)> {
        let base_rows = self.core.model().row_count();
        self.deltas
            .cuts()
            .active_rows()
            .enumerate()
            .filter_map(|(offset, cut)| {
                let row_idx = u32::try_from(base_rows.saturating_add(offset)).ok()?;
                Some((LpRow::new(row_idx), cut.id()))
            })
            .collect()
    }

    /// Atomically replaces objective coefficients and invalidates warm edge weights on change.
    /// Pre-scales every entry before mutating `deltas` or `scaled_lp` so mid-loop failures leave
    /// state completely untouched.
    pub(super) fn set_obj_override(&mut self, costs: &[i64]) -> Result<bool, Error> {
        let base = self.core.model();
        if costs.len() != base.var_count() {
            return Err(Error::DimensionMismatch);
        }
        let mut parsed = Vec::with_capacity(costs.len());
        for &c in costs {
            parsed.push(Model::parse_coeff(c)?);
        }
        if self.deltas.obj_override() == Some(parsed.as_slice()) {
            return Ok(false);
        }

        let pre_scaled = if self.cuts_dirty {
            None
        } else {
            let sense = base.sense();
            let scaling = self.mat.active_core.scaling();
            let mut scaled_costs = Vec::with_capacity(parsed.len());
            for (lp_col, &c) in base.all_var_bounds().keys().zip(&parsed) {
                let min_c = match sense {
                    ObjSense::Minimize => c,
                    ObjSense::Maximize => -c,
                };
                let s = scaling
                    .scale_cost(lp_col, min_c)
                    .ok_or(Error::DimensionMismatch)?;
                let finite = FiniteF64::new(s).map_err(|_| Error::NumericalFailure {
                    stage: Stage::Scaling,
                })?;
                scaled_costs.push((Col::structural(lp_col), finite));
            }
            Some(scaled_costs)
        };

        let changed = self.deltas.set_obj_override_slice(base, costs)?;
        debug_assert!(changed);
        if let Some(scaled_costs) = pre_scaled {
            let lp = Arc::make_mut(&mut self.mat.scaled_lp);
            for (col, cost) in scaled_costs {
                lp.set_cost_raw(col, cost);
            }
        }
        self.mat.warm.invalidate_weights();
        Ok(true)
    }

    /// Clears any active objective override, reverting eagerly and invalidating warm edge weights.
    pub(super) fn clear_obj_override(&mut self) -> bool {
        let changed = self.deltas.clear_obj_override();
        if changed {
            if !self.cuts_dirty {
                let base_costs = self.mat.active_core.scaled().min_costs();
                let lp = Arc::make_mut(&mut self.mat.scaled_lp);
                for lp_col in self.core.model().all_var_bounds().keys() {
                    let ext = Col::structural(lp_col);
                    if let Some(&cost) = base_costs.get(ext) {
                        lp.set_cost_raw(ext, cost);
                    }
                }
            }
            self.mat.warm.invalidate_weights();
        }
        changed
    }

    pub(super) const fn mark(&self) -> TrailMark {
        self.deltas.bounds().mark()
    }

    pub(super) fn undo(&mut self, mark: TrailMark) {
        if self.deltas.bounds().mark() == mark {
            return;
        }
        if self.cuts_dirty {
            self.deltas.bounds_mut().undo(mark);
            return;
        }
        let var_count = self.core.model().var_count();
        let row_count = self.core.model().row_count();
        let base_scaled = self.mat.active_core.scaled();
        let scaling = self.mat.active_core.scaling();
        let lp = Arc::make_mut(&mut self.mat.scaled_lp);
        let warm = &mut self.mat.warm;
        self.deltas
            .bounds_mut()
            .undo_with(mark, |col, prev| match prev {
                None => {
                    if let Some(range) = base_scaled.col_bounds(col) {
                        lp.set_col_bound_raw(col, range);
                        let res = warm.sanitize_col(col, lp);
                        debug_assert!(res.is_ok(), "dimension-locked sanitize_col must succeed");
                    }
                }
                Some(iv) => {
                    let updated = match col.classify(var_count, row_count) {
                        Some(ColumnKind::Structural(lp_col)) => {
                            let res = lp.update_col_bound(lp_col, iv, scaling);
                            debug_assert!(
                                res.is_ok(),
                                "previously validated column bound must scale"
                            );
                            res.is_ok()
                        }
                        Some(ColumnKind::Logical(lp_row)) => {
                            let res = lp.update_row_bound(lp_row, iv, scaling);
                            debug_assert!(res.is_ok(), "previously validated row bound must scale");
                            res.is_ok()
                        }
                        None => false,
                    };
                    if updated {
                        let res = warm.sanitize_col(col, lp);
                        debug_assert!(res.is_ok(), "dimension-locked sanitize_col must succeed");
                    }
                }
            });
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
        let ext = Col::structural(col);
        let prev_mark = self.deltas.bounds().mark();
        let prev_range = self.mat.scaled_lp.col_bounds(ext);
        let changed = self.deltas.bounds_mut().tighten(ext, side, bound, base)?;
        if changed && !self.cuts_dirty {
            let iv = self.deltas.bounds().effective(ext, base);
            let scaling = self.mat.active_core.scaling();
            let lp = Arc::make_mut(&mut self.mat.scaled_lp);
            if let Err(err) = lp.update_col_bound(col, iv, scaling) {
                self.deltas.bounds_mut().undo(prev_mark);
                return Err(err);
            }
            if let Err(err) = self.mat.warm.sanitize_col(ext, lp) {
                if let Some(old) = prev_range {
                    lp.set_col_bound_raw(ext, old);
                }
                self.deltas.bounds_mut().undo(prev_mark);
                return Err(err);
            }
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
        let ext = Col::logical(self.core.model().var_count(), row)?;
        let prev_mark = self.deltas.bounds().mark();
        let prev_range = self.mat.scaled_lp.col_bounds(ext);
        let changed = self.deltas.bounds_mut().tighten(ext, side, bound, base)?;
        if changed && !self.cuts_dirty {
            let iv = self.deltas.bounds().effective(ext, base);
            let scaling = self.mat.active_core.scaling();
            let lp = Arc::make_mut(&mut self.mat.scaled_lp);
            if let Err(err) = lp.update_row_bound(row, iv, scaling) {
                self.deltas.bounds_mut().undo(prev_mark);
                return Err(err);
            }
            if let Err(err) = self.mat.warm.sanitize_col(ext, lp) {
                if let Some(old) = prev_range {
                    lp.set_col_bound_raw(ext, old);
                }
                self.deltas.bounds_mut().undo(prev_mark);
                return Err(err);
            }
        }
        Ok(changed)
    }

    pub(super) fn add_row(
        &mut self,
        bounds: Interval<i64>,
        entries: &[(LpCol, i64)],
    ) -> Result<CutId, Error> {
        let id = self.deltas.cuts_mut().add_row(bounds, entries)?;
        self.cuts_dirty = true;
        Ok(id)
    }

    pub(super) fn deactivate_row(&mut self, id: CutId) -> Result<bool, Error> {
        let changed = self.deltas.cuts_mut().deactivate_row(id)?;
        if changed {
            self.cuts_dirty = true;
        }
        Ok(changed)
    }

    /// Compacts inactive cuts without recycling [`CutId`]s and returns the number removed.
    pub(super) fn compact_rows(&mut self) -> usize {
        self.deltas.cuts_mut().compact()
    }

    pub(super) fn add_rows(&mut self, rows: &[CutRow<'_>]) -> Result<Vec<CutId>, Error> {
        let ids = self.deltas.cuts_mut().add_batch(rows)?;
        if !ids.is_empty() {
            self.cuts_dirty = true;
        }
        Ok(ids)
    }

    pub(super) fn deactivate_rows(&mut self, ids: &[CutId]) -> Result<usize, Error> {
        let changed_count = self.deltas.cuts_mut().deactivate_batch(ids)?;
        if changed_count > 0 {
            self.cuts_dirty = true;
        }
        Ok(changed_count)
    }

    /// Materializes pending cut additions/deactivations atomically: builds the complete next
    /// [`MaterializedState`] before performing one single state swap.
    pub(super) fn ensure_materialized(&mut self, policy: &Policy) -> Result<(), Error> {
        if !self.cuts_dirty {
            return Ok(());
        }
        let next_state = self.build_next_materialized(policy)?;
        self.mat = next_state;
        self.cuts_dirty = false;
        Ok(())
    }

    fn build_next_materialized(&self, policy: &Policy) -> Result<MaterializedState, Error> {
        let base = self.core.model();
        let old_snap = self.mat.warm.basis_snapshot();
        let old_row_count = self.mat.active_core.model().row_count();
        let var_count = base.var_count();
        let base_rows = base.row_count();
        let mut next_cuts = Vec::new();

        let next_core = if self.deltas.cuts().active_count() == 0 {
            Arc::clone(&self.core)
        } else {
            let mut builder = Model::builder().with_sense(base.sense());
            builder.set_obj_offset_coeff(base.obj_offset());
            for col in base.all_var_bounds().keys() {
                let iv = base.var_bounds(col).ok_or(Error::DimensionMismatch)?;
                let obj = base.obj_coeff(col).ok_or(Error::DimensionMismatch)?;
                let _ = builder.add_var_coeff(iv, obj)?;
            }
            let mut entries_buf: Vec<(LpCol, Coeff)> = Vec::new();
            for row in base.all_row_bounds().keys() {
                let iv = base.row_bounds(row).ok_or(Error::DimensionMismatch)?;
                let (cols, coeffs) = base.row(row).ok_or(Error::DimensionMismatch)?;
                entries_buf.clear();
                entries_buf.extend(cols.iter().zip(coeffs).map(|(&c, &v)| (c, v)));
                let _ = builder.add_row_entries_coeff(iv, &entries_buf)?;
            }
            for cut in self.deltas.cuts().active_rows() {
                let _ = builder.add_row_entries_coeff(cut.bounds(), cut.entries())?;
                next_cuts.push(cut.id());
            }
            let ext_model = builder.build()?;
            self.core.with_extended_model(ext_model, base_rows)?
        };

        let next_view = WorkingView::from_parts(
            next_core.model(),
            (!self.deltas.bounds().is_empty()).then_some(self.deltas.bounds()),
            self.deltas.obj_override(),
        );
        let next_scaled = if self.deltas.bounds().is_empty() && self.deltas.obj_override().is_none()
        {
            next_core.scaled_arc()
        } else {
            Arc::new(
                next_core
                    .scaled()
                    .refresh_bounds_and_costs(next_view, next_core.scaling())?,
            )
        };

        let new_rows = next_core.model().row_count();
        let mut next_warm = if old_row_count != new_rows || self.mat.materialized_cuts != next_cuts
        {
            let next_part = Self::migrate_partition(
                next_core.model(),
                &old_snap,
                var_count,
                base_rows,
                &self.mat.materialized_cuts,
                &next_cuts,
            )?;
            WarmEngine::from_partition_migrated(next_part, var_count, new_rows, policy)?
        } else {
            self.mat.warm.clone()
        };
        next_warm.sync_bounds(&next_scaled)?;

        Ok(MaterializedState {
            active_core: next_core,
            scaled_lp: next_scaled,
            materialized_cuts: next_cuts,
            warm: next_warm,
        })
    }
    /// Migrates a warm basis partition across appended/deactivated cut rows.
    ///
    /// New cut rows keep their logical slack basic so warm dual re-solve preserves the full base
    /// basis verbatim; surviving nonbasic base/cut logical slots absorb previously basic
    /// structural columns in canonical order.
    fn migrate_partition(
        new_model: &Model,
        old_snap: &BasisSnapshot,
        var_count: usize,
        base_rows: usize,
        old_cuts: &[CutId],
        new_cuts: &[CutId],
    ) -> Result<Partition, Error> {
        let new_rows = new_model.row_count();
        let old_rows = old_snap.row_count();
        let mut proj = crate::basis::BasisProjector::new(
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
            proj.record_vacated_row(Col::logical(var_count, row)?, row, bounds)?;
        }
        for (offset, &cut_id) in new_cuts.iter().enumerate() {
            let Some(old_offset) = old_cuts.iter().position(|&id| id == cut_id) else {
                continue;
            };
            let old_row_idx = base_rows.checked_add(old_offset).ok_or_else(|| {
                Error::Capacity(CapacityError::u32_overflow(TableKind::Rows, usize::MAX))
            })?;
            let old_row = LpRow::new(TableKind::Rows.check_u32(old_row_idx)?);
            let new_row_idx = base_rows.checked_add(offset).ok_or_else(|| {
                Error::Capacity(CapacityError::u32_overflow(TableKind::Rows, usize::MAX))
            })?;
            let new_row = LpRow::new(TableKind::Rows.check_u32(new_row_idx)?);
            let bounds = new_model
                .row_bounds(new_row)
                .ok_or(Error::DimensionMismatch)?;
            proj.record_vacated_row(Col::logical(var_count, old_row)?, new_row, bounds)?;
        }
        let basic_targets =
            old_snap.basic_cols().iter().filter_map(|(_, &old_col)| {
                match old_col.classify(var_count, old_rows) {
                    Some(ColumnKind::Structural(lp_col)) => Some(lp_col),
                    Some(ColumnKind::Logical(_)) | None => None,
                }
            });
        proj.finish(basic_targets)
    }
}
