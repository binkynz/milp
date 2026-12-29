//! Dual simplex ratio candidate collection, pivot preparation/commit, post-pivot queue/weight
//! updates, cost-shift restoration, perturbation, and direct-dot consistency checks.

use milp_core::clock::RunControl;
use milp_core::index::TableKind;
use milp_core::units::PositiveFiniteF64;
use milp_core::util::{f64_max, f64_min};

use super::pricing::{BoxBounds, DualPhase, LeavingRow};
use super::row_heap::dual_row_score;
use super::{DualDriver, reapply_cost_shifts};
use crate::basis::{
    Basis, NonbasicStatus, PivotFtranIo, RefactorReason, RepairMode, SpikeSource, Status,
};
use crate::error::{Error, Stage};
use crate::lp::{ColumnKind, Position};
use crate::simplex::pricing::Tolerances;
use crate::simplex::ratio::DualCandidate;
use crate::simplex::schedule::PricingRule;
use crate::simplex::weights::{WeightOutcome, WeightPivot, WeightState};
use crate::simplex::{
    BfrtFlips, EngineState, PivotOutcome, PivotRequest, SimplexWorkspace, SolveContext,
    apply_pivot_tx,
};

const ACTIVITY_ROUNDOFF: f64 = 1e-11;
const RELAXED_ZERO_FACTOR: f64 = 10.0;
const RELAXED_PIVOT_FACTOR: f64 = 1e-3;

/// Dual ratio-test winner paired with the positive pivot floor that admitted it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DualSelection {
    /// Selected entering candidate column.
    pub(crate) entering: DualCandidate,
    /// Pivot floor used during candidate collection (`pivot_tol`, or relaxed retry floor).
    pub(crate) pivot_floor: PositiveFiniteF64,
}

/// Prepared dual pivot quantities computed before basis mutation so rejected pivots leave
/// `overlay`, `schedule`, and `reduced_costs` untouched.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PreparedDualPivot {
    pub(crate) primal_step: f64,
    pub(crate) dual_step: f64,
    pub(crate) expected: f64,
    pub(crate) entering_rc_shift: Option<f64>,
    pub(crate) tau_work: u64,
}

/// Outcome of a committed dual pivot transaction.
pub(crate) struct CommittedDualPivot {
    pub(crate) pivot: WeightPivot<Position>,
    pub(crate) refactor: Option<RefactorReason>,
}

impl CommittedDualPivot {
    /// Checks whether scaled row activities `A x - s` remain within tolerance of zero.
    pub(super) fn is_primal_consistent(ctx: SolveContext<'_>, state: &EngineState) -> bool {
        let largest = state.iterate.primal_norm_inf();
        let limit = f64_max(1e-7, 100.0 * ctx.policy.zero_tol()) + ACTIVITY_ROUNDOFF * largest;
        state
            .iterate
            .max_primal_residual(ctx.lp)
            .is_ok_and(|res| res.get().total_cmp(&limit).is_le())
    }

    /// Checks whether `ws.rho^T B = e_{leaving.position}^T` within relative tolerance `1e-7`.
    pub(super) fn is_pivot_row_consistent(
        ctx: SolveContext<'_>,
        state: &EngineState,
        leaving: LeavingRow,
        ws: &SimplexWorkspace,
    ) -> Result<bool, Error> {
        let var_count = ctx.lp.var_count();
        let row_count = ctx.lp.row_count();
        let basic_count = state.basis.partition().row_count();
        for pos_idx in 0..basic_count {
            let pos = Position::new(TableKind::IndexTable.check_u32(pos_idx)?);
            let col = state
                .basis
                .partition()
                .basic_col(pos)
                .ok_or(Error::DimensionMismatch)?;
            let mut error = if pos == leaving.position { -1.0 } else { 0.0 };
            let mut magnitude = 1.0;
            match col
                .classify(var_count, row_count)
                .ok_or(Error::DimensionMismatch)?
            {
                ColumnKind::Structural(lp_col) => {
                    let (rows, vals) = ctx.lp.col(lp_col).ok_or(Error::DimensionMismatch)?;
                    for (&row, &entry) in rows.iter().zip(vals) {
                        let mult = ws.rho.get(row).ok_or(Error::DimensionMismatch)?;
                        let term = entry * mult;
                        error += term;
                        magnitude += term.abs();
                    }
                }
                ColumnKind::Logical(row) => {
                    let mult = ws.rho.get(row).ok_or(Error::DimensionMismatch)?;
                    let term = -mult;
                    error += term;
                    magnitude += term.abs();
                }
            }
            if !error.is_finite() || error.abs().total_cmp(&(1e-7 * magnitude)).is_gt() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Collects dual ratio-test candidates and selects the entering column, retrying once with a
    /// relaxed floor if an unbounded genuine sub-`pivot_tol` entry caused `-inf` margin.
    pub(crate) fn select_dual_with_retry(
        ctx: SolveContext<'_>,
        state: &EngineState,
        aux_bounds: Option<BoxBounds>,
        leaving: LeavingRow,
        rule: PricingRule,
        ws: &mut SimplexWorkspace,
    ) -> Result<Option<DualSelection>, Error> {
        let excess = leaving.violation.get();
        let pivot_tol = PositiveFiniteF64::new(ctx.policy.pivot_tol()).map_err(|_| {
            Error::NumericalFailure {
                stage: Stage::Solve,
            }
        })?;
        Self::collect_dual_candidates_with_floor(
            ctx,
            state,
            aux_bounds,
            leaving,
            pivot_tol.get(),
            ws,
        )?;
        if let Some(entering) = ws.ratio.select_dual(rule, excess, leaving.tol)? {
            return Ok(Some(DualSelection {
                entering,
                pivot_floor: pivot_tol,
            }));
        }
        if !excess.is_finite()
            || ws
                .ratio
                .dual_margin(excess)
                .total_cmp(&f64::NEG_INFINITY)
                .is_ne()
        {
            return Ok(None);
        }
        let relaxed_val = f64_max(
            ctx.policy.zero_tol() * RELAXED_ZERO_FACTOR,
            pivot_tol.get() * RELAXED_PIVOT_FACTOR,
        );
        if relaxed_val.total_cmp(&pivot_tol.get()).is_ge() {
            return Ok(None);
        }
        let relaxed_floor =
            PositiveFiniteF64::new(relaxed_val).map_err(|_| Error::NumericalFailure {
                stage: Stage::Solve,
            })?;
        Self::collect_dual_candidates_with_floor(
            ctx,
            state,
            aux_bounds,
            leaving,
            relaxed_floor.get(),
            ws,
        )?;
        Ok(ws
            .ratio
            .select_dual(rule, excess, leaving.tol)?
            .map(|entering| DualSelection {
                entering,
                pivot_floor: relaxed_floor,
            }))
    }

    /// Collects blocking dual ratio-test candidates from `ws.work_row` admitting entries strictly
    /// above `pivot_floor`.
    pub(crate) fn collect_dual_candidates_with_floor(
        ctx: SolveContext<'_>,
        state: &EngineState,
        aux_bounds: Option<BoxBounds>,
        leaving: LeavingRow,
        pivot_floor: f64,
        ws: &mut SimplexWorkspace,
    ) -> Result<(), Error> {
        ws.ratio.clear_dual();
        let dir = leaving.direction().as_f64();
        let zero_tol = ctx.policy.zero_tol();
        let mut rho_norm = 0.0_f64;
        for &row in ws.rho.touched() {
            let mult = ws.rho.get(row).ok_or(Error::DimensionMismatch)?;
            if !mult.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: Stage::Solve,
                });
            }
            rho_norm = f64_max(rho_norm, mult.abs());
        }
        let speck_zero = zero_tol * rho_norm;
        let mut t_max_unbounded = f64::INFINITY;
        for &col in ws.work_row.touched() {
            let status = state
                .basis
                .partition()
                .status(col)
                .ok_or(Error::DimensionMismatch)?;
            let raw = ws.work_row.get(col).ok_or(Error::DimensionMismatch)?;
            if !raw.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: Stage::Solve,
                });
            }
            let oriented = raw * dir;
            let blocks = match status {
                Status::Nonbasic(NonbasicStatus::AtLower) => oriented.total_cmp(&0.0).is_gt(),
                Status::Nonbasic(NonbasicStatus::AtUpper) => oriented.total_cmp(&0.0).is_lt(),
                Status::Nonbasic(NonbasicStatus::Free | NonbasicStatus::SuperBasic) => {
                    oriented != 0.0
                }
                Status::Nonbasic(NonbasicStatus::Fixed) | Status::Basic(_) => false,
            };
            if !blocks {
                continue;
            }
            let abs_oriented = oriented.abs();
            let width = match DualPhase::active_range(ctx.lp, aux_bounds, col)?.width() {
                Some(0.0) => continue,
                Some(w) => PositiveFiniteF64::new(w).ok(),
                None => None,
            };
            if abs_oriented.total_cmp(&pivot_floor).is_le() {
                if abs_oriented.total_cmp(&speck_zero).is_gt()
                    || ctx
                        .lp
                        .is_genuine_row_entry(&ws.rho, col, abs_oriented, zero_tol)
                {
                    let slack = width.map_or(f64::INFINITY, |w| {
                        let prod = abs_oriented * w.get();
                        if prod.is_finite() {
                            prod
                        } else {
                            f64::INFINITY
                        }
                    });
                    ws.ratio.absorb_slack(slack);
                }
                continue;
            }
            if abs_oriented.total_cmp(&speck_zero).is_le()
                && !ctx
                    .lp
                    .is_genuine_row_entry(&ws.rho, col, abs_oriented, zero_tol)
            {
                continue;
            }
            let rc = state.iterate.rc_val_checked(col)?;
            let cost = ctx.lp.min_cost(col).ok_or(Error::DimensionMismatch)?;
            let cand = DualCandidate::try_new(
                col,
                f64_max(rc * oriented.signum(), 0.0),
                oriented,
                Tolerances::dual_at(ctx.policy.dual_tol(), cost),
                width,
            )?;
            if width.is_none() {
                t_max_unbounded = f64_min(t_max_unbounded, cand.relaxed_floor());
            } else if cand.ratio().total_cmp(&t_max_unbounded).is_gt() {
                continue;
            }
            ws.ratio.push_dual(cand);
        }
        Ok(())
    }
}

impl DualDriver<'_> {
    /// Solves `FTRAN` for the entering column, aggregated BFRT bound flips, and dual steepest-edge
    /// `tau`, returning `Some(PreparedDualPivot)` or `None` on pivot disagreement or floor rejection.
    pub(super) fn prepare_pivot(
        &mut self,
        leaving: LeavingRow,
        selection: DualSelection,
        control: &mut RunControl<'_>,
    ) -> Result<Option<PreparedDualPivot>, Error> {
        let entering = selection.entering;
        self.state.basis.ftran_for_pivot(
            self.ctx.lp,
            entering.col(),
            self.ctx.policy,
            PivotFtranIo {
                out: &mut self.ws.alpha,
                scratch: &mut self.ws.solve,
            },
            control,
        )?;
        let pivot = self
            .ws
            .alpha
            .get(leaving.position)
            .ok_or(Error::DimensionMismatch)?;
        let expected = self
            .ws
            .work_row
            .get(entering.col())
            .ok_or(Error::DimensionMismatch)?;
        if !Tolerances::pivots_agree(pivot, expected)
            || pivot.abs().total_cmp(&selection.pivot_floor.get()).is_le()
        {
            self.ws.solve.invalidate_spike();
            return Ok(None);
        }
        self.ws.flip_rhs.clear();
        self.ws.flip_sol.clear();
        if !self.ws.ratio.flips().is_empty() {
            for flip in self.ws.ratio.flips() {
                let delta = flip.signed_delta();
                if let Err(err) =
                    Basis::extract_col_scaled(self.ctx.lp, flip.col(), &mut self.ws.work_col)
                {
                    self.ws.solve.invalidate_spike();
                    return Err(err);
                }
                for &row in self.ws.work_col.touched() {
                    let val = self.ws.work_col.get(row).ok_or(Error::DimensionMismatch)?;
                    self.ws
                        .flip_rhs
                        .accumulate(row, val * delta, |acc, d| acc + d)?;
                }
            }
            if let Err(err) = self.state.basis.ftran_with(
                &self.ws.flip_rhs,
                &mut self.ws.flip_sol,
                self.ctx.policy,
                &mut self.ws.solve,
                control,
            ) {
                self.ws.solve.invalidate_spike();
                return Err(err);
            }
        }
        let mut tau_work = 0_u64;
        if matches!(self.weights.state(), WeightState::SteepestEdge { .. })
            && !self.weights.is_approx_dse()
        {
            let before = control.tallies().work.get();
            if let Err(err) = self.state.basis.ftran_tau(
                &self.ws.rho,
                &mut self.ws.tau,
                self.ctx.policy,
                &mut self.ws.solve,
                control,
            ) {
                self.ws.solve.invalidate_spike();
                return Err(err);
            }
            tau_work = control.tallies().work.get().saturating_sub(before);
        }
        let flipped = self
            .ws
            .flip_sol
            .get(leaving.position)
            .ok_or(Error::DimensionMismatch)?;
        let primal_step = (leaving.excess() - flipped) / pivot;
        let rc_ent = self.state.iterate.rc_val_checked(entering.col())?;
        let (dual_step, entering_rc_shift) = if entering.rc_mag() == 0.0 {
            let cost = self
                .ctx
                .lp
                .min_cost(entering.col())
                .ok_or(Error::DimensionMismatch)?;
            let tol = Tolerances::dual_at(self.ctx.policy.dual_tol(), cost);
            let shift = ((self.overlay.is_shifted() && rc_ent != 0.0)
                || rc_ent.abs().total_cmp(&tol).is_gt())
            .then_some(-rc_ent);
            (0.0, shift)
        } else {
            (leaving.direction().as_f64() * entering.ratio(), None)
        };
        Ok(Some(PreparedDualPivot {
            primal_step,
            dual_step,
            expected,
            entering_rc_shift,
            tau_work,
        }))
    }

    /// Executes the prepared dual pivot via [`apply_pivot_tx`] and applies any deferred entering
    /// cost shift only after the transaction succeeds. Returns `None` on `SingularSlot`.
    pub(super) fn commit_pivot(
        &mut self,
        aux_bounds: Option<BoxBounds>,
        leaving: LeavingRow,
        sel: DualSelection,
        prep: PreparedDualPivot,
        control: &mut RunControl<'_>,
    ) -> Result<Option<CommittedDualPivot>, Error> {
        let leaving_range = DualPhase::active_range(self.ctx.lp, aux_bounds, leaving.col)?;
        let req = PivotRequest {
            leaving: leaving.position,
            entering: sel.entering.col(),
            leaving_target: leaving.leaving_target(leaving_range)?,
            primal_step: prep.primal_step,
            dual_step: prep.dual_step,
            flips: BfrtFlips::count(self.ws.ratio.flips().len()),
            expected_pivot: prep.expected,
            pivot_floor: sel.pivot_floor,
            spike: SpikeSource::CachedIfMatching,
        };
        match apply_pivot_tx(
            self.ctx.lp,
            self.state,
            self.ws,
            req,
            self.ctx.policy,
            control,
        )? {
            PivotOutcome::SingularSlot => Ok(None),
            PivotOutcome::Applied { delta, refactor } => {
                if let Some(shift) = prep.entering_rc_shift {
                    let col_count = self.state.basis.partition().col_count();
                    self.overlay
                        .add_cost_shift(col_count, sel.entering.col(), shift)?;
                }
                Ok(Some(CommittedDualPivot {
                    pivot: WeightPivot {
                        leaving: delta.leaving_pos,
                        entering: delta.entering,
                        pivot_alpha: delta.pivot_elem,
                        ref_norm_sq: 0.0,
                    },
                    refactor,
                }))
            }
        }
    }

    /// Updates the indexed infeasible-row max-heap (incremental vs full rescan) and dual edge
    /// weights after an accepted pivot.
    pub(super) fn finish_pivot(&mut self, pivot: WeightPivot<Position>) -> Result<(), Error> {
        let aux_bounds = self.phase.aux_bounds();
        let outcome =
            self.weights
                .update_dual(pivot, &self.ws.alpha, &self.ws.rho, &self.ws.tau)?;
        self.weights.note_devex_entering(pivot.entering);
        let weights_reset = matches!(outcome, WeightOutcome::ResetRequired);
        if weights_reset {
            self.weights
                .reset_dual(self.ctx.lp, self.state.basis.partition())?;
        }
        let row_count = self.state.basis.partition().row_count();
        let floor = self.weights.floor();
        let dirty_est = self
            .ws
            .ratio
            .changed_rows()
            .len()
            .saturating_add(self.ws.alpha.touched_count());
        if weights_reset || Tolerances::should_full_rescan(dirty_est, row_count) {
            LeavingRow::enqueue_all_infeasible(
                self.ctx.lp,
                self.state,
                self.weights,
                aux_bounds,
                self.ctx.policy.primal_tol(),
                &mut self.ws.row_heap,
            )?;
        } else {
            let primal_tol = self.ctx.policy.primal_tol();
            let mut refresh = |pos: Position| -> Result<(), Error> {
                if let Some(row) =
                    LeavingRow::inspect(self.ctx.lp, self.state, aux_bounds, pos, primal_tol)?
                {
                    let (_, score) = dual_row_score(
                        row.violation,
                        row.tol,
                        self.weights.weight_checked(pos)?,
                        floor,
                    )?;
                    self.ws.row_heap.update(pos, row.col, score)?;
                } else {
                    self.ws.row_heap.remove(pos);
                }
                Ok(())
            };
            for &pos in self.ws.ratio.changed_rows() {
                refresh(pos)?;
            }
            for &pos in self.ws.alpha.touched() {
                refresh(pos)?;
            }
            refresh(pivot.leaving)?;
        }
        Ok(())
    }

    pub(super) fn recompute_primals(
        &mut self,
        aux_bounds: Option<BoxBounds>,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        self.schedule.reset_recompute();
        self.state.iterate.recompute_primal(
            self.ctx.lp,
            &self.state.basis,
            self.ws,
            self.ctx.policy,
            control,
        )?;
        LeavingRow::enqueue_all_infeasible(
            self.ctx.lp,
            self.state,
            self.weights,
            aux_bounds,
            self.ctx.policy.primal_tol(),
            &mut self.ws.row_heap,
        )
    }

    pub(super) fn rebuild_factor(&mut self, control: &mut RunControl<'_>) -> Result<bool, Error> {
        let report = self.state.basis.refactorize_or_repair(
            self.ctx.lp,
            self.ctx.view,
            self.ctx.policy,
            RepairMode::RestingBound,
            &mut self.ws.lu,
            control,
        )?;
        let intact = report.is_intact();
        if !intact {
            self.weights.repair_dual(
                self.ctx.lp,
                self.state.basis.partition(),
                &report.repaired_slots,
            )?;
        }
        Ok(intact)
    }

    pub(super) fn refresh_state(&mut self, control: &mut RunControl<'_>) -> Result<(), Error> {
        self.ws.row_heap.clear_rejected();
        self.ws.ratio.clear_entry_penalties();
        if !self.rebuild_factor(control)? {
            return self.settle_state(control);
        }
        self.state.iterate.recompute_duals(
            self.ctx.lp,
            &self.state.basis,
            self.ws,
            self.ctx.policy,
            control,
        )?;
        if self.phase.is_phase_one() && !self.overlay.is_shifted() {
            if DualPhase::is_real_dual_feasible(
                self.ctx.lp,
                self.state,
                self.ctx.policy.dual_tol(),
            )? {
                self.phase = DualPhase::phase_two(self.ctx.lp);
            }
            if !DualPhase::place_nonbasics(
                self.ctx.lp,
                self.state,
                self.phase.aux_bounds(),
                self.ctx.policy.dual_tol(),
            )? {
                return self.settle_state(control);
            }
            return self.recompute_primals(self.phase.aux_bounds(), control);
        }
        reapply_cost_shifts(self.ctx, self.state, &self.overlay, self.ws, control)?;
        if !DualPhase::place_nonbasics(
            self.ctx.lp,
            self.state,
            self.phase.aux_bounds(),
            self.ctx.policy.dual_tol(),
        )? && !self.shift_dual_violations()?
        {
            return self.settle_state(control);
        }
        self.recompute_primals(self.phase.aux_bounds(), control)
    }

    pub(super) fn settle_state(&mut self, control: &mut RunControl<'_>) -> Result<(), Error> {
        self.overlay.clear();
        self.ws.row_heap.clear_rejected();
        self.ws.ratio.clear_entry_penalties();
        self.state.iterate.recompute_duals(
            self.ctx.lp,
            &self.state.basis,
            self.ws,
            self.ctx.policy,
            control,
        )?;
        self.phase = if DualPhase::is_real_dual_feasible(
            self.ctx.lp,
            self.state,
            self.ctx.policy.dual_tol(),
        )? {
            DualPhase::phase_two(self.ctx.lp)
        } else {
            DualPhase::PhaseOne(BoxBounds::RECESSION)
        };
        let _ = DualPhase::place_nonbasics(
            self.ctx.lp,
            self.state,
            self.phase.aux_bounds(),
            self.ctx.policy.dual_tol(),
        )?;
        self.recompute_primals(self.phase.aux_bounds(), control)
    }
}
