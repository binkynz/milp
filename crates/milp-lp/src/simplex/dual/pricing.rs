//! Dual simplex auxiliary Phase-I box bounds, leaving-row selection (with BUG-3-fixed
//! order-independent unweighted fallback), nonbasic placement, cutoff check, and sparse ray hints.

use milp_core::clock::{CounterFamily, Ops, RunControl, StopKind};
use milp_core::coord::{LpCol, LpRow};
use milp_core::domain::BoundSide;
use milp_core::index::TableKind;
use milp_core::positive_finite_f64;
use milp_core::sparse::Scattered;
use milp_core::units::{FiniteF64, PositiveFiniteF64, Sign};
use milp_core::util::f64_max;

use super::DualDriver;
use super::row_heap::{InfeasibleRowHeap, dual_row_score};
use crate::basis::Status;
use crate::error::{Error, Stage};
use crate::lp::{Col, ColumnKind, Position, ScaledLp, ScaledRange};
use crate::simplex::pricing::Tolerances;
use crate::simplex::schedule::PricingRule;
use crate::simplex::weights::{DseSwitch, EdgeWeightEngine};
use crate::simplex::{EngineState, Iterate, LeavingTarget};

const MIN_TOL_DENOM: f64 = 1e-12;

/// Active phase of dual simplex encoding Phase-I box bounds vs Phase-II cost norm.
#[derive(Clone, Copy, Debug)]
pub(crate) enum DualPhase {
    /// Phase I using auxiliary recession box bounds.
    PhaseOne(BoxBounds),
    /// Phase II using real working bounds and cached objective norm `||c||_inf`.
    PhaseTwo { cost_norm: f64 },
}

impl DualPhase {
    /// Constructs Phase II caching `||c||_inf` from `lp`.
    #[must_use]
    pub(crate) fn phase_two(lp: &ScaledLp) -> Self {
        Self::PhaseTwo {
            cost_norm: lp.cost_norm_inf(),
        }
    }

    /// Returns `Some(boxes)` during Phase I or `None` during Phase II.
    #[must_use]
    pub(crate) const fn aux_bounds(self) -> Option<BoxBounds> {
        match self {
            Self::PhaseOne(boxes) => Some(boxes),
            Self::PhaseTwo { .. } => None,
        }
    }

    /// Returns `true` during Phase I.
    #[must_use]
    pub(crate) const fn is_phase_one(self) -> bool {
        matches!(self, Self::PhaseOne(_))
    }

    /// Cached objective norm in Phase II, or computed from `lp` on rare Phase-I stall paths.
    #[must_use]
    pub(crate) fn cost_norm(self, lp: &ScaledLp) -> f64 {
        match self {
            Self::PhaseTwo { cost_norm } => cost_norm,
            Self::PhaseOne(_) => lp.cost_norm_inf(),
        }
    }
}

/// Auxiliary Phase-I box bounds derived infallibly in O(1) from each column's working interval.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BoxBounds {
    free: PositiveFiniteF64,
    one_sided: PositiveFiniteF64,
}

impl BoxBounds {
    /// Standard recession boxes encouraging free columns into the basis.
    pub(crate) const RECESSION: Self = Self {
        free: positive_finite_f64!(1000.0),
        one_sided: positive_finite_f64!(1.0),
    };

    /// Relaxes `range` to its finite Phase-I box (infallible).
    #[must_use]
    pub(crate) fn relax(self, range: ScaledRange) -> ScaledRange {
        let zero = FiniteF64::ZERO;
        let (lo, hi) = match (range.is_lower_finite(), range.is_upper_finite()) {
            (true, true) => (zero, zero),
            (true, false) => (zero, self.one_sided.as_finite()),
            (false, true) => (FiniteF64::new(-self.one_sided.get()).unwrap_or(zero), zero),
            (false, false) => (
                FiniteF64::new(-self.free.get()).unwrap_or(zero),
                self.free.as_finite(),
            ),
        };
        ScaledRange::from_finite_box(lo, hi)
    }
}

/// Selected primal-infeasible basic row leaving the basis in one dual simplex pivot.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LeavingRow {
    /// Basis slot index.
    pub(crate) position: Position,
    /// Basic extended column currently occupying `position`.
    pub(crate) col: Col,
    /// Violated bound side (`Lower` or `Upper`).
    pub(crate) side: BoundSide,
    /// Violated bound endpoint value (`lower` or `upper`).
    pub(crate) bound: f64,
    /// Strictly positive violation magnitude `|x - bound|`.
    pub(crate) violation: PositiveFiniteF64,
    /// Effective primal feasibility tolerance at `bound`.
    pub(crate) tol: f64,
}

impl LeavingRow {
    /// Sign of the violation (`Pos` above upper bound, `Neg` below lower bound).
    #[must_use]
    pub(super) const fn direction(self) -> Sign {
        match self.side {
            BoundSide::Upper => Sign::Pos,
            BoundSide::Lower => Sign::Neg,
        }
    }

    /// Signed violation `x - bound` (`< 0` below lower, `> 0` above upper).
    #[must_use]
    pub(crate) const fn excess(self) -> f64 {
        match self.side {
            BoundSide::Upper => self.violation.get(),
            BoundSide::Lower => -self.violation.get(),
        }
    }

    /// Typed leaving target assigned after the column exits the basis.
    pub(super) fn leaving_target(self, range: ScaledRange) -> Result<LeavingTarget, Error> {
        LeavingTarget::from_side(range.is_fixed(), self.side, self.bound)
    }
}

impl DualPhase {
    /// Active range lookup respecting optional Phase-I box bounds.
    pub(super) fn active_range(
        lp: &ScaledLp,
        aux_bounds: Option<BoxBounds>,
        col: Col,
    ) -> Result<ScaledRange, Error> {
        let raw = lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;
        Ok(match aux_bounds {
            Some(boxes) => boxes.relax(raw),
            None => raw,
        })
    }

    /// Returns `true` when every nonbasic column has a dual-feasible resting status under
    /// the real working bounds (without mutating statuses).
    pub(super) fn is_real_dual_feasible(
        lp: &ScaledLp,
        state: &EngineState,
        base_dual_tol: f64,
    ) -> Result<bool, Error> {
        for (col, &status) in state.basis.partition().col_status().iter() {
            let Some(nb) = status.as_nonbasic() else {
                continue;
            };
            let rc = state.iterate.rc_val_checked(col)?;
            if !rc.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: Stage::Solve,
                });
            }
            let cost = lp.min_cost(col).ok_or(Error::DimensionMismatch)?;
            let tol = Tolerances::dual_at(base_dual_tol, cost);
            let range = lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;
            let resting = range.place_nonbasic_status(Some(nb), rc, tol);
            if resting.dual_violation(rc, tol).total_cmp(&0.0).is_gt() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Places every nonbasic column at a dual-feasible resting bound under the active
    /// range (real working bounds or Phase-I box bounds). Returns `false` if any column remains
    /// dual-infeasible.
    pub(super) fn place_nonbasics(
        lp: &ScaledLp,
        state: &mut EngineState,
        aux_bounds: Option<BoxBounds>,
        base_dual_tol: f64,
    ) -> Result<bool, Error> {
        let mut feasible = true;
        let col_count = state.basis.partition().col_count();
        for idx in 0..col_count {
            let col = Col::new(TableKind::Columns.check_u32(idx)?);
            let Some(nb) = state
                .basis
                .partition()
                .status(col)
                .ok_or(Error::DimensionMismatch)?
                .as_nonbasic()
            else {
                continue;
            };
            let range = Self::active_range(lp, aux_bounds, col)?;
            let rc = state.iterate.rc_val_checked(col)?;
            if !rc.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: Stage::Solve,
                });
            }
            let cost = lp.min_cost(col).ok_or(Error::DimensionMismatch)?;
            let tol = Tolerances::dual_at(base_dual_tol, cost);
            let target = range.place_nonbasic_status(Some(nb), rc, tol);
            if target.dual_violation(rc, tol).total_cmp(&0.0).is_gt() {
                feasible = false;
            }
            state.basis.set_nonbasic_status(col, target)?;
            state
                .iterate
                .set_primal(col, range.resting_value(target)?)?;
        }
        Ok(feasible)
    }

    /// Restores nonbasic columns whose Phase-I box status is invalid under real working bounds
    /// without mutating primal values.
    pub(crate) fn normalize_nonbasic_statuses(
        lp: &ScaledLp,
        state: &mut EngineState,
    ) -> Result<(), Error> {
        let col_count = state.basis.partition().col_count();
        for idx in 0..col_count {
            let col = Col::new(TableKind::Columns.check_u32(idx)?);
            let Some(nb) = state
                .basis
                .partition()
                .status(col)
                .and_then(Status::as_nonbasic)
            else {
                continue;
            };
            let range = lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;
            let next = nb.sanitize(range);
            if next != nb {
                state.basis.set_nonbasic_status(col, next)?;
            }
        }
        Ok(())
    }

    /// Checks whether a Phase-I optimal zero-violation iterate yields a valid dual Farkas ray hint
    /// from the oriented `BTRAN` vector `rho` (returning `None` if uncertified or zero).
    pub(super) fn build_farkas_hint(
        rho: &Scattered<LpRow, f64>,
        leaving_dir: Sign,
        zero_tol: f64,
    ) -> Option<Vec<(LpRow, f64)>> {
        let mut norm = 0.0_f64;
        for &row in rho.touched() {
            let val = rho.get(row)?;
            if !val.is_finite() {
                return None;
            }
            norm = f64_max(norm, val.abs());
        }
        if norm.total_cmp(&zero_tol).is_le() {
            return None;
        }
        let scale = leaving_dir.as_f64() / norm;
        let mut ray = Vec::with_capacity(rho.touched_count());
        for &row in rho.touched() {
            let val = rho.get(row)? * scale;
            if val.abs().total_cmp(&zero_tol).is_gt() {
                ray.push((row, val));
            }
        }
        ray.sort_unstable_by_key(|&(row, _)| row);
        (!ray.is_empty()).then_some(ray)
    }

    /// Builds a sparse normalized primal recession-ray hint from a box-phase iterate if its
    /// minimization objective rate `c_min^T x` is strictly negative.
    pub(super) fn build_recession_ray_hint(
        lp: &ScaledLp,
        state: &EngineState,
        snap_tol: f64,
    ) -> Option<Vec<(LpCol, f64)>> {
        let var_count = lp.var_count();
        let row_count = lp.row_count();
        let mut rate = 0.0_f64;
        let mut norm = 0.0_f64;
        let mut ray = Vec::new();
        for col_idx in 0..var_count {
            let raw = u32::try_from(col_idx).ok()?;
            let col = Col::new(raw);
            let Some(ColumnKind::Structural(lp_col)) = col.classify(var_count, row_count) else {
                return None;
            };
            let val = state.iterate.primal_val(col)?;
            if !val.is_finite() {
                return None;
            }
            if val.abs().total_cmp(&snap_tol).is_le() {
                continue;
            }
            rate += lp.min_cost(col)? * val;
            norm = f64_max(norm, val.abs());
            ray.push((lp_col, val));
        }
        if !rate.is_finite() || rate.total_cmp(&0.0).is_ge() || norm.total_cmp(&snap_tol).is_le() {
            return None;
        }
        for (_, val) in &mut ray {
            *val /= norm;
        }
        (!ray.is_empty()).then_some(ray)
    }
}

impl LeavingRow {
    /// Inspects basic slot `position` and returns a [`LeavingRow`] if its primal value violates
    /// either active bound past tolerance.
    pub(crate) fn inspect(
        lp: &ScaledLp,
        state: &EngineState,
        aux_bounds: Option<BoxBounds>,
        position: Position,
        base_primal_tol: f64,
    ) -> Result<Option<Self>, Error> {
        let col = state
            .basis
            .partition()
            .basic_col(position)
            .ok_or(Error::DimensionMismatch)?;
        let x = state.iterate.primal_val_checked(col)?;
        if !x.is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::Solve,
            });
        }
        let range = DualPhase::active_range(lp, aux_bounds, col)?;
        if range.is_lower_finite() {
            let lo = range.lower();
            let diff = lo - x;
            if !diff.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: Stage::Solve,
                });
            }
            let tol = Tolerances::primal_at(base_primal_tol, lo);
            if diff.total_cmp(&tol).is_gt() {
                let violation =
                    PositiveFiniteF64::new(diff).map_err(|_| Error::NumericalFailure {
                        stage: Stage::Solve,
                    })?;
                return Ok(Some(Self {
                    position,
                    col,
                    side: BoundSide::Lower,
                    bound: lo,
                    violation,
                    tol,
                }));
            }
        }
        if range.is_upper_finite() {
            let hi = range.upper();
            let diff = x - hi;
            if !diff.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: Stage::Solve,
                });
            }
            let tol = Tolerances::primal_at(base_primal_tol, hi);
            if diff.total_cmp(&tol).is_gt() {
                let violation =
                    PositiveFiniteF64::new(diff).map_err(|_| Error::NumericalFailure {
                        stage: Stage::Solve,
                    })?;
                return Ok(Some(Self {
                    position,
                    col,
                    side: BoundSide::Upper,
                    bound: hi,
                    violation,
                    tol,
                }));
            }
        }
        Ok(None)
    }

    /// Rebuilds the indexed infeasible-row max-heap by scanning every basis slot.
    pub(crate) fn enqueue_all_infeasible(
        lp: &ScaledLp,
        state: &EngineState,
        weights: &EdgeWeightEngine<Position, DseSwitch>,
        aux_bounds: Option<BoxBounds>,
        primal_tol: f64,
        row_heap: &mut InfeasibleRowHeap,
    ) -> Result<(), Error> {
        let row_count = state.basis.partition().row_count();
        row_heap.ensure_dim(lp.row_count_u32())?;
        row_heap.clear();
        let floor = weights.floor();
        for idx in 0..row_count {
            let pos = Position::new(TableKind::IndexTable.check_u32(idx)?);
            if row_heap.is_rejected(pos) {
                continue;
            }
            if let Some(row) = Self::inspect(lp, state, aux_bounds, pos, primal_tol)? {
                let (_, score) =
                    dual_row_score(row.violation, row.tol, weights.weight_checked(pos)?, floor)?;
                row_heap.update(pos, row.col, score)?;
            }
        }
        Ok(())
    }

    /// Selects the leaving primal-infeasible row using the indexed max-heap, falling back to an
    /// order-independent two-tier scan when large weights hide a truly infeasible row.
    #[expect(
        clippy::too_many_arguments,
        reason = "shared by DualDriver::select_leaving and unit tests without single-use env structs"
    )]
    pub(crate) fn select(
        lp: &ScaledLp,
        state: &EngineState,
        weights: &EdgeWeightEngine<Position, DseSwitch>,
        aux_bounds: Option<BoxBounds>,
        primal_tol: f64,
        rule: PricingRule,
        row_heap: &mut InfeasibleRowHeap,
        control: &mut RunControl<'_>,
    ) -> Result<Option<Self>, Error> {
        let floor = weights.floor();
        let mut ops = 0_u64;

        if rule == PricingRule::Bland {
            let mut best: Option<Self> = None;
            for entry in row_heap.entries() {
                ops = ops.saturating_add(1);
                if row_heap.is_rejected(entry.pos) {
                    continue;
                }
                let Some(row) = Self::inspect(lp, state, aux_bounds, entry.pos, primal_tol)? else {
                    continue;
                };
                if best.is_none_or(|cur| row.col < cur.col) {
                    best = Some(row);
                }
            }
            let _ = control.record(CounterFamily::Scan, Ops::new(ops.max(1)));
            return Ok(best);
        }

        while let Some(top) = row_heap.pop_best() {
            ops = ops.saturating_add(1);
            if row_heap.is_rejected(top.pos) {
                continue;
            }
            let Some(row) = Self::inspect(lp, state, aux_bounds, top.pos, primal_tol)? else {
                continue;
            };
            let w = f64_max(weights.weight_checked(top.pos)?, floor.get());
            let (_, score) = dual_row_score(row.violation, row.tol, w, floor)?;
            if score.get().total_cmp(&1.0).is_le() {
                let _ = control.record(CounterFamily::Scan, Ops::new(ops.max(1)));
                return Self::select_unweighted_fallback(
                    lp, state, weights, aux_bounds, primal_tol, row_heap, row, control,
                );
            }
            row_heap.update(top.pos, row.col, score)?;
            let _ = control.record(CounterFamily::Scan, Ops::new(ops.max(1)));
            return Ok(Some(row));
        }

        let _ = control.record(CounterFamily::Scan, Ops::new(ops.max(1)));
        Ok(None)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal leaf fallback helper matching LeavingRow::select"
    )]
    fn select_unweighted_fallback(
        lp: &ScaledLp,
        state: &EngineState,
        weights: &EdgeWeightEngine<Position, DseSwitch>,
        aux_bounds: Option<BoxBounds>,
        primal_tol: f64,
        row_heap: &mut InfeasibleRowHeap,
        seed: Self,
        control: &mut RunControl<'_>,
    ) -> Result<Option<Self>, Error> {
        let floor = weights.floor();
        let mut best = seed;
        let seed_ratio = seed.violation.get() / f64_max(seed.tol, MIN_TOL_DENOM);
        let mut best_infeas_sq = seed_ratio * seed_ratio;
        let seed_w = f64_max(weights.weight_checked(seed.position)?, floor.get());
        let seed_score =
            FiniteF64::new(best_infeas_sq / seed_w).map_err(|_| Error::NumericalFailure {
                stage: Stage::Solve,
            })?;
        let mut best_score = seed_score;
        let mut ops = 0_u64;

        for entry in row_heap.entries() {
            let pos = entry.pos;
            if row_heap.is_rejected(pos) || pos == seed.position {
                continue;
            }
            ops = ops.saturating_add(1);
            let Some(row) = Self::inspect(lp, state, aux_bounds, pos, primal_tol)? else {
                continue;
            };
            let ratio = row.violation.get() / f64_max(row.tol, MIN_TOL_DENOM);
            let infeas_sq = ratio * ratio;
            let w = f64_max(weights.weight_checked(pos)?, floor.get());
            let best_weighted = best_score.get().total_cmp(&1.0).is_gt();
            let beats = if best_weighted {
                let cmp = infeas_sq.total_cmp(&(best_score.get() * w));
                cmp.is_gt() || (cmp.is_eq() && row.col < best.col)
            } else if infeas_sq.total_cmp(&w).is_gt() {
                true
            } else {
                let cmp = infeas_sq.total_cmp(&best_infeas_sq);
                cmp.is_gt() || (cmp.is_eq() && row.col < best.col)
            };
            if beats {
                let score = FiniteF64::new(infeas_sq / w).map_err(|_| Error::NumericalFailure {
                    stage: Stage::Solve,
                })?;
                best = row;
                best_score = score;
                best_infeas_sq = infeas_sq;
            }
        }
        if best.position != seed.position {
            row_heap.update(seed.position, seed.col, seed_score)?;
        }
        row_heap.update(best.position, best.col, best_score)?;
        let _ = control.record(CounterFamily::Scan, Ops::new(ops.max(1)));
        Ok(Some(best))
    }
}

impl DualDriver<'_> {
    pub(super) fn select_leaving(
        &mut self,
        control: &mut RunControl<'_>,
    ) -> Result<Option<LeavingRow>, Error> {
        LeavingRow::select(
            self.ctx.lp,
            self.state,
            self.weights,
            self.phase.aux_bounds(),
            self.ctx.policy.primal_tol(),
            self.schedule.pricing_rule(),
            &mut self.ws.row_heap,
            control,
        )
    }

    pub(super) fn try_dual_cutoff(
        &mut self,
        control: &mut RunControl<'_>,
    ) -> Result<Option<StopKind>, Error> {
        let dual_tol = self.ctx.policy.dual_tol();
        if control.limits().cutoff().is_none()
            || !DualPhase::is_real_dual_feasible(self.ctx.lp, self.state, dual_tol)?
        {
            return Ok(None);
        }
        let Some(lb) = self.state.iterate.safe_dual_lower_bound(
            self.ctx.lp,
            self.state.basis.partition(),
            dual_tol,
        ) else {
            return Ok(None);
        };
        let Some(unscaled) = Iterate::unscale_safe_min_lower_bound(
            lb,
            self.ctx.cost_exp,
            self.ctx.view.min_obj_offset().get(),
        ) else {
            return Ok(None);
        };
        match control.check_min_cutoff(unscaled) {
            Err(kind) => Ok(Some(kind)),
            Ok(()) => Ok(None),
        }
    }
}
