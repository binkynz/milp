//! Fixed-logical displacement and batched dual push phase for crossover, reusing live
//! [`Basis`] and [`apply_pivot_tx`].

use milp_core::clock::{CounterFamily, Ops};
use milp_core::util::f64_max;

use super::{BOUND_PUSH_REL, CrossoverDriver, CrossoverOutcome};
use crate::engine::basis::{Basis, NonbasicStatus, RepairMode, Status};
use crate::engine::lp::ScaledRange;
use crate::engine::simplex::pivot::{PivotOutcome, PivotRequest, apply_pivot_tx};
use crate::engine::simplex::pricing::price_row_transpose;
use crate::engine::types::{Col, ColumnKind, Error, Position, classify_col};

const DUAL_PUSH_REL: f64 = 1e-5;
const MAX_DUAL_PUSH_PASSES: usize = 2;

struct LeaveCandidate {
    dist: f64,
    piv_abs: f64,
    pos: Position,
    status: NonbasicStatus,
    bound: f64,
}

impl LeaveCandidate {
    fn beats(&self, other: &Self) -> bool {
        match self.dist.total_cmp(&other.dist) {
            core::cmp::Ordering::Less => true,
            core::cmp::Ordering::Greater => false,
            core::cmp::Ordering::Equal => match other.piv_abs.total_cmp(&self.piv_abs) {
                core::cmp::Ordering::Less => true,
                core::cmp::Ordering::Greater => false,
                core::cmp::Ordering::Equal => self.pos < other.pos,
            },
        }
    }
}

impl CrossoverDriver<'_, '_, '_> {
    /// Swaps basic fixed logical rows out of the basis against nonbasic structural columns.
    pub(super) fn swap_fixed_logicals(&mut self) -> Result<Option<CrossoverOutcome>, Error> {
        let lp = self.ctx.lp;
        let var_count = lp.var_count();
        let row_count = lp.row_count();
        let piv_tol = self.ctx.policy.pivot_tol();
        let mut fixed_slots = Vec::new();
        for (pos, &col) in self.state.basis.partition().basic_cols().iter() {
            if lp
                .col_bounds(col)
                .ok_or(Error::DimensionMismatch)?
                .is_fixed()
            {
                fixed_slots.push(pos);
            }
        }
        for pos in fixed_slots {
            if let Some(stop) = self.control.check_stop() {
                return Ok(Some(CrossoverOutcome::Stopped(stop)));
            }
            let bc = self
                .state
                .basis
                .partition()
                .basic_col(pos)
                .ok_or(Error::DimensionMismatch)?;
            let fixed_val = lp.col_bounds(bc).ok_or(Error::DimensionMismatch)?.lower();
            self.ws.unit.clear();
            self.ws.unit.set(pos, 1.0)?;
            self.state.basis.btran_with(
                &self.ws.unit,
                &mut self.ws.rho,
                self.ctx.policy,
                &mut self.ws.solve,
                self.control,
            )?;
            price_row_transpose(lp, &self.ws.rho, &mut self.ws.work_row, self.control)?;

            let mut best: Option<(f64, Col)> = None;
            for &col in self.ws.work_row.touched() {
                if !matches!(
                    classify_col(var_count, row_count, col),
                    Some(ColumnKind::Structural(_))
                ) {
                    continue;
                }
                let st = self
                    .state
                    .basis
                    .partition()
                    .status(col)
                    .ok_or(Error::DimensionMismatch)?;
                if st.is_basic() || matches!(st, Status::Nonbasic(NonbasicStatus::Fixed)) {
                    continue;
                }
                let val = self
                    .ws
                    .work_row
                    .get(col)
                    .ok_or(Error::DimensionMismatch)?
                    .abs();
                if val.total_cmp(&piv_tol).is_gt()
                    && best.is_none_or(|(bv, bc_col)| {
                        val.total_cmp(&bv).is_gt() || (val.total_cmp(&bv).is_eq() && col < bc_col)
                    })
                {
                    best = Some((val, col));
                }
            }
            let Some((_, entering)) = best else {
                continue;
            };
            Basis::extract_col_scaled(lp, entering, &mut self.ws.work_col)?;
            self.state.basis.ftran_with(
                &self.ws.work_col,
                &mut self.ws.alpha,
                self.ctx.policy,
                &mut self.ws.solve,
                self.control,
            )?;
            let expected_pivot = self
                .ws
                .work_row
                .get(entering)
                .ok_or(Error::DimensionMismatch)?;
            let piv = self.ws.alpha.get(pos).ok_or(Error::DimensionMismatch)?;
            if piv.abs().total_cmp(&piv_tol).is_le() {
                continue;
            }
            let rc_e = *self
                .state
                .iterate
                .reduced_costs
                .get(entering)
                .ok_or(Error::DimensionMismatch)?;
            let dual_step = rc_e / piv;
            if !dual_step.is_finite() {
                continue;
            }
            let outcome = apply_pivot_tx(
                lp,
                self.state,
                self.ws,
                PivotRequest {
                    leaving: pos,
                    entering,
                    leaving_status: NonbasicStatus::Fixed,
                    leaving_bound: fixed_val,
                    primal_step: 0.0,
                    dual_step,
                    flip_count: 0,
                    expected_pivot,
                    pivot_floor: piv_tol,
                    use_cached_spike: false,
                },
                self.ctx.policy,
                self.control,
            )?;
            let _ = self.control.charge_ops(CounterFamily::Engine, Ops::new(1));
            if matches!(
                outcome,
                PivotOutcome::Applied {
                    refactor: Some(_),
                    ..
                }
            ) {
                self.state.basis.refactorize_or_repair(
                    lp,
                    self.ctx.view,
                    self.ctx.policy,
                    RepairMode::EjectToSuperBasic,
                    &mut self.ws.lu,
                    self.control,
                )?;
            }
        }
        Ok(None)
    }

    /// Drives nonbasic dual violations toward zero by pivoting against basic variables resting near
    /// their bounds via [`apply_pivot_tx`].
    pub(super) fn dual_push(&mut self) -> Result<Option<CrossoverOutcome>, Error> {
        let dual_tol = f64_max(self.ctx.policy.dual_tol() * 10.0, DUAL_PUSH_REL);
        for _pass in 0..MAX_DUAL_PUSH_PASSES {
            let viols = self.collect_dual_violations(dual_tol)?;
            if viols.is_empty() {
                break;
            }
            let mut pivoted_any = false;
            for (_, entering) in viols {
                if let Some(stop) = self.control.check_stop() {
                    return Ok(Some(CrossoverOutcome::Stopped(stop)));
                }
                if self.try_dual_push_pivot(entering, dual_tol)? {
                    pivoted_any = true;
                }
            }
            if !pivoted_any {
                break;
            }
        }
        Ok(None)
    }

    fn collect_dual_violations(&self, dual_tol: f64) -> Result<Vec<(f64, Col)>, Error> {
        let mut viols: Vec<(f64, Col)> = Vec::new();
        for (col, &status) in self.state.basis.partition().col_status().iter() {
            if status.is_basic() || matches!(status, Status::Nonbasic(NonbasicStatus::Fixed)) {
                continue;
            }
            let rc = *self
                .state
                .iterate
                .reduced_costs
                .get(col)
                .ok_or(Error::DimensionMismatch)?;
            let v = status.dual_violation(rc, dual_tol);
            if v.total_cmp(&0.0).is_gt() {
                viols.push((v, col));
            }
        }
        viols.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        Ok(viols)
    }

    fn try_dual_push_pivot(&mut self, entering: Col, dual_tol: f64) -> Result<bool, Error> {
        let lp = self.ctx.lp;
        let piv_tol = self.ctx.policy.pivot_tol();
        let cur_status = self
            .state
            .basis
            .partition()
            .status(entering)
            .ok_or(Error::DimensionMismatch)?;
        if cur_status.is_basic() {
            return Ok(false);
        }
        let rc_e = *self
            .state
            .iterate
            .reduced_costs
            .get(entering)
            .ok_or(Error::DimensionMismatch)?;
        if cur_status
            .dual_violation(rc_e, dual_tol)
            .total_cmp(&0.0)
            .is_le()
        {
            return Ok(false);
        }

        Basis::extract_col_scaled(lp, entering, &mut self.ws.work_col)?;
        self.state.basis.ftran_with(
            &self.ws.work_col,
            &mut self.ws.alpha,
            self.ctx.policy,
            &mut self.ws.solve,
            self.control,
        )?;

        let mut best: Option<LeaveCandidate> = None;
        for &pos in self.ws.alpha.touched() {
            let a = self.ws.alpha.get(pos).ok_or(Error::DimensionMismatch)?;
            let piv_abs = a.abs();
            if piv_abs.total_cmp(&piv_tol).is_le() {
                continue;
            }
            let bc = self
                .state
                .basis
                .partition()
                .basic_col(pos)
                .ok_or(Error::DimensionMismatch)?;
            let range = lp.col_bounds(bc).ok_or(Error::DimensionMismatch)?;
            let x_b = *self
                .state
                .iterate
                .primal
                .get(bc)
                .ok_or(Error::DimensionMismatch)?;
            let Some((dist, status, bound)) = nearest_bound_within(range, x_b, BOUND_PUSH_REL)
            else {
                continue;
            };
            let cand = LeaveCandidate {
                dist,
                piv_abs,
                pos,
                status,
                bound,
            };
            if best.as_ref().is_none_or(|prev| cand.beats(prev)) {
                best = Some(cand);
            }
        }
        let Some(leave) = best else {
            return Ok(false);
        };
        self.ws.unit.clear();
        self.ws.unit.set(leave.pos, 1.0)?;
        self.state.basis.btran_with(
            &self.ws.unit,
            &mut self.ws.rho,
            self.ctx.policy,
            &mut self.ws.solve,
            self.control,
        )?;
        price_row_transpose(lp, &self.ws.rho, &mut self.ws.work_row, self.control)?;
        let expected_pivot = self
            .ws
            .work_row
            .get(entering)
            .ok_or(Error::DimensionMismatch)?;
        let piv = self
            .ws
            .alpha
            .get(leave.pos)
            .ok_or(Error::DimensionMismatch)?;
        let dual_step = rc_e / piv;
        if !dual_step.is_finite() {
            return Ok(false);
        }
        let outcome = apply_pivot_tx(
            lp,
            self.state,
            self.ws,
            PivotRequest {
                leaving: leave.pos,
                entering,
                leaving_status: leave.status,
                leaving_bound: leave.bound,
                primal_step: 0.0,
                dual_step,
                flip_count: 0,
                expected_pivot,
                pivot_floor: self.ctx.policy.pivot_tol(),
                use_cached_spike: false,
            },
            self.ctx.policy,
            self.control,
        )?;
        match outcome {
            PivotOutcome::Applied { refactor, .. } => {
                let _ = self.control.charge_ops(CounterFamily::Engine, Ops::new(1));
                if refactor.is_some() {
                    self.state.basis.refactorize_or_repair(
                        lp,
                        self.ctx.view,
                        self.ctx.policy,
                        RepairMode::EjectToSuperBasic,
                        &mut self.ws.lu,
                        self.control,
                    )?;
                }
                Ok(true)
            }
            PivotOutcome::SingularSlot(_) => Ok(false),
        }
    }
}

fn nearest_bound_within(
    range: ScaledRange,
    x: f64,
    rel_tol: f64,
) -> Option<(f64, NonbasicStatus, f64)> {
    if range.is_fixed() {
        return Some((0.0, NonbasicStatus::Fixed, range.lower()));
    }
    let lo_cand = range.is_lower_finite().then(|| {
        let d = (x - range.lower()).abs();
        let t = rel_tol * (1.0 + range.lower().abs());
        (d, t, NonbasicStatus::AtLower, range.lower())
    });
    let hi_cand = range.is_upper_finite().then(|| {
        let d = (range.upper() - x).abs();
        let t = rel_tol * (1.0 + range.upper().abs());
        (d, t, NonbasicStatus::AtUpper, range.upper())
    });
    match (lo_cand, hi_cand) {
        (Some(l), Some(h)) => {
            let pick = if l.0.total_cmp(&h.0).is_le() { l } else { h };
            (pick.0.total_cmp(&pick.1).is_le()).then_some((pick.0, pick.2, pick.3))
        }
        (Some(l), None) => (l.0.total_cmp(&l.1).is_le()).then_some((l.0, l.2, l.3)),
        (None, Some(h)) => (h.0.total_cmp(&h.1).is_le()).then_some((h.0, h.2, h.3)),
        (None, None) => None,
    }
}
