//! Batched primal push phase for crossover: eliminates `SuperBasic` variables while maintaining
//! primal feasibility via live [`Basis`] and [`apply_pivot_tx`].

use milp_core::clock::{CounterFamily, Ops};
use milp_core::util::{f64_max, f64_min};

use super::{CrossoverDriver, CrossoverOutcome};
use crate::engine::basis::{Basis, NonbasicStatus, RepairMode, Status};
use crate::engine::lp::ScaledRange;
use crate::engine::simplex::pivot::{PivotOutcome, PivotRequest, apply_pivot_tx};
use crate::engine::simplex::pricing::price_row_transpose;
use crate::engine::types::{Col, Error, Position};

struct PushLeave {
    pos: Position,
    status: NonbasicStatus,
    bound: f64,
    primal_step: f64,
}

#[derive(Clone, Copy)]
enum PushTarget {
    Bound { bound: f64, status: NonbasicStatus },
    Zero,
}

struct PushPlan {
    dir: f64,
    target: PushTarget,
}

impl CrossoverDriver<'_, '_, '_> {
    /// Pushes every `SuperBasic` column toward its nearest bound, pivoting out blocking basic
    /// variables (or fixed logicals immediately) via [`apply_pivot_tx`].
    pub(super) fn primal_push(&mut self) -> Result<Option<CrossoverOutcome>, Error> {
        let lp = self.ctx.lp;
        let mut superbasics: Vec<(f64, Col)> = Vec::new();
        for (col, &status) in self.state.basis.partition().col_status().iter() {
            if matches!(status, Status::Nonbasic(NonbasicStatus::SuperBasic)) {
                let range = lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;
                let x = *self
                    .state
                    .iterate
                    .primal
                    .get(col)
                    .ok_or(Error::DimensionMismatch)?;
                superbasics.push((interior_score(range, x), col));
            }
        }
        superbasics.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        for (_, entering) in superbasics {
            if let Some(stop) = self.control.check_stop() {
                return Ok(Some(CrossoverOutcome::Stopped(stop)));
            }
            if !matches!(
                self.state.basis.partition().status(entering),
                Some(Status::Nonbasic(NonbasicStatus::SuperBasic))
            ) {
                continue;
            }
            let range = lp.col_bounds(entering).ok_or(Error::DimensionMismatch)?;
            let x_e = *self
                .state
                .iterate
                .primal
                .get(entering)
                .ok_or(Error::DimensionMismatch)?;
            let plan = push_direction(range, x_e);

            Basis::extract_col_scaled(lp, entering, &mut self.ws.work_col)?;
            self.state.basis.ftran_with(
                &self.ws.work_col,
                &mut self.ws.alpha,
                self.ctx.policy,
                &mut self.ws.solve,
                self.control,
            )?;

            let mut leave_opt = self.pick_leave(plan.dir, x_e, plan.target)?;
            if leave_opt.is_none() && matches!(plan.target, PushTarget::Zero) {
                leave_opt = self.pick_leave(-plan.dir, x_e, plan.target)?;
            }
            let Some(leave) = leave_opt else {
                if let PushTarget::Bound { bound, status } = plan.target {
                    let step = bound - x_e;
                    for &pos in self.ws.alpha.touched() {
                        let a = self.ws.alpha.get(pos).ok_or(Error::DimensionMismatch)?;
                        let bc = self
                            .state
                            .basis
                            .partition()
                            .basic_col(pos)
                            .ok_or(Error::DimensionMismatch)?;
                        *self
                            .state
                            .iterate
                            .primal
                            .get_mut(bc)
                            .ok_or(Error::DimensionMismatch)? -= step * a;
                    }
                    *self
                        .state
                        .iterate
                        .primal
                        .get_mut(entering)
                        .ok_or(Error::DimensionMismatch)? = bound;
                    self.state.basis.set_nonbasic_status(entering, status)?;
                }
                continue;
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
            let rc_e = *self
                .state
                .iterate
                .reduced_costs
                .get(entering)
                .ok_or(Error::DimensionMismatch)?;
            let piv = self
                .ws
                .alpha
                .get(leave.pos)
                .ok_or(Error::DimensionMismatch)?;
            if piv.abs().total_cmp(&self.ctx.policy.pivot_tol()).is_le() {
                continue;
            }
            let dual_step = rc_e / piv;
            if !dual_step.is_finite() {
                continue;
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
                    primal_step: leave.primal_step,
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
                PivotOutcome::Applied {
                    refactor: Some(_), ..
                } => {
                    self.state.basis.refactorize_or_repair(
                        lp,
                        self.ctx.view,
                        self.ctx.policy,
                        RepairMode::EjectToSuperBasic,
                        &mut self.ws.lu,
                        self.control,
                    )?;
                }
                PivotOutcome::Applied { refactor: None, .. } => {}
                PivotOutcome::SingularSlot(_) => {
                    self.state
                        .basis
                        .set_nonbasic_status(entering, NonbasicStatus::SuperBasic)?;
                }
            }
            let _ = self.control.charge_ops(CounterFamily::Engine, Ops::new(1));
        }
        Ok(None)
    }

    fn pick_leave(
        &self,
        dir: f64,
        x_e: f64,
        target: PushTarget,
    ) -> Result<Option<PushLeave>, Error> {
        let lp = self.ctx.lp;
        let piv_tol = self.ctx.policy.pivot_tol();
        let max_theta = match target {
            PushTarget::Bound { bound, .. } => (bound - x_e).abs(),
            PushTarget::Zero => f64::INFINITY,
        };
        let mut best_fixed: Option<(f64, Position)> = None;
        let mut best_block: Option<(f64, f64, PushLeave)> = None;

        for &pos in self.ws.alpha.touched() {
            let a = self.ws.alpha.get(pos).ok_or(Error::DimensionMismatch)?;
            if a.abs().total_cmp(&piv_tol).is_le() {
                continue;
            }
            let bc = self
                .state
                .basis
                .partition()
                .basic_col(pos)
                .ok_or(Error::DimensionMismatch)?;
            let range = lp.col_bounds(bc).ok_or(Error::DimensionMismatch)?;
            if range.is_fixed() {
                if best_fixed.is_none_or(|(bp, _)| a.abs().total_cmp(&bp).is_gt()) {
                    best_fixed = Some((a.abs(), pos));
                }
                continue;
            }
            let x_b = *self
                .state
                .iterate
                .primal
                .get(bc)
                .ok_or(Error::DimensionMismatch)?;
            let slope = -dir * a;
            let cand = if slope.total_cmp(&0.0).is_lt() && range.is_lower_finite() {
                Some((
                    f64_max((range.lower() - x_b) / slope, 0.0),
                    NonbasicStatus::AtLower,
                    range.lower(),
                ))
            } else if slope.total_cmp(&0.0).is_gt() && range.is_upper_finite() {
                Some((
                    f64_max((range.upper() - x_b) / slope, 0.0),
                    NonbasicStatus::AtUpper,
                    range.upper(),
                ))
            } else {
                None
            };
            if let Some((theta, status, bound)) = cand
                && theta.total_cmp(&max_theta).is_le()
                && best_block.as_ref().is_none_or(|(bt, bp, _)| {
                    theta.total_cmp(bt).is_lt()
                        || (theta.total_cmp(bt).is_eq() && a.abs().total_cmp(bp).is_gt())
                })
            {
                best_block = Some((
                    theta,
                    a.abs(),
                    PushLeave {
                        pos,
                        status,
                        bound,
                        primal_step: dir * theta,
                    },
                ));
            }
        }

        if let Some((_, pos)) = best_fixed {
            let bc = self
                .state
                .basis
                .partition()
                .basic_col(pos)
                .ok_or(Error::DimensionMismatch)?;
            let val = lp.col_bounds(bc).ok_or(Error::DimensionMismatch)?.lower();
            return Ok(Some(PushLeave {
                pos,
                status: NonbasicStatus::Fixed,
                bound: val,
                primal_step: 0.0,
            }));
        }
        Ok(best_block.map(|(_, _, leave)| leave))
    }
}

fn interior_score(range: ScaledRange, x: f64) -> f64 {
    if range.is_free() {
        return f64::INFINITY;
    }
    let dl = if range.is_lower_finite() {
        f64_max(x - range.lower(), 0.0)
    } else {
        f64::INFINITY
    };
    let du = if range.is_upper_finite() {
        f64_max(range.upper() - x, 0.0)
    } else {
        f64::INFINITY
    };
    f64_min(dl, du)
}

fn push_direction(range: ScaledRange, x: f64) -> PushPlan {
    match (range.is_lower_finite(), range.is_upper_finite()) {
        (true, true) => {
            if (x - range.lower())
                .abs()
                .total_cmp(&(range.upper() - x).abs())
                .is_le()
            {
                PushPlan {
                    dir: -1.0,
                    target: PushTarget::Bound {
                        bound: range.lower(),
                        status: NonbasicStatus::AtLower,
                    },
                }
            } else {
                PushPlan {
                    dir: 1.0,
                    target: PushTarget::Bound {
                        bound: range.upper(),
                        status: NonbasicStatus::AtUpper,
                    },
                }
            }
        }
        (true, false) => PushPlan {
            dir: -1.0,
            target: PushTarget::Bound {
                bound: range.lower(),
                status: NonbasicStatus::AtLower,
            },
        },
        (false, true) => PushPlan {
            dir: 1.0,
            target: PushTarget::Bound {
                bound: range.upper(),
                status: NonbasicStatus::AtUpper,
            },
        },
        (false, false) => {
            let dir = if x.total_cmp(&0.0).is_ge() { -1.0 } else { 1.0 };
            PushPlan {
                dir,
                target: PushTarget::Zero,
            }
        }
    }
}
