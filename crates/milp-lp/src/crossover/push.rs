//! Batched primal push phase for crossover: eliminates `SuperBasic` variables while maintaining
//! primal feasibility via live [`Basis`] and [`apply_pivot_tx`].

use milp_core::clock::{CounterFamily, Ops};
use milp_core::domain::BoundSide;
use milp_core::units::{FiniteF64, PositiveFiniteF64, Sign};
use milp_core::util::{f64_max, f64_min};

use super::{Crossover, CrossoverOutcome};
use crate::basis::{Basis, NonbasicStatus, RepairMode, SpikeSource, Status};
use crate::error::{Error, Stage};
use crate::lp::{Col, EngineOutcome, Position, ScaledRange};
use crate::simplex::{BfrtFlips, LeavingTarget, PivotOutcome, PivotRequest, apply_pivot_tx};

struct PushLeave {
    pos: Position,
    target: LeavingTarget,
    primal_step: f64,
}

#[derive(Clone, Copy)]
enum PushTarget {
    Bound { side: BoundSide, value: FiniteF64 },
    Zero,
}

#[derive(Clone, Copy)]
struct PushPlan {
    dir: Sign,
    target: PushTarget,
}

impl Crossover<'_, '_, '_> {
    /// Pushes every `SuperBasic` column toward its nearest bound (or `0.0` for free columns),
    /// pivoting out blocking basic variables (or fixed logicals immediately) via [`apply_pivot_tx`].
    pub(super) fn primal_push(&mut self) -> Result<Option<CrossoverOutcome>, Error> {
        let lp = self.ctx.lp;
        let pivot_floor = PositiveFiniteF64::new(self.ctx.policy.pivot_tol()).map_err(|_| {
            Error::NumericalFailure {
                stage: Stage::Solve,
            }
        })?;
        let mut superbasics: Vec<(f64, Col)> = Vec::new();
        for (col, &status) in self.state.basis.partition().col_status().iter() {
            if matches!(status, Status::Nonbasic(NonbasicStatus::SuperBasic)) {
                let range = lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;
                let x = self.state.iterate.primal_val_checked(col)?;
                superbasics.push((interior_score(range, x), col));
            }
        }
        superbasics.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        for (_, entering) in superbasics {
            if let Some(stop) = self.control.check_stop() {
                return Ok(Some(EngineOutcome::Stopped(stop)));
            }
            if !matches!(
                self.state.basis.partition().status(entering),
                Some(Status::Nonbasic(NonbasicStatus::SuperBasic))
            ) {
                continue;
            }
            let range = lp.col_bounds(entering).ok_or(Error::DimensionMismatch)?;
            let x_e = self.state.iterate.primal_val_checked(entering)?;
            let plan = push_direction(range, x_e)?;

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
                leave_opt = self.pick_leave(plan.dir.flip(), x_e, plan.target)?;
            }
            let Some(leave) = leave_opt else {
                self.shift_unblocked_superbasic(entering, x_e, plan.target)?;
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
            lp.price_row_transpose(&self.ws.rho, &mut self.ws.work_row, self.control)?;
            let expected_pivot = self
                .ws
                .work_row
                .get(entering)
                .ok_or(Error::DimensionMismatch)?;
            let rc_e = self.state.iterate.rc_val_checked(entering)?;
            let piv = self
                .ws
                .alpha
                .get(leave.pos)
                .ok_or(Error::DimensionMismatch)?;
            if piv.abs().total_cmp(&pivot_floor.get()).is_le() {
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
                    leaving_target: leave.target,
                    primal_step: leave.primal_step,
                    dual_step,
                    flips: BfrtFlips::NONE,
                    expected_pivot,
                    pivot_floor,
                    spike: SpikeSource::Fresh,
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
                PivotOutcome::SingularSlot => {
                    self.state
                        .basis
                        .set_nonbasic_status(entering, NonbasicStatus::SuperBasic)?;
                }
            }
            let _ = self.control.charge_ops(CounterFamily::Engine, Ops::new(1));
        }
        Ok(None)
    }

    /// Shifts an unblocked superbasic to its bound (or free superbasic to `0.0` only when every
    /// affected basic variable stays finite and within `primal_tol` of its active bounds).
    fn shift_unblocked_superbasic(
        &mut self,
        entering: Col,
        x_e: f64,
        target: PushTarget,
    ) -> Result<(), Error> {
        let lp = self.ctx.lp;
        let (dest, status) = match target {
            PushTarget::Bound { side, value } => {
                let st = match side {
                    BoundSide::Lower => NonbasicStatus::AtLower,
                    BoundSide::Upper => NonbasicStatus::AtUpper,
                };
                (value.get(), st)
            }
            PushTarget::Zero => {
                let step = -x_e;
                let tol = self.ctx.policy.primal_tol();
                let safe = self.ws.alpha.touched().iter().all(|&pos| {
                    let (Some(a), Some(bc)) = (
                        self.ws.alpha.get(pos),
                        self.state.basis.partition().basic_col(pos),
                    ) else {
                        return false;
                    };
                    let (Some(range), Some(x_b)) =
                        (lp.col_bounds(bc), self.state.iterate.primal_val(bc))
                    else {
                        return false;
                    };
                    let next = x_b - step * a;
                    next.is_finite()
                        && (!range.is_lower_finite()
                            || (range.lower() - next).total_cmp(&tol).is_le())
                        && (!range.is_upper_finite()
                            || (next - range.upper()).total_cmp(&tol).is_le())
                });
                if !safe {
                    return Ok(());
                }
                (0.0, NonbasicStatus::Free)
            }
        };
        let step = dest - x_e;
        for &pos in self.ws.alpha.touched() {
            let a = self.ws.alpha.get(pos).ok_or(Error::DimensionMismatch)?;
            let bc = self
                .state
                .basis
                .partition()
                .basic_col(pos)
                .ok_or(Error::DimensionMismatch)?;
            self.state.iterate.add_primal(bc, -step * a)?;
        }
        self.state.iterate.set_primal(entering, dest)?;
        self.state.basis.set_nonbasic_status(entering, status)
    }

    fn pick_leave(
        &self,
        dir: Sign,
        x_e: f64,
        target: PushTarget,
    ) -> Result<Option<PushLeave>, Error> {
        let lp = self.ctx.lp;
        let piv_tol = self.ctx.policy.pivot_tol();
        let dir_f = dir.as_f64();
        let max_theta = match target {
            PushTarget::Bound { value, .. } => (value.get() - x_e).abs(),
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
            let x_b = self.state.iterate.primal_val_checked(bc)?;
            let slope = -dir_f * a;
            let cand = if slope.total_cmp(&0.0).is_lt() && range.is_lower_finite() {
                Some((
                    f64_max((range.lower() - x_b) / slope, 0.0),
                    BoundSide::Lower,
                    range.lower(),
                ))
            } else if slope.total_cmp(&0.0).is_gt() && range.is_upper_finite() {
                Some((
                    f64_max((range.upper() - x_b) / slope, 0.0),
                    BoundSide::Upper,
                    range.upper(),
                ))
            } else {
                None
            };
            if let Some((theta, side, bound)) = cand
                && theta.total_cmp(&max_theta).is_le()
                && best_block.as_ref().is_none_or(|(bt, bp, _)| {
                    theta.total_cmp(bt).is_lt()
                        || (theta.total_cmp(bt).is_eq() && a.abs().total_cmp(bp).is_gt())
                })
            {
                let value = FiniteF64::new(bound).map_err(|_| Error::NumericalFailure {
                    stage: Stage::Solve,
                })?;
                best_block = Some((
                    theta,
                    a.abs(),
                    PushLeave {
                        pos,
                        target: LeavingTarget::AtBound { side, value },
                        primal_step: dir_f * theta,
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
            let fixed = FiniteF64::new(val).map_err(|_| Error::NumericalFailure {
                stage: Stage::Solve,
            })?;
            return Ok(Some(PushLeave {
                pos,
                target: LeavingTarget::Fixed(fixed),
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

fn push_direction(range: ScaledRange, x: f64) -> Result<PushPlan, Error> {
    let finite = |v: f64| {
        FiniteF64::new(v).map_err(|_| Error::NumericalFailure {
            stage: Stage::Solve,
        })
    };
    Ok(match (range.is_lower_finite(), range.is_upper_finite()) {
        (true, true) => {
            if (x - range.lower())
                .abs()
                .total_cmp(&(range.upper() - x).abs())
                .is_le()
            {
                PushPlan {
                    dir: Sign::Neg,
                    target: PushTarget::Bound {
                        side: BoundSide::Lower,
                        value: finite(range.lower())?,
                    },
                }
            } else {
                PushPlan {
                    dir: Sign::Pos,
                    target: PushTarget::Bound {
                        side: BoundSide::Upper,
                        value: finite(range.upper())?,
                    },
                }
            }
        }
        (true, false) => PushPlan {
            dir: Sign::Neg,
            target: PushTarget::Bound {
                side: BoundSide::Lower,
                value: finite(range.lower())?,
            },
        },
        (false, true) => PushPlan {
            dir: Sign::Pos,
            target: PushTarget::Bound {
                side: BoundSide::Upper,
                value: finite(range.upper())?,
            },
        },
        (false, false) => PushPlan {
            dir: Sign::from_bool(x.total_cmp(&0.0).is_lt()),
            target: PushTarget::Zero,
        },
    })
}
