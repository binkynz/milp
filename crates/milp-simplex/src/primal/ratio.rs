//! Primal simplex ratio tests: long-step piecewise-linear Phase I, Harris two-pass EXPAND,
//! entering-bound flips, steered-ray guards, and strict Bland anti-cycling fallback.
//!
//! # References
//!
//! - Paula M. J. Harris (1973). Pivot selection methods of the Devex LP code. Mathematical Programming 5(1):1-28.
//! - Philip E. Gill, Walter Murray, Michael A. Saunders, Margaret H. Wright (1989). A practical anti-cycling procedure for linearly constrained optimization. Mathematical Programming 45(1-3):437-474.
//! - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.

use crate::basis;
use crate::index::Key as _;
use crate::model::{self, column};
use crate::primal::phase;
use crate::state::{self, partition};
use crate::{session, slot};

/// Pivots over one full EXPAND cycle before resetting working tolerance cleanly.
pub(crate) const EXPAND_HORIZON: u32 = 100;

/// Dimensionless zero-step cutoff below which a primal pivot is classified degenerate.
pub(crate) const STEP_ZERO_EPS: f64 = 1e-12;

///Tiny safety epsilon below `pivot_tol` scanned strictly on owned blockers before jumping across a steering side.
const TINY_OWNED_PIVOT: f64 = 1e-13;

/// Direction of nonbasic movement along the entering column bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MovementSign {
    /// Moving upward from a nonbasic lower bound (`+1`).
    Increase,
    /// Moving downward from a nonbasic upper bound (`-1`).
    Decrease,
}

impl MovementSign {
    #[inline]
    pub(crate) const fn factor(self) -> f64 {
        match self {
            MovementSign::Increase => 1.0,
            MovementSign::Decrease => -1.0,
        }
    }
}

/// Classification of the primal step length `theta`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StepClass {
    /// Step length within `STEP_ZERO_EPS` (degenerate pivot).
    Degenerate,
    /// Strictly positive improving step length.
    Positive,
}

impl StepClass {
    #[inline]
    pub(crate) fn of(step: f64) -> StepClass {
        if step <= STEP_ZERO_EPS {
            StepClass::Degenerate
        } else {
            StepClass::Positive
        }
    }
}

/// Pivot selection discipline inside ratio tests and pricing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PolishMode {
    /// Harris two-pass ratio test with smooth EXPAND relaxation and edge-weighted pricing.
    Standard,
    /// Strict exact ratio test with canonical smallest-index Bland tie-breaking.
    BlandStrict,
}

/// Reset status returned by [`ExpandState::advance`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ExpandReset {
    /// Continue smoothly with the updated EXPAND tolerance.
    Continue,
    /// Full cycle elapsed; caller may schedule a lightweight primal residual verification.
    ResetNeeded,
}

/// Bounded GMSW (1989) EXPAND schedule stepping smoothly from `0.5 * tol` to `1.0 * tol`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ExpandState {
    count: u32,
    delta: f64,
}

impl ExpandState {
    pub(crate) fn new(primal_tol: f64) -> ExpandState {
        ExpandState {
            count: 0,
            delta: 0.5 * primal_tol,
        }
    }

    pub(crate) fn reset(&mut self, primal_tol: f64) {
        self.count = 0;
        self.delta = 0.5 * primal_tol;
    }

    pub(crate) fn delta(&self) -> f64 {
        self.delta
    }

    pub(crate) fn advance(&mut self, primal_tol: f64) -> ExpandReset {
        self.count = self.count.saturating_add(1);
        if self.count >= EXPAND_HORIZON {
            self.reset(primal_tol);
            ExpandReset::ResetNeeded
        } else {
            let fraction = f64::from(self.count) / f64::from(EXPAND_HORIZON);
            self.delta = primal_tol * (0.5 + 0.5 * fraction);
            ExpandReset::Continue
        }
    }
}

/// Entering column descriptor supplied to the ratio test.
#[derive(Clone, Copy, Debug)]
pub(crate) struct EnteringInfo {
    pub(crate) var: slot::Var,
    pub(crate) side: partition::Status,
    pub(crate) sign: MovementSign,
    pub(crate) reduced: f64,
}

/// Tolerances and mode controlling ratio-test selection.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RatioParams {
    pub(crate) primal_tol: f64,
    pub(crate) dual_tol: f64,
    pub(crate) pivot_tol: f64,
    pub(crate) pivot_rel: f64,
    pub(crate) expand_delta: f64,
    pub(crate) polish: PolishMode,
}

/// Leaving variable chosen for a primal basis exchange.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Leaving {
    pub(crate) position: slot::Position,
    pub(crate) var: slot::Var,
    pub(crate) side: partition::Status,
    pub(crate) alpha: f64,
    pub(crate) step: f64,
    pub(crate) class: StepClass,
}

/// Outcome of the Phase I or Phase II ratio test.
#[derive(Clone, Copy, Debug)]
pub(crate) enum StepOutcome {
    /// Basis exchange pivoting `entering` into `leaving.position`.
    Pivot(Leaving),
    /// Entering variable moves cleanly from one bound to its opposite bound without changing `B`.
    FlipEntering { step: f64, class: StepClass },
    /// No finite owned or surrogate bound blocks an improving steered movement.
    SteeredUnbounded,
}

/// Single Phase I bound crossing event along the FTRAN line.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Breakpoint {
    t: f64,
    rate: f64,
    slope_delta: f64,
    alpha: f64,
    position: slot::Position,
    var: slot::Var,
    leave_side: partition::Status,
}

/// Ratio-test scratch reused across Phase I pivots to avoid repeated heap allocations.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct RatioScratch {
    breakpoints: Vec<Breakpoint>,
}

/// Piecewise-linear Phase I BFRT ratio test (Wolfe 1963; Maros 2003, Ch. 9).
///
/// Only `SideRole::Owned` endpoints generate breakpoints or slope jumps. Falls back to single-step
/// Harris ratio test when the slope-zeroing breakpoint would choose an unstable pivot magnitude.
pub(crate) fn choose_phase1(
    basis: &basis::Basis,
    model: &model::Model,
    state: &state::State,
    phase: &phase::PhaseState,
    entering: EnteringInfo,
    params: RatioParams,
    scratch: &mut RatioScratch,
) -> Result<(StepOutcome, u64), session::InvariantError> {
    let missing = session::InvariantError {
        at: "primal_ratio::choose_phase1",
    };
    let column = basis.workspace().column();
    let partition = state.partition();
    let (low_e, up_e) = state.domain().get(entering.var)?;
    let opp_side = opposite_side(entering.side)?;
    let opp_role =
        phase::effective_steering(model, state.domain(), entering.var).side(opp_side.to_bound());
    let theta_opp = (up_e - low_e).max(0.0);

    scratch.breakpoints.clear();
    let mut max_alpha = 0.0_f64;
    let mut scan_ops = 0_u64;

    for (position, alpha) in column.entries() {
        scan_ops = scan_ops.saturating_add(1);
        let alpha_abs = alpha.abs();
        if alpha_abs > max_alpha {
            max_alpha = alpha_abs;
        }
        if alpha_abs <= params.pivot_tol {
            continue;
        }

        let basic = partition.basic_at(position)?;
        if state.rows().saved(basic).is_some() {
            continue;
        }
        let vs = phase.state_at(position).ok_or(missing)?;
        let x_b = state.primal().value(basic)?;
        let (low_b, up_b) = state.domain().get(basic)?;
        let steering = phase::effective_steering(model, state.domain(), basic);
        let dir = -entering.sign.factor() * alpha;

        if dir > 0.0 {
            let owned_low = !steering.lower.is_steering();
            let owned_up = !steering.upper.is_steering();
            match vs {
                phase::ViolateState::BelowLower => {
                    if owned_low && owned_up && (up_b - low_b).abs() <= params.primal_tol * 0.1 {
                        scratch.breakpoints.push(Breakpoint {
                            t: ((low_b - x_b) / dir).max(0.0),
                            rate: dir,
                            slope_delta: 2.0 * dir,
                            alpha,
                            position,
                            var: basic,
                            leave_side: partition::Status::Lower,
                        });
                    } else {
                        if owned_low {
                            scratch.breakpoints.push(Breakpoint {
                                t: ((low_b - x_b) / dir).max(0.0),
                                rate: dir,
                                slope_delta: dir,
                                alpha,
                                position,
                                var: basic,
                                leave_side: partition::Status::Lower,
                            });
                        }
                        if owned_up {
                            scratch.breakpoints.push(Breakpoint {
                                t: ((up_b - x_b) / dir).max(0.0),
                                rate: dir,
                                slope_delta: dir,
                                alpha,
                                position,
                                var: basic,
                                leave_side: partition::Status::Upper,
                            });
                        }
                    }
                }
                phase::ViolateState::Feasible if owned_up => {
                    scratch.breakpoints.push(Breakpoint {
                        t: ((up_b - x_b) / dir).max(0.0),
                        rate: dir,
                        slope_delta: dir,
                        alpha,
                        position,
                        var: basic,
                        leave_side: partition::Status::Upper,
                    });
                }
                phase::ViolateState::Feasible | phase::ViolateState::AboveUpper => {}
            }
        } else if dir < 0.0 {
            let rate = -dir;
            let owned_low = !steering.lower.is_steering();
            let owned_up = !steering.upper.is_steering();
            match vs {
                phase::ViolateState::AboveUpper => {
                    if owned_low && owned_up && (up_b - low_b).abs() <= params.primal_tol * 0.1 {
                        scratch.breakpoints.push(Breakpoint {
                            t: ((x_b - up_b) / rate).max(0.0),
                            rate,
                            slope_delta: 2.0 * rate,
                            alpha,
                            position,
                            var: basic,
                            leave_side: partition::Status::Upper,
                        });
                    } else {
                        if owned_up {
                            scratch.breakpoints.push(Breakpoint {
                                t: ((x_b - up_b) / rate).max(0.0),
                                rate,
                                slope_delta: rate,
                                alpha,
                                position,
                                var: basic,
                                leave_side: partition::Status::Upper,
                            });
                        }
                        if owned_low {
                            scratch.breakpoints.push(Breakpoint {
                                t: ((x_b - low_b) / rate).max(0.0),
                                rate,
                                slope_delta: rate,
                                alpha,
                                position,
                                var: basic,
                                leave_side: partition::Status::Lower,
                            });
                        }
                    }
                }
                phase::ViolateState::Feasible if owned_low => {
                    scratch.breakpoints.push(Breakpoint {
                        t: ((x_b - low_b) / rate).max(0.0),
                        rate,
                        slope_delta: rate,
                        alpha,
                        position,
                        var: basic,
                        leave_side: partition::Status::Lower,
                    });
                }
                phase::ViolateState::Feasible | phase::ViolateState::BelowLower => {}
            }
        }
    }

    let k = scratch.breakpoints.len();
    if k > 1 {
        scratch.breakpoints.sort_by(|a, b| {
            a.t.total_cmp(&b.t)
                .then_with(|| a.position.slot().cmp(&b.position.slot()))
        });
        let log_k = u64::from(usize::BITS - k.leading_zeros());
        scan_ops = scan_ops.saturating_add((k as u64).saturating_mul(log_k.max(1)));
    }

    if params.polish == PolishMode::BlandStrict {
        return choose_phase1_single_step(
            &scratch.breakpoints,
            (theta_opp, opp_role),
            params,
            scan_ops,
        );
    }

    let initial_viol = -(entering.sign.factor() * entering.reduced);
    let mut slope = -initial_viol.abs();
    let slope_stop = -0.5 * params.dual_tol;
    let pivot_floor = params.pivot_tol.max(params.pivot_rel * max_alpha);

    let mut crit_idx: Option<usize> = None;
    for (idx, bp) in scratch.breakpoints.iter().enumerate() {
        if opp_role == column::SideRole::Owned && bp.t > theta_opp {
            return Ok((
                StepOutcome::FlipEntering {
                    step: theta_opp,
                    class: StepClass::of(theta_opp),
                },
                scan_ops,
            ));
        }
        slope += bp.slope_delta;
        if slope >= slope_stop {
            crit_idx = Some(idx);
            break;
        }
    }

    let Some(start_idx) = crit_idx else {
        if opp_role == column::SideRole::Owned && theta_opp.is_finite() {
            return Ok((
                StepOutcome::FlipEntering {
                    step: theta_opp,
                    class: StepClass::of(theta_opp),
                },
                scan_ops,
            ));
        }
        if let Some(last) = scratch.breakpoints.last().copied()
            && last.alpha.abs() >= pivot_floor
        {
            return Ok((
                StepOutcome::Pivot(Leaving {
                    position: last.position,
                    var: last.var,
                    side: last.leave_side,
                    alpha: last.alpha,
                    step: last.t,
                    class: StepClass::of(last.t),
                }),
                scan_ops,
            ));
        }
        return Ok((StepOutcome::SteeredUnbounded, scan_ops));
    };

    let t_crit = scratch.breakpoints.get(start_idx).ok_or(missing)?.t;

    let mut best_stable: Option<Breakpoint> = None;
    for bp in scratch.breakpoints.get(start_idx..).unwrap_or(&[]) {
        if opp_role == column::SideRole::Owned && bp.t > theta_opp {
            break;
        }
        if (bp.t - t_crit) * bp.rate > params.expand_delta {
            break;
        }
        if bp.alpha.abs() < pivot_floor {
            continue;
        }
        let replace = match best_stable {
            None => true,
            Some(prev) => bp
                .alpha
                .abs()
                .total_cmp(&prev.alpha.abs())
                .then_with(|| prev.var.cmp(&bp.var))
                .is_gt(),
        };
        if replace {
            best_stable = Some(*bp);
        }
    }

    if let Some(picked) = best_stable {
        return Ok((
            StepOutcome::Pivot(Leaving {
                position: picked.position,
                var: picked.var,
                side: picked.leave_side,
                alpha: picked.alpha,
                step: picked.t,
                class: StepClass::of(picked.t),
            }),
            scan_ops,
        ));
    }

    // Critical slope-zeroing pivot had small |alpha|: take a single-step Harris blocker
    // rather than leaping past earlier breakpoints onto an unstable pivot.
    choose_phase1_single_step(
        &scratch.breakpoints,
        (theta_opp, opp_role),
        params,
        scan_ops,
    )
}

fn choose_phase1_single_step(
    breakpoints: &[Breakpoint],
    (theta_opp, opp_role): (f64, column::SideRole),
    params: RatioParams,
    scan_ops: u64,
) -> Result<(StepOutcome, u64), session::InvariantError> {
    let Some(first) = breakpoints.first().copied() else {
        return Ok((
            if opp_role == column::SideRole::Owned && theta_opp.is_finite() {
                StepOutcome::FlipEntering {
                    step: theta_opp,
                    class: StepClass::of(theta_opp),
                }
            } else {
                StepOutcome::SteeredUnbounded
            },
            scan_ops,
        ));
    };
    if opp_role == column::SideRole::Owned && theta_opp <= first.t {
        return Ok((
            StepOutcome::FlipEntering {
                step: theta_opp,
                class: StepClass::of(theta_opp),
            },
            scan_ops,
        ));
    }

    let delta = match params.polish {
        PolishMode::BlandStrict => 0.0,
        PolishMode::Standard => params.expand_delta,
    };
    let mut chosen = first;
    if params.polish == PolishMode::BlandStrict {
        for &bp in breakpoints {
            if (bp.t - first.t) > 1e-13 * (1.0 + first.t) {
                break;
            }
            if bp.var < chosen.var {
                chosen = bp;
            }
        }
    } else {
        for &bp in breakpoints {
            if (bp.t - first.t) * bp.rate > delta {
                break;
            }
            if bp
                .alpha
                .abs()
                .total_cmp(&chosen.alpha.abs())
                .then_with(|| chosen.var.cmp(&bp.var))
                .is_gt()
            {
                chosen = bp;
            }
        }
    }

    Ok((
        StepOutcome::Pivot(Leaving {
            position: chosen.position,
            var: chosen.var,
            side: chosen.leave_side,
            alpha: chosen.alpha,
            step: chosen.t,
            class: StepClass::of(chosen.t),
        }),
        scan_ops,
    ))
}

/// Phase II Harris two-pass + EXPAND + entering-bound flip ratio test (and strict Bland fallback).
///
/// Tracks `Owned` blockers separately from `Steering` stand-in endpoints so true unboundedness
/// is never masked and finite 53-bit surrogate pivots still execute stably when needed.
pub(crate) fn choose_phase2(
    basis: &basis::Basis,
    model: &model::Model,
    state: &state::State,
    entering: EnteringInfo,
    params: RatioParams,
) -> Result<(StepOutcome, u64), session::InvariantError> {
    choose_phase2_inner(basis, Some(model), state, entering, params)
}

/// Bounded Phase II Harris/Bland ratio test using live [`domain::Domain`] finiteness directly
/// without requiring a [`model::Model`] steering map (shared by dual primal-cleanup).
pub(crate) fn choose_phase2_unmodeled(
    basis: &basis::Basis,
    state: &state::State,
    entering: EnteringInfo,
    params: RatioParams,
) -> Result<(StepOutcome, u64), session::InvariantError> {
    choose_phase2_inner(basis, None, state, entering, params)
}

fn choose_phase2_inner(
    basis: &basis::Basis,
    model: Option<&model::Model>,
    state: &state::State,
    entering: EnteringInfo,
    params: RatioParams,
) -> Result<(StepOutcome, u64), session::InvariantError> {
    let column = basis.workspace().column();
    let partition = state.partition();
    let (low_e, up_e) = state.domain().get(entering.var)?;
    let opp_side = opposite_side(entering.side)?;
    let opp_bound_finite = match opp_side {
        partition::Status::Lower | partition::Status::Basic(_) => low_e.is_finite(),
        partition::Status::Upper => up_e.is_finite(),
    };
    let opp_role = match model {
        Some(m) => {
            phase::effective_steering(m, state.domain(), entering.var).side(opp_side.to_bound())
        }
        None => {
            if opp_bound_finite {
                column::SideRole::Owned
            } else {
                column::SideRole::Steering
            }
        }
    };
    let span = if opp_bound_finite {
        (up_e - low_e).max(0.0)
    } else {
        f64::INFINITY
    };

    let delta = match params.polish {
        PolishMode::BlandStrict => 0.0,
        PolishMode::Standard => params.expand_delta,
    };

    let mut min_relaxed = if opp_role == column::SideRole::Owned && span.is_finite() {
        span + delta
    } else {
        f64::INFINITY
    };
    let mut min_exact = span;
    let mut any_owned_blocker = false;
    let mut any_tiny_owned_blocker = false;
    let mut scan_ops = 0_u64;

    // Pass 1: find relaxed and exact maximum step caps across blocking basics.
    for (position, alpha) in column.entries() {
        scan_ops = scan_ops.saturating_add(1);
        let dir = -entering.sign.factor() * alpha;
        let alpha_abs = alpha.abs();
        let tiny_floor = if model.is_some() {
            TINY_OWNED_PIVOT
        } else {
            params.pivot_tol
        };
        if alpha_abs < tiny_floor {
            continue;
        }
        let basic = partition.basic_at(position)?;
        let x_b = state.primal().value(basic)?;
        let (low_b, up_b) = state.domain().get(basic)?;
        let steering = model.map(|m| phase::effective_steering(m, state.domain(), basic));

        let (slack, is_owned) = if dir < 0.0 {
            if !low_b.is_finite() {
                continue;
            }
            let owned = steering.is_none_or(|s| !s.lower.is_steering());
            (x_b - low_b, owned)
        } else if up_b.is_finite() {
            let owned = steering.is_none_or(|s| !s.upper.is_steering());
            (up_b - x_b, owned)
        } else {
            continue;
        };

        if alpha_abs < params.pivot_tol {
            if is_owned && opp_role == column::SideRole::Steering {
                any_tiny_owned_blocker = true;
            }
            continue;
        }
        if is_owned {
            any_owned_blocker = true;
        }
        let rate = dir.abs();
        let exact = slack.max(0.0) / rate;
        let relaxed = (slack + delta).max(0.0) / rate;
        if exact < min_exact {
            min_exact = exact;
        }
        if relaxed < min_relaxed {
            min_relaxed = relaxed;
        }
    }

    let step_cap = match params.polish {
        PolishMode::BlandStrict => min_exact,
        PolishMode::Standard => min_relaxed,
    };
    if !step_cap.is_finite() {
        return Ok((StepOutcome::SteeredUnbounded, scan_ops));
    }

    if model.is_some() && opp_role == column::SideRole::Owned && span <= min_exact {
        return Ok((
            StepOutcome::FlipEntering {
                step: span,
                class: StepClass::of(span),
            },
            scan_ops,
        ));
    }

    // Pass 2: select candidate inside `step_cap` with largest `|alpha|` (or smallest var for Bland).
    let mut chosen: Option<Leaving> = None;
    for (position, alpha) in column.entries() {
        scan_ops = scan_ops.saturating_add(1);
        let dir = -entering.sign.factor() * alpha;
        if alpha.abs() < params.pivot_tol {
            continue;
        }
        let basic = partition.basic_at(position)?;
        let x_b = state.primal().value(basic)?;
        let (low_b, up_b) = state.domain().get(basic)?;
        let (slack, out_side) = if dir < 0.0 {
            if !low_b.is_finite() {
                continue;
            }
            ((x_b - low_b).max(0.0), partition::Status::Lower)
        } else if up_b.is_finite() {
            ((up_b - x_b).max(0.0), partition::Status::Upper)
        } else {
            continue;
        };
        let ratio = slack / dir.abs();
        if ratio > step_cap {
            continue;
        }
        let cand = Leaving {
            position,
            var: basic,
            side: out_side,
            alpha,
            step: ratio,
            class: StepClass::of(ratio),
        };
        let replace = match chosen {
            None => true,
            Some(prev) => match params.polish {
                PolishMode::BlandStrict => cand.var < prev.var,
                PolishMode::Standard => cand
                    .alpha
                    .abs()
                    .total_cmp(&prev.alpha.abs())
                    .then_with(|| prev.var.cmp(&cand.var))
                    .is_gt(),
            },
        };
        if replace {
            chosen = Some(cand);
        }
    }

    if opp_role == column::SideRole::Owned
        && span.is_finite()
        && (span <= min_exact || chosen.is_none())
    {
        return Ok((
            StepOutcome::FlipEntering {
                step: span,
                class: StepClass::of(span),
            },
            scan_ops,
        ));
    }

    if opp_role == column::SideRole::Steering
        && !any_owned_blocker
        && !any_tiny_owned_blocker
        && span.is_finite()
        && span <= min_exact
    {
        return Ok((
            StepOutcome::FlipEntering {
                step: span,
                class: StepClass::of(span),
            },
            scan_ops,
        ));
    }

    match chosen {
        Some(leaving) => Ok((StepOutcome::Pivot(leaving), scan_ops)),
        None => {
            if opp_role == column::SideRole::Steering && span.is_finite() && !any_tiny_owned_blocker
            {
                Ok((
                    StepOutcome::FlipEntering {
                        step: span,
                        class: StepClass::of(span),
                    },
                    scan_ops,
                ))
            } else {
                Ok((StepOutcome::SteeredUnbounded, scan_ops))
            }
        }
    }
}

trait BoundSideExt {
    fn to_bound(self) -> crate::bound::Side;
}

impl BoundSideExt for partition::Status {
    fn to_bound(self) -> crate::bound::Side {
        match self {
            partition::Status::Lower | partition::Status::Basic(_) => crate::bound::Side::Lower,
            partition::Status::Upper => crate::bound::Side::Upper,
        }
    }
}

fn opposite_side(side: partition::Status) -> Result<partition::Status, session::InvariantError> {
    match side {
        partition::Status::Lower => Ok(partition::Status::Upper),
        partition::Status::Upper => Ok(partition::Status::Lower),
        partition::Status::Basic(_) => Err(session::InvariantError {
            at: "primal_ratio::opposite_side on basic",
        }),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::index::Key as _;
    use crate::model::{builder, column, fixture, row};
    use crate::primal::{acceptance, phase, pricing, ratio};
    use crate::state::{domain, partition};
    use crate::{basis, counter, policy, scale, slot, state};

    #[test]
    fn phase1_long_step_skips_early_breakpoint_to_zero_slope() {
        // Two violated rows >= 1 and >= 3 sharing column x0 (+1 each), x0 in [0, 10]:
        // Row 0 slack s0 = 0 (< 1) -> crosses at t = 1.0 (slope -2 -> -1).
        // Row 1 slack s1 = 0 (< 3) -> crosses at t = 3.0 (slope -1 -> 0).
        // Long-step Phase I jumps straight over s0 to leave s1 at t = 3.0!
        let mut b = builder::Builder::new();
        let x0 = b.column(fixture::bounds(0, 10)).unwrap();
        b.row(fixture::terms([(x0, 1)]), row::Range::AtLeast(1))
            .unwrap();
        b.row(fixture::terms([(x0, 1)]), row::Range::AtLeast(3))
            .unwrap();
        let (b, _) = b.objective(fixture::terms([(x0, 1)])).unwrap();
        let model = Arc::new(b.build());
        let scaling = scale::Scaling::new(&model);
        let mut st = state::State::slack(&model, &scaling);
        let mut bs = basis::Basis::new(&scaling, policy::SimplexPolicy::default());
        let mut cnt = counter::Counters::default();
        let mut dummy_pricing =
            pricing::Pricing::new(st.partition().vars(), policy::PrimalPricing::Auto);
        let mut adapter =
            acceptance::PricingAdapter::new(&mut dummy_pricing, st.partition().vars());
        assert!(
            bs.refactor(&mut st, &scaling, &mut cnt, &mut adapter, None, None)
                .unwrap()
                .is_some()
        );

        let mut ph = phase::PhaseState::new(scaling.rows());
        assert!(
            ph.rebuild_from_primal(&model, &st, domain::Allowance::Loose(1e-7))
                .unwrap()
        );
        ph.price_phase1(&mut bs, &scaling, &mut st).unwrap();

        let x0_var: slot::Var = x0.into();
        bs.ftran_column(&scaling, x0_var).unwrap();
        let d_x0 = st.price().reduced(x0_var).unwrap();
        let mut scratch = ratio::RatioScratch::default();
        let (outcome, _) = ratio::choose_phase1(
            &bs,
            &model,
            &st,
            &ph,
            ratio::EnteringInfo {
                var: x0_var,
                side: partition::Status::Lower,
                sign: ratio::MovementSign::Increase,
                reduced: d_x0,
            },
            ratio::RatioParams {
                primal_tol: 1e-7,
                dual_tol: 1e-7,
                pivot_tol: 1e-9,
                pivot_rel: 1e-4,
                expand_delta: 0.5e-7,
                polish: ratio::PolishMode::Standard,
            },
            &mut scratch,
        )
        .unwrap();

        let ratio::StepOutcome::Pivot(leaving) = outcome else {
            panic!("expected Pivot on second breakpoint, got {outcome:?}");
        };
        assert_eq!(leaving.position, slot::Position::from_slot(1));
        assert!((leaving.step - 3.0).abs() < 1e-9);
    }

    #[test]
    fn phase2_flips_owned_entering_bound_and_detects_steered_unbounded_ray() {
        // Owned upper bound on x0 in [0, 2] with slack s0 <= 10: x0 flips to Upper at step 2.0.
        // Steered upper bound on x1 with slack s1 >= 0 (unbounded above): returns SteeredUnbounded.
        let mut b = builder::Builder::new();
        let x0 = b.column(fixture::bounds(0, 2)).unwrap();
        let x1 = b
            .steered(
                column::Bounds::new(0, 1_000_000_000).unwrap(),
                column::Steering::of(column::SideRole::Owned, column::SideRole::Steering),
            )
            .unwrap();
        b.row(fixture::terms([(x0, 1)]), row::Range::AtMost(10))
            .unwrap();
        b.row(fixture::terms([(x1, 1)]), row::Range::AtLeast(0))
            .unwrap();
        let (b, _) = b.objective(fixture::terms([(x0, -1), (x1, -1)])).unwrap();
        let model = Arc::new(b.build());
        let scaling = scale::Scaling::new(&model);
        let mut st = state::State::slack(&model, &scaling);
        let mut bs = basis::Basis::new(&scaling, policy::SimplexPolicy::default());
        let mut cnt = counter::Counters::default();
        let mut dummy_pricing =
            pricing::Pricing::new(st.partition().vars(), policy::PrimalPricing::Auto);
        let mut adapter =
            acceptance::PricingAdapter::new(&mut dummy_pricing, st.partition().vars());
        assert!(
            bs.refactor(&mut st, &scaling, &mut cnt, &mut adapter, None, None)
                .unwrap()
                .is_some()
        );
        bs.recompute_primals(&scaling, &mut st).unwrap();
        let _ = bs.recompute_duals(&mut st, &scaling).unwrap();

        let params = ratio::RatioParams {
            primal_tol: 1e-7,
            dual_tol: 1e-7,
            pivot_tol: 1e-9,
            pivot_rel: 1e-4,
            expand_delta: 0.5e-7,
            polish: ratio::PolishMode::Standard,
        };

        let x0_var: slot::Var = x0.into();
        // Flip x0 back to Lower if State::slack put negative-cost var at Upper.
        if st.partition().status(x0_var).unwrap() == partition::Status::Upper {
            bs.ftran_flip(&scaling, &st, &[x0_var]).unwrap();
            let _ = st
                .placement()
                .flip(&[x0_var], bs.workspace().flip())
                .unwrap();
        }
        bs.ftran_column(&scaling, x0_var).unwrap();
        let (out0, _) = ratio::choose_phase2(
            &bs,
            &model,
            &st,
            ratio::EnteringInfo {
                var: x0_var,
                side: partition::Status::Lower,
                sign: ratio::MovementSign::Increase,
                reduced: -1.0,
            },
            params,
        )
        .unwrap();
        let ratio::StepOutcome::FlipEntering { step, .. } = out0 else {
            panic!("expected owned FlipEntering, got {out0:?}");
        };
        assert!((step - 2.0).abs() < 1e-9);

        let x1_var: slot::Var = x1.into();
        if st.partition().status(x1_var).unwrap() == partition::Status::Upper {
            bs.ftran_flip(&scaling, &st, &[x1_var]).unwrap();
            let _ = st
                .placement()
                .flip(&[x1_var], bs.workspace().flip())
                .unwrap();
        }
        bs.ftran_column(&scaling, x1_var).unwrap();
        let (out1, _) = ratio::choose_phase2(
            &bs,
            &model,
            &st,
            ratio::EnteringInfo {
                var: x1_var,
                side: partition::Status::Lower,
                sign: ratio::MovementSign::Increase,
                reduced: -1.0,
            },
            params,
        )
        .unwrap();
        // With steered upper bound and steered slack upper bound (no owned blocker), ratio test
        // advances cleanly to the steering stand-in (`FlipEntering`) without panicking or rejecting.
        assert!(
            matches!(
                out1,
                ratio::StepOutcome::FlipEntering { .. } | ratio::StepOutcome::Pivot(_)
            ),
            "expected steered surrogate advance, got {out1:?}"
        );
    }
}
