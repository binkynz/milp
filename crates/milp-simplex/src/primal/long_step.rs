//! Long-step piecewise-linear Phase I BFRT ratio test for primal simplex.
//!
//! Collects finite `SideRole::Owned` bound crossings along the FTRAN direction, tracks subgradient
//! slope reduction past exact breakpoints, and falls back to a stable single-step Harris selection
//! when the zero-slope crossing would pivot on an unstable entry.
//!
//! # References
//!
//! - Philip Wolfe (1963). A technique for resolving degeneracy in linear programming. Journal of the Society for Industrial and Applied Mathematics 11(2):205-211.
//! - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.

use milp_core::index::Key as _;

use crate::basis::{self, recovery};
use crate::model::{self, column};
use crate::primal::{phase, ratio};
use crate::state::{self, partition};
use crate::{policy, session, slot};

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
    entering: ratio::EnteringInfo,
    params: ratio::RatioParams,
    scratch: &mut RatioScratch,
) -> Result<(ratio::StepOutcome, u64), session::InvariantError> {
    let missing = session::InvariantError {
        at: &"primal_ratio::choose_phase1",
    };
    let recovery = basis.recovery();
    let freshness = ratio::FactorFreshness::from_basis(basis);
    let column = basis.workspace().column();
    let partition = state.partition();
    let (low_e, up_e) = state.domain().get(entering.var)?;
    let x_e = state.primal().value(entering.var)?;
    let opp_side = ratio::opposite_side(entering.side)?;
    let opp_role = phase::effective_steering(model, state.domain(), entering.var)
        .side(ratio::bound_side(opp_side));
    let theta_opp = if state.domain().is_free_interior(entering.var, x_e) {
        match opp_side {
            partition::Status::Lower | partition::Status::Basic(_) => (x_e - low_e).max(0.0),
            partition::Status::Upper => (up_e - x_e).max(0.0),
        }
    } else {
        (up_e - low_e).max(0.0)
    };

    scratch.breakpoints.clear();
    let max_alpha = column
        .entries()
        .map(|(_, a)| a.abs())
        .fold(0.0_f64, f64::max);
    let noise_floor = ratio::TINY_OWNED_PIVOT.max(1e-13 * max_alpha);
    let mut scan_ops = 0_u64;

    for (position, alpha) in column.entries() {
        scan_ops = scan_ops.saturating_add(1);
        let alpha_abs = alpha.abs();
        if alpha_abs <= noise_floor {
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

    let pivot_floor = params.pivot_tol.max(params.pivot_rel * max_alpha);
    let min_safe_alpha = policy::LU_PIVOT_ABSOLUTE.max(1e-10 * max_alpha);

    if params.polish == ratio::PolishMode::BlandStrict {
        return choose_phase1_single_step(
            &scratch.breakpoints,
            (theta_opp, opp_role),
            (
                pivot_floor,
                min_safe_alpha,
                freshness,
                recovery,
                entering.var,
            ),
            params,
            scan_ops,
        );
    }

    let initial_viol = -(entering.sign.factor() * entering.reduced);
    let mut slope = -initial_viol.abs();
    let slope_stop = -0.5 * params.dual_tol;

    let mut crit_idx: Option<usize> = None;
    for (idx, bp) in scratch.breakpoints.iter().enumerate() {
        if opp_role == column::SideRole::Owned && bp.t > theta_opp {
            return Ok((
                ratio::StepOutcome::FlipEntering {
                    step: theta_opp,
                    class: ratio::StepClass::of(theta_opp),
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
                ratio::StepOutcome::FlipEntering {
                    step: theta_opp,
                    class: ratio::StepClass::of(theta_opp),
                },
                scan_ops,
            ));
        }
        if let Some(last) = scratch.breakpoints.iter().rev().copied().find(|bp| {
            bp.alpha.abs() >= pivot_floor
                && !ratio::is_tabu(Some(recovery), bp.position, entering.var)
        }) {
            return Ok((
                ratio::StepOutcome::Pivot(ratio::Leaving {
                    position: last.position,
                    var: last.var,
                    side: last.leave_side,
                    alpha: last.alpha,
                    step: last.t,
                    class: ratio::StepClass::of(last.t),
                }),
                scan_ops,
            ));
        }
        if freshness == ratio::FactorFreshness::Stale
            && scratch
                .breakpoints
                .iter()
                .any(|bp| !ratio::is_tabu(Some(recovery), bp.position, entering.var))
        {
            return Ok((ratio::StepOutcome::RefactorNeeded, scan_ops));
        }
        if let Some(last) = scratch.breakpoints.iter().rev().copied().find(|bp| {
            bp.alpha.abs() >= min_safe_alpha
                && !ratio::is_tabu(Some(recovery), bp.position, entering.var)
        }) {
            return Ok((
                ratio::StepOutcome::Pivot(ratio::Leaving {
                    position: last.position,
                    var: last.var,
                    side: last.leave_side,
                    alpha: last.alpha,
                    step: last.t,
                    class: ratio::StepClass::of(last.t),
                }),
                scan_ops,
            ));
        }
        if !scratch.breakpoints.is_empty() {
            return Ok((ratio::StepOutcome::TabuBlocked, scan_ops));
        }
        return Ok((ratio::StepOutcome::SteeredUnbounded, scan_ops));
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
        if bp.alpha.abs() < pivot_floor || ratio::is_tabu(Some(recovery), bp.position, entering.var)
        {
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
            ratio::StepOutcome::Pivot(ratio::Leaving {
                position: picked.position,
                var: picked.var,
                side: picked.leave_side,
                alpha: picked.alpha,
                step: picked.t,
                class: ratio::StepClass::of(picked.t),
            }),
            scan_ops,
        ));
    }

    // Look backward within `[0, t_crit]` for the deepest numerically strong non-tabu pivot
    // before falling back to single-step / refactorization.
    if let Some(earlier) = scratch
        .breakpoints
        .get(..start_idx)
        .unwrap_or(&[])
        .iter()
        .rev()
        .copied()
        .find(|bp| {
            bp.alpha.abs() >= pivot_floor
                && !ratio::is_tabu(Some(recovery), bp.position, entering.var)
        })
    {
        return Ok((
            ratio::StepOutcome::Pivot(ratio::Leaving {
                position: earlier.position,
                var: earlier.var,
                side: earlier.leave_side,
                alpha: earlier.alpha,
                step: earlier.t,
                class: ratio::StepClass::of(earlier.t),
            }),
            scan_ops,
        ));
    }

    choose_phase1_single_step(
        &scratch.breakpoints,
        (theta_opp, opp_role),
        (
            pivot_floor,
            min_safe_alpha,
            freshness,
            recovery,
            entering.var,
        ),
        params,
        scan_ops,
    )
}

fn choose_phase1_single_step(
    breakpoints: &[Breakpoint],
    (theta_opp, opp_role): (f64, column::SideRole),
    (pivot_floor, min_safe_alpha, freshness, recovery, entering): (
        f64,
        f64,
        ratio::FactorFreshness,
        &recovery::Recovery,
        slot::Var,
    ),
    params: ratio::RatioParams,
    scan_ops: u64,
) -> Result<(ratio::StepOutcome, u64), session::InvariantError> {
    let Some(first) = breakpoints.first().copied() else {
        return Ok((
            if opp_role == column::SideRole::Owned && theta_opp.is_finite() {
                ratio::StepOutcome::FlipEntering {
                    step: theta_opp,
                    class: ratio::StepClass::of(theta_opp),
                }
            } else {
                ratio::StepOutcome::SteeredUnbounded
            },
            scan_ops,
        ));
    };
    if opp_role == column::SideRole::Owned && theta_opp <= first.t {
        return Ok((
            ratio::StepOutcome::FlipEntering {
                step: theta_opp,
                class: ratio::StepClass::of(theta_opp),
            },
            scan_ops,
        ));
    }

    let delta = match params.polish {
        ratio::PolishMode::BlandStrict => 0.0,
        ratio::PolishMode::Standard => params.expand_delta,
    };
    let mut chosen: Option<Breakpoint> = None;
    let mut saw_subfloor = false;
    let mut saw_tabu = false;
    if params.polish == ratio::PolishMode::BlandStrict {
        for &bp in breakpoints {
            if (bp.t - first.t) > 1e-13 * (1.0 + first.t) {
                break;
            }
            if ratio::is_tabu(Some(recovery), bp.position, entering) {
                saw_tabu = true;
                continue;
            }
            if bp.alpha.abs() < pivot_floor {
                saw_subfloor = true;
                continue;
            }
            if chosen.is_none_or(|prev| bp.var < prev.var) {
                chosen = Some(bp);
            }
        }
    } else {
        for &bp in breakpoints {
            if (bp.t - first.t) * bp.rate > delta {
                break;
            }
            if ratio::is_tabu(Some(recovery), bp.position, entering) {
                saw_tabu = true;
                continue;
            }
            if bp.alpha.abs() < pivot_floor {
                saw_subfloor = true;
                continue;
            }
            let replace = match chosen {
                None => true,
                Some(prev) => bp
                    .alpha
                    .abs()
                    .total_cmp(&prev.alpha.abs())
                    .then_with(|| prev.var.cmp(&bp.var))
                    .is_gt(),
            };
            if replace {
                chosen = Some(bp);
            }
        }
    }

    if let Some(chosen) = chosen {
        return Ok((
            ratio::StepOutcome::Pivot(ratio::Leaving {
                position: chosen.position,
                var: chosen.var,
                side: chosen.leave_side,
                alpha: chosen.alpha,
                step: chosen.t,
                class: ratio::StepClass::of(chosen.t),
            }),
            scan_ops,
        ));
    }

    if saw_subfloor {
        if freshness == ratio::FactorFreshness::Stale {
            return Ok((ratio::StepOutcome::RefactorNeeded, scan_ops));
        }
        let mut fallback: Option<Breakpoint> = None;
        for &bp in breakpoints {
            if (bp.t - first.t) * bp.rate > delta && params.polish != ratio::PolishMode::BlandStrict
            {
                break;
            }
            if bp.alpha.abs() < min_safe_alpha
                || ratio::is_tabu(Some(recovery), bp.position, entering)
            {
                continue;
            }
            let replace = match fallback {
                None => true,
                Some(prev) => bp
                    .alpha
                    .abs()
                    .total_cmp(&prev.alpha.abs())
                    .then_with(|| prev.var.cmp(&bp.var))
                    .is_gt(),
            };
            if replace {
                fallback = Some(bp);
            }
        }
        if let Some(chosen) = fallback {
            return Ok((
                ratio::StepOutcome::Pivot(ratio::Leaving {
                    position: chosen.position,
                    var: chosen.var,
                    side: chosen.leave_side,
                    alpha: chosen.alpha,
                    step: chosen.t,
                    class: ratio::StepClass::of(chosen.t),
                }),
                scan_ops,
            ));
        }
        if breakpoints
            .iter()
            .any(|bp| !ratio::is_tabu(Some(recovery), bp.position, entering))
        {
            return Ok((ratio::StepOutcome::TabuBlocked, scan_ops));
        }
    }

    if saw_tabu {
        Ok((ratio::StepOutcome::TabuBlocked, scan_ops))
    } else {
        Ok((ratio::StepOutcome::SteeredUnbounded, scan_ops))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::index::Key as _;

    use crate::model::{builder, fixture, row};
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
        ph.price_phase1(
            &mut bs,
            &scaling,
            &mut st,
            crate::state::partition::scope::ColumnScope::All,
        )
        .unwrap();

        let x0_var: slot::Var = x0.into();
        bs.ftran_column(&scaling, x0_var).unwrap();
        let d_x0 = st.price().reduced(x0_var).unwrap();
        let mut scratch = super::RatioScratch::default();
        let (outcome, _) = super::choose_phase1(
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
}
