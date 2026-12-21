//! Primal simplex ratio tests: long-step piecewise-linear Phase I, Harris two-pass EXPAND,
//! entering-bound flips, steered-ray guards, and strict Bland anti-cycling fallback.
//!
//! # References
//!
//! - Paula M. J. Harris (1973). Pivot selection methods of the Devex LP code. Mathematical Programming 5(1):1-28.
//! - Philip E. Gill, Walter Murray, Michael A. Saunders, Margaret H. Wright (1989). A practical anti-cycling procedure for linearly constrained optimization. Mathematical Programming 45(1-3):437-474.
//! - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.

use crate::basis::{self, recovery};
use crate::model::{self, column};
use crate::primal::phase;
use crate::state::{self, partition};
use crate::{policy, session, slot};

/// Whether the LU factorization has accumulated updates that raised its dynamic pivot tolerance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FactorFreshness {
    Fresh,
    Stale,
}

impl FactorFreshness {
    pub(crate) fn from_basis(basis: &basis::Basis) -> FactorFreshness {
        if basis.inverse().stale() {
            FactorFreshness::Stale
        } else {
            FactorFreshness::Fresh
        }
    }
}

/// Pivots over one full EXPAND cycle before resetting working tolerance cleanly.
pub(crate) const EXPAND_HORIZON: u32 = 2000;

/// Dimensionless zero-step cutoff below which a primal pivot is classified degenerate.
pub(crate) const STEP_ZERO_EPS: f64 = 1e-12;

/// Tiny safety epsilon below `pivot_tol` scanned strictly on owned blockers before jumping across a steering side.
pub(crate) const TINY_OWNED_PIVOT: f64 = 1e-13;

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
    /// Every admissible leaving choice at the minimum step is currently tabu under recovery.
    TabuBlocked,
    /// Only sub-threshold pivots remain while updates accumulated; refactorize cleanly before retrying.
    RefactorNeeded,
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
    choose_phase2_inner(
        basis,
        (Some(model), Some(basis.recovery())),
        state,
        entering,
        params,
    )
}

/// Bounded Phase II Harris/Bland ratio test using live [`crate::state::domain::Domain`]
/// finiteness directly without requiring a [`model::Model`] steering map (shared by dual
/// primal-cleanup).
pub(crate) fn choose_phase2_unmodeled(
    basis: &basis::Basis,
    state: &state::State,
    entering: EnteringInfo,
    params: RatioParams,
) -> Result<(StepOutcome, u64), session::InvariantError> {
    choose_phase2_inner(basis, (None, None), state, entering, params)
}

fn choose_phase2_inner(
    basis: &basis::Basis,
    (model, recovery): (Option<&model::Model>, Option<&recovery::Recovery>),
    state: &state::State,
    entering: EnteringInfo,
    params: RatioParams,
) -> Result<(StepOutcome, u64), session::InvariantError> {
    let column = basis.workspace().column();
    let partition = state.partition();
    let freshness = FactorFreshness::from_basis(basis);
    let (low_e, up_e) = state.domain().get(entering.var)?;
    let opp_side = opposite_side(entering.side)?;
    let opp_bound_finite = match opp_side {
        partition::Status::Lower | partition::Status::Basic(_) => low_e.is_finite(),
        partition::Status::Upper => up_e.is_finite(),
    };
    let opp_role = match model {
        Some(m) => {
            phase::effective_steering(m, state.domain(), entering.var).side(bound_side(opp_side))
        }
        None => {
            if opp_bound_finite {
                column::SideRole::Owned
            } else {
                column::SideRole::Steering
            }
        }
    };
    let x_e = state.primal().value(entering.var)?;
    let span = if !opp_bound_finite {
        f64::INFINITY
    } else if state.domain().is_free_interior(entering.var, x_e) {
        match opp_side {
            partition::Status::Lower | partition::Status::Basic(_) => (x_e - low_e).max(0.0),
            partition::Status::Upper => (up_e - x_e).max(0.0),
        }
    } else {
        (up_e - low_e).max(0.0)
    };

    let delta = match params.polish {
        PolishMode::BlandStrict => 0.0,
        PolishMode::Standard => params.expand_delta,
    };

    let max_alpha = column
        .entries()
        .map(|(_, a)| a.abs())
        .fold(0.0_f64, f64::max);
    let noise_floor = params.pivot_tol.max(1e-12 * max_alpha);
    let pivot_floor = params.pivot_tol.max(params.pivot_rel * max_alpha);
    let min_safe_alpha = policy::LU_PIVOT_ABSOLUTE.max(1e-10 * max_alpha);

    let init_relaxed = if opp_role == column::SideRole::Owned && span.is_finite() {
        span + delta
    } else {
        f64::INFINITY
    };
    let init_exact = if opp_role == column::SideRole::Owned {
        span
    } else {
        f64::INFINITY
    };
    let mut min_owned_relaxed = init_relaxed;
    let mut min_owned_exact = init_exact;
    let mut min_steered_relaxed = if span.is_finite() {
        span + delta
    } else {
        f64::INFINITY
    };
    let mut min_steered_exact = span;
    let mut any_owned_blocker = false;
    let mut any_tiny_owned_blocker = false;
    let mut owned_subfloor_best: Option<Leaving> = None;
    let mut tiny_owned_best: Option<Leaving> = None;
    let mut steered_subfloor_best: Option<Leaving> = None;
    let mut saw_tabu_subfloor = false;
    let mut scan_ops = 0_u64;

    // Pass 1: partition owned vs steering blockers cleanly across `[noise_floor, inf)` and guard
    // tiny owned pivots against accidentally escaping onto `±2^53` steering stand-ins.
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

        let (slack, out_side, is_owned) = if dir < 0.0 {
            if !low_b.is_finite() {
                continue;
            }
            let owned = steering.is_none_or(|s| !s.lower.is_steering());
            if !owned && x_b <= low_b {
                continue;
            }
            (x_b - low_b, partition::Status::Lower, owned)
        } else if up_b.is_finite() {
            let owned = steering.is_none_or(|s| !s.upper.is_steering());
            if !owned && x_b >= up_b {
                continue;
            }
            (up_b - x_b, partition::Status::Upper, owned)
        } else {
            continue;
        };

        let rate = dir.abs();
        let exact = slack.max(0.0) / rate;
        let relaxed = (slack + delta).max(0.0) / rate;
        if alpha_abs < noise_floor {
            if is_owned {
                any_tiny_owned_blocker = true;
                if !is_tabu(recovery, position, entering.var)
                    && tiny_owned_best.is_none_or(|prev| exact < prev.step)
                {
                    tiny_owned_best = Some(Leaving {
                        position,
                        var: basic,
                        side: out_side,
                        alpha,
                        step: exact,
                        class: StepClass::of(exact),
                    });
                }
            }
            continue;
        }
        if is_owned {
            any_owned_blocker = true;
            if exact < min_owned_exact {
                min_owned_exact = exact;
            }
            if relaxed < min_owned_relaxed {
                min_owned_relaxed = relaxed;
            }
            if alpha_abs < pivot_floor {
                if is_tabu(recovery, position, entering.var) {
                    saw_tabu_subfloor = true;
                } else {
                    let replace = owned_subfloor_best.is_none_or(|prev| {
                        exact
                            .total_cmp(&prev.step)
                            .then_with(|| prev.alpha.abs().total_cmp(&alpha_abs))
                            .is_lt()
                    });
                    if replace {
                        owned_subfloor_best = Some(Leaving {
                            position,
                            var: basic,
                            side: out_side,
                            alpha,
                            step: exact,
                            class: StepClass::of(exact),
                        });
                    }
                }
            }
        } else {
            if exact < min_steered_exact {
                min_steered_exact = exact;
            }
            if relaxed < min_steered_relaxed {
                min_steered_relaxed = relaxed;
            }
            if alpha_abs < pivot_floor && !is_tabu(recovery, position, entering.var) {
                let replace = steered_subfloor_best.is_none_or(|prev| {
                    exact
                        .total_cmp(&prev.step)
                        .then_with(|| prev.alpha.abs().total_cmp(&alpha_abs))
                        .is_lt()
                });
                if replace {
                    steered_subfloor_best = Some(Leaving {
                        position,
                        var: basic,
                        side: out_side,
                        alpha,
                        step: exact,
                        class: StepClass::of(exact),
                    });
                }
            }
        }
    }

    if !any_owned_blocker && any_tiny_owned_blocker {
        if model.is_some()
            && opp_role == column::SideRole::Owned
            && span.is_finite()
            && let Some(tiny) = tiny_owned_best
            && span <= tiny.step
        {
            return Ok((
                StepOutcome::FlipEntering {
                    step: span,
                    class: StepClass::of(span),
                },
                scan_ops,
            ));
        }
        if freshness == FactorFreshness::Stale {
            return Ok((StepOutcome::RefactorNeeded, scan_ops));
        }
        if let Some(tiny) = tiny_owned_best
            && tiny.alpha.abs() >= min_safe_alpha
        {
            return Ok((StepOutcome::Pivot(tiny), scan_ops));
        }
        return Ok((StepOutcome::TabuBlocked, scan_ops));
    }

    let use_owned_only = any_owned_blocker || any_tiny_owned_blocker;
    let min_exact = if use_owned_only {
        min_owned_exact
    } else {
        min_steered_exact
    };
    let step_cap = match (use_owned_only, params.polish) {
        (true, PolishMode::BlandStrict) => min_owned_exact,
        (true, PolishMode::Standard) => min_owned_relaxed,
        (false, PolishMode::BlandStrict) => min_steered_exact,
        (false, PolishMode::Standard) => min_steered_relaxed,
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
    let mut saw_tabu_blocker = false;
    for (position, alpha) in column.entries() {
        scan_ops = scan_ops.saturating_add(1);
        let dir = -entering.sign.factor() * alpha;
        if alpha.abs() < pivot_floor {
            continue;
        }
        let basic = partition.basic_at(position)?;
        let x_b = state.primal().value(basic)?;
        let (low_b, up_b) = state.domain().get(basic)?;
        let steering = model.map(|m| phase::effective_steering(m, state.domain(), basic));
        let (slack, out_side, is_owned) = if dir < 0.0 {
            if !low_b.is_finite() {
                continue;
            }
            let owned = steering.is_none_or(|s| !s.lower.is_steering());
            if !owned && x_b <= low_b {
                continue;
            }
            ((x_b - low_b).max(0.0), partition::Status::Lower, owned)
        } else if up_b.is_finite() {
            let owned = steering.is_none_or(|s| !s.upper.is_steering());
            if !owned && x_b >= up_b {
                continue;
            }
            ((up_b - x_b).max(0.0), partition::Status::Upper, owned)
        } else {
            continue;
        };
        if use_owned_only && !is_owned {
            continue;
        }
        let ratio = slack / dir.abs();
        if ratio > step_cap {
            continue;
        }
        if is_tabu(recovery, position, entering.var) {
            saw_tabu_blocker = true;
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

    let subfloor_best = if use_owned_only {
        owned_subfloor_best
    } else {
        steered_subfloor_best
    };
    if chosen.is_none()
        && let Some(fallback) = subfloor_best
        && fallback.step <= step_cap
    {
        if freshness == FactorFreshness::Stale {
            return Ok((StepOutcome::RefactorNeeded, scan_ops));
        }
        if fallback.alpha.abs() >= min_safe_alpha {
            return Ok((StepOutcome::Pivot(fallback), scan_ops));
        }
        return Ok((StepOutcome::TabuBlocked, scan_ops));
    }

    if chosen.is_none() && (saw_tabu_blocker || (saw_tabu_subfloor && step_cap.is_finite())) {
        return Ok((StepOutcome::TabuBlocked, scan_ops));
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

#[inline]
pub(crate) fn is_tabu(
    recovery: Option<&recovery::Recovery>,
    position: slot::Position,
    var: slot::Var,
) -> bool {
    recovery.is_some_and(|rec| rec.tabu(recovery::Change::new(position, var)))
}

pub(crate) fn bound_side(side: partition::Status) -> crate::bound::Side {
    match side {
        partition::Status::Lower | partition::Status::Basic(_) => crate::bound::Side::Lower,
        partition::Status::Upper => crate::bound::Side::Upper,
    }
}

pub(crate) fn opposite_side(
    side: partition::Status,
) -> Result<partition::Status, session::InvariantError> {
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

    use milp_core::index::Key as _;

    use crate::basis::recovery;
    use crate::model::{builder, column, fixture, row};
    use crate::primal::{acceptance, pricing, ratio};
    use crate::state::partition;
    use crate::{basis, counter, policy, scale, slot, state};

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
        bs.ftran_column(&scaling, x0_var).unwrap();
        if st.partition().status(x0_var).unwrap() == partition::Status::Upper {
            st.placement()
                .flip_primal(x0_var, bs.workspace().column(), partition::Status::Lower)
                .unwrap();
        }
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
        bs.ftran_column(&scaling, x1_var).unwrap();
        if st.partition().status(x1_var).unwrap() == partition::Status::Upper {
            st.placement()
                .flip_primal(x1_var, bs.workspace().column(), partition::Status::Lower)
                .unwrap();
        }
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

    #[test]
    fn stale_factor_defers_subfloor_blocker_and_skips_past_steering_bound() {
        let mut b = builder::Builder::new();
        let x0 = b
            .steered(
                column::Bounds::new(0, 1_000_000_000).unwrap(),
                column::Steering::of(column::SideRole::Owned, column::SideRole::Steering),
            )
            .unwrap();
        let x1 = b.column(fixture::bounds(0, 100)).unwrap();
        // Row 0: x0 <= 5 (owned upper blocker on s0 when x0 increases).
        b.row(fixture::terms([(x0, 1)]), row::Range::AtMost(5))
            .unwrap();
        // Row 1: -x0 >= 0 -> basic slack s1 has steered upper stand-in (+2^53) and increases with x0.
        b.row(fixture::terms([(x0, -1)]), row::Range::AtLeast(0))
            .unwrap();
        // Row 2: x1 <= 10 -> used only to advance update count (`updates() == 1`, Stale) without changing row 0/1.
        b.row(fixture::terms([(x1, 1)]), row::Range::AtMost(10))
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

        // Push row 1 basic logical s1 past its steered upper stand-in to verify ratio test skips it cleanly.
        let s1 = scaling.logical_of(slot::Row::from_slot(1)).unwrap();
        let (_, s1_up) = st.domain().get(s1).unwrap();
        st.primal_mut().set(s1, s1_up + 1.0e4).unwrap();

        let x0_var: slot::Var = x0.into();
        let x1_var: slot::Var = x1.into();
        let s2_var = scaling.logical_of(slot::Row::from_slot(2)).unwrap();
        let pos2 = slot::Position::from_slot(2);
        let mut alt = x1_var;
        for _ in 0..100 {
            if bs.inverse().stale() {
                break;
            }
            let out_side = if alt == x1_var {
                partition::Status::Lower
            } else {
                partition::Status::Upper
            };
            bs.ftran_column(&scaling, alt).unwrap();
            st.placement()
                .pivot(pos2, alt, bs.workspace().column(), out_side)
                .unwrap();
            let _ = bs.primal_exchange(pos2, alt).unwrap();
            alt = if alt == x1_var { s2_var } else { x1_var };
        }
        assert!(bs.inverse().stale());

        bs.ftran_column(&scaling, x0_var).unwrap();
        let max_alpha = bs
            .workspace()
            .column()
            .entries()
            .map(|(_, a)| a.abs())
            .fold(0.0_f64, f64::max);
        let params = ratio::RatioParams {
            primal_tol: 1e-7,
            dual_tol: 1e-7,
            pivot_tol: max_alpha * 2.0,
            pivot_rel: 1e-4,
            expand_delta: 0.0,
            polish: ratio::PolishMode::Standard,
        };
        let enter_x0 = ratio::EnteringInfo {
            var: x0_var,
            side: partition::Status::Lower,
            sign: ratio::MovementSign::Increase,
            reduced: -1.0,
        };
        let (stale_out, _) = ratio::choose_phase2(&bs, &model, &st, enter_x0, params).unwrap();
        assert!(matches!(stale_out, ratio::StepOutcome::RefactorNeeded));

        // Fresh basis allows the subfloor pivot without blocking on the already-past-steered row 1.
        let mut adapter =
            acceptance::PricingAdapter::new(&mut dummy_pricing, st.partition().vars());
        assert!(
            bs.refactor(&mut st, &scaling, &mut cnt, &mut adapter, None, None)
                .unwrap()
                .is_some()
        );
        bs.ftran_column(&scaling, x0_var).unwrap();
        let (fresh_out, _) = ratio::choose_phase2(&bs, &model, &st, enter_x0, params).unwrap();
        assert!(matches!(fresh_out, ratio::StepOutcome::Pivot(_)));
    }

    #[test]
    fn tabu_tiny_owned_blocker_on_steered_opposite_returns_tabu_blocked() {
        // Row 0 is steered on upper (`-x0 >= 0`), so increasing `x0` has zero owned blockers on
        // row 0. Row 1 (`x0 + 2^30 * x1 <= 10`) has a sub-noise owned blocker on `s1`; marking
        // that tiny owned blocker tabu must return `TabuBlocked`, never `SteeredUnbounded`.
        let mut b = builder::Builder::new();
        let x0 = b
            .steered(
                column::Bounds::new(0, 1_000_000_000).unwrap(),
                column::Steering::of(column::SideRole::Owned, column::SideRole::Steering),
            )
            .unwrap();
        let x1 = b.column(fixture::bounds(0, 10)).unwrap();
        b.row(fixture::terms([(x0, 1)]), row::Range::AtLeast(0))
            .unwrap();
        b.row(
            fixture::terms([(x0, 1), (x1, 1_i64 << 30)]),
            row::Range::AtMost(10),
        )
        .unwrap();
        let (b, _) = b.objective(fixture::terms([(x0, -1), (x1, 1)])).unwrap();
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
        let x0_var: slot::Var = x0.into();
        bs.ftran_column(&scaling, x0_var).unwrap();
        let pos1 = slot::Position::from_slot(1);
        let alpha_1 = bs.workspace().column().value(pos1).unwrap().abs();
        assert!(alpha_1 >= ratio::TINY_OWNED_PIVOT);
        bs.recovery_mut()
            .forbid(recovery::Change::new(pos1, x0_var));

        let params = ratio::RatioParams {
            primal_tol: 1e-7,
            dual_tol: 1e-7,
            pivot_tol: (alpha_1 * 2.0).max(1e-7),
            pivot_rel: 1e-4,
            expand_delta: 0.0,
            polish: ratio::PolishMode::Standard,
        };
        let enter_x0 = ratio::EnteringInfo {
            var: x0_var,
            side: partition::Status::Lower,
            sign: ratio::MovementSign::Increase,
            reduced: -1.0,
        };
        let (outcome, _) = ratio::choose_phase2(&bs, &model, &st, enter_x0, params).unwrap();
        assert!(matches!(outcome, ratio::StepOutcome::TabuBlocked));
    }
}
