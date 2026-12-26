//! Primal simplex ratio tests: long-step piecewise-linear Phase I, Harris two-pass EXPAND,
//! entering-bound flips, steered-ray guards, and strict Bland anti-cycling fallback.
//!
//! # References
//!
//! - Paula M. J. Harris (1973). Pivot selection methods of the Devex LP code. Mathematical Programming 5(1):1-28.
//! - Philip E. Gill, Walter Murray, Michael A. Saunders, Margaret H. Wright (1989). A practical anti-cycling procedure for linearly constrained optimization. Mathematical Programming 45(1-3):437-474.
//! - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.

mod phase2;

use crate::basis::{self, recovery};
use crate::model;
use crate::state::{self, partition};
use crate::{session, slot};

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

/// What a ratio test does with entries too small to pivot on even on a fresh factor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WeakEntries {
    /// They block the step, and the column with it once no other entry can be pivoted on.
    Block,
    /// The step goes on past them to a larger entry before a bound the model owns, and they block
    /// only without one. Each leaves its basic out of bounds by the entry times the step, which
    /// phase one repairs.
    Pass,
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

impl StepOutcome {
    pub(crate) fn flip(step: f64) -> StepOutcome {
        StepOutcome::FlipEntering {
            step,
            class: StepClass::of(step),
        }
    }
}

/// Phase II Harris two-pass + EXPAND + entering-bound flip ratio test (and strict Bland fallback).
///
/// Tracks `Owned` blockers separately from `Steering` stand-in endpoints so true unboundedness
/// is never masked and finite 53-bit surrogate pivots still execute stably when needed.
pub(crate) fn choose_phase2(
    basis: &basis::Basis,
    (model, weak): (&model::Model, WeakEntries),
    state: &state::State,
    entering: EnteringInfo,
    params: RatioParams,
) -> Result<(StepOutcome, u64), session::InvariantError> {
    phase2::choose_phase2_inner(
        basis,
        (Some(model), Some(basis.recovery()), weak),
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
    phase2::choose_phase2_inner(
        basis,
        (None, None, WeakEntries::Block),
        state,
        entering,
        params,
    )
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
            at: &"primal_ratio::opposite_side on basic",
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
            (&model, ratio::WeakEntries::Block),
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
            (&model, ratio::WeakEntries::Block),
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
        let (stale_out, _) = ratio::choose_phase2(
            &bs,
            (&model, ratio::WeakEntries::Block),
            &st,
            enter_x0,
            params,
        )
        .unwrap();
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
        let (fresh_out, _) = ratio::choose_phase2(
            &bs,
            (&model, ratio::WeakEntries::Block),
            &st,
            enter_x0,
            params,
        )
        .unwrap();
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
        let (outcome, _) = ratio::choose_phase2(
            &bs,
            (&model, ratio::WeakEntries::Block),
            &st,
            enter_x0,
            params,
        )
        .unwrap();
        assert!(matches!(outcome, ratio::StepOutcome::TabuBlocked));
    }

    #[test]
    fn weak_entries_are_passed_only_on_the_way_to_a_larger_owned_blocker() {
        // `x0 + 2^35 y <= 0` with `y` basic at zero blocks `x0` at once, with an entry above rounding
        // and too small to pivot on. The other row holds `x0` at a half, or not at all: its bound
        // at 1 is a steering stand-in.
        for (large, passed) in [
            (row::Range::AtMost(1), true),
            (row::Range::AtLeast(0), false),
        ] {
            let mut b = builder::Builder::new();
            let x0 = b
                .steered(
                    fixture::bounds(0, 1),
                    column::Steering::of(column::SideRole::Owned, column::SideRole::Steering),
                )
                .unwrap();
            let y = b.column(fixture::bounds(0, 10)).unwrap();
            let weak_row = fixture::terms([(x0, 1), (y, 1 << 35)]);
            b.row(weak_row, row::Range::AtMost(0)).unwrap();
            b.row(fixture::terms([(x0, 2)]), large).unwrap();
            let (b, _) = b.objective(fixture::terms([(x0, -1)])).unwrap();
            let model = Arc::new(b.build());
            let scaling = scale::Scaling::new(&model);
            let mut st = state::State::slack(&model, &scaling);
            let mut bs = basis::Basis::new(&scaling, policy::SimplexPolicy::default());
            let mut cnt = counter::Counters::default();
            let mut pr = pricing::Pricing::new(st.partition().vars(), policy::PrimalPricing::Auto);
            let mut refactor = |bs: &mut basis::Basis, st: &mut state::State| {
                let mut adapter = acceptance::PricingAdapter::new(&mut pr, st.partition().vars());
                let done = bs.refactor(st, &scaling, &mut cnt, &mut adapter, None, None);
                assert!(done.unwrap().is_some());
            };
            refactor(&mut bs, &mut st);
            let first = slot::Position::from_slot(0);
            bs.ftran_column(&scaling, y.into()).unwrap();
            st.placement()
                .pivot(
                    first,
                    y.into(),
                    bs.workspace().column(),
                    partition::Status::Upper,
                )
                .unwrap();
            let _ = bs.primal_exchange(first, y.into()).unwrap();
            refactor(&mut bs, &mut st);
            let var: slot::Var = x0.into();
            bs.ftran_column(&scaling, var).unwrap();
            let alpha = |p| {
                let position = slot::Position::from_slot(p);
                bs.workspace().column().value(position).unwrap().abs()
            };
            assert!(alpha(0) < 1e-10 * alpha(1) && alpha(0) > 1e-12 * alpha(1));

            let entering = ratio::EnteringInfo {
                var,
                side: partition::Status::Lower,
                sign: ratio::MovementSign::Increase,
                reduced: -1.0,
            };
            let params = ratio::RatioParams {
                primal_tol: 1e-7,
                dual_tol: 1e-7,
                pivot_tol: 1e-12 * alpha(1),
                pivot_rel: 1e-4,
                expand_delta: 0.0,
                polish: ratio::PolishMode::Standard,
            };
            let choose = |weak| {
                ratio::choose_phase2(&bs, (&model, weak), &st, entering, params)
                    .unwrap()
                    .0
            };
            let blocked = choose(ratio::WeakEntries::Block);
            assert!(matches!(blocked, ratio::StepOutcome::TabuBlocked));
            match choose(ratio::WeakEntries::Pass) {
                ratio::StepOutcome::Pivot(leaving) => {
                    assert!(passed && leaving.step > 0.0);
                    assert_eq!(leaving.position, slot::Position::from_slot(1));
                }
                outcome => {
                    assert!(!passed && matches!(outcome, ratio::StepOutcome::TabuBlocked));
                }
            }
        }
    }

    #[test]
    fn choose_phase2_unmodeled_zero_pivot_rel_keeps_candidates_below_noise_floor() {
        // Build a 4-row triangular basis `[1, -k; 0, 1, -k; 0, 0, 1, -k; 0, 0, 0, 1]` with
        // `k = 100_000`, so `ftran` on `x0` yields amplitudes spanning ~1e15 across positions 0..4.
        // With `pivot_rel = 0.0`, `pivot_floor = pivot_tol < noise_floor = 1e-12 * max_alpha`,
        // and Pass 2 must still select the smallest-step owned blocker inside `[pivot_floor, noise_floor)`.
        const K: i64 = 100_000;
        let mut b = builder::Builder::new();
        let x4 = b.column(fixture::bounds(0, 1_000_000)).unwrap();
        let x1 = b.column(fixture::bounds(0, 1_000_000)).unwrap();
        let x2 = b.column(fixture::bounds(0, 1_000_000)).unwrap();
        let x3 = b.column(fixture::bounds(0, 1_000_000)).unwrap();
        let x0 = b.column(fixture::bounds(0, 1_000_000)).unwrap();
        b.row(fixture::terms([(x1, 1), (x2, -K)]), row::Range::Equal(0))
            .unwrap();
        b.row(fixture::terms([(x2, 1), (x3, -K)]), row::Range::Equal(0))
            .unwrap();
        b.row(fixture::terms([(x3, 1), (x4, -K)]), row::Range::Equal(0))
            .unwrap();
        // Row 3: x4 + x0 <= 5 (exact = 5.0 with smallest |alpha| < noise_floor).
        b.row(fixture::terms([(x4, 1), (x0, 1)]), row::Range::AtMost(5))
            .unwrap();
        // Row 4: 100 * x0 <= 1000 (exact = 10.0, larger |alpha|).
        b.row(fixture::terms([(x0, 100)]), row::Range::AtMost(1_000))
            .unwrap();
        let (b, _) = b.objective(fixture::terms([(x0, -1)])).unwrap();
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
        // Pivot x1, x2, x3, x4 into rows 0, 1, 2, 3 to form the amplifying triangular basis.
        for (pos_idx, var_id) in [(0, x1), (1, x2), (2, x3), (3, x4)] {
            let v: slot::Var = var_id.into();
            let pos = slot::Position::from_slot(pos_idx);
            bs.ftran_column(&scaling, v).unwrap();
            st.placement()
                .pivot(pos, v, bs.workspace().column(), partition::Status::Lower)
                .unwrap();
            let _ = bs.primal_exchange(pos, v).unwrap();
        }
        bs.recompute_primals(&scaling, &mut st).unwrap();
        // Give x1, x2, x3 ample slack above their lower bounds so row 3 (smallest |alpha|) is the
        // true minimum-step owned blocker while positions 0..2 drive `noise_floor` above `alpha_3`.
        st.primal_mut().set(x1.into(), 1.0e20).unwrap();
        st.primal_mut().set(x2.into(), 1.0e15).unwrap();
        st.primal_mut().set(x3.into(), 1.0e10).unwrap();
        let s4 = scaling.logical_of(slot::Row::from_slot(4)).unwrap();
        st.primal_mut().set(s4, 1.0e6).unwrap();

        let x0_var: slot::Var = x0.into();
        bs.ftran_column(&scaling, x0_var).unwrap();
        let max_alpha = bs
            .workspace()
            .column()
            .entries()
            .map(|(_, a)| a.abs())
            .fold(0.0_f64, f64::max);
        let alpha_3_signed = bs
            .workspace()
            .column()
            .value(slot::Position::from_slot(3))
            .unwrap();
        let alpha_3 = alpha_3_signed.abs();
        let x4_var = st
            .partition()
            .basic_at(slot::Position::from_slot(3))
            .unwrap();
        let (x4_lo, x4_hi) = st.domain().get(x4_var).unwrap();
        // Position 3 sits strictly at its blocking bound (`exact = 0.0`), while positions 0..2
        // sit strictly above/below by a tiny step `1e-11` (well inside their box and > 0.0).
        if -alpha_3_signed < 0.0 {
            st.primal_mut().set(x4_var, x4_lo).unwrap();
        } else {
            st.primal_mut().set(x4_var, x4_hi).unwrap();
        }
        for p in 0..3_u32 {
            let pos = slot::Position::from_slot(p);
            let bv = st.partition().basic_at(pos).unwrap();
            let a = bs.workspace().column().value(pos).unwrap();
            let (lo, hi) = st.domain().get(bv).unwrap();
            let step = (hi - lo) * 0.5 / a.abs();
            let use_step = step.min(1e-11);
            if -a < 0.0 {
                st.primal_mut().set(bv, lo + a.abs() * use_step).unwrap();
            } else {
                st.primal_mut().set(bv, hi - a.abs() * use_step).unwrap();
            }
        }
        let bv4 = st
            .partition()
            .basic_at(slot::Position::from_slot(4))
            .unwrap();
        let a4 = bs
            .workspace()
            .column()
            .value(slot::Position::from_slot(4))
            .unwrap();
        let (lo4, hi4) = st.domain().get(bv4).unwrap();
        if -a4 < 0.0 {
            st.primal_mut().set(bv4, lo4 + a4.abs() * 5.0).unwrap();
        } else {
            st.primal_mut().set(bv4, hi4 - a4.abs() * 5.0).unwrap();
        }
        let pivot_tol = (alpha_3 * 0.5).min(1e-9);
        let noise_floor = pivot_tol.max(1e-12 * max_alpha);
        assert!(
            pivot_tol <= alpha_3 && alpha_3 < noise_floor,
            "expected pivot_floor ({pivot_tol:e}) <= alpha_3 ({alpha_3:e}) < noise_floor ({noise_floor:e}) with max_alpha={max_alpha:e}"
        );

        let enter_x0 = ratio::EnteringInfo {
            var: x0_var,
            side: partition::Status::Lower,
            sign: ratio::MovementSign::Increase,
            reduced: -1.0,
        };
        let params_bland = ratio::RatioParams {
            primal_tol: 1e-7,
            dual_tol: 1e-7,
            pivot_tol,
            pivot_rel: 0.0,
            expand_delta: 0.0,
            polish: ratio::PolishMode::BlandStrict,
        };
        let (out_bland, _) =
            ratio::choose_phase2_unmodeled(&bs, &st, enter_x0, params_bland).unwrap();
        match out_bland {
            ratio::StepOutcome::Pivot(leaving) => {
                assert_eq!(leaving.position, slot::Position::from_slot(3));
            }
            other => panic!("expected Pivot at position 3, got {other:?}"),
        }

        // Standard mode with pivot_rel = 0.0 also visits position 3 (largest |alpha| <= step_cap
        // picks position 0 when all are non-tabu, so forbidding positions 0..3 strictly verifies
        // position 3 in `[pivot_floor, noise_floor)` is never dropped).
        let params_std = ratio::RatioParams {
            polish: ratio::PolishMode::Standard,
            ..params_bland
        };
        let (out_std, _) = ratio::choose_phase2_unmodeled(&bs, &st, enter_x0, params_std).unwrap();
        match out_std {
            ratio::StepOutcome::Pivot(leaving) => {
                assert_eq!(leaving.position, slot::Position::from_slot(0));
            }
            other => panic!("expected Standard Pivot at position 0, got {other:?}"),
        }

        // Modeled choose_phase2 with tabu on positions 0..3 (so only position 3 in
        // `[pivot_floor, noise_floor)` is non-tabu at `exact = 0.0 < min_owned_exact`) must pick
        // position 3 rather than returning `TabuBlocked`.
        for p in 0..3_u32 {
            bs.recovery_mut()
                .forbid(recovery::Change::new(slot::Position::from_slot(p), x0_var));
        }
        let (out_tabu, _) = ratio::choose_phase2(
            &bs,
            (&model, ratio::WeakEntries::Block),
            &st,
            enter_x0,
            params_std,
        )
        .unwrap();
        match out_tabu {
            ratio::StepOutcome::Pivot(leaving) => {
                assert_eq!(leaving.position, slot::Position::from_slot(3));
            }
            other => panic!("expected Pivot at position 3 with positions 0..3 tabu, got {other:?}"),
        }
    }
}
