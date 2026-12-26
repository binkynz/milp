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
    let max_alpha = basis
        .workspace()
        .column()
        .entries()
        .map(|(_, a)| a.abs())
        .fold(0.0_f64, f64::max);
    let mut scan_ops =
        scratch.collect(basis, (model, phase), state, entering, max_alpha, params)?;

    let k = scratch.breakpoints.len();
    if k > 1 {
        scratch.breakpoints.sort_by(|a, b| {
            a.t.total_cmp(&b.t)
                .then_with(|| a.position.slot().cmp(&b.position.slot()))
        });
        let log_k = u64::from(usize::BITS - k.leading_zeros());
        scan_ops = scan_ops.saturating_add((k as u64).saturating_mul(log_k.max(1)));
    }

    let test = StepTest {
        recovery: basis.recovery(),
        entering: entering.var,
        freshness: ratio::FactorFreshness::from_basis(basis),
        pivot_floor: params.pivot_tol.max(params.pivot_rel * max_alpha),
        min_safe_alpha: policy::LU_PIVOT_ABSOLUTE.max(1e-10 * max_alpha),
        opposite: opposite_bound(model, state, entering)?,
        params,
    };
    let outcome = match params.polish {
        ratio::PolishMode::BlandStrict => test.single_step(&scratch.breakpoints),
        ratio::PolishMode::Standard => {
            let initial_viol = -(entering.sign.factor() * entering.reduced);
            test.long_step(&scratch.breakpoints, -initial_viol.abs())
        }
    };
    Ok((outcome, scan_ops))
}

// How far the entering variable's opposite bound is, and whether the model owns it.
fn opposite_bound(
    model: &model::Model,
    state: &state::State,
    entering: ratio::EnteringInfo,
) -> Result<(f64, column::SideRole), session::InvariantError> {
    let (low, up) = state.domain().get(entering.var)?;
    let x = state.primal().value(entering.var)?;
    let side = ratio::opposite_side(entering.side)?;
    let role = phase::effective_steering(model, state.domain(), entering.var)
        .side(ratio::bound_side(side));
    let theta = if state.domain().is_free_interior(entering.var, x) {
        match side {
            partition::Status::Lower | partition::Status::Basic(_) => (x - low).max(0.0),
            partition::Status::Upper => (up - x).max(0.0),
        }
    } else {
        (up - low).max(0.0)
    };
    Ok((theta, role))
}

impl RatioScratch {
    // Lists the owned bounds the basics cross along the column, returning the entries read.
    fn collect(
        &mut self,
        basis: &basis::Basis,
        (model, phase): (&model::Model, &phase::PhaseState),
        state: &state::State,
        entering: ratio::EnteringInfo,
        max_alpha: f64,
        params: ratio::RatioParams,
    ) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"primal_ratio::choose_phase1",
        };
        self.breakpoints.clear();
        let noise_floor = ratio::TINY_OWNED_PIVOT.max(1e-13 * max_alpha);
        let mut scan_ops = 0_u64;
        for (position, alpha) in basis.workspace().column().entries() {
            scan_ops = scan_ops.saturating_add(1);
            if alpha.abs() <= noise_floor {
                continue;
            }

            let basic = state.partition().basic_at(position)?;
            if state.rows().saved(basic).is_some() {
                continue;
            }
            let violation = phase.state_at(position).ok_or(missing)?;
            let x = state.primal().value(basic)?;
            let (low, up) = state.domain().get(basic)?;
            let steering = phase::effective_steering(model, state.domain(), basic);
            let owned_low = !steering.lower.is_steering();
            let owned_up = !steering.upper.is_steering();
            let dir = -entering.sign.factor() * alpha;

            // Moving up, a basic below its box crosses the lower bound and then the upper; moving
            // down, one above it crosses the upper and then the lower.
            let rate = dir.abs();
            let (outside, near, far) = if dir > 0.0 {
                (
                    phase::ViolateState::BelowLower,
                    (owned_low, low - x, partition::Status::Lower),
                    (owned_up, up - x, partition::Status::Upper),
                )
            } else if dir < 0.0 {
                (
                    phase::ViolateState::AboveUpper,
                    (owned_up, x - up, partition::Status::Upper),
                    (owned_low, x - low, partition::Status::Lower),
                )
            } else {
                continue;
            };
            let mut cross = |(owned, gap, side): (bool, f64, partition::Status), slope_delta| {
                if owned {
                    self.breakpoints.push(Breakpoint {
                        t: (gap / rate).max(0.0),
                        rate,
                        slope_delta,
                        alpha,
                        position,
                        var: basic,
                        leave_side: side,
                    });
                }
            };
            if violation == outside {
                if owned_low && owned_up && (up - low).abs() <= params.primal_tol * 0.1 {
                    cross(near, 2.0 * rate);
                } else {
                    cross(near, rate);
                    cross(far, rate);
                }
            } else if violation == phase::ViolateState::Feasible {
                cross(far, rate);
            }
        }
        Ok(scan_ops)
    }
}

impl Breakpoint {
    fn pivot(self) -> ratio::StepOutcome {
        ratio::StepOutcome::Pivot(ratio::Leaving {
            position: self.position,
            var: self.var,
            side: self.leave_side,
            alpha: self.alpha,
            step: self.t,
            class: ratio::StepClass::of(self.t),
        })
    }

    // Whether this pivots on a larger entry than `held`, or on an equal one of a smaller variable.
    fn stronger_than(&self, held: Option<Breakpoint>) -> bool {
        held.is_none_or(|held| {
            self.alpha
                .abs()
                .total_cmp(&held.alpha.abs())
                .then_with(|| held.var.cmp(&self.var))
                .is_gt()
        })
    }
}

// What decides among the breakpoints of one column.
struct StepTest<'a> {
    recovery: &'a recovery::Recovery,
    entering: slot::Var,
    freshness: ratio::FactorFreshness,
    pivot_floor: f64,
    min_safe_alpha: f64,
    opposite: (f64, column::SideRole),
    params: ratio::RatioParams,
}

impl StepTest<'_> {
    fn is_tabu(&self, bp: &Breakpoint) -> bool {
        ratio::is_tabu(Some(self.recovery), bp.position, self.entering)
    }

    fn admits(&self, bp: &Breakpoint, floor: f64) -> bool {
        bp.alpha.abs() >= floor && !self.is_tabu(bp)
    }

    // Steps to where the slope reaches zero, pivoting on the strongest entry near there.
    fn long_step(&self, breakpoints: &[Breakpoint], mut slope: f64) -> ratio::StepOutcome {
        let (theta_opp, opp_role) = self.opposite;
        let past_opposite =
            |bp: &Breakpoint| opp_role == column::SideRole::Owned && bp.t > theta_opp;
        let slope_stop = -0.5 * self.params.dual_tol;
        let mut critical = None;
        for (idx, bp) in breakpoints.iter().enumerate() {
            if past_opposite(bp) {
                return ratio::StepOutcome::flip(theta_opp);
            }
            slope += bp.slope_delta;
            if slope >= slope_stop {
                critical = Some((idx, bp.t));
                break;
            }
        }
        let Some((start, t_crit)) = critical else {
            return self.past_every_breakpoint(breakpoints);
        };

        let mut best_stable: Option<Breakpoint> = None;
        for bp in breakpoints.get(start..).unwrap_or(&[]) {
            if past_opposite(bp) || (bp.t - t_crit) * bp.rate > self.params.expand_delta {
                break;
            }
            if bp.alpha.abs() < self.pivot_floor || self.is_tabu(bp) {
                continue;
            }
            if bp.stronger_than(best_stable) {
                best_stable = Some(*bp);
            }
        }
        // Look backward within `[0, t_crit]` for the deepest numerically strong non-tabu pivot
        // before falling back to single-step / refactorization.
        let earlier = breakpoints.get(..start).unwrap_or(&[]);
        best_stable
            .or_else(|| self.last_admitted(earlier, self.pivot_floor))
            .map_or_else(|| self.single_step(breakpoints), Breakpoint::pivot)
    }

    fn last_admitted(&self, breakpoints: &[Breakpoint], floor: f64) -> Option<Breakpoint> {
        breakpoints
            .iter()
            .rev()
            .copied()
            .find(|bp| self.admits(bp, floor))
    }

    // The step when the slope stays negative past the last breakpoint.
    fn past_every_breakpoint(&self, breakpoints: &[Breakpoint]) -> ratio::StepOutcome {
        let (theta_opp, opp_role) = self.opposite;
        if opp_role == column::SideRole::Owned && theta_opp.is_finite() {
            return ratio::StepOutcome::flip(theta_opp);
        }
        if let Some(last) = self.last_admitted(breakpoints, self.pivot_floor) {
            return last.pivot();
        }
        if self.freshness == ratio::FactorFreshness::Stale
            && breakpoints.iter().any(|bp| !self.is_tabu(bp))
        {
            return ratio::StepOutcome::RefactorNeeded;
        }
        if let Some(last) = self.last_admitted(breakpoints, self.min_safe_alpha) {
            return last.pivot();
        }
        if breakpoints.is_empty() {
            ratio::StepOutcome::SteeredUnbounded
        } else {
            ratio::StepOutcome::TabuBlocked
        }
    }

    // Steps to the first breakpoint, pivoting on the strongest entry within the relaxation of it,
    // or under Bland's rule on the smallest variable tied there.
    fn single_step(&self, breakpoints: &[Breakpoint]) -> ratio::StepOutcome {
        let (theta_opp, opp_role) = self.opposite;
        let Some(first) = breakpoints.first().copied() else {
            return if opp_role == column::SideRole::Owned && theta_opp.is_finite() {
                ratio::StepOutcome::flip(theta_opp)
            } else {
                ratio::StepOutcome::SteeredUnbounded
            };
        };
        if opp_role == column::SideRole::Owned && theta_opp <= first.t {
            return ratio::StepOutcome::flip(theta_opp);
        }

        let is_bland = self.params.polish == ratio::PolishMode::BlandStrict;
        let mut chosen: Option<Breakpoint> = None;
        let mut saw_subfloor = false;
        let mut saw_tabu = false;
        for &bp in breakpoints {
            let beyond = if is_bland {
                (bp.t - first.t) > 1e-13 * (1.0 + first.t)
            } else {
                (bp.t - first.t) * bp.rate > self.params.expand_delta
            };
            if beyond {
                break;
            }
            if self.is_tabu(&bp) {
                saw_tabu = true;
                continue;
            }
            if bp.alpha.abs() < self.pivot_floor {
                saw_subfloor = true;
                continue;
            }
            let replaces = if is_bland {
                chosen.is_none_or(|prev| bp.var < prev.var)
            } else {
                bp.stronger_than(chosen)
            };
            if replaces {
                chosen = Some(bp);
            }
        }

        if let Some(chosen) = chosen {
            return chosen.pivot();
        }
        if saw_subfloor {
            if self.freshness == ratio::FactorFreshness::Stale {
                return ratio::StepOutcome::RefactorNeeded;
            }
            if let Some(chosen) = self.strongest_weak(breakpoints, first) {
                return chosen.pivot();
            }
            saw_tabu |= breakpoints.iter().any(|bp| !self.is_tabu(bp));
        }
        if saw_tabu {
            ratio::StepOutcome::TabuBlocked
        } else {
            ratio::StepOutcome::SteeredUnbounded
        }
    }

    // The strongest entry a fresh factor can still pivot on, though below the pivot floor.
    fn strongest_weak(&self, breakpoints: &[Breakpoint], first: Breakpoint) -> Option<Breakpoint> {
        let mut fallback: Option<Breakpoint> = None;
        for &bp in breakpoints {
            if self.params.polish != ratio::PolishMode::BlandStrict
                && (bp.t - first.t) * bp.rate > self.params.expand_delta
            {
                break;
            }
            if bp.alpha.abs() < self.min_safe_alpha || self.is_tabu(&bp) {
                continue;
            }
            if bp.stronger_than(fallback) {
                fallback = Some(bp);
            }
        }
        fallback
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
