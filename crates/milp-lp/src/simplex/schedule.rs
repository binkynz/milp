//! Pure `Copy` sans-IO loop scheduling state machine governing stall detection, perturbation,
//! Bland anti-cycling fallback, clean-up recomputes, singular-slot retries, and logical resets.

use milp_core::sparse::Scattered;
use milp_core::units::FiniteF64;
use milp_core::util::usize_to_u64;

use super::EngineState;
use super::ratio::BoundFlip;
use crate::basis::RefactorReason;
use crate::lp::Col;

/// Action emitted after an accepted pivot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum PivotAction {
    /// Proceed with the next iteration normally.
    Continue,
    /// Refactorize the active basis before continuing.
    Refactor(RefactorReason),
    /// Apply a deterministic tolerance-scaled perturbation round.
    Perturb,
    /// Switch pivot selection to Bland's smallest-index anti-cycling rule.
    SwitchToBland,
}

/// Action emitted when pricing or leaving-row selection detects an optimal candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum OptimalAction {
    /// Candidate is unshifted; continue optimality verification.
    Continue,
    /// Remove active perturbations and re-verify on exact data.
    UnperturbAndVerify,
    /// Clean-up budget exhausted; terminate cleanly.
    Abort,
}

/// Action emitted after a singular pivot or failed refactor update.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum SingularAction {
    /// Attempt singular-slot repair or reset to the logical basis.
    RepairOrReset,
    /// Retry budget exhausted; terminate cleanly.
    Abort,
}

/// Observation recorded after one accepted simplex pivot.
#[derive(Clone, Copy, Debug)]
pub(super) struct PivotObs {
    /// Scale-invariant step magnitude (`|dual_step|` for dual, `|primal_step * rc|` for primal).
    pub(super) step_abs: f64,
    /// Minimum magnitude required for the pivot to count as non-degenerate progress.
    pub(super) min_gain: f64,
    /// Optional refactor trigger returned by `Basis::pivot_with_floor`.
    pub(super) refactor_reason: Option<RefactorReason>,
}

/// Thresholds controlling anti-cycling and recovery budgets.
#[derive(Clone, Copy, Debug)]
struct LoopLimits {
    stall_perturb_init: u64,
    stall_perturb_max: u64,
    stall_bland: u64,
    recompute_period: u64,
    max_perturbations: u32,
    max_clean_ups: u32,
    max_singular_retries: u32,
    max_logical_resets: u32,
}

/// Active anti-cycling pricing mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PricingRule {
    Weighted,
    Bland,
}

/// Pure sans-IO scheduler guaranteeing bounded recovery and livelock-free termination.
#[derive(Clone, Copy, Debug)]
pub(super) struct LoopSchedule {
    limits: LoopLimits,
    rule: PricingRule,
    perturbations: u32,
    clean_ups: u32,
    singular_retries: u32,
    logical_resets: u32,
    pivots_since_recompute: u64,
    stall_count: u64,
    stall_window: u64,
}

impl LoopSchedule {
    /// Creates a schedule tuned for dual simplex with adaptive window doubling and delayed Bland
    /// fallback.
    #[must_use]
    pub(super) const fn dual() -> Self {
        Self {
            limits: LoopLimits {
                stall_perturb_init: 30,
                stall_perturb_max: 240,
                stall_bland: 500,
                recompute_period: 250,
                max_perturbations: 6,
                max_clean_ups: 50,
                max_singular_retries: 5,
                max_logical_resets: 2,
            },
            rule: PricingRule::Weighted,
            perturbations: 0,
            clean_ups: 0,
            singular_retries: 0,
            logical_resets: 0,
            pivots_since_recompute: 0,
            stall_count: 0,
            stall_window: 30,
        }
    }

    /// Creates a schedule tuned for primal simplex with adaptive window doubling and delayed Bland
    /// fallback.
    #[must_use]
    pub(super) const fn primal() -> Self {
        Self {
            limits: LoopLimits {
                stall_perturb_init: 30,
                stall_perturb_max: 240,
                stall_bland: 350,
                recompute_period: 250,
                max_perturbations: 3,
                max_clean_ups: 64,
                max_singular_retries: 3,
                max_logical_resets: 3,
            },
            rule: PricingRule::Weighted,
            perturbations: 0,
            clean_ups: 0,
            singular_retries: 0,
            logical_resets: 0,
            pivots_since_recompute: 0,
            stall_count: 0,
            stall_window: 30,
        }
    }

    /// Updates stall and refactor counters after an accepted pivot and returns the next action.
    pub(super) fn on_pivot(&mut self, obs: PivotObs) -> PivotAction {
        self.pivots_since_recompute = self.pivots_since_recompute.saturating_add(1);
        self.singular_retries = 0;

        let mut action = PivotAction::Continue;
        if obs.step_abs.is_finite() && obs.step_abs.total_cmp(&obs.min_gain).is_gt() {
            self.stall_count = 0;
            self.stall_window = self.limits.stall_perturb_init;
            self.rule = PricingRule::Weighted;
        } else {
            self.stall_count = self.stall_count.saturating_add(1);
        }

        if let Some(reason) = obs.refactor_reason {
            return PivotAction::Refactor(reason);
        }
        if self.stall_count >= self.limits.stall_bland {
            if self.rule != PricingRule::Bland {
                self.rule = PricingRule::Bland;
                action = PivotAction::SwitchToBland;
            }
        } else if self.stall_count >= self.stall_window
            && self.perturbations < self.limits.max_perturbations
        {
            self.perturbations = self.perturbations.saturating_add(1);
            self.stall_count = 0;
            self.stall_window = self
                .stall_window
                .saturating_mul(2)
                .min(self.limits.stall_perturb_max);
            action = PivotAction::Perturb;
        }
        if self.pivots_since_recompute >= self.limits.recompute_period
            && action == PivotAction::Continue
        {
            return PivotAction::Refactor(RefactorReason::UpdateLimit);
        }
        action
    }

    /// Evaluates what to do when the pricing or leaving-row rule detects an optimal candidate.
    pub(super) const fn on_optimal_candidate(&mut self, shifted: bool) -> OptimalAction {
        if shifted {
            self.clean_ups = self.clean_ups.saturating_add(1);
            if self.clean_ups <= self.limits.max_clean_ups {
                OptimalAction::UnperturbAndVerify
            } else {
                OptimalAction::Abort
            }
        } else {
            OptimalAction::Continue
        }
    }

    /// Accounts for a singular pivot or failed refactor update, aborting once capped.
    pub(super) const fn on_singular(&mut self) -> SingularAction {
        self.singular_retries = self.singular_retries.saturating_add(1);
        if self.singular_retries <= self.limits.max_singular_retries {
            SingularAction::RepairOrReset
        } else {
            SingularAction::Abort
        }
    }

    /// Consumes one clean-up verification round, returning `false` when exhausted.
    pub(super) const fn begin_clean_up(&mut self) -> bool {
        self.clean_ups = self.clean_ups.saturating_add(1);
        self.clean_ups <= self.limits.max_clean_ups
    }

    /// Consumes one fallback reset to the all-logical basis, returning `false` when exhausted.
    pub(super) const fn begin_logical_reset(&mut self) -> bool {
        self.logical_resets = self.logical_resets.saturating_add(1);
        self.logical_resets <= self.limits.max_logical_resets
    }

    /// Returns `true` when degenerate pivots exceed `5_000 + 50 * col_count`.
    #[must_use]
    pub(super) fn is_exhausted(&self, col_count: usize) -> bool {
        let cap = 5_000_u64.saturating_add(usize_to_u64(col_count).saturating_mul(50));
        self.stall_count > cap
    }

    /// Active anti-cycling pricing rule.
    #[must_use]
    pub(super) const fn pricing_rule(&self) -> PricingRule {
        self.rule
    }

    /// Resets the counter tracking pivots since the latest clean iterate recomputation.
    pub(super) const fn reset_recompute(&mut self) {
        self.pivots_since_recompute = 0;
    }

    /// Pivots accepted since the latest clean iterate recomputation.
    #[must_use]
    pub(super) const fn pivots_since_recompute(&self) -> u64 {
        self.pivots_since_recompute
    }

    /// Returns `true` when the latest pivot stalled (degenerate progress).
    #[must_use]
    pub(super) const fn is_stalling(&self) -> bool {
        self.stall_count > 0
    }
}

/// Tracks dual-objective monotonicity across pivots so sub-tolerance steps and cycling
/// BFRT bound-flip oscillations register as stalled instead of resetting anti-cycling counters.
#[derive(Clone, Copy, Debug, Default)]
pub(super) enum DualProgress {
    /// No finite anchor recorded yet.
    #[default]
    Unanchored,
    /// Tracking current and best-seen dual objective values.
    Tracked { cur: FiniteF64, best: FiniteF64 },
}

impl DualProgress {
    /// Resets both current and best-seen dual objective (on `settle`, phase change, or `Perturb`).
    pub(super) const fn reset(&mut self) {
        *self = Self::Unanchored;
    }

    /// Re-anchors `cur` from `sum_{j in N} x_j * rc_j` after a fresh dual recompute.
    pub(super) fn sync_from_state(&mut self, state: &EngineState) {
        let mut sum = 0.0_f64;
        for (col, &status) in state.basis.partition().col_status().iter() {
            if status.is_nonbasic()
                && let (Some(x), Some(rc)) =
                    (state.iterate.primal_val(col), state.iterate.rc_val(col))
            {
                sum += x * rc;
            }
        }
        let Ok(cur) = FiniteF64::new(sum) else {
            return;
        };
        *self = match *self {
            Self::Unanchored => Self::Tracked { cur, best: cur },
            Self::Tracked { best, .. } => Self::Tracked { cur, best },
        };
    }

    /// Computes exact pivot delta
    /// `dual_step * leaving.excess + sum_flips delta_f * (rc_f - dual_step * a_f)` prior to
    /// mutating `state` (returning `0.0` if non-finite).
    #[must_use]
    pub(super) fn pivot_delta(
        state: &EngineState,
        leaving_excess: f64,
        dual_step: f64,
        row_vals: &Scattered<Col, f64>,
        flips: &[BoundFlip],
    ) -> f64 {
        let mut delta = dual_step * leaving_excess;
        for flip in flips {
            let rc = state.iterate.rc_val(flip.col()).unwrap_or(0.0);
            let a = row_vals.get(flip.col()).unwrap_or(0.0);
            delta += flip.signed_delta() * (rc - dual_step * a);
        }
        if delta.is_finite() { delta } else { 0.0 }
    }

    /// Advances `cur` by `delta` and returns the effective progress magnitude (`0.0` when `rc_mag`
    /// is inside the dual feasibility tolerance or `cur` fails to exceed the best-seen dual
    /// objective by `rel_tol * (1 + |best|)`).
    pub(super) fn record_pivot(&mut self, delta: f64, rc_above_tol: bool, rel_tol: f64) -> f64 {
        let (prev_cur, prev_best) = match *self {
            Self::Unanchored => {
                let Ok(next) = FiniteF64::new(delta) else {
                    self.reset();
                    return 0.0;
                };
                *self = Self::Tracked {
                    cur: next,
                    best: next,
                };
                return if rc_above_tol && delta.total_cmp(&0.0).is_gt() {
                    delta
                } else {
                    0.0
                };
            }
            Self::Tracked { cur, best } => (cur.get(), best.get()),
        };
        let Ok(cur) = FiniteF64::new(prev_cur + delta) else {
            self.reset();
            return 0.0;
        };
        let threshold = prev_best + rel_tol * (1.0 + prev_best.abs());
        if cur.get().total_cmp(&threshold).is_gt() {
            let gain = cur.get() - threshold;
            *self = Self::Tracked { cur, best: cur };
            if rc_above_tol { gain + rel_tol } else { 0.0 }
        } else {
            *self = Self::Tracked {
                cur,
                best: FiniteF64::new(prev_best).unwrap_or(cur),
            };
            0.0
        }
    }
}
