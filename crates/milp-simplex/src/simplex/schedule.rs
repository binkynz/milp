//! Pure `Copy` sans-IO loop scheduling state machine governing stall detection, perturbation,
//! Bland anti-cycling fallback, clean-up recomputes, singular-slot retries, and logical resets.

use milp_core::util::usize_to_u64;

use crate::basis::RefactorReason;

/// Action emitted by [`LoopSchedule`] transitions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum LoopAction {
    /// Proceed with the next iteration normally.
    Continue,
    /// Refactorize the active basis before continuing.
    Refactor(RefactorReason),
    /// Apply a deterministic tolerance-scaled perturbation round.
    Perturb,
    /// Switch pivot selection to Bland's smallest-index anti-cycling rule.
    SwitchToBland,
    /// Remove active perturbations and re-verify optimality/feasibility on exact data.
    UnperturbAndVerify,
    /// Attempt singular-slot repair or reset to the logical basis.
    RepairOrReset,
    /// Recovery budget exhausted; terminate cleanly without further looping.
    Abort,
}

/// Observation recorded after one accepted simplex pivot.
#[derive(Clone, Copy, Debug)]
pub(super) struct PivotObs {
    /// Scale-invariant step magnitude (`|dual_step|` for dual, `|primal_step * rc|` for primal).
    pub(super) step_abs: f64,
    /// Minimum magnitude required for the pivot to count as non-degenerate progress.
    pub(super) min_gain: f64,
    /// Optional refactor trigger returned by [`crate::basis::Basis::pivot_with`].
    pub(super) refactor_reason: Option<RefactorReason>,
}

/// Thresholds controlling anti-cycling and recovery budgets.
#[derive(Clone, Copy, Debug)]
struct LoopLimits {
    stall_perturb: u64,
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

/// Whether tolerance-scaled perturbations are currently active.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ShiftState {
    Unshifted,
    Shifted,
}

/// Pure sans-IO scheduler guaranteeing bounded recovery and livelock-free termination.
#[derive(Clone, Copy, Debug)]
pub(super) struct LoopSchedule {
    limits: LoopLimits,
    rule: PricingRule,
    shift_state: ShiftState,
    perturbations: u32,
    clean_ups: u32,
    singular_retries: u32,
    logical_resets: u32,
    pivots_since_recompute: u64,
    stall_count: u64,
}

impl LoopSchedule {
    /// Creates a schedule tuned for dual simplex.
    #[must_use]
    pub(super) const fn dual() -> Self {
        Self {
            limits: LoopLimits {
                stall_perturb: 30,
                stall_bland: 500,
                recompute_period: 250,
                max_perturbations: 6,
                max_clean_ups: 50,
                max_singular_retries: 5,
                max_logical_resets: 2,
            },
            rule: PricingRule::Weighted,
            shift_state: ShiftState::Unshifted,
            perturbations: 0,
            clean_ups: 0,
            singular_retries: 0,
            logical_resets: 0,
            pivots_since_recompute: 0,
            stall_count: 0,
        }
    }

    /// Creates a schedule tuned for primal simplex.
    #[must_use]
    pub(super) const fn primal() -> Self {
        Self {
            limits: LoopLimits {
                stall_perturb: 30,
                stall_bland: 150,
                recompute_period: 250,
                max_perturbations: 3,
                max_clean_ups: 64,
                max_singular_retries: 3,
                max_logical_resets: 3,
            },
            rule: PricingRule::Weighted,
            shift_state: ShiftState::Unshifted,
            perturbations: 0,
            clean_ups: 0,
            singular_retries: 0,
            logical_resets: 0,
            pivots_since_recompute: 0,
            stall_count: 0,
        }
    }

    /// Updates stall and refactor counters after an accepted pivot and returns the next action.
    pub(super) fn on_pivot(&mut self, obs: PivotObs) -> LoopAction {
        self.pivots_since_recompute = self.pivots_since_recompute.saturating_add(1);
        self.singular_retries = 0;

        let mut action = LoopAction::Continue;
        if obs.step_abs.is_finite() && obs.step_abs.total_cmp(&obs.min_gain).is_gt() {
            self.stall_count = 0;
            self.rule = PricingRule::Weighted;
        } else {
            self.stall_count = self.stall_count.saturating_add(1);
        }

        if let Some(reason) = obs.refactor_reason {
            return LoopAction::Refactor(reason);
        }
        if self.stall_count >= self.limits.stall_bland {
            if self.rule != PricingRule::Bland {
                self.rule = PricingRule::Bland;
                action = LoopAction::SwitchToBland;
            }
        } else if self.stall_count >= self.limits.stall_perturb
            && self.perturbations < self.limits.max_perturbations
        {
            self.perturbations = self.perturbations.saturating_add(1);
            self.stall_count = 0;
            action = LoopAction::Perturb;
        }
        if self.pivots_since_recompute >= self.limits.recompute_period
            && action == LoopAction::Continue
        {
            return LoopAction::Refactor(RefactorReason::UpdateLimit);
        }
        action
    }

    /// Evaluates what to do when the pricing or leaving-row rule detects an optimal candidate.
    pub(super) const fn on_optimal_candidate(&mut self) -> LoopAction {
        if matches!(self.shift_state, ShiftState::Shifted) {
            self.clean_ups = self.clean_ups.saturating_add(1);
            if self.clean_ups <= self.limits.max_clean_ups {
                LoopAction::UnperturbAndVerify
            } else {
                LoopAction::Abort
            }
        } else {
            LoopAction::Continue
        }
    }

    /// Accounts for a singular pivot or failed refactor update, aborting once capped.
    pub(super) const fn on_singular(&mut self) -> LoopAction {
        self.singular_retries = self.singular_retries.saturating_add(1);
        if self.singular_retries <= self.limits.max_singular_retries {
            LoopAction::RepairOrReset
        } else {
            LoopAction::Abort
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

    /// Updates whether perturbations are currently active.
    pub(super) const fn set_shift_state(&mut self, shift_state: ShiftState) {
        self.shift_state = shift_state;
    }

    /// Returns `true` when perturbations are currently active.
    #[must_use]
    pub(super) const fn is_shifted(&self) -> bool {
        matches!(self.shift_state, ShiftState::Shifted)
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
}
