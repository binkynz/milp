//! Prefix-safe deterministic ROI gating manager for primal heuristics.
//!
//! [`HeurManager`] reads only [`clock::ClockView`] (cumulative spent work),
//! ensuring every gating decision (`Run` vs `Skip(SkipReason)`) depends solely
//! on the solver prefix already executed and never on remaining global budget,
//! total limit, or wall-clock time.

use milp_core::clock;
use milp_model::policy;

use crate::{self as heur, scheduler::account};

const DEFAULT_EMA_ALPHA: f64 = 0.30;
const DEFAULT_ROI_PRIOR: f64 = 0.20;
const DEFAULT_MIN_ROI: f64 = 0.05;
const DEFAULT_BASE_COOLDOWN_WU: u64 = 1_024;
const DEFAULT_MAX_COOLDOWN_SHIFT: u32 = 5;
const DEFAULT_MAX_LNS_COOLDOWN_SHIFT: u32 = 3;
const DEFAULT_EXPLORATION_CALLS: u64 = 2;

/// Reason [`HeurManager::check`] declined to launch a heuristic rule.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SkipReason {
    /// Rule is disabled by policy or caller override.
    Disabled,
    /// Rule already has an unmatched [`HeurManager::begin_call`] in flight.
    InFlight,
    /// Rule is still cooling down until `next_eligible_sub_ticks` on [`clock::ClockView`].
    Cooldown {
        /// Cumulative `ClockView` sub-tick threshold for eligibility.
        next_eligible_sub_ticks: u64,
    },
    /// Rule EMA ROI fell below `min_roi` after exploration calls.
    LowRoi {
        /// Current exponential moving average return on investment.
        ema_roi: f64,
        /// Minimum EMA ROI required after exploration calls.
        min_roi: f64,
    },
}

/// Deterministic admission decision emitted by [`HeurManager::check`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GateDecision {
    /// Heuristic is eligible to execute on the current prefix.
    Run,
    /// Heuristic should be skipped for the given [`SkipReason`].
    Skip(SkipReason),
}

impl GateDecision {
    /// Returns `true` when this decision permits running the heuristic.
    #[must_use]
    pub const fn is_run(self) -> bool {
        matches!(self, Self::Run)
    }
}

/// Parameters governing [`HeurManager`]'s prefix-safe ROI and cooldown gating.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ManagerConfig {
    /// Smoothing factor in `(0, 1]` for EMA ROI updates.
    pub ema_alpha: f64,
    /// Initial ROI prior assigned before a rule's first completed call.
    pub roi_prior: f64,
    /// Minimum EMA ROI required after `exploration_calls`.
    pub min_roi: f64,
    /// Minimum cooldown floor in sub-ticks after a call finishes.
    pub base_cooldown_sub_ticks: u64,
    /// Maximum miss-backoff shift exponent for standard rules.
    pub max_cooldown_shift: u32,
    /// Maximum miss-backoff shift exponent for LNS rules.
    pub max_lns_cooldown_shift: u32,
    /// Initial calls granted before `min_roi` gating activates.
    pub exploration_calls: u64,
}

impl Default for ManagerConfig {
    fn default() -> Self {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        Self {
            ema_alpha: DEFAULT_EMA_ALPHA,
            roi_prior: DEFAULT_ROI_PRIOR,
            min_roi: DEFAULT_MIN_ROI,
            base_cooldown_sub_ticks: wu(DEFAULT_BASE_COOLDOWN_WU),
            max_cooldown_shift: DEFAULT_MAX_COOLDOWN_SHIFT,
            max_lns_cooldown_shift: DEFAULT_MAX_LNS_COOLDOWN_SHIFT,
            exploration_calls: DEFAULT_EXPLORATION_CALLS,
        }
    }
}

/// Per-rule ROI, spend, cooldown, and in-flight state tracked by [`HeurManager`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RuleGateState {
    /// Exponential moving average ROI across completed calls.
    pub ema_roi: f64,
    /// Total completed calls recorded for this rule.
    pub calls: u64,
    /// Consecutive completed calls without incumbent improvement.
    pub consecutive_misses: u32,
    /// Cumulative sub-ticks spent by this rule.
    pub spent_sub_ticks: u64,
    /// Cumulative `ClockView` sub-ticks at which cooldown expires.
    pub cooldown_until_sub_ticks: u64,
    /// Cumulative `ClockView` sub-tick mark when an active call began, if any.
    pub in_flight_start_sub_ticks: Option<u64>,
}

impl RuleGateState {
    const fn new(roi_prior: f64) -> Self {
        Self {
            ema_roi: roi_prior,
            calls: 0,
            consecutive_misses: 0,
            spent_sub_ticks: 0,
            cooldown_until_sub_ticks: 0,
            in_flight_start_sub_ticks: None,
        }
    }
}

/// Prefix-safe heuristic admission manager reading only [`clock::ClockView`].
#[derive(Clone, Debug, PartialEq)]
pub struct HeurManager {
    config: ManagerConfig,
    enabled: [bool; heur::RuleFamily::COUNT],
    rules: [RuleGateState; heur::RuleFamily::COUNT],
}

impl Default for HeurManager {
    fn default() -> Self {
        Self::new(ManagerConfig::default())
    }
}

impl HeurManager {
    /// Creates a new [`HeurManager`] with all rules initially enabled.
    #[must_use]
    pub fn new(config: ManagerConfig) -> Self {
        Self {
            config,
            enabled: [true; heur::RuleFamily::COUNT],
            rules: [RuleGateState::new(config.roi_prior); heur::RuleFamily::COUNT],
        }
    }

    /// Creates a [`HeurManager`] initialized with rule enablement from `heur_policy`.
    #[must_use]
    pub fn from_heur_policy(heur_policy: &policy::HeurPolicy) -> Self {
        let mut mgr = Self::new(ManagerConfig::default());
        let suite_on = heur_policy.enabled.is_on();
        for rule in heur::RuleFamily::ALL {
            let rule_on = suite_on && account::is_rule_policy_enabled(rule, heur_policy);
            mgr.set_enabled(rule, rule_on);
        }
        mgr
    }

    /// Returns the configuration governing this manager.
    #[must_use]
    pub const fn config(&self) -> ManagerConfig {
        self.config
    }

    /// Enables or disables `rule` explicitly.
    pub fn set_enabled(&mut self, rule: heur::RuleFamily, enabled: bool) {
        if let Some(slot) = self.enabled.get_mut(rule.index()) {
            *slot = enabled;
        }
    }

    /// Returns the tracked gating state for `rule`.
    #[must_use]
    pub fn state(&self, rule: heur::RuleFamily) -> RuleGateState {
        self.rules
            .get(rule.index())
            .copied()
            .unwrap_or_else(|| RuleGateState::new(self.config.roi_prior))
    }

    /// Evaluates whether `id` may run using only cumulative spent work from `view`.
    #[must_use]
    pub fn check(&self, id: heur::RuleFamily, view: &clock::ClockView<'_>) -> GateDecision {
        let is_enabled = self.enabled.get(id.index()).copied().unwrap_or(false);
        if !is_enabled {
            return GateDecision::Skip(SkipReason::Disabled);
        }
        let state = self.state(id);
        if state.in_flight_start_sub_ticks.is_some() {
            return GateDecision::Skip(SkipReason::InFlight);
        }
        let now = view.spent_sub_ticks();
        if now < state.cooldown_until_sub_ticks {
            let next_eligible_sub_ticks = state.cooldown_until_sub_ticks;
            return GateDecision::Skip(SkipReason::Cooldown {
                next_eligible_sub_ticks,
            });
        }
        if state.calls >= self.config.exploration_calls && state.ema_roi < self.config.min_roi {
            return GateDecision::Skip(SkipReason::LowRoi {
                ema_roi: state.ema_roi,
                min_roi: self.config.min_roi,
            });
        }
        GateDecision::Run
    }

    /// Returns `true` when [`Self::check`] permits `id` to run at `view`.
    #[must_use]
    pub fn can_run(&self, id: heur::RuleFamily, view: &clock::ClockView<'_>) -> bool {
        self.check(id, view).is_run()
    }

    /// Marks the start of a call to `id` at the cumulative work mark in `view`.
    pub fn begin_call(&mut self, id: heur::RuleFamily, view: &clock::ClockView<'_>) {
        if let Some(state) = self.rules.get_mut(id.index()) {
            state.in_flight_start_sub_ticks = Some(view.spent_sub_ticks());
        }
    }

    /// Records completion of a call, updating EMA ROI, spend, and cooldown from `view`.
    pub fn finish_call(
        &mut self,
        id: heur::RuleFamily,
        spent_sub_ticks: u64,
        improved: bool,
        view: &clock::ClockView<'_>,
    ) {
        let Some(state) = self.rules.get_mut(id.index()) else {
            return;
        };
        let measured = state
            .in_flight_start_sub_ticks
            .take()
            .map_or(spent_sub_ticks, |start| {
                spent_sub_ticks.max(view.spent_sub_ticks().saturating_sub(start))
            });
        state.calls = state.calls.saturating_add(1);
        state.spent_sub_ticks = state.spent_sub_ticks.saturating_add(measured);
        let inst_roi = if improved {
            state.consecutive_misses = 0;
            let wu = clock::DetClock::sub_ticks_to_work_units(measured).max(1) as f64;
            (1.0 / (1.0 + 0.15 * wu.log2().max(1.0))).clamp(0.25, 4.0)
        } else {
            state.consecutive_misses = state.consecutive_misses.saturating_add(1);
            0.0
        };
        let alpha = self.config.ema_alpha.clamp(0.01, 1.0);
        state.ema_roi = (1.0 - alpha) * state.ema_roi + alpha * inst_roi;
        let max_shift = match id.lns_class() {
            heur::LnsClass::Standard => self.config.max_cooldown_shift,
            heur::LnsClass::Lns => self.config.max_lns_cooldown_shift,
        };
        let shift = if improved {
            0
        } else {
            state.consecutive_misses.min(max_shift)
        };
        let cooldown = self
            .config
            .base_cooldown_sub_ticks
            .max(measured)
            .checked_shl(shift)
            .unwrap_or(u64::MAX);
        state.cooldown_until_sub_ticks = view.spent_sub_ticks().saturating_add(cooldown);
    }

    /// Synchronizes rule stats from `acc` without consulting any remaining budget.
    pub fn sync_from_account(
        &mut self,
        id: heur::RuleFamily,
        acc: account::RuleAccount,
        view: &clock::ClockView<'_>,
    ) {
        let Some(state) = self.rules.get_mut(id.index()) else {
            return;
        };
        state.ema_roi = acc.ema_roi;
        state.calls = acc.calls;
        state.consecutive_misses = acc.consecutive_misses;
        state.spent_sub_ticks = acc.work_spent_sub_ticks;
        state.cooldown_until_sub_ticks = state
            .cooldown_until_sub_ticks
            .max(view.spent_sub_ticks().min(acc.last_lp_axis_sub_ticks));
    }

    /// Halves miss streaks on dual-bound improvements, optionally exempting LNS rules.
    pub fn notify_dual_bound_improved(&mut self, exempt_lns: bool) {
        for rule in heur::RuleFamily::ALL {
            if exempt_lns && rule.lns_class() == heur::LnsClass::Lns {
                continue;
            }
            if let Some(state) = self.rules.get_mut(rule.index()) {
                state.consecutive_misses /= 2;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_model::policy;

    use crate::{self as heur, scheduler::account};

    fn run_trace(budget_ticks: u64) -> Vec<(super::GateDecision, super::RuleGateState)> {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(budget_ticks));
        let mut mgr = super::HeurManager::new(super::ManagerConfig {
            min_roi: 0.12,
            exploration_calls: 2,
            base_cooldown_sub_ticks: wu(1_024),
            ..super::ManagerConfig::default()
        });
        let rule = heur::RuleFamily::Rounding;
        let mut out = Vec::new();

        // Call 1: runs immediately and misses -> enters cooldown.
        let v0 = frame.view();
        out.push((mgr.check(rule, &v0), mgr.state(rule)));
        mgr.begin_call(rule, &v0);
        frame.charge_sub_ticks(wu(512));
        let v1 = frame.view();
        out.push((mgr.check(rule, &v1), mgr.state(rule)));
        mgr.finish_call(rule, wu(512), false, &v1);

        // Immediately after finish: blocked by cooldown.
        let v2 = frame.view();
        out.push((mgr.check(rule, &v2), mgr.state(rule)));

        // Advance past cooldown (2 * 1024 WU = 2048 WU) -> eligible again.
        frame.charge_sub_ticks(wu(2_048));
        let v3 = frame.view();
        out.push((mgr.check(rule, &v3), mgr.state(rule)));
        mgr.begin_call(rule, &v3);
        frame.charge_sub_ticks(wu(512));
        let v4 = frame.view();
        mgr.finish_call(rule, wu(512), false, &v4);

        // Advance past 4x cooldown -> blocked by LowRoi after 2 misses.
        frame.charge_sub_ticks(wu(4_096));
        let v5 = frame.view();
        out.push((mgr.check(rule, &v5), mgr.state(rule)));

        let _ = frame.finish();
        out
    }

    #[test]
    fn gating_decisions_are_identical_across_1x_and_100x_budgets() {
        let small = run_trace(10_000);
        let large = run_trace(1_000_000);
        assert_eq!(small, large);
        assert_eq!(
            small.first().map(|(d, _)| *d),
            Some(super::GateDecision::Run)
        );
        assert!(matches!(
            small.get(1).map(|(d, _)| *d),
            Some(super::GateDecision::Skip(super::SkipReason::InFlight))
        ));
        assert!(matches!(
            small.get(2).map(|(d, _)| *d),
            Some(super::GateDecision::Skip(
                super::SkipReason::Cooldown { .. }
            ))
        ));
        assert_eq!(
            small.get(3).map(|(d, _)| *d),
            Some(super::GateDecision::Run)
        );
        assert!(matches!(
            small.get(4).map(|(d, _)| *d),
            Some(super::GateDecision::Skip(super::SkipReason::LowRoi { .. }))
        ));
    }

    #[test]
    fn policy_sync_and_dual_bound_exemption_work_cleanly() {
        let mut hp = policy::HeurPolicy::default();
        hp.submip.rins_enabled = policy::Switch::Off;
        let mut mgr = super::HeurManager::from_heur_policy(&hp);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let view = clk.view();

        assert!(!mgr.can_run(heur::RuleFamily::Rins, &view));
        assert!(!mgr.can_run(heur::RuleFamily::Polish, &view));
        assert!(mgr.can_run(heur::RuleFamily::Rounding, &view));

        let acc = account::RuleAccount {
            ema_roi: 0.75,
            calls: 5,
            consecutive_misses: 4,
            work_spent_sub_ticks: 9_000,
            ..account::RuleAccount::default()
        };
        mgr.sync_from_account(heur::RuleFamily::Rounding, acc, &view);
        assert_eq!(mgr.state(heur::RuleFamily::Rounding).calls, 5);
        assert_eq!(mgr.state(heur::RuleFamily::Rounding).consecutive_misses, 4);

        mgr.begin_call(heur::RuleFamily::Rens, &view);
        mgr.finish_call(heur::RuleFamily::Rens, 100, false, &view);
        mgr.begin_call(heur::RuleFamily::Rens, &view);
        mgr.finish_call(heur::RuleFamily::Rens, 100, false, &view);
        mgr.notify_dual_bound_improved(true);
        assert_eq!(mgr.state(heur::RuleFamily::Rounding).consecutive_misses, 2);
        assert_eq!(mgr.state(heur::RuleFamily::Rens).consecutive_misses, 2);

        clk.charge_sub_ticks(1);
        let _ = clk.view();
    }
}
