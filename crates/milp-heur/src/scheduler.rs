//! Unified deterministic ROI scheduler and diving arm selector for primal
//! heuristics.
//!
//! Tracks per-rule and isolated live-node diving accounts in a single source of
//! truth (`HeurScheduler`) paired with sequential-equivalent worker updates via
//! [`SchedulerDelta`]. Tree rules are paced by the unified deterministic
//! [`pacing::RuleAllowance`] formula, live-node dive credit replenishes smoothly
//! with `DetClock` LP work relative to [`regime::SearchRegime`], and LNS rules
//! receive uniform dual-improvement exemptions without arbitrary size walls.
//!
//! # References
//!
//! - Timo Berthold (2006). Primal Heuristics for Mixed Integer Programs.
//!   Diploma thesis, Technische Universitat Berlin.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis,
//!   Technische Universitat Berlin.
//! - Gregor Hendel, Matthias Miltenberger, and Jakob Witzig (2018). Adaptive
//!   Algorithmic Behavior for Solving Mixed Integer Programs Using Bandit
//!   Algorithms. Operations Research Proceedings.
//! - Gregor Hendel (2022). Adaptive Large Neighborhood Search for Mixed
//!   Integer Programming. Mathematical Programming Computation 14:185-221.

pub(crate) mod account;
mod config;
mod select;

use milp_core::pacing;
use milp_model::ablation;
use milp_model::kernel::dive;
use milp_model::kernel::metrics;
use milp_model::kernel::regime;
use milp_model::policy;

pub use self::account::{
    IncumbentOutcome, LiveDiveGrant, LnsCostPrior, PlannedTreeRule, RuleAccount, RuleEligibility,
    RuleLane, RuleOutcomeEvent, RuleScoreContext, SchedulerDelta, SnapshotFreshness,
    SubMipCostSample, TreeCostModel, TreeSelectionRequest, capped_lns_useful,
    compute_improvement_frac_and_ppm, compute_improvement_ppm, tree_lp_axis_sub_ticks,
};
pub use self::config::{
    AdaptationConfig, BudgetShareConfig, LiveDiveBudgetConfig, SchedulerConfig,
};
use crate::{self as heur, submip};

const DEFAULT_LIVE_DIVE_WARMUP_NODE_LP_WU: u64 = 32_768;
const DEFAULT_EXPLORATION_COEFF: f64 = 0.20;

/// Unified primal heuristic scheduler, ROI state, cooldown tracker, and credit pool.
#[derive(Clone, Debug, PartialEq)]
pub struct HeurScheduler {
    config: SchedulerConfig,
    ablation: ablation::AblationOverrides,
    accounts: [RuleAccount; heur::RuleFamily::COUNT],
    dive_family_account: RuleAccount,
    live_dive_accounts: [RuleAccount; dive::DiveArm::ALL.len()],
    deferred_root_fired: bool,
    tree_heur_work_sub_ticks: u64,
    live_dive_work_sub_ticks: u64,
    global_consecutive_misses: u32,
    credits: account::PoolCredits,
    incumbent_pool_len: usize,
}

impl Default for HeurScheduler {
    fn default() -> Self {
        Self::new(SchedulerConfig::default())
    }
}

impl HeurScheduler {
    /// Constructs a fresh scheduler seeded with initial setup credit allowances.
    #[must_use]
    pub fn new(config: SchedulerConfig) -> Self {
        Self {
            config,
            ablation: ablation::AblationOverrides::default(),
            accounts: [RuleAccount::default(); heur::RuleFamily::COUNT],
            dive_family_account: RuleAccount::default(),
            live_dive_accounts: [RuleAccount::default(); dive::DiveArm::ALL.len()],
            deferred_root_fired: false,
            tree_heur_work_sub_ticks: 0,
            live_dive_work_sub_ticks: 0,
            global_consecutive_misses: 0,
            credits: account::PoolCredits {
                live_dive_sub_ticks: config.live_dive.min_sub_ticks,
                last_live_dive_lp_sub_ticks: 0,
                nodes_processed: 0,
            },
            incumbent_pool_len: 0,
        }
    }

    /// Constructs a fresh scheduler configured from `heur_policy`.
    #[must_use]
    pub fn from_heur_policy(heur_policy: &policy::HeurPolicy) -> Self {
        Self::new(SchedulerConfig::from_heur_policy(heur_policy))
    }

    /// Returns the scheduler configuration.
    #[must_use]
    pub const fn config(&self) -> SchedulerConfig {
        self.config
    }

    /// Borrows the active per-component ablation overrides.
    #[must_use]
    pub const fn ablation_overrides(&self) -> &ablation::AblationOverrides {
        &self.ablation
    }

    /// Replaces the per-component ablation overrides governing rule dispatch and scaling.
    pub fn set_ablation_overrides(&mut self, overrides: ablation::AblationOverrides) {
        self.ablation = overrides;
    }

    /// Returns `true` when `rule` is enabled under the active ablation overrides.
    #[must_use]
    pub fn is_rule_enabled(&self, rule: heur::RuleFamily) -> bool {
        self.ablation.is_enabled(rule.component_id())
    }

    /// Applies integer per-mille ablation scaling to a rule's base sub-tick budget.
    #[must_use]
    pub fn scale_rule_budget(&self, rule: heur::RuleFamily, base_sub_ticks: u64) -> u64 {
        self.ablation
            .apply_to_budget(rule.component_id(), base_sub_ticks)
    }

    /// Updates `live_dive_credit_sub_ticks`, `nodes_processed`, and `incumbent_pool_len` from
    /// committed `Metrics` and `SearchRegime` at epoch boundaries without altering historical rule
    /// accounts.
    pub fn refresh_credits(
        &mut self,
        search_metrics: &metrics::Metrics,
        regime: &regime::SearchRegime,
        heur_policy: &policy::HeurPolicy,
        incumbent_pool_len: usize,
        num_workers: usize,
    ) {
        self.incumbent_pool_len = incumbent_pool_len;
        self.credits.nodes_processed = search_metrics.nodes_processed();
        if heur_policy.enabled.is_off() || regime.is_gap_closed() {
            self.credits.live_dive_sub_ticks = 0;
            return;
        }

        let node_lp_sub = search_metrics.phase_sub_ticks(metrics::Phase::NodeLp);
        let (live_succ, live_calls) = self
            .live_dive_accounts
            .iter()
            .fold((0_u64, 0_u64), |(s, c), acc| {
                (s.saturating_add(acc.successes), c.saturating_add(acc.calls))
            });
        let live_roi = pacing::roi_factor(live_succ, live_calls);
        let reg_mult = pacing::regime_multiplier(regime.relative_gap(), false);
        let live_root = account::scale_sub_ticks(self.config.live_dive.min_sub_ticks, reg_mult);
        let live_share = self.config.live_dive.lp_share * reg_mult * (live_roi / 5.0);
        let live_cap = live_root.saturating_add(account::scale_sub_ticks(node_lp_sub, live_share));
        let workers = u64::try_from(num_workers.max(1)).unwrap_or(1);
        self.credits.live_dive_sub_ticks = (live_cap.saturating_sub(self.live_dive_work_sub_ticks)
            / workers)
            .min(self.config.live_dive.max_sub_ticks.saturating_mul(2));
        self.credits.last_live_dive_lp_sub_ticks = node_lp_sub;
    }

    /// Evaluates the unified [`pacing::RuleAllowance`] for `rule` in tree search using committed
    /// `DetClock` work counters, node count, and primal-dual regime.
    ///
    /// For [`heur::LnsClass::Lns`] rules, `min_useful_sub_ticks` is floored at
    /// `prior_cost_sub_ticks` (one useful call) and clamped by `per_call_cap_sub_ticks` so cheap
    /// early rejections cannot shrink `2 * w_spent / n` below the work needed to reach a root LP.
    #[must_use]
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors pure RuleAllowance inputs directly without adding a wrapper struct"
    )]
    pub fn tree_rule_allowance(
        &self,
        rule: heur::RuleFamily,
        node_lp_sub_ticks: u64,
        root_lp_sub_ticks: u64,
        nodes_processed: u64,
        regime: &regime::SearchRegime,
        prior_cost_sub_ticks: u64,
        submip: &policy::SubMipPolicy,
    ) -> pacing::RuleAllowance {
        let acc = self.tree_account(rule);
        let is_lns = rule.lns_class() == heur::LnsClass::Lns;
        let root_credit_sub_ticks = if is_lns {
            self.config.budget.lns_initial_credit_sub_ticks
        } else {
            self.config.budget.std_initial_credit_sub_ticks
        };
        let cum_lp_work_sub_ticks =
            node_lp_sub_ticks.saturating_add(root_lp_sub_ticks.min(node_lp_sub_ticks));
        let per_call_cap_sub_ticks = is_lns.then(|| {
            if submip.enabled.is_on() {
                submip.submip_work_cap.sub_ticks()
            } else {
                0
            }
        });
        pacing::RuleAllowance::compute(pacing::RuleAllowanceInput {
            root_credit_sub_ticks,
            cum_lp_work_sub_ticks,
            nodes_processed,
            successes: acc.tree_successes,
            calls: acc.tree_calls,
            spent_sub_ticks: acc.tree_work_spent_sub_ticks,
            prior_cost_sub_ticks,
            relative_gap: regime.relative_gap(),
            gap_closed: regime.is_gap_closed(),
            min_useful_floor_sub_ticks: if is_lns { prior_cost_sub_ticks } else { 0 },
            per_call_cap_sub_ticks,
            floor_min_useful: true,
        })
    }

    fn tree_account(&self, rule: heur::RuleFamily) -> RuleAccount {
        match rule {
            heur::RuleFamily::Dive(_) => self.dive_family_account,
            _ => self.account(rule),
        }
    }

    /// Replays a worker or stage [`SchedulerDelta`] deterministically into `self`.
    pub fn merge_delta(&mut self, delta: &SchedulerDelta) {
        for &event in &delta.events {
            self.apply_outcome_event(event);
        }
        for &sample in &delta.cost_samples {
            self.record_submip_reach(sample.rule, sample.spent_sub_ticks, sample.reach);
        }
        if delta.deferred_root_fired {
            self.deferred_root_fired = true;
        }
        self.tree_heur_work_sub_ticks = self
            .tree_heur_work_sub_ticks
            .saturating_add(delta.tree_heur_work_sub_ticks);
        self.live_dive_work_sub_ticks = self
            .live_dive_work_sub_ticks
            .saturating_add(delta.live_dive_work_sub_ticks);
    }

    /// Records a single standard or periodic rule invocation directly into `self`.
    pub fn record_rule_outcome(
        &mut self,
        stage: heur::ExecutionStage,
        rule: Option<heur::RuleFamily>,
        outcome: IncumbentOutcome,
        gap_closed_frac: f64,
        work_spent_sub_ticks: u64,
        lp_axis_sub_ticks: u64,
    ) {
        self.apply_outcome_event(RuleOutcomeEvent {
            lane: RuleLane::Rule { stage, rule },
            outcome,
            gap_closed_frac,
            work_spent_sub_ticks,
            lp_axis_sub_ticks,
        });
    }

    /// Records an inline live-node warm-basis dive outcome, refunding unused granted budget back
    /// into `live_dive_credit_sub_ticks` while keeping periodic dive accounts isolated.
    pub fn record_live_dive_outcome(
        &mut self,
        grant: LiveDiveGrant,
        outcome: IncumbentOutcome,
        gap_closed_frac: f64,
        work_spent_sub_ticks: u64,
        lp_axis_sub_ticks: u64,
    ) {
        let ceiling = self.config.live_dive.max_sub_ticks.saturating_mul(2);
        if work_spent_sub_ticks <= grant.budget_sub_ticks {
            let refund = grant.budget_sub_ticks.saturating_sub(work_spent_sub_ticks);
            self.credits.live_dive_sub_ticks = self
                .credits
                .live_dive_sub_ticks
                .saturating_add(refund)
                .min(ceiling);
        } else {
            let overrun = work_spent_sub_ticks.saturating_sub(grant.budget_sub_ticks);
            self.credits.live_dive_sub_ticks =
                self.credits.live_dive_sub_ticks.saturating_sub(overrun);
        }

        self.apply_outcome_event(RuleOutcomeEvent {
            lane: RuleLane::LiveDive(grant.arm),
            outcome,
            gap_closed_frac,
            work_spent_sub_ticks,
            lp_axis_sub_ticks,
        });
        self.live_dive_work_sub_ticks = self
            .live_dive_work_sub_ticks
            .saturating_add(work_spent_sub_ticks);
    }

    fn apply_outcome_event(&mut self, event: RuleOutcomeEvent) {
        if event.work_spent_sub_ticks > 0 || event.outcome == IncumbentOutcome::FoundIncumbent {
            match event.outcome {
                IncumbentOutcome::FoundIncumbent => self.global_consecutive_misses = 0,
                IncumbentOutcome::NoImprovement => {
                    self.global_consecutive_misses =
                        self.global_consecutive_misses.saturating_add(1);
                }
            }
        }
        match event.lane {
            RuleLane::Rule { stage, rule } => {
                let Some(r) = rule else {
                    return;
                };
                let is_tree = stage == heur::ExecutionStage::Tree;
                if is_tree && matches!(r, heur::RuleFamily::Dive(_)) {
                    account::apply_event_to_account(
                        &mut self.dive_family_account,
                        true,
                        event,
                        self.config.adaptation.roi_ema_alpha,
                    );
                }
                if let Some(acc) = self.accounts.get_mut(r.index()) {
                    account::apply_event_to_account(
                        acc,
                        is_tree,
                        event,
                        self.config.adaptation.roi_ema_alpha,
                    );
                }
            }
            RuleLane::LiveDive(arm) => {
                if let Some(acc) = self.live_dive_accounts.get_mut(arm.index()) {
                    account::apply_event_to_account(
                        acc,
                        false,
                        event,
                        self.config.adaptation.roi_ema_alpha,
                    );
                }
            }
        }
    }

    /// Records how far one sub-MIP call of `rule` that spent `spent_sub_ticks` got. A call that
    /// stopped on its budget short of a mark only bounds that cost from below, so it records twice
    /// its spend until a call reaches the mark.
    pub fn record_submip_reach(
        &mut self,
        rule: heur::RuleFamily,
        spent_sub_ticks: u64,
        reach: submip::SubMipReach,
    ) {
        let (entry, dive) = match reach {
            submip::SubMipReach::NotRun => return,
            submip::SubMipReach::ExpiredBeforeRoot => (spent_sub_ticks.saturating_mul(2), None),
            submip::SubMipReach::RootSolved {
                after_root_sub_ticks,
                to_first_leaf_sub_ticks,
                expired,
            } => (
                spent_sub_ticks.saturating_sub(after_root_sub_ticks),
                to_first_leaf_sub_ticks
                    .or_else(|| expired.then(|| after_root_sub_ticks.saturating_mul(2))),
            ),
        };
        let Some(acc) = self.accounts.get_mut(rule.index()) else {
            return;
        };
        acc.entry_sum_sub_ticks = acc.entry_sum_sub_ticks.saturating_add(entry);
        acc.entry_samples = acc.entry_samples.saturating_add(1);
        if let Some(d) = dive {
            acc.dive_sum_sub_ticks = acc.dive_sum_sub_ticks.saturating_add(d);
            acc.dive_samples = acc.dive_samples.saturating_add(1);
        }
    }

    /// Responds to global dual-bound improvements by halving standard consecutive miss streaks
    /// (including tree and live diving accounts), uniformly exempting all [`heur::LnsClass::Lns`]
    /// rules when `submip.lns_dual_reset_exempt` is enabled.
    pub fn notify_dual_bound_improved(&mut self, submip: &policy::SubMipPolicy) {
        let exempt_lns = submip.lns_dual_reset_exempt.is_on();
        for rule in heur::RuleFamily::ALL {
            if exempt_lns && rule.lns_class() == heur::LnsClass::Lns {
                continue;
            }
            if let Some(acc) = self.accounts.get_mut(rule.index()) {
                acc.consecutive_misses /= 2;
            }
        }
        self.dive_family_account.consecutive_misses /= 2;
        for acc in &mut self.live_dive_accounts {
            acc.consecutive_misses /= 2;
        }
    }

    /// Returns the account record for `rule`.
    #[must_use]
    pub fn account(&self, rule: heur::RuleFamily) -> RuleAccount {
        self.accounts.get(rule.index()).copied().unwrap_or_default()
    }

    /// Returns the isolated periodic tree-diving family account.
    #[must_use]
    pub const fn dive_family_account(&self) -> RuleAccount {
        self.dive_family_account
    }

    /// Returns the isolated live-node diving account record for `arm`.
    #[must_use]
    pub fn live_dive_account(&self, arm: dive::DiveArm) -> RuleAccount {
        self.live_dive_accounts
            .get(arm.index())
            .copied()
            .unwrap_or_default()
    }

    /// Global consecutive misses across heuristic invocations.
    #[must_use]
    pub const fn global_consecutive_misses(&self) -> u32 {
        self.global_consecutive_misses
    }

    /// Returns `true` after the one-shot deferred root heuristic pass has run.
    #[must_use]
    pub const fn is_deferred_root_fired(&self) -> bool {
        self.deferred_root_fired
    }

    /// Marks the one-shot deferred root heuristic pass as fired.
    pub fn mark_deferred_root_fired(&mut self) {
        self.deferred_root_fired = true;
    }

    /// Cumulative periodic tree heuristic work spent in sub-ticks.
    #[must_use]
    pub const fn tree_heur_work_sub_ticks(&self) -> u64 {
        self.tree_heur_work_sub_ticks
    }

    /// Cumulative live-node warm-basis diving work spent in sub-ticks.
    #[must_use]
    pub const fn live_dive_work_sub_ticks(&self) -> u64 {
        self.live_dive_work_sub_ticks
    }

    /// Last observed incumbent pool length recorded by [`Self::refresh_credits`].
    #[must_use]
    pub const fn incumbent_pool_len(&self) -> usize {
        self.incumbent_pool_len
    }

    /// Remaining live-node warm-basis dive credit in sub-ticks.
    #[must_use]
    pub const fn live_dive_credit_sub_ticks(&self) -> u64 {
        self.credits.live_dive_sub_ticks
    }

    /// Mean deterministic work per tree call of `rule`'s family (`0` before its first tree call).
    /// Periodic dive arms pool across all eight arms so diving history shares effort feedback.
    #[must_use]
    pub fn tree_family_average_work_sub_ticks(&self, rule: heur::RuleFamily) -> u64 {
        match rule {
            heur::RuleFamily::Dive(_) => {
                let (work, calls) = dive::DiveArm::ALL
                    .iter()
                    .map(|&arm| self.account(heur::RuleFamily::Dive(arm)))
                    .fold((0_u64, 0_u64), |(w, c), acc| {
                        (
                            w.saturating_add(acc.tree_work_spent_sub_ticks),
                            c.saturating_add(acc.tree_calls),
                        )
                    });
                work.checked_div(calls).unwrap_or(0)
            }
            _ => {
                let acc = self.account(rule);
                acc.tree_work_spent_sub_ticks
                    .checked_div(acc.tree_calls)
                    .unwrap_or(0)
            }
        }
    }

    /// Work one useful LNS call of `rule` needs: its mean measured entry (call start to sub-root LP
    /// optimum) plus its mean measured dive (sub-root LP to first sub-incumbent).
    #[must_use]
    pub fn lns_useful_cost_sub_ticks(&self, rule: heur::RuleFamily, prior: LnsCostPrior) -> u64 {
        let acc = self.account(rule);
        let entry = acc
            .entry_sum_sub_ticks
            .checked_div(acc.entry_samples)
            .or_else(|| {
                let (sum, n) = heur::RuleFamily::ALL
                    .iter()
                    .filter(|r| r.lns_class() == heur::LnsClass::Lns)
                    .map(|&r| self.account(r))
                    .fold((0_u64, 0_u64), |(s, c), d| {
                        (
                            s.saturating_add(d.entry_sum_sub_ticks),
                            c.saturating_add(d.entry_samples),
                        )
                    });
                sum.checked_div(n)
            })
            .unwrap_or_else(|| prior.setup_sub_ticks.saturating_add(prior.lp_sub_ticks));
        let dive = acc
            .dive_sum_sub_ticks
            .checked_div(acc.dive_samples)
            .unwrap_or(prior.dive_sub_ticks);

        entry.saturating_add(dive).max(1)
    }
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_exact::number;
    use milp_model::kernel::{metrics, regime};
    use milp_model::policy;

    use crate::{self as heur, scheduler, submip};

    struct TestCosts {
        dive_cost: u64,
        std_cost: u64,
        lns_cost: u64,
    }

    impl scheduler::TreeCostModel for TestCosts {
        fn min_useful_sub_ticks(&self, rule: heur::RuleFamily) -> u64 {
            match rule {
                heur::RuleFamily::Dive(_) => self.dive_cost,
                _ => self.std_cost,
            }
        }

        fn lns_need_sub_ticks(&self, _rule: heur::RuleFamily) -> u64 {
            self.lns_cost
        }
    }

    #[test]
    fn delta_merge_preserves_exact_sequential_equivalence_and_dive_isolation() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let hp = policy::HeurPolicy::default();
        let mut seq = scheduler::HeurScheduler::from_heur_policy(&hp);

        let mut d1 = scheduler::SchedulerDelta::new();
        d1.record_rule_outcome(
            heur::ExecutionStage::Root,
            Some(heur::RuleFamily::Dive(
                milp_model::kernel::dive::DiveArm::Fractional,
            )),
            scheduler::IncumbentOutcome::NoImprovement,
            0.0,
            wu(1_000),
            0,
        );
        d1.record_rule_outcome(
            heur::ExecutionStage::Tree,
            Some(heur::RuleFamily::Rins),
            scheduler::IncumbentOutcome::FoundIncumbent,
            0.4,
            wu(4_000),
            wu(50_000),
        );
        d1.record_submip_reach(
            heur::RuleFamily::Rins,
            900,
            submip::SubMipReach::RootSolved {
                after_root_sub_ticks: 400,
                to_first_leaf_sub_ticks: Some(150),
                expired: false,
            },
        );
        d1.record_tree_work(wu(4_000));

        let mut d2 = scheduler::SchedulerDelta::new();
        d2.record_rule_outcome(
            heur::ExecutionStage::Tree,
            Some(heur::RuleFamily::Dive(
                milp_model::kernel::dive::DiveArm::Guided,
            )),
            scheduler::IncumbentOutcome::FoundIncumbent,
            0.25,
            wu(3_000),
            wu(60_000),
        );
        d2.record_live_dive_outcome(
            milp_model::kernel::dive::DiveArm::Fractional,
            scheduler::IncumbentOutcome::NoImprovement,
            0.0,
            wu(512),
            wu(60_000),
        );
        d2.record_live_dive_work(wu(512));
        d2.mark_deferred_root_fired();

        let mut combined_delta = scheduler::SchedulerDelta::new();
        combined_delta.merge(&d1);
        combined_delta.merge(&d2);
        seq.merge_delta(&combined_delta);

        let mut step_by_step = scheduler::HeurScheduler::from_heur_policy(&hp);
        step_by_step.merge_delta(&d1);
        step_by_step.merge_delta(&d2);

        assert_eq!(seq, step_by_step);
        assert!(seq.is_deferred_root_fired());
        assert_eq!(seq.tree_heur_work_sub_ticks(), wu(4_000));
        assert_eq!(seq.live_dive_work_sub_ticks(), wu(512));
        // Root dive miss stays out of isolated periodic tree dive_family_account and live_dive_accounts.
        assert_eq!(seq.dive_family_account().calls, 1);
        assert_eq!(seq.dive_family_account().successes, 1);
        assert_eq!(seq.dive_family_account().consecutive_misses, 0);
        assert_eq!(
            seq.tree_family_average_work_sub_ticks(heur::RuleFamily::Dive(
                milp_model::kernel::dive::DiveArm::Fractional
            )),
            wu(3_000)
        );
        assert_eq!(
            seq.live_dive_account(milp_model::kernel::dive::DiveArm::Fractional)
                .calls,
            1
        );
        assert_eq!(
            seq.live_dive_account(milp_model::kernel::dive::DiveArm::Fractional)
                .consecutive_misses,
            1
        );
        assert_eq!(seq.global_consecutive_misses(), 1);
    }

    #[test]
    fn live_dive_isolates_accounts_and_refunds_unused_budget() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let hp = policy::HeurPolicy::default();
        let cfg = scheduler::SchedulerConfig::default();
        let m = metrics::Metrics::new();
        let r_open = regime::SearchRegime::default();
        let r_closed = regime::SearchRegime::from_f64_bounds_and_metrics(
            Some(10.0),
            Some(0),
            Some(10.0),
            &m,
            0,
            regime::RegimeConfig::default(),
        );
        let mut sched = scheduler::HeurScheduler::new(cfg);
        sched.refresh_credits(&m, &r_open, &hp, 0, 1);
        let g1 = sched
            .grant_live_dive_credit(wu(100_000), &r_open, &hp)
            .expect("grant live dive");
        assert!(g1.budget_sub_ticks >= cfg.live_dive.min_sub_ticks);
        let after = sched.live_dive_credit_sub_ticks();
        let spent = wu(512).min(g1.budget_sub_ticks);
        sched.record_live_dive_outcome(
            g1,
            scheduler::IncumbentOutcome::NoImprovement,
            0.0,
            spent,
            wu(100_000),
        );
        let exp = after + g1.budget_sub_ticks - spent;
        assert_eq!(sched.live_dive_credit_sub_ticks(), exp);
        assert_eq!(
            sched.account(heur::RuleFamily::Dive(g1.arm)).calls,
            0,
            "live dive must not pollute periodic dive account"
        );
        let acc = sched.live_dive_account(g1.arm);
        assert_eq!((acc.calls, acc.consecutive_misses), (1, 1));
        assert!(
            sched
                .grant_live_dive_credit(wu(100_000), &r_open, &hp)
                .is_some()
        );
        assert!(
            sched
                .grant_live_dive_credit(wu(65_536), &r_closed, &hp)
                .is_none()
        );
    }

    #[test]
    fn uniform_lns_dual_bound_improved_skips_all_lns_and_halves_standard() {
        let mut sched = scheduler::HeurScheduler::default();
        for rule in heur::RuleFamily::ALL {
            for _ in 0..8 {
                sched.record_rule_outcome(
                    heur::ExecutionStage::Tree,
                    Some(rule),
                    scheduler::IncumbentOutcome::NoImprovement,
                    0.0,
                    1_000,
                    0,
                );
            }
        }
        let submip_pol = policy::SubMipPolicy::default();
        sched.notify_dual_bound_improved(&submip_pol);

        for rule in heur::RuleFamily::ALL {
            let misses = sched.account(rule).consecutive_misses;
            if rule.lns_class() == heur::LnsClass::Lns {
                assert_eq!(misses, 8, "LNS rule {rule:?} must stay exempt");
            } else {
                assert_eq!(misses, 4, "Standard rule {rule:?} must halve misses");
            }
        }
        assert_eq!(sched.dive_family_account().consecutive_misses, 32);
    }

    #[test]
    fn tree_allowance_self_throttles_expensive_miss_and_ignores_zero_work_noops() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let mut sched = scheduler::HeurScheduler::default();
        let submip_pol = policy::SubMipPolicy::default();
        let rule = heur::RuleFamily::Rounding;
        let expected_cost = wu(1_024);

        // 0-work no-ops must not inflate `calls` (`n`) or `global_consecutive_misses`.
        for _ in 0..5 {
            sched.record_rule_outcome(
                heur::ExecutionStage::Tree,
                Some(rule),
                scheduler::IncumbentOutcome::NoImprovement,
                0.0,
                0,
                wu(4_096),
            );
        }
        assert_eq!(sched.account(rule).calls, 0);
        assert_eq!(sched.account(rule).tree_calls, 0);
        assert_eq!(sched.global_consecutive_misses(), 0);

        // Record one expensive failed tree call (100_000 WU).
        let fail_cost = wu(100_000);
        sched.record_rule_outcome(
            heur::ExecutionStage::Tree,
            Some(rule),
            scheduler::IncumbentOutcome::NoImprovement,
            0.0,
            fail_cost,
            wu(100_000),
        );
        // min_useful = 2 * w_spent / n = 200_000 WU.
        assert_eq!(
            sched.tree_rule_cooldown_sub_ticks(rule, expected_cost, &submip_pol),
            fail_cost * 2
        );
        // Open-gap regime = 2.0, root_credit = 16_384, roi = 3.0 -> 0.30 * cum_lp + 32_768.
        // At cum_lp = 500_000: allowance = 182_768, remaining = 82_768 < 200_000 -> paused.
        assert!(!sched.is_tree_rule_due(rule, wu(500_000), expected_cost, &submip_pol));
        // At cum_lp = 1_000_000: allowance = 332_768, remaining = 232_768 >= 200_000 -> resumes.
        assert!(sched.is_tree_rule_due(rule, wu(1_000_000), expected_cost, &submip_pol));

        // Prefix invariance: identical committed counters yield bit-identical allowances.
        let r_open = regime::SearchRegime::default();
        let a1 = sched.tree_rule_allowance(
            rule,
            wu(1_000_000),
            wu(200_000),
            42,
            &r_open,
            expected_cost,
            &submip_pol,
        );
        let a2 = sched.tree_rule_allowance(
            rule,
            wu(1_000_000),
            wu(200_000),
            42,
            &r_open,
            expected_cost,
            &submip_pol,
        );
        assert_eq!(a1, a2);
    }

    #[test]
    fn unified_dive_selector_prefers_higher_roi_without_lockout_or_mode_knobs() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let mut sched = scheduler::HeurScheduler::default();
        for expected in milp_model::kernel::dive::DiveArm::ALL {
            let picked = sched.select_dive_arm(false, u8::MAX);
            assert_eq!(picked, Some(expected));
            sched.record_rule_outcome(
                heur::ExecutionStage::Tree,
                Some(heur::RuleFamily::Dive(expected)),
                scheduler::IncumbentOutcome::NoImprovement,
                0.0,
                wu(256),
                0,
            );
        }
        sched.record_rule_outcome(
            heur::ExecutionStage::Tree,
            Some(heur::RuleFamily::Dive(
                milp_model::kernel::dive::DiveArm::Guided,
            )),
            scheduler::IncumbentOutcome::FoundIncumbent,
            0.9,
            wu(64),
            0,
        );
        let ranked = sched.rank_dive_arms(false);
        assert_eq!(
            ranked.first(),
            Some(&milp_model::kernel::dive::DiveArm::Guided)
        );
    }

    #[test]
    fn lns_useful_cost_moves_from_prior_to_measured_and_ranks_rules() {
        let mut sched = scheduler::HeurScheduler::default();
        let prior = scheduler::LnsCostPrior {
            setup_sub_ticks: 1_000,
            lp_sub_ticks: 1_000,
            dive_sub_ticks: 1_000,
        };
        assert_eq!(
            sched.lns_useful_cost_sub_ticks(heur::RuleFamily::Rens, prior),
            3_000
        );
        sched.record_submip_reach(
            heur::RuleFamily::Proximity,
            200,
            submip::SubMipReach::RootSolved {
                after_root_sub_ticks: 100,
                to_first_leaf_sub_ticks: Some(100),
                expired: false,
            },
        );
        sched.record_submip_reach(
            heur::RuleFamily::Rins,
            2_000,
            submip::SubMipReach::RootSolved {
                after_root_sub_ticks: 1_000,
                to_first_leaf_sub_ticks: Some(1_000),
                expired: false,
            },
        );
        let mut rules = vec![heur::RuleFamily::Rins, heur::RuleFamily::Proximity];
        sched.rank_lns_rules(&mut rules, prior);
        assert_eq!(rules.first(), Some(&heur::RuleFamily::Proximity));

        let hp = policy::HeurPolicy::default();
        let mut m = metrics::Metrics::new();
        m.record_phase(metrics::Phase::NodeLp, 1_000_000);
        let r_open = regime::SearchRegime::default();
        sched.refresh_credits(&m, &r_open, &hp, 0, 1);
        let dive_expensive = TestCosts {
            dive_cost: u64::MAX / 4,
            std_cost: 1_024,
            lns_cost: 32_768,
        };
        let picked = sched.select_best_tree_rule(&scheduler::TreeSelectionRequest {
            class_filter: Some(heur::LnsClass::Standard),
            node_lp_sub_ticks: 1_000_000,
            root_lp_sub_ticks: 100_000,
            frac_snapshot_freshness: scheduler::SnapshotFreshness::Stale,
            regime: &r_open,
            heur_policy: &hp,
            cost_model: &dive_expensive,
            incumbent_pool_len: 0,
        });
        assert!(picked.is_some());
        let _ = number::Rational::zero();
    }

    #[test]
    fn without_lns_misses_drops_only_lns_misses_and_keeps_cost_samples_and_std_outcomes() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let mut delta = scheduler::SchedulerDelta::new();
        delta.record_rule_outcome(
            heur::ExecutionStage::Root,
            Some(heur::RuleFamily::CutoffJump),
            scheduler::IncumbentOutcome::NoImprovement,
            0.0,
            wu(500),
            0,
        );
        delta.record_rule_outcome(
            heur::ExecutionStage::Root,
            Some(heur::RuleFamily::Rins),
            scheduler::IncumbentOutcome::NoImprovement,
            0.0,
            wu(4_000),
            0,
        );
        delta.record_rule_outcome(
            heur::ExecutionStage::Root,
            Some(heur::RuleFamily::Dins),
            scheduler::IncumbentOutcome::FoundIncumbent,
            0.35,
            wu(3_000),
            0,
        );
        delta.record_submip_reach(
            heur::RuleFamily::Rins,
            wu(4_000),
            submip::SubMipReach::RootSolved {
                after_root_sub_ticks: wu(1_500),
                to_first_leaf_sub_ticks: None,
                expired: false,
            },
        );
        let filtered = delta.without_lns_misses();
        assert_eq!(filtered.events.len(), 2);
        assert_eq!(
            filtered.events.first().map(|e| e.lane),
            Some(scheduler::RuleLane::Rule {
                stage: heur::ExecutionStage::Root,
                rule: Some(heur::RuleFamily::CutoffJump),
            })
        );
        assert_eq!(
            filtered.events.get(1).map(|e| e.lane),
            Some(scheduler::RuleLane::Rule {
                stage: heur::ExecutionStage::Root,
                rule: Some(heur::RuleFamily::Dins),
            })
        );
        assert_eq!(filtered.cost_samples.len(), 1);
    }

    #[test]
    fn tree_rens_snapshot_freshness_applies_uniformly_regardless_of_epoch_index() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let hp = policy::HeurPolicy::default();
        let mut sched = scheduler::HeurScheduler::from_heur_policy(&hp);
        let mut m = metrics::Metrics::new();
        m.record_phase(metrics::Phase::NodeLp, wu(65_536));
        let r_inc = regime::SearchRegime::from_f64_bounds_and_metrics(
            Some(120.0),
            Some(1),
            Some(100.0),
            &m,
            0,
            regime::RegimeConfig::default(),
        );
        sched.refresh_credits(&m, &r_inc, &hp, 1, 1);
        for rule in [
            heur::RuleFamily::Rins,
            heur::RuleFamily::Crossover,
            heur::RuleFamily::Dins,
            heur::RuleFamily::LocalBranching,
            heur::RuleFamily::Proximity,
        ] {
            sched.record_rule_outcome(
                heur::ExecutionStage::Tree,
                Some(rule),
                scheduler::IncumbentOutcome::NoImprovement,
                0.0,
                wu(300_000),
                wu(65_536),
            );
        }
        let costs = TestCosts {
            dive_cost: wu(1_024),
            std_cost: wu(1_024),
            lns_cost: wu(32_768),
        };
        let stale_pick = sched.select_best_tree_rule(&scheduler::TreeSelectionRequest {
            class_filter: Some(heur::LnsClass::Lns),
            node_lp_sub_ticks: wu(65_536),
            root_lp_sub_ticks: wu(32_768),
            frac_snapshot_freshness: scheduler::SnapshotFreshness::Stale,
            regime: &r_inc,
            heur_policy: &hp,
            cost_model: &costs,
            incumbent_pool_len: 1,
        });
        assert!(stale_pick.is_none());
        let fresh_pick = sched.select_best_tree_rule(&scheduler::TreeSelectionRequest {
            class_filter: Some(heur::LnsClass::Lns),
            node_lp_sub_ticks: wu(65_536),
            root_lp_sub_ticks: wu(32_768),
            frac_snapshot_freshness: scheduler::SnapshotFreshness::Fresh,
            regime: &r_inc,
            heur_policy: &hp,
            cost_model: &costs,
            incumbent_pool_len: 1,
        });
        assert_eq!(fresh_pick.map(|p| p.rule), Some(heur::RuleFamily::Rens));
    }

    #[test]
    fn lns_tree_allowance_floors_min_useful_at_lns_need_even_after_cheap_misses() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let submip = policy::SubMipPolicy::default();
        let mut sched = scheduler::HeurScheduler::default();
        let rins = heur::RuleFamily::Rins;
        let lns_need = wu(400_000);
        // Simulate a cheap early rejection so 2 * w / n = 200 WU << lns_need.
        sched.record_rule_outcome(
            heur::ExecutionStage::Tree,
            Some(rins),
            scheduler::IncumbentOutcome::NoImprovement,
            0.0,
            wu(100),
            wu(100_000),
        );
        let r_open = regime::SearchRegime::default();
        // Low LP: remaining < lns_need, so LNS must not launch despite 2 * w / n == 200 WU.
        let low = sched.tree_rule_allowance(rins, wu(10_000), 0, 10, &r_open, lns_need, &submip);
        // root_credit = 262_144, regime = 2.0 -> allowance ~ 527k >= 400k; use a larger lns_need.
        assert_eq!(low.min_useful_sub_ticks, lns_need);
        assert!(low.call_slice_sub_ticks >= lns_need);

        let big_need = wu(600_000);
        let blocked =
            sched.tree_rule_allowance(rins, wu(10_000), 0, 10, &r_open, big_need, &submip);
        assert_eq!(blocked.min_useful_sub_ticks, big_need);
        assert!(blocked.remaining_sub_ticks < big_need);
        assert!(!blocked.can_launch);
        assert_eq!(blocked.call_slice_sub_ticks, 0);

        // lns_need above per_call_cap clamps cleanly to per_call_cap.
        let cap = submip.submip_work_cap.sub_ticks();
        let huge = sched.tree_rule_allowance(
            rins,
            wu(10_000_000),
            wu(10_000_000),
            0,
            &r_open,
            cap.saturating_mul(2),
            &submip,
        );
        assert_eq!(huge.min_useful_sub_ticks, cap);
        assert!(huge.can_launch);
        assert_eq!(huge.call_slice_sub_ticks, cap);
    }
}
