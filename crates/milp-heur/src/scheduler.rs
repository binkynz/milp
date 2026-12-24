//! Unified deterministic ROI scheduler and diving arm selector for primal
//! heuristics.
//!
//! Tracks per-rule and isolated live-node diving accounts in a single source of
//! truth (`HeurScheduler`) paired with sequential-equivalent worker updates via
//! [`SchedulerDelta`]. Pool credits replenish smoothly with deterministic
//! `DetClock` LP work relative to [`regime::SearchRegime`], tree cooldowns scale
//! continuously with expected rule cost, and LNS rules receive uniform
//! dual-improvement exemptions without arbitrary size walls or reset cliffs.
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
const DEFAULT_STD_COOLDOWN_MULT: u64 = 8;
const MAX_COOLDOWN_SHIFT: u32 = 16;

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
                std_sub_ticks: config.budget.std_initial_credit_sub_ticks,
                lns_sub_ticks: config.budget.lns_initial_credit_sub_ticks,
                live_dive_sub_ticks: config.live_dive.min_sub_ticks,
                last_live_dive_lp_sub_ticks: 0,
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

    /// Updates `std_pool_credit_sub_ticks`, `lns_pool_credit_sub_ticks`, and
    /// `live_dive_credit_sub_ticks` smoothly from committed `Metrics` and `SearchRegime` at epoch
    /// boundaries without altering historical rule accounts.
    ///
    /// `exempt_sub_mip_sub_ticks` is the sub-MIP work the LNS pool is not charged for; it only
    /// offsets spend and never adds credit.
    pub fn refresh_credits(
        &mut self,
        search_metrics: &metrics::Metrics,
        regime: &regime::SearchRegime,
        heur_policy: &policy::HeurPolicy,
        exempt_sub_mip_sub_ticks: u64,
        incumbent_pool_len: usize,
        num_workers: usize,
    ) {
        self.incumbent_pool_len = incumbent_pool_len;
        if heur_policy.enabled.is_off() || regime.is_gap_closed() {
            self.credits.std_sub_ticks = 0;
            self.credits.lns_sub_ticks = 0;
            self.credits.live_dive_sub_ticks = 0;
            return;
        }

        let node_lp_sub = search_metrics.phase_sub_ticks(metrics::Phase::NodeLp);
        let root_lp_sub = search_metrics.phase_sub_ticks(metrics::Phase::RootLp);
        let tree_heur_sub = search_metrics.phase_sub_ticks(metrics::Phase::TreeHeuristics);
        let periodic_tree_heur_sub = tree_heur_sub.saturating_sub(self.live_dive_work_sub_ticks);
        let tree_sub_mip_sub = search_metrics
            .phase_sub_ticks(metrics::Phase::SubMip)
            .saturating_sub(exempt_sub_mip_sub_ticks);

        let w = regime.steering();
        let root_weight = 0.25 + 0.25 * w.normalized_gap;
        let lp_ref = node_lp_sub.saturating_add(account::scale_sub_ticks(root_lp_sub, root_weight));

        let urgency_blend =
            (0.40 * w.normalized_gap + 0.30 * w.primal_urgency + 0.30 * w.primal_weight)
                .clamp(0.0, 1.0);
        let std_share = self.config.budget.std_lp_share_min
            + (self.config.budget.std_lp_share_max - self.config.budget.std_lp_share_min)
                * urgency_blend;
        let lns_share = self.config.budget.lns_lp_share_min
            + (self.config.budget.lns_lp_share_max - self.config.budget.lns_lp_share_min)
                * urgency_blend;

        let std_init = account::scale_sub_ticks(
            self.config.budget.std_initial_credit_sub_ticks,
            0.35 + 0.65 * w.normalized_gap,
        );
        let lns_init = account::scale_sub_ticks(
            self.config.budget.lns_initial_credit_sub_ticks,
            0.50 + 0.50 * w.normalized_gap,
        );

        let std_pool_cap = std_init.saturating_add(account::scale_sub_ticks(lp_ref, std_share));
        let lns_pool_cap = lns_init.saturating_add(account::scale_sub_ticks(lp_ref, lns_share));
        self.credits.std_sub_ticks = std_pool_cap.saturating_sub(periodic_tree_heur_sub);
        self.credits.lns_sub_ticks = lns_pool_cap.saturating_sub(tree_sub_mip_sub);

        let live_share = self.config.live_dive.lp_share
            * (0.40 + 0.50 * w.primal_urgency + 0.35 * w.primal_weight);
        let live_cap = self
            .config
            .live_dive
            .min_sub_ticks
            .saturating_add(account::scale_sub_ticks(node_lp_sub, live_share));
        let workers = u64::try_from(num_workers.max(1)).unwrap_or(1);
        self.credits.live_dive_sub_ticks = (live_cap.saturating_sub(self.live_dive_work_sub_ticks)
            / workers)
            .min(self.config.live_dive.max_sub_ticks.saturating_mul(2));
        self.credits.last_live_dive_lp_sub_ticks = node_lp_sub;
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
        match event.outcome {
            IncumbentOutcome::FoundIncumbent => self.global_consecutive_misses = 0,
            IncumbentOutcome::NoImprovement => {
                self.global_consecutive_misses = self.global_consecutive_misses.saturating_add(1);
            }
        }
        match event.lane {
            RuleLane::Rule { stage, rule } => {
                let Some(r) = rule else {
                    return;
                };
                let is_tree = stage == heur::ExecutionStage::Tree;
                if is_tree {
                    match r.lns_class() {
                        heur::LnsClass::Standard => {
                            self.credits.std_sub_ticks = self
                                .credits
                                .std_sub_ticks
                                .saturating_sub(event.work_spent_sub_ticks);
                        }
                        heur::LnsClass::Lns => {
                            self.credits.lns_sub_ticks = self
                                .credits
                                .lns_sub_ticks
                                .saturating_sub(event.work_spent_sub_ticks);
                        }
                    }
                    if matches!(r, heur::RuleFamily::Dive(_)) {
                        account::apply_event_to_account(
                            &mut self.dive_family_account,
                            true,
                            event,
                            self.config.adaptation.roi_ema_alpha,
                        );
                    }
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

    /// Remaining Standard-class credit pool in sub-ticks.
    #[must_use]
    pub const fn std_pool_credit_sub_ticks(&self) -> u64 {
        self.credits.std_sub_ticks
    }

    /// Remaining LNS-class credit pool in sub-ticks.
    #[must_use]
    pub const fn lns_pool_credit_sub_ticks(&self) -> u64 {
        self.credits.lns_sub_ticks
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
        sched.refresh_credits(&m, &r_open, &hp, 0, 0, 1);
        let (std0, lns0) = (
            sched.std_pool_credit_sub_ticks(),
            sched.lns_pool_credit_sub_ticks(),
        );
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
            (
                sched.std_pool_credit_sub_ticks(),
                sched.lns_pool_credit_sub_ticks(),
            ),
            (std0, lns0)
        );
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
    fn tree_cost_proportional_cooldown_backs_off_smoothly_and_resets_on_hit() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let mut sched = scheduler::HeurScheduler::default();
        let submip_pol = policy::SubMipPolicy::default();
        let rule = heur::RuleFamily::Rounding;
        let expected_cost = wu(1_024);
        let base = expected_cost * 8; // 8_192 WU

        assert!(!sched.is_tree_rule_due(rule, wu(2_047), expected_cost, &submip_pol));
        assert!(sched.is_tree_rule_due(rule, wu(2_048), expected_cost, &submip_pol));

        sched.record_rule_outcome(
            heur::ExecutionStage::Tree,
            Some(rule),
            scheduler::IncumbentOutcome::NoImprovement,
            0.0,
            wu(256),
            wu(2_048),
        );
        assert_eq!(
            sched.tree_rule_cooldown_sub_ticks(rule, expected_cost, &submip_pol),
            base * 2
        );
        assert!(!sched.is_tree_rule_due(
            rule,
            wu(2_048) + base * 2 - 1,
            expected_cost,
            &submip_pol
        ));
        assert!(sched.is_tree_rule_due(rule, wu(2_048) + base * 2, expected_cost, &submip_pol));

        sched.record_rule_outcome(
            heur::ExecutionStage::Tree,
            Some(rule),
            scheduler::IncumbentOutcome::FoundIncumbent,
            0.5,
            wu(256),
            wu(20_000),
        );
        assert_eq!(
            sched.tree_rule_cooldown_sub_ticks(rule, expected_cost, &submip_pol),
            base
        );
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
        sched.refresh_credits(&m, &r_open, &hp, 0, 0, 1);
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
        sched.refresh_credits(&m, &r_inc, &hp, 0, 1, 1);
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
                wu(1),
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
}
