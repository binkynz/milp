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

use std::cmp::Ordering;

use milp_core::clock;
use milp_model::kernel::{dive::DiveArm, metrics, regime};
use milp_model::policy;

use crate::heur::{self, submip};

pub use super::account::{
    IncumbentOutcome, LiveDiveGrant, LnsCostPrior, PlannedTreeRule, RuleAccount, RuleEligibility,
    RuleLane, RuleOutcomeEvent, RuleScoreContext, SchedulerConfig, SchedulerDelta,
    SnapshotFreshness, SubMipCostSample, TreeCostModel, TreeSelectionRequest, capped_lns_useful,
    compute_improvement_frac_and_ppm, compute_improvement_ppm, tree_lp_axis_sub_ticks,
};

const DEFAULT_LIVE_DIVE_WARMUP_NODE_LP_WU: u64 = 32_768;
const DEFAULT_EXPLORATION_COEFF: f64 = 0.20;
const DEFAULT_STD_COOLDOWN_MULT: u64 = 8;
const MAX_COOLDOWN_SHIFT: u32 = 16;

/// Unified primal heuristic scheduler, ROI state, cooldown tracker, and credit pool.
#[derive(Clone, Debug, PartialEq)]
pub struct HeurScheduler {
    config: SchedulerConfig,
    accounts: [RuleAccount; heur::RuleFamily::COUNT],
    dive_family_account: RuleAccount,
    live_dive_accounts: [RuleAccount; DiveArm::ALL.len()],
    deferred_root_fired: bool,
    tree_heur_work_sub_ticks: u64,
    live_dive_work_sub_ticks: u64,
    global_consecutive_misses: u32,
    std_pool_credit_sub_ticks: u64,
    lns_pool_credit_sub_ticks: u64,
    live_dive_credit_sub_ticks: u64,
    last_live_dive_lp_sub_ticks: u64,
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
            accounts: [RuleAccount::default(); heur::RuleFamily::COUNT],
            dive_family_account: RuleAccount::default(),
            live_dive_accounts: [RuleAccount::default(); DiveArm::ALL.len()],
            deferred_root_fired: false,
            tree_heur_work_sub_ticks: 0,
            live_dive_work_sub_ticks: 0,
            global_consecutive_misses: 0,
            std_pool_credit_sub_ticks: config.std_initial_credit_sub_ticks,
            lns_pool_credit_sub_ticks: config.lns_initial_credit_sub_ticks,
            live_dive_credit_sub_ticks: config.live_dive_min_sub_ticks,
            last_live_dive_lp_sub_ticks: 0,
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

    /// Updates `std_pool_credit_sub_ticks`, `lns_pool_credit_sub_ticks`, and
    /// `live_dive_credit_sub_ticks` smoothly from committed `Metrics` and `SearchRegime` at epoch
    /// boundaries without altering historical rule accounts.
    pub fn refresh_credits(
        &mut self,
        search_metrics: &metrics::Metrics,
        regime: &regime::SearchRegime,
        heur_policy: &policy::HeurPolicy,
        root_sub_mip_sub_ticks: u64,
        incumbent_pool_len: usize,
        num_workers: usize,
    ) {
        self.incumbent_pool_len = incumbent_pool_len;
        if heur_policy.enabled.is_off() || regime.is_gap_closed() {
            self.std_pool_credit_sub_ticks = 0;
            self.lns_pool_credit_sub_ticks = 0;
            self.live_dive_credit_sub_ticks = 0;
            return;
        }

        let node_lp_sub = search_metrics.phase_sub_ticks(metrics::Phase::NodeLp);
        let root_lp_sub = search_metrics.phase_sub_ticks(metrics::Phase::RootLp);
        let tree_heur_sub = search_metrics.phase_sub_ticks(metrics::Phase::TreeHeuristics);
        let periodic_tree_heur_sub = tree_heur_sub.saturating_sub(self.live_dive_work_sub_ticks);
        let tree_sub_mip_sub = search_metrics
            .phase_sub_ticks(metrics::Phase::SubMip)
            .saturating_sub(root_sub_mip_sub_ticks);

        let w = regime.steering();
        let root_weight = 0.25 + 0.25 * w.normalized_gap;
        let lp_ref = node_lp_sub.saturating_add(scale_sub_ticks(root_lp_sub, root_weight));

        let urgency_blend =
            (0.40 * w.normalized_gap + 0.30 * w.primal_urgency + 0.30 * w.primal_weight)
                .clamp(0.0, 1.0);
        let std_share = self.config.std_lp_share_min
            + (self.config.std_lp_share_max - self.config.std_lp_share_min) * urgency_blend;
        let lns_share = self.config.lns_lp_share_min
            + (self.config.lns_lp_share_max - self.config.lns_lp_share_min) * urgency_blend;

        let std_init = scale_sub_ticks(
            self.config.std_initial_credit_sub_ticks,
            0.35 + 0.65 * w.normalized_gap,
        );
        let lns_init = scale_sub_ticks(
            self.config.lns_initial_credit_sub_ticks,
            0.50 + 0.50 * w.normalized_gap,
        );

        let std_pool_cap = std_init.saturating_add(scale_sub_ticks(lp_ref, std_share));
        let lns_pool_cap = lns_init.saturating_add(scale_sub_ticks(lp_ref, lns_share));
        self.std_pool_credit_sub_ticks = std_pool_cap.saturating_sub(periodic_tree_heur_sub);
        self.lns_pool_credit_sub_ticks = lns_pool_cap.saturating_sub(tree_sub_mip_sub);

        let live_share = self.config.live_dive_lp_share
            * (0.40 + 0.50 * w.primal_urgency + 0.35 * w.primal_weight);
        let live_cap = self
            .config
            .live_dive_min_sub_ticks
            .saturating_add(scale_sub_ticks(node_lp_sub, live_share));
        let workers = u64::try_from(num_workers.max(1)).unwrap_or(1);
        self.live_dive_credit_sub_ticks = (live_cap.saturating_sub(self.live_dive_work_sub_ticks)
            / workers)
            .min(self.config.live_dive_max_sub_ticks.saturating_mul(2));
        self.last_live_dive_lp_sub_ticks = node_lp_sub;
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
        let ceiling = self.config.live_dive_max_sub_ticks.saturating_mul(2);
        if work_spent_sub_ticks <= grant.budget_sub_ticks {
            let refund = grant.budget_sub_ticks.saturating_sub(work_spent_sub_ticks);
            self.live_dive_credit_sub_ticks = self
                .live_dive_credit_sub_ticks
                .saturating_add(refund)
                .min(ceiling);
        } else {
            let overrun = work_spent_sub_ticks.saturating_sub(grant.budget_sub_ticks);
            self.live_dive_credit_sub_ticks =
                self.live_dive_credit_sub_ticks.saturating_sub(overrun);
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
                            self.std_pool_credit_sub_ticks = self
                                .std_pool_credit_sub_ticks
                                .saturating_sub(event.work_spent_sub_ticks);
                        }
                        heur::LnsClass::Lns => {
                            self.lns_pool_credit_sub_ticks = self
                                .lns_pool_credit_sub_ticks
                                .saturating_sub(event.work_spent_sub_ticks);
                        }
                    }
                    if matches!(r, heur::RuleFamily::Dive(_)) {
                        apply_event_to_account(
                            &mut self.dive_family_account,
                            true,
                            event,
                            self.config.roi_ema_alpha,
                        );
                    }
                }
                if let Some(acc) = self.accounts.get_mut(r.index()) {
                    apply_event_to_account(acc, is_tree, event, self.config.roi_ema_alpha);
                }
            }
            RuleLane::LiveDive(arm) => {
                if let Some(acc) = self.live_dive_accounts.get_mut(arm.index()) {
                    apply_event_to_account(acc, false, event, self.config.roi_ema_alpha);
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
    pub fn live_dive_account(&self, arm: DiveArm) -> RuleAccount {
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
        self.std_pool_credit_sub_ticks
    }

    /// Remaining LNS-class credit pool in sub-ticks.
    #[must_use]
    pub const fn lns_pool_credit_sub_ticks(&self) -> u64 {
        self.lns_pool_credit_sub_ticks
    }

    /// Remaining live-node warm-basis dive credit in sub-ticks.
    #[must_use]
    pub const fn live_dive_credit_sub_ticks(&self) -> u64 {
        self.live_dive_credit_sub_ticks
    }

    /// Mean deterministic work per tree call of `rule`'s family (`0` before its first tree call).
    /// Periodic dive arms pool across all eight arms so diving history shares effort feedback.
    #[must_use]
    pub fn tree_family_average_work_sub_ticks(&self, rule: heur::RuleFamily) -> u64 {
        match rule {
            heur::RuleFamily::Dive(_) => {
                let (work, calls) = DiveArm::ALL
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

    /// Orders `rules` by hits plus a Laplace prior per unit of expected useful work (`LnsCostPrior`),
    /// breaking ties canonically by [`heur::RuleFamily::index`].
    pub fn rank_lns_rules(&self, rules: &mut [heur::RuleFamily], prior: LnsCostPrior) {
        let key = |rule: heur::RuleFamily| {
            let acc = self.account(rule);
            let useful = self.lns_useful_cost_sub_ticks(rule, prior).max(1);
            let num = (acc.successes as f64) + 0.5;
            let den = ((acc.calls as f64) + 1.0) * (useful as f64);
            num / den
        };
        rules.sort_by(|&a, &b| {
            key(b)
                .total_cmp(&key(a))
                .then_with(|| a.index().cmp(&b.index()))
        });
    }

    /// Selects the highest-scoring enabled [`DiveArm`] using [`HeurScheduler`]'s unified
    /// ROI EMA, Laplace prior, `0.20 / sqrt(calls + 1)` exploration bonus, and exponential miss
    /// backoff with canonical `arm.index()` tie-breaking.
    #[must_use]
    pub fn select_dive_arm(&self, live: bool, enabled_mask: u8) -> Option<DiveArm> {
        let mut best: Option<(f64, DiveArm)> = None;
        for arm in DiveArm::ALL {
            let idx = arm.index();
            if (enabled_mask & (1_u8 << idx)) == 0 {
                continue;
            }
            let acc = if live {
                self.live_dive_account(arm)
            } else {
                self.account(heur::RuleFamily::Dive(arm))
            };
            let score = self.score_dive_arm_account(acc);
            if best.is_none_or(|(bs, ba)| {
                score.total_cmp(&bs).is_gt() || (score.total_cmp(&bs).is_eq() && idx < ba.index())
            }) {
                best = Some((score, arm));
            }
        }
        best.map(|(_, arm)| arm)
    }

    /// Ranks all eight [`DiveArm`]s deterministically, placing the top-scoring arm first.
    #[must_use]
    pub fn rank_dive_arms(&self, live: bool) -> [DiveArm; 8] {
        let mut out = DiveArm::ALL;
        let score_of = |arm: DiveArm| {
            let acc = if live {
                self.live_dive_account(arm)
            } else {
                self.account(heur::RuleFamily::Dive(arm))
            };
            self.score_dive_arm_account(acc)
        };
        out.sort_by(|&a, &b| {
            score_of(b)
                .total_cmp(&score_of(a))
                .then_with(|| a.index().cmp(&b.index()))
        });
        out
    }

    fn score_dive_arm_account(&self, acc: RuleAccount) -> f64 {
        let avg_sub = acc
            .work_spent_sub_ticks
            .checked_div(acc.calls)
            .unwrap_or(1)
            .max(1);
        let avg_wu = clock::DetClock::sub_ticks_to_work_units(avg_sub).max(1) as f64;
        let cost_norm = 1.0 / (1.0 + 0.05 * avg_wu.log2().max(1.0));
        let laplace_rate =
            ((acc.successes.saturating_add(1)) as f64) / ((acc.calls.saturating_add(2)) as f64);
        let explore_bonus = DEFAULT_EXPLORATION_COEFF / ((acc.calls as f64) + 1.0).sqrt();
        let shift = i32::try_from(
            acc.consecutive_misses
                .min(self.config.max_miss_backoff_shift),
        )
        .unwrap_or(5);
        let backoff = 0.5_f64.powi(shift);
        ((0.65 * acc.ema_roi + 0.35 * laplace_rate + explore_bonus) * cost_norm * backoff).max(0.0)
    }

    fn tree_cooldown_account(&self, rule: heur::RuleFamily) -> RuleAccount {
        match rule {
            heur::RuleFamily::Dive(_) => self.dive_family_account,
            _ => self.account(rule),
        }
    }

    fn base_cooldown_sub_ticks(
        rule: heur::RuleFamily,
        expected_cost_sub_ticks: u64,
        submip: &policy::SubMipPolicy,
    ) -> u64 {
        match rule.lns_class() {
            heur::LnsClass::Lns => capped_lns_useful(expected_cost_sub_ticks, submip).max(1),
            heur::LnsClass::Standard => expected_cost_sub_ticks
                .max(1)
                .saturating_mul(DEFAULT_STD_COOLDOWN_MULT),
        }
    }

    /// Returns the continuous cost-proportional tree LP-axis cooldown interval for `rule`.
    #[must_use]
    pub fn tree_rule_cooldown_sub_ticks(
        &self,
        rule: heur::RuleFamily,
        expected_cost_sub_ticks: u64,
        submip: &policy::SubMipPolicy,
    ) -> u64 {
        let acc = self.tree_cooldown_account(rule);
        let base = Self::base_cooldown_sub_ticks(rule, expected_cost_sub_ticks, submip);
        let max_shift = match rule.lns_class() {
            heur::LnsClass::Standard => self.config.max_miss_backoff_shift,
            heur::LnsClass::Lns => self.config.max_lns_backoff_shift,
        };
        let shift = acc
            .consecutive_misses
            .min(max_shift)
            .min(MAX_COOLDOWN_SHIFT);
        base.checked_shl(shift).unwrap_or(u64::MAX)
    }

    /// Returns `true` when tree LP-axis work `lp_axis_sub_ticks` has advanced past `rule`'s
    /// cost-proportional exponential cooldown since its last attempt (or `base_interval / 4` on
    /// its first attempt).
    #[must_use]
    pub fn is_tree_rule_due(
        &self,
        rule: heur::RuleFamily,
        lp_axis_sub_ticks: u64,
        expected_cost_sub_ticks: u64,
        submip: &policy::SubMipPolicy,
    ) -> bool {
        let acc = self.tree_cooldown_account(rule);
        let base = Self::base_cooldown_sub_ticks(rule, expected_cost_sub_ticks, submip);
        if acc.tree_calls == 0 && acc.calls == 0 && acc.last_lp_axis_sub_ticks == 0 {
            return lp_axis_sub_ticks >= base / 4;
        }
        let cooldown_sub = self.tree_rule_cooldown_sub_ticks(rule, expected_cost_sub_ticks, submip);
        lp_axis_sub_ticks.saturating_sub(acc.last_lp_axis_sub_ticks) >= cooldown_sub
    }

    /// Computes the deterministic, cost-normalized, regime-weighted ROI score for `rule`.
    #[must_use]
    pub fn score_rule(
        &self,
        rule: heur::RuleFamily,
        regime: &regime::SearchRegime,
        ctx: RuleScoreContext,
    ) -> f64 {
        let acc = self.account(rule);
        self.score_account_for_rule(acc, rule, regime, ctx)
    }

    fn score_account_for_rule(
        &self,
        acc: RuleAccount,
        rule: heur::RuleFamily,
        regime: &regime::SearchRegime,
        ctx: RuleScoreContext,
    ) -> f64 {
        let w = regime.steering();
        let elig = RuleEligibility::of(rule);

        let role_weight = match elig {
            RuleEligibility::Constructive => {
                let fast_prior = if acc.calls == 0
                    && matches!(
                        rule,
                        heur::RuleFamily::DepGraph
                            | heur::RuleFamily::RapidClique
                            | heur::RuleFamily::IntervalSweep
                            | heur::RuleFamily::SetCover
                    ) {
                    0.85
                } else {
                    1.0
                };
                fast_prior * (0.52 + 0.42 * w.primal_urgency + 0.28 * w.primal_weight)
            }
            RuleEligibility::Discovery => {
                let gap_decay = if regime.incumbent_state().is_absent() {
                    1.0
                } else {
                    (-self.config.gap_decay_rate * (1.0 - w.normalized_gap)).exp()
                };
                let pre_inc_rens_scale =
                    if rule == heur::RuleFamily::Rens && regime.incumbent_state().is_absent() {
                        0.75
                    } else {
                        1.0
                    };
                (0.52 + 0.44 * w.primal_urgency + 0.28 * w.primal_weight)
                    * gap_decay
                    * pre_inc_rens_scale
            }
            RuleEligibility::Improvement => {
                if regime.incumbent_state().is_absent() {
                    return 0.0;
                }
                let aggr_norm = w.aggressiveness.clamp(0.25, 1.5);
                0.50 + 0.45 * w.normalized_gap
                    + 0.25 * aggr_norm * w.dual_urgency
                    + 0.15 * w.dual_weight
            }
            RuleEligibility::PostSearchOnly => return 0.0,
        };

        let explore_bonus = DEFAULT_EXPLORATION_COEFF / ((acc.calls as f64) + 1.0).sqrt();
        let laplace_rate =
            ((acc.successes.saturating_add(1)) as f64) / ((acc.calls.saturating_add(2)) as f64);
        let cost_wu = clock::DetClock::sub_ticks_to_work_units(ctx.expected_cost_sub_ticks.max(1))
            .max(1) as f64;
        let cost_norm = 1.0 / (1.0 + 0.05 * cost_wu.log2().max(1.0));
        let base_roi = (0.65 * acc.ema_roi + 0.35 * laplace_rate + explore_bonus) * cost_norm;

        let max_shift = match rule.lns_class() {
            heur::LnsClass::Standard => self.config.max_miss_backoff_shift,
            heur::LnsClass::Lns => self.config.max_lns_backoff_shift,
        };
        let shift = i32::try_from(acc.consecutive_misses.min(max_shift)).unwrap_or(5);
        let backoff = 0.5_f64.powi(shift);

        let idle_lp = ctx
            .lp_axis_sub_ticks
            .saturating_sub(acc.last_lp_axis_sub_ticks);
        let freshness = if ctx.cooldown_sub_ticks > 0 {
            1.0 + 0.35 * ((idle_lp as f64) / (ctx.cooldown_sub_ticks as f64)).min(6.0)
        } else {
            1.0
        };

        (base_roi * role_weight * backoff * freshness).max(0.0)
    }

    /// Selects the highest-ranked due and affordable tree heuristic rule without head-of-line
    /// blocking of cheap `Standard` rules, unifying all 8 periodic `Dive` arms.
    #[must_use]
    pub fn select_best_tree_rule(&self, req: &TreeSelectionRequest<'_>) -> Option<PlannedTreeRule> {
        if req.heur_policy.enabled.is_off() || req.regime.is_gap_closed() {
            return None;
        }
        let incumbent_state = req.regime.incumbent_state();
        let effective_pool_len = self.incumbent_pool_len.max(req.incumbent_pool_len);

        let mut best_lns: Option<PlannedTreeRule> = None;
        let mut best_std: Option<PlannedTreeRule> = None;

        for candidate_rule in heur::RuleFamily::ALL {
            let (rule, score_acc) = match candidate_rule {
                // Collapse all 8 periodic Dive arms into one unified-selector entry.
                heur::RuleFamily::Dive(DiveArm::Fractional) => {
                    let Some(arm) = self.select_dive_arm(false, u8::MAX) else {
                        continue;
                    };
                    let chosen = heur::RuleFamily::Dive(arm);
                    let mut acc = self.account(chosen);
                    if self.dive_family_account.tree_calls > 0 {
                        acc.consecutive_misses = self.dive_family_account.consecutive_misses;
                        acc.last_lp_axis_sub_ticks =
                            self.dive_family_account.last_lp_axis_sub_ticks;
                    }
                    (chosen, acc)
                }
                heur::RuleFamily::Dive(_) => continue,
                other => (other, self.account(other)),
            };
            let lns_class = rule.lns_class();
            if req.class_filter.is_some_and(|filter| lns_class != filter) {
                continue;
            }
            if !is_rule_policy_enabled(rule, req.heur_policy) {
                continue;
            }
            if !RuleEligibility::of(rule).is_eligible(incumbent_state) {
                continue;
            }
            if rule == heur::RuleFamily::Crossover && effective_pool_len < 2 {
                continue;
            }
            if rule == heur::RuleFamily::Rens
                && req.frac_snapshot_freshness != SnapshotFreshness::Fresh
            {
                continue;
            }

            let expected_cost_sub_ticks = match lns_class {
                heur::LnsClass::Lns => req.cost_model.lns_need_sub_ticks(rule).max(1),
                heur::LnsClass::Standard => req.cost_model.min_useful_sub_ticks(rule).max(1),
            };
            let due_lp_sub = tree_lp_axis_sub_ticks(
                lns_class == heur::LnsClass::Lns,
                req.node_lp_sub_ticks,
                req.root_lp_sub_ticks,
            );
            if !self.is_tree_rule_due(
                rule,
                due_lp_sub,
                expected_cost_sub_ticks,
                &req.heur_policy.submip,
            ) {
                continue;
            }

            let cap_sub_ticks = match lns_class {
                heur::LnsClass::Lns => {
                    let rem = self.lns_pool_credit_sub_ticks;
                    if rem < expected_cost_sub_ticks {
                        continue;
                    }
                    rem
                }
                heur::LnsClass::Standard => {
                    let rem = self.std_pool_credit_sub_ticks;
                    if rem < expected_cost_sub_ticks {
                        continue;
                    }
                    rem
                }
            };

            let base_cooldown = Self::base_cooldown_sub_ticks(
                rule,
                expected_cost_sub_ticks,
                &req.heur_policy.submip,
            );
            let score = self.score_account_for_rule(
                score_acc,
                rule,
                req.regime,
                RuleScoreContext {
                    lp_axis_sub_ticks: due_lp_sub,
                    cooldown_sub_ticks: base_cooldown,
                    expected_cost_sub_ticks,
                },
            );
            let planned = PlannedTreeRule {
                rule,
                cap_sub_ticks,
                score,
            };
            let wins_over = |cur: &PlannedTreeRule| {
                planned.score.total_cmp(&cur.score) == Ordering::Greater
                    || (planned.score.total_cmp(&cur.score) == Ordering::Equal
                        && planned.rule.index() < cur.rule.index())
            };
            match lns_class {
                heur::LnsClass::Standard => {
                    if best_std.as_ref().is_none_or(wins_over) {
                        best_std = Some(planned);
                    }
                }
                heur::LnsClass::Lns => {
                    if best_lns.as_ref().is_none_or(wins_over) {
                        best_lns = Some(planned);
                    }
                }
            }
        }

        match (best_lns, best_std) {
            (Some(lns), Some(std)) => {
                if std.score.total_cmp(&lns.score) == Ordering::Greater
                    || (std.score.total_cmp(&lns.score) == Ordering::Equal
                        && std.rule.index() < lns.rule.index())
                {
                    Some(std)
                } else {
                    Some(lns)
                }
            }
            (lns, None) => lns,
            (None, std) => std,
        }
    }

    /// Evaluates whether live-node warm-basis diving is credit-funded at the current node.
    #[must_use]
    pub fn grant_live_dive_credit(
        &mut self,
        node_lp_sub_ticks: u64,
        regime: &regime::SearchRegime,
        heur_policy: &policy::HeurPolicy,
    ) -> Option<LiveDiveGrant> {
        if heur_policy.enabled.is_off()
            || regime.is_gap_closed()
            || node_lp_sub_ticks
                < clock::DetClock::work_units_to_sub_ticks(DEFAULT_LIVE_DIVE_WARMUP_NODE_LP_WU)
        {
            return None;
        }
        let w = regime.steering();
        let lp_delta = node_lp_sub_ticks.saturating_sub(self.last_live_dive_lp_sub_ticks);
        if lp_delta > 0 {
            let live_share = self.config.live_dive_lp_share
                * (0.40 + 0.50 * w.primal_urgency + 0.35 * w.primal_weight);
            self.live_dive_credit_sub_ticks = self
                .live_dive_credit_sub_ticks
                .saturating_add(scale_sub_ticks(lp_delta, live_share))
                .min(self.config.live_dive_max_sub_ticks.saturating_mul(2));
            self.last_live_dive_lp_sub_ticks = node_lp_sub_ticks;
        }

        let arm = self.select_dive_arm(true, u8::MAX)?;
        let miss_shift = self.live_dive_account(arm).consecutive_misses.min(4);
        let min_cost = self
            .config
            .live_dive_min_sub_ticks
            .checked_shl(miss_shift)
            .unwrap_or(self.config.live_dive_max_sub_ticks)
            .min(self.config.live_dive_max_sub_ticks);
        if self.live_dive_credit_sub_ticks < min_cost {
            return None;
        }
        let desired = scale_sub_ticks(
            self.live_dive_credit_sub_ticks,
            (0.40 + 0.40 * w.primal_urgency).clamp(0.25, 0.85),
        )
        .clamp(min_cost, self.config.live_dive_max_sub_ticks);
        let budget = desired.min(self.live_dive_credit_sub_ticks);
        self.live_dive_credit_sub_ticks = self.live_dive_credit_sub_ticks.saturating_sub(budget);
        Some(LiveDiveGrant {
            arm,
            budget_sub_ticks: budget,
        })
    }
}

fn apply_event_to_account(
    acc: &mut RuleAccount,
    is_tree: bool,
    event: RuleOutcomeEvent,
    roi_ema_alpha: f64,
) {
    acc.calls = acc.calls.saturating_add(1);
    acc.work_spent_sub_ticks = acc
        .work_spent_sub_ticks
        .saturating_add(event.work_spent_sub_ticks);
    if is_tree {
        acc.tree_calls = acc.tree_calls.saturating_add(1);
        acc.tree_work_spent_sub_ticks = acc
            .tree_work_spent_sub_ticks
            .saturating_add(event.work_spent_sub_ticks);
        acc.last_lp_axis_sub_ticks = acc.last_lp_axis_sub_ticks.max(event.lp_axis_sub_ticks);
    }

    let inst_roi = match event.outcome {
        IncumbentOutcome::FoundIncumbent => {
            acc.successes = acc.successes.saturating_add(1);
            acc.consecutive_misses = 0;
            let work_wu =
                clock::DetClock::sub_ticks_to_work_units(event.work_spent_sub_ticks).max(1) as f64;
            ((1.0 + 2.0 * event.gap_closed_frac.clamp(0.0, 1.0))
                / (1.0 + 0.15 * work_wu.log2().max(1.0)))
            .clamp(0.25, 4.0)
        }
        IncumbentOutcome::NoImprovement => {
            acc.consecutive_misses = acc.consecutive_misses.saturating_add(1);
            0.0
        }
    };
    let alpha = roi_ema_alpha.clamp(0.01, 1.0);
    acc.ema_roi = (1.0 - alpha) * acc.ema_roi + alpha * inst_roi;
}

const fn is_rule_policy_enabled(rule: heur::RuleFamily, heur_policy: &policy::HeurPolicy) -> bool {
    let sub = &heur_policy.submip;
    match rule {
        heur::RuleFamily::FeasibilityPump => {
            heur_policy.dive_and_pump.feasibility_pump_enabled.is_on()
        }
        heur::RuleFamily::Rens => sub.enabled.is_on() && sub.rens_enabled.is_on(),
        heur::RuleFamily::Rins => sub.enabled.is_on() && sub.rins_enabled.is_on(),
        heur::RuleFamily::Crossover => sub.enabled.is_on() && sub.crossover_enabled.is_on(),
        heur::RuleFamily::Dins => sub.enabled.is_on() && sub.dins_enabled.is_on(),
        heur::RuleFamily::LocalBranching | heur::RuleFamily::Proximity => {
            sub.enabled.is_on() && sub.local_branching_enabled.is_on()
        }
        heur::RuleFamily::Polish => false,
        _ => true,
    }
}

fn scale_sub_ticks(sub_ticks: u64, factor: f64) -> u64 {
    if sub_ticks == 0 || !factor.is_finite() || factor <= 0.0 {
        return 0;
    }
    ((sub_ticks as f64) * factor)
        .round()
        .clamp(0.0, u64::MAX as f64) as u64
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_exact::number;
    use milp_model::kernel::{metrics, regime};
    use milp_model::policy;

    use crate::heur::{self, scheduler, submip};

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
        assert!(g1.budget_sub_ticks >= cfg.live_dive_min_sub_ticks);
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
