//! Deterministic scoring, cooldown scheduling, dive-arm selection, and tree dispatch.

use milp_core::{clock, util};
use milp_model::kernel::dive;
use milp_model::kernel::regime;
use milp_model::policy;

use super::account;
use crate as heur;

impl super::HeurScheduler {
    /// Orders `rules` by hits plus a Laplace prior per unit of expected useful work (`LnsCostPrior`),
    /// breaking ties canonically by [`heur::RuleFamily::index`].
    pub fn rank_lns_rules(&self, rules: &mut [heur::RuleFamily], prior: account::LnsCostPrior) {
        let score_of = |&rule: &heur::RuleFamily| {
            let acc = self.account(rule);
            let useful = self.lns_useful_cost_sub_ticks(rule, prior).max(1);
            let num = (acc.successes as f64) + 0.5;
            let den = ((acc.calls as f64) + 1.0) * (useful as f64);
            num / den
        };
        util::sort_by_score_desc(rules, score_of, |rule| rule.index());
    }

    /// Selects the highest-scoring enabled [`dive::DiveArm`] using [`super::HeurScheduler`]'s unified
    /// ROI EMA, Laplace prior, `0.20 / sqrt(calls + 1)` exploration bonus, and exponential miss
    /// backoff with canonical `arm.index()` tie-breaking.
    #[must_use]
    pub fn select_dive_arm(&self, live: bool, enabled_mask: u8) -> Option<dive::DiveArm> {
        let mut best: Option<(f64, dive::DiveArm)> = None;
        for arm in dive::DiveArm::ALL {
            let idx = arm.index();
            if (enabled_mask & (1_u8 << idx)) == 0
                || !self.is_rule_enabled(heur::RuleFamily::Dive(arm))
            {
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

    /// Ranks all eight [`dive::DiveArm`]s deterministically, placing the top-scoring arm first.
    #[must_use]
    pub fn rank_dive_arms(&self, live: bool) -> [dive::DiveArm; 8] {
        let mut out = dive::DiveArm::ALL;
        let score_of = |&arm: &dive::DiveArm| {
            let acc = if live {
                self.live_dive_account(arm)
            } else {
                self.account(heur::RuleFamily::Dive(arm))
            };
            self.score_dive_arm_account(acc)
        };
        util::sort_by_score_desc(&mut out, score_of, |arm| arm.index());
        out
    }

    fn score_dive_arm_account(&self, acc: account::RuleAccount) -> f64 {
        let avg_sub = acc
            .work_spent_sub_ticks
            .checked_div(acc.calls)
            .unwrap_or(1)
            .max(1);
        let avg_wu = clock::DetClock::sub_ticks_to_work_units(avg_sub).max(1) as f64;
        let cost_norm = 1.0 / (1.0 + 0.05 * avg_wu.log2().max(1.0));
        let laplace_rate =
            ((acc.successes.saturating_add(1)) as f64) / ((acc.calls.saturating_add(2)) as f64);
        let explore_bonus = super::DEFAULT_EXPLORATION_COEFF / ((acc.calls as f64) + 1.0).sqrt();
        let shift = i32::try_from(
            acc.consecutive_misses
                .min(self.config.adaptation.max_miss_backoff_shift),
        )
        .unwrap_or(5);
        let backoff = 0.5_f64.powi(shift);
        ((0.65 * acc.ema_roi + 0.35 * laplace_rate + explore_bonus) * cost_norm * backoff).max(0.0)
    }

    fn tree_cooldown_account(&self, rule: heur::RuleFamily) -> account::RuleAccount {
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
            heur::LnsClass::Lns => {
                account::capped_lns_useful(expected_cost_sub_ticks, submip).max(1)
            }
            heur::LnsClass::Standard => expected_cost_sub_ticks
                .max(1)
                .saturating_mul(super::DEFAULT_STD_COOLDOWN_MULT),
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
            heur::LnsClass::Standard => self.config.adaptation.max_miss_backoff_shift,
            heur::LnsClass::Lns => self.config.adaptation.max_lns_backoff_shift,
        };
        let shift = acc
            .consecutive_misses
            .min(max_shift)
            .min(super::MAX_COOLDOWN_SHIFT);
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
        ctx: account::RuleScoreContext,
    ) -> f64 {
        let acc = self.account(rule);
        self.score_account_for_rule(acc, rule, regime, ctx)
    }

    fn score_account_for_rule(
        &self,
        acc: account::RuleAccount,
        rule: heur::RuleFamily,
        regime: &regime::SearchRegime,
        ctx: account::RuleScoreContext,
    ) -> f64 {
        let w = regime.steering();
        let elig = account::RuleEligibility::of(rule);

        let role_weight = match elig {
            account::RuleEligibility::Constructive => {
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
            account::RuleEligibility::Discovery => {
                let gap_decay = if regime.incumbent_state().is_absent() {
                    1.0
                } else {
                    (-self.config.adaptation.gap_decay_rate * (1.0 - w.normalized_gap)).exp()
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
            account::RuleEligibility::Improvement => {
                if regime.incumbent_state().is_absent() {
                    return 0.0;
                }
                let aggr_norm = w.aggressiveness.clamp(0.25, 1.5);
                0.50 + 0.45 * w.normalized_gap
                    + 0.25 * aggr_norm * w.dual_urgency
                    + 0.15 * w.dual_weight
            }
            account::RuleEligibility::PostSearchOnly => return 0.0,
        };

        let explore_bonus = super::DEFAULT_EXPLORATION_COEFF / ((acc.calls as f64) + 1.0).sqrt();
        let laplace_rate =
            ((acc.successes.saturating_add(1)) as f64) / ((acc.calls.saturating_add(2)) as f64);
        let cost_wu = clock::DetClock::sub_ticks_to_work_units(ctx.expected_cost_sub_ticks.max(1))
            .max(1) as f64;
        let cost_norm = 1.0 / (1.0 + 0.05 * cost_wu.log2().max(1.0));
        let base_roi = (0.65 * acc.ema_roi + 0.35 * laplace_rate + explore_bonus) * cost_norm;

        let max_shift = match rule.lns_class() {
            heur::LnsClass::Standard => self.config.adaptation.max_miss_backoff_shift,
            heur::LnsClass::Lns => self.config.adaptation.max_lns_backoff_shift,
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
    pub fn select_best_tree_rule(
        &self,
        req: &account::TreeSelectionRequest<'_>,
    ) -> Option<account::PlannedTreeRule> {
        if req.heur_policy.enabled.is_off() || req.regime.is_gap_closed() {
            return None;
        }

        heur::RuleFamily::ALL
            .into_iter()
            .filter_map(|family| self.tree_entry(family))
            .filter(|&(rule, _)| self.admits_tree_rule(rule, req))
            .filter_map(|(rule, acc)| self.plan_tree_rule(rule, acc, req))
            .reduce(|best, planned| {
                if planned.outranks(&best) {
                    planned
                } else {
                    best
                }
            })
    }

    /// The rule and account that stand for `family` in the tree selection. All periodic dive arms
    /// share one entry, the arm that is up next.
    fn tree_entry(
        &self,
        family: heur::RuleFamily,
    ) -> Option<(heur::RuleFamily, account::RuleAccount)> {
        match family {
            heur::RuleFamily::Dive(dive::DiveArm::Fractional) => {
                let rule = heur::RuleFamily::Dive(self.select_dive_arm(false, u8::MAX)?);
                let mut acc = self.account(rule);
                if self.dive_family_account.tree_calls > 0 {
                    acc.consecutive_misses = self.dive_family_account.consecutive_misses;
                    acc.last_lp_axis_sub_ticks = self.dive_family_account.last_lp_axis_sub_ticks;
                }
                Some((rule, acc))
            }
            heur::RuleFamily::Dive(_) => None,
            other => Some((other, self.account(other))),
        }
    }

    /// Whether `rule` is asked for, enabled, and has its inputs.
    fn admits_tree_rule(
        &self,
        rule: heur::RuleFamily,
        req: &account::TreeSelectionRequest<'_>,
    ) -> bool {
        let has_inputs = match rule {
            heur::RuleFamily::Crossover => self.incumbent_pool_len.max(req.incumbent_pool_len) >= 2,
            heur::RuleFamily::Rens => {
                req.frac_snapshot_freshness == account::SnapshotFreshness::Fresh
            }
            _ => true,
        };

        has_inputs
            && req
                .class_filter
                .is_none_or(|filter| rule.lns_class() == filter)
            && account::is_rule_policy_enabled(rule, req.heur_policy)
            && self.is_rule_enabled(rule)
            && account::RuleEligibility::of(rule).is_eligible(req.regime.incumbent_state())
    }

    /// Scores `rule` if it is due and its class has the credit for one useful call.
    fn plan_tree_rule(
        &self,
        rule: heur::RuleFamily,
        acc: account::RuleAccount,
        req: &account::TreeSelectionRequest<'_>,
    ) -> Option<account::PlannedTreeRule> {
        let is_lns = rule.lns_class() == heur::LnsClass::Lns;
        let (need, cap_sub_ticks) = if is_lns {
            let need = req.cost_model.lns_need_sub_ticks(rule);
            (need, self.credits.lns_sub_ticks)
        } else {
            let need = req.cost_model.min_useful_sub_ticks(rule);
            (need, self.credits.std_sub_ticks)
        };
        let expected_cost_sub_ticks = need.max(1);
        let submip = &req.heur_policy.submip;
        let lp_axis_sub_ticks =
            account::tree_lp_axis_sub_ticks(is_lns, req.node_lp_sub_ticks, req.root_lp_sub_ticks);
        if !self.is_tree_rule_due(rule, lp_axis_sub_ticks, expected_cost_sub_ticks, submip)
            || cap_sub_ticks < expected_cost_sub_ticks
        {
            return None;
        }
        let score = self.score_account_for_rule(
            acc,
            rule,
            req.regime,
            account::RuleScoreContext {
                lp_axis_sub_ticks,
                cooldown_sub_ticks: Self::base_cooldown_sub_ticks(
                    rule,
                    expected_cost_sub_ticks,
                    submip,
                ),
                expected_cost_sub_ticks,
            },
        );

        Some(account::PlannedTreeRule {
            rule,
            cap_sub_ticks,
            score,
        })
    }

    /// Evaluates whether live-node warm-basis diving is credit-funded at the current node.
    #[must_use]
    pub fn grant_live_dive_credit(
        &mut self,
        node_lp_sub_ticks: u64,
        regime: &regime::SearchRegime,
        heur_policy: &policy::HeurPolicy,
    ) -> Option<account::LiveDiveGrant> {
        if heur_policy.enabled.is_off()
            || regime.is_gap_closed()
            || node_lp_sub_ticks
                < clock::DetClock::work_units_to_sub_ticks(
                    super::DEFAULT_LIVE_DIVE_WARMUP_NODE_LP_WU,
                )
        {
            return None;
        }
        let w = regime.steering();
        let lp_delta = node_lp_sub_ticks.saturating_sub(self.credits.last_live_dive_lp_sub_ticks);
        if lp_delta > 0 {
            let live_share = self.config.live_dive.lp_share
                * (0.40 + 0.50 * w.primal_urgency + 0.35 * w.primal_weight);
            self.credits.live_dive_sub_ticks = self
                .credits
                .live_dive_sub_ticks
                .saturating_add(account::scale_sub_ticks(lp_delta, live_share))
                .min(self.config.live_dive.max_sub_ticks.saturating_mul(2));
            self.credits.last_live_dive_lp_sub_ticks = node_lp_sub_ticks;
        }

        let arm = self.select_dive_arm(true, u8::MAX)?;
        let miss_shift = self.live_dive_account(arm).consecutive_misses.min(4);
        let min_cost = self
            .config
            .live_dive
            .min_sub_ticks
            .checked_shl(miss_shift)
            .unwrap_or(self.config.live_dive.max_sub_ticks)
            .min(self.config.live_dive.max_sub_ticks);
        if self.credits.live_dive_sub_ticks < min_cost {
            return None;
        }
        let desired = account::scale_sub_ticks(
            self.credits.live_dive_sub_ticks,
            (0.40 + 0.40 * w.primal_urgency).clamp(0.25, 0.85),
        )
        .clamp(min_cost, self.config.live_dive.max_sub_ticks);
        let budget = self
            .scale_rule_budget(
                heur::RuleFamily::Dive(arm),
                desired.min(self.credits.live_dive_sub_ticks),
            )
            .min(self.credits.live_dive_sub_ticks);
        if budget == 0 {
            return None;
        }
        self.credits.live_dive_sub_ticks = self.credits.live_dive_sub_ticks.saturating_sub(budget);
        Some(account::LiveDiveGrant {
            arm,
            budget_sub_ticks: budget,
        })
    }
}
