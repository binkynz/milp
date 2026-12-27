//! Deterministic scoring, cooldown scheduling, dive-arm selection, and tree dispatch.

use milp_core::{clock, pacing, util};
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
    /// ROI EMA, Laplace prior, `0.20 / sqrt(calls + 1)` exploration bonus, and Laplace-smoothed ROI
    /// scaling with canonical `arm.index()` tie-breaking.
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
        let roi_scale = pacing::roi_factor(acc.successes, acc.calls) / 5.0;
        ((0.65 * acc.ema_roi + 0.35 * laplace_rate + explore_bonus) * cost_norm * roi_scale)
            .max(0.0)
    }

    /// Returns the anti-fragmentation cost threshold (`2 * w_spent / n` when `n > 0`, else
    /// `expected_cost_sub_ticks`) used by the unified [`pacing::RuleAllowance`] gate.
    ///
    /// Test-only helper: passes `min_useful_floor_sub_ticks: 0`; the real LNS tree gate in
    /// [`super::HeurScheduler::tree_rule_allowance`] floors `min_useful` at `prior_cost_sub_ticks`.
    #[must_use]
    pub fn tree_rule_cooldown_sub_ticks(
        &self,
        rule: heur::RuleFamily,
        expected_cost_sub_ticks: u64,
        submip: &policy::SubMipPolicy,
    ) -> u64 {
        let prior = match rule.lns_class() {
            heur::LnsClass::Lns => {
                account::capped_lns_useful(expected_cost_sub_ticks, submip).max(1)
            }
            heur::LnsClass::Standard => expected_cost_sub_ticks.max(1),
        };
        let acc = self.tree_account(rule);
        pacing::RuleAllowance::compute(pacing::RuleAllowanceInput {
            root_credit_sub_ticks: 0,
            cum_lp_work_sub_ticks: 0,
            nodes_processed: self.credits.nodes_processed,
            successes: acc.tree_successes,
            calls: acc.tree_calls,
            spent_sub_ticks: acc.tree_work_spent_sub_ticks,
            prior_cost_sub_ticks: prior,
            relative_gap: None,
            gap_closed: false,
            min_useful_floor_sub_ticks: 0,
            per_call_cap_sub_ticks: (rule.lns_class() == heur::LnsClass::Lns)
                .then(|| submip.submip_work_cap.sub_ticks()),
            floor_min_useful: true,
        })
        .min_useful_sub_ticks
    }

    /// Returns `true` when `rule` passes the unified [`pacing::RuleAllowance`] gate at
    /// `lp_axis_sub_ticks` (open-gap exploration multiplier `2.0`).
    #[must_use]
    pub fn is_tree_rule_due(
        &self,
        rule: heur::RuleFamily,
        lp_axis_sub_ticks: u64,
        expected_cost_sub_ticks: u64,
        submip: &policy::SubMipPolicy,
    ) -> bool {
        let prior = match rule.lns_class() {
            heur::LnsClass::Lns => {
                account::capped_lns_useful(expected_cost_sub_ticks, submip).max(1)
            }
            heur::LnsClass::Standard => expected_cost_sub_ticks.max(1),
        };
        let allowance = self.tree_rule_allowance(
            rule,
            lp_axis_sub_ticks,
            0,
            self.credits.nodes_processed,
            &regime::SearchRegime::default(),
            prior,
            submip,
        );
        allowance.can_launch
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

        let roi_scale = pacing::roi_factor(acc.successes, acc.calls) / 5.0;

        let idle_lp = ctx
            .lp_axis_sub_ticks
            .saturating_sub(acc.last_lp_axis_sub_ticks);
        let freshness = if ctx.cooldown_sub_ticks > 0 {
            1.0 + 0.35 * ((idle_lp as f64) / (ctx.cooldown_sub_ticks as f64)).min(6.0)
        } else {
            1.0
        };

        (base_roi * role_weight * roi_scale * freshness).max(0.0)
    }

    /// Selects the highest-ranked due tree heuristic rule across eligible candidates, unifying
    /// all 8 periodic `Dive` arms.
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

    /// Scores `rule` if it passes the unified [`pacing::RuleAllowance`] gate.
    fn plan_tree_rule(
        &self,
        rule: heur::RuleFamily,
        acc: account::RuleAccount,
        req: &account::TreeSelectionRequest<'_>,
    ) -> Option<account::PlannedTreeRule> {
        let is_lns = rule.lns_class() == heur::LnsClass::Lns;
        let prior_cost_sub_ticks = if is_lns {
            req.cost_model.lns_need_sub_ticks(rule)
        } else {
            req.cost_model.min_useful_sub_ticks(rule)
        };
        let allowance = self.tree_rule_allowance(
            rule,
            req.node_lp_sub_ticks,
            req.root_lp_sub_ticks,
            self.credits.nodes_processed,
            req.regime,
            prior_cost_sub_ticks.max(1),
            &req.heur_policy.submip,
        );
        if !allowance.can_launch || allowance.call_slice_sub_ticks == 0 {
            return None;
        }
        let lp_axis_sub_ticks =
            account::tree_lp_axis_sub_ticks(is_lns, req.node_lp_sub_ticks, req.root_lp_sub_ticks);
        let expected_cost_sub_ticks = allowance.min_useful_sub_ticks.max(1);
        let score = self.score_account_for_rule(
            acc,
            rule,
            req.regime,
            account::RuleScoreContext {
                lp_axis_sub_ticks,
                cooldown_sub_ticks: expected_cost_sub_ticks,
                expected_cost_sub_ticks,
            },
        );

        Some(account::PlannedTreeRule {
            rule,
            cap_sub_ticks: allowance.call_slice_sub_ticks,
            min_useful_sub_ticks: allowance.min_useful_sub_ticks,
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
        let (live_succ, live_calls) = self
            .live_dive_accounts
            .iter()
            .fold((0_u64, 0_u64), |(s, c), acc| {
                (s.saturating_add(acc.successes), c.saturating_add(acc.calls))
            });
        let lp_delta = node_lp_sub_ticks.saturating_sub(self.credits.last_live_dive_lp_sub_ticks);
        if lp_delta > 0 {
            let live_roi = pacing::roi_factor(live_succ, live_calls);
            let reg_mult = pacing::regime_multiplier(regime.relative_gap(), false);
            let delta_credit = account::scale_sub_ticks(
                lp_delta,
                self.config.live_dive.lp_share * reg_mult * (live_roi / 5.0),
            );
            self.credits.live_dive_sub_ticks = self
                .credits
                .live_dive_sub_ticks
                .saturating_add(delta_credit)
                .min(self.config.live_dive.max_sub_ticks.saturating_mul(2));
            self.credits.last_live_dive_lp_sub_ticks = node_lp_sub_ticks;
        }

        let arm = self.select_dive_arm(true, u8::MAX)?;
        let arm_acc = self.live_dive_account(arm);
        let allowance = pacing::RuleAllowance::compute(pacing::RuleAllowanceInput {
            root_credit_sub_ticks: self.config.live_dive.min_sub_ticks,
            cum_lp_work_sub_ticks: node_lp_sub_ticks,
            nodes_processed: self.credits.nodes_processed,
            successes: arm_acc.successes,
            calls: arm_acc.calls,
            spent_sub_ticks: arm_acc.work_spent_sub_ticks,
            prior_cost_sub_ticks: self.config.live_dive.min_sub_ticks,
            relative_gap: regime.relative_gap(),
            gap_closed: false,
            min_useful_floor_sub_ticks: 0,
            per_call_cap_sub_ticks: Some(self.config.live_dive.max_sub_ticks),
            floor_min_useful: true,
        });
        let min_cost = allowance.min_useful_sub_ticks.clamp(
            self.config.live_dive.min_sub_ticks,
            self.config.live_dive.max_sub_ticks,
        );
        if self.credits.live_dive_sub_ticks < min_cost {
            return None;
        }
        let desired = allowance
            .call_slice_sub_ticks
            .max(min_cost)
            .min(self.config.live_dive.max_sub_ticks);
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
