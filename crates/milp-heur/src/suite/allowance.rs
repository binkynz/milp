//! Reference costs of a stage and the work each of its rules is allowed.

use milp_core::{clock, util};
use milp_model::kernel::metrics;
use milp_model::policy;

use crate as heur;
use crate::{adapter, scheduler};

/// Reference costs that hold for the whole stage.
pub(super) struct StageCosts {
    pub(super) node_lp_sub: u64,
    pub(super) root_lp_sub: u64,
    /// Root LP work, or the caller's LP cost hint when that is larger.
    pub(super) eff_root_lp_sub: u64,
    pub(super) lns_prior: scheduler::LnsCostPrior,
}

impl StageCosts {
    pub(super) fn measure(
        req: &super::SuiteStageRequest<'_>,
        lp_cost_hint_sub_ticks: Option<u64>,
        clock: &clock::DetClock,
    ) -> Self {
        let root_lp_sub = req.metrics.phase_sub_ticks(metrics::Phase::RootLp);
        let eff_root_lp_sub = root_lp_sub.max(lp_cost_hint_sub_ticks.unwrap_or(0));
        let model_prior =
            scheduler::LnsCostPrior::for_model(&clock.weights(), req.model, eff_root_lp_sub);
        let lns_prior = if req.stage == heur::ExecutionStage::Tree {
            scheduler::LnsCostPrior::for_tree(
                model_prior.setup_sub_ticks,
                req.model.total_nnz(),
                req.metrics,
            )
        } else {
            model_prior
        };

        Self {
            node_lp_sub: req.metrics.phase_sub_ticks(metrics::Phase::NodeLp),
            root_lp_sub,
            eff_root_lp_sub,
            lns_prior,
        }
    }
}

/// Decision on whether a rule runs next.
pub(super) enum Allowance {
    Run(policy::DetBudget),
    Skip,
    /// The stage budget is used up.
    StageSpent,
}

impl super::HeurSuite {
    /// Work `rule` may spend with `rules_left` rules, itself included, still to come.
    pub(super) fn rule_allowance(
        &self,
        req: &super::SuiteStageRequest<'_>,
        costs: &StageCosts,
        rule: heur::RuleFamily,
        rules_left: u64,
        search_spent: u64,
    ) -> Allowance {
        let is_lns = rule.lns_class() == heur::LnsClass::Lns;
        // One useful call within the per-call cap (`0` when disabled or zero-capped).
        let lns_need = if is_lns {
            let useful = self
                .scheduler
                .lns_useful_cost_sub_ticks(rule, costs.lns_prior);
            let need = scheduler::capped_lns_useful(useful, &self.heur_policy.submip);
            if need == 0 {
                return Allowance::Skip;
            }
            Some(need)
        } else {
            None
        };
        // Scale root LNS sub-MIP calls continuously from RootLp and one useful call.
        let lns_cap = lns_need
            .filter(|_| req.stage == heur::ExecutionStage::Root)
            .and_then(|need| adapter::context::root_lns_cap_sub_ticks(costs.eff_root_lp_sub, need));

        let base = match req.stage_budget_sub_ticks {
            Some(total) => {
                let left = total.saturating_sub(search_spent);
                if left == 0 {
                    return Allowance::StageSpent;
                }
                match stage_share(req.stage, left, rules_left, lns_need, lns_cap) {
                    Some(share) => share,
                    None => return Allowance::Skip,
                }
            }
            None => self.unbudgeted_allowance(req, costs, rule, lns_need, lns_cap),
        };
        let scaled = self.scheduler.scale_rule_budget(rule, base);
        if scaled == 0 {
            return Allowance::Skip;
        }

        Allowance::Run(policy::DetBudget::from_sub_ticks(scaled))
    }

    /// Allowance without a stage budget: tree rules use the unified [`milp_core::pacing::RuleAllowance`];
    /// other stages use their reference cost scaled smoothly by miss count.
    fn unbudgeted_allowance(
        &self,
        req: &super::SuiteStageRequest<'_>,
        costs: &StageCosts,
        rule: heur::RuleFamily,
        lns_need: Option<u64>,
        lns_cap: Option<u64>,
    ) -> u64 {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let nnz = util::sat_u64(req.model.total_nnz().max(1));
        let base = match req.stage {
            heur::ExecutionStage::Tree => {
                let prior = lns_need.unwrap_or_else(|| wu(16_384).max(nnz));
                let allowance = self.scheduler.tree_rule_allowance(
                    rule,
                    costs.node_lp_sub,
                    costs.root_lp_sub,
                    req.metrics.nodes_processed(),
                    &req.regime,
                    prior,
                    &self.heur_policy.submip,
                );
                return allowance.call_slice_sub_ticks;
            }
            heur::ExecutionStage::PreLp => wu(8_192).max(nnz.saturating_mul(wu(128))),
            heur::ExecutionStage::Root | heur::ExecutionStage::Polish => {
                let lp_sub = costs.eff_root_lp_sub;
                let raw = lp_sub.max(wu(65_536)).max(lns_need.unwrap_or(0));
                let size_cap = (req.stage == heur::ExecutionStage::Root).then(|| {
                    let nnz_sub = nnz.saturating_mul(8_192).max(524_288);
                    lp_sub.saturating_mul(2).max(nnz_sub.saturating_mul(2))
                });
                lns_cap.or(size_cap).map_or(raw, |cap| raw.min(cap))
            }
        };
        let account = self.scheduler.account(rule);
        let adaptation = &self.scheduler.config().adaptation;
        let max_shift = if lns_need.is_some() {
            adaptation.max_lns_backoff_shift
        } else {
            adaptation.max_miss_backoff_shift
        };
        let shift = account.consecutive_misses.min(max_shift);
        let shifted = (base >> shift).max(u64::from(account.calls == 0));
        if lns_need.is_none() {
            return shifted;
        }

        let submip_cap = self.heur_policy.submip.submip_work_cap.sub_ticks();
        if submip_cap > 0 {
            shifted.min(submip_cap)
        } else {
            shifted
        }
    }
}

/// Share of the `left` stage budget, up to twice an even split, for the next of `rules_left`
/// rules. An LNS rule gets at least one useful call; `None` when the root cannot afford one.
fn stage_share(
    stage: heur::ExecutionStage,
    left: u64,
    rules_left: u64,
    lns_need: Option<u64>,
    lns_cap: Option<u64>,
) -> Option<u64> {
    let elastic = if rules_left <= 1 {
        left
    } else {
        left.saturating_mul(2)
            .checked_div(rules_left.saturating_add(1))
            .unwrap_or(1)
            .max(1)
            .min(left)
    };
    let bounded = lns_cap.map_or(elastic, |cap| elastic.min(cap));

    match (stage, lns_need) {
        (heur::ExecutionStage::Tree, Some(need)) => Some(bounded.max(need).min(left)),
        (heur::ExecutionStage::Root, Some(need)) => (need <= left).then(|| bounded.max(need)),
        _ => Some(bounded),
    }
}
