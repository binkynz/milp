//! Pure deterministic barrier epoch planning matching `specs/EpochCoordinator.tla`.

use milp_core::clock;
use milp_exact::number;
use milp_heur::{self as heur, dive, scheduler, verify};
use milp_model::kernel::{cert_policy, metrics, model, propagation, regime};
use milp_model::policy;

use crate as search;
use crate::branch::{store, trail};

/// Marks the opposite binary decision delta on any direct open sibling in `local_queue` once
/// `closed` finishes as an explored leaf with no children and a proven dual closure.
pub(crate) fn mark_proven_leaf_sibling_explored(
    closed: &store::StoredNode,
    closure_proof: crate::branch::eval::LeafClosureProof,
    local_queue: &mut [store::StoredNode],
) {
    if closure_proof == crate::branch::eval::LeafClosureProof::Proven {
        mark_direct_sibling_explored(closed, local_queue);
    }
}

/// Marks the opposite binary decision delta on any direct open sibling in `local_queue` once
/// `closed` finishes as an explored leaf with no children.
pub(crate) fn mark_direct_sibling_explored(
    closed: &store::StoredNode,
    local_queue: &mut [store::StoredNode],
) {
    let Some(parent_id) = closed.tree.parent else {
        return;
    };
    for sib in local_queue {
        if sib.tree.parent == Some(parent_id)
            && sib.tree.depth == closed.tree.depth
            && sib.id != closed.id
        {
            let _ = trail::mark_opposite_binary_sibling_explored(
                &closed.payload.deltas,
                &mut sib.payload.deltas,
                closed.tree.depth,
            );
        }
    }
}

pub(crate) use scheduler::tree_lp_axis_sub_ticks;

/// Work (sub-ticks) of one useful tree call of the LNS `rule`, within the per-call cap: the
/// scheduler's measured entry and dive, priced before samples by [`scheduler::LnsCostPrior::for_tree`].
#[must_use]
pub(crate) fn tree_lns_need_sub_ticks(
    rule: heur::RuleFamily,
    costs: TreeRuleCosts,
    search_metrics: &metrics::Metrics,
    sched: &scheduler::HeurScheduler,
    submip: &policy::SubMipPolicy,
) -> u64 {
    let prior =
        scheduler::LnsCostPrior::for_tree(costs.lns_setup_sub_ticks, costs.nnz, search_metrics);

    scheduler::capped_lns_useful(sched.lns_useful_cost_sub_ticks(rule, prior), submip)
}

/// Model-size prices (in sub-ticks) of one tree heuristic call's fixed setup and step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TreeRuleCosts {
    /// Propagator, trail and objective setup (Scan work).
    setup_sub_ticks: u64,
    /// One fixpoint sweep from the full root queue: the step of an LP-free rule.
    pass_sub_ticks: u64,
    /// Whether the model has continuous columns (inline completion reserve applies to `FeasibilityPump`).
    has_continuous: bool,
    /// Sub-MIP setup (sub-model build, LP session, propagator and trail; Scan work).
    lns_setup_sub_ticks: u64,
    /// Model nonzeros, to scale the measured cold root LP to the model.
    nnz: usize,
}

impl TreeRuleCosts {
    /// Prices the setup and one sweep on `km` with the clock family `weights`.
    #[must_use]
    pub(crate) fn for_model(km: &model::Model, weights: clock::FamilyWeights) -> Self {
        let setup_ops = propagation::Propagation::setup_ops_for(km)
            .saturating_add(verify::trail_setup_ops(km, None))
            .saturating_add(verify::objective_coeffs_ops(km, 0).saturating_mul(2));
        Self {
            setup_sub_ticks: weights.charge_for(clock::CounterFamily::Scan, setup_ops),
            pass_sub_ticks: weights.charge_for(
                clock::CounterFamily::Propagation,
                propagation::Propagation::sweep_ops_for(km),
            ),
            has_continuous: verify::has_continuous_columns(km),
            lns_setup_sub_ticks: scheduler::LnsCostPrior::for_model(&weights, km, 0)
                .setup_sub_ticks,
            nnz: km.total_nnz(),
        }
    }

    /// Cost of an LP-free call of `sweeps` propagation sweeps after the setup.
    pub(crate) const fn sweep_call_sub_ticks(self, sweeps: u64) -> u64 {
        self.setup_sub_ticks
            .saturating_add(self.pass_sub_ticks.saturating_mul(sweeps))
    }

    /// Cost of a call of `rule` that takes `steps` steps: a mean node LP (root LP before the
    /// first node) grossed up for the completion reserve if LP-backed, else one sweep.
    fn call_sub_ticks(
        self,
        rule: heur::RuleFamily,
        steps: u64,
        search_metrics: &metrics::Metrics,
    ) -> u64 {
        if !is_lp_backed(rule) {
            return self.sweep_call_sub_ticks(steps);
        }
        let lp_step_sub = search_metrics
            .phase_sub_ticks(metrics::Phase::NodeLp)
            .checked_div(search_metrics.nodes_processed())
            .filter(|&mean| mean > 0)
            .unwrap_or_else(|| search_metrics.phase_sub_ticks(metrics::Phase::RootLp));
        let search_need = self
            .setup_sub_ticks
            .saturating_add(lp_step_sub.saturating_mul(steps));
        // Only rules that run inline mixed-integer completion reserve 25% of their frame;
        // deferred-completion rules (`Dive`) spend their full search frame on search.
        if self.has_continuous && rule == heur::RuleFamily::FeasibilityPump {
            search_need.saturating_mul(4) / 3
        } else {
            search_need
        }
    }
}

const fn is_lp_backed(rule: heur::RuleFamily) -> bool {
    matches!(
        rule,
        heur::RuleFamily::Dive(_) | heur::RuleFamily::FeasibilityPump
    )
}

/// Smallest useful tree budget (sub-ticks) of `rule`: setup plus
/// [`dive::min_useful_lp_steps`] LP steps (LP-backed) or one sweep (LP-free), raised to twice
/// the family's mean tree call up to [`standard_tree_budget_ceiling`], so a rule that keeps
/// exhausting its budget gets doubling calls at halving frequency.
#[must_use]
pub(crate) fn min_useful_tree_cost_sub_ticks(
    rule: heur::RuleFamily,
    costs: TreeRuleCosts,
    search_metrics: &metrics::Metrics,
    sched: &scheduler::HeurScheduler,
    heur_pol: &policy::HeurPolicy,
) -> u64 {
    let steps = if is_lp_backed(rule) {
        dive::min_useful_lp_steps(heur_pol)
    } else {
        1
    };
    let estimate = costs.call_sub_ticks(rule, steps, search_metrics);
    let doubled_history = sched
        .tree_family_average_work_sub_ticks(rule)
        .saturating_mul(2)
        .min(standard_tree_budget_ceiling(
            rule,
            costs,
            search_metrics,
            heur_pol,
        ));

    estimate.max(doubled_history).max(1)
}

/// Largest Standard tree budget (sub-ticks) of `rule`: `1/16` of the LP reference work,
/// bounded by a call over the full dive planning horizon ([`dive::planning_depth`] steps).
#[must_use]
pub(crate) fn standard_tree_budget_ceiling(
    rule: heur::RuleFamily,
    costs: TreeRuleCosts,
    search_metrics: &metrics::Metrics,
    heur_pol: &policy::HeurPolicy,
) -> u64 {
    let node_lp_sub = search_metrics.phase_sub_ticks(metrics::Phase::NodeLp);
    let root_lp_sub = search_metrics.phase_sub_ticks(metrics::Phase::RootLp);
    let lp_ref = node_lp_sub.saturating_add(root_lp_sub.min(node_lp_sub));
    let horizon = u64::try_from(dive::planning_depth(heur_pol)).unwrap_or(u64::MAX);

    (lp_ref / 16).min(costs.call_sub_ticks(rule, horizon, search_metrics))
}

pub(crate) fn epoch_regime(
    coord: &search::commit::CoordinatorState,
    m: &metrics::Metrics,
    sched: &scheduler::HeurScheduler,
) -> regime::SearchRegime {
    let inc = coord.primal_dual.incumbent.as_ref();
    regime::SearchRegime::from_bounds_and_metrics(
        inc.map(|r| &r.point.objective),
        inc.map(|r| r.found_work_sub_ticks),
        coord.primal_dual.best_dual_bound.as_ref(),
        m,
        sched.global_consecutive_misses(),
        regime::RegimeConfig::default(),
    )
}

pub(crate) fn incumbent_only_regime(
    incumbent_bound: Option<&number::Rational>,
    m: &metrics::Metrics,
    sched: &scheduler::HeurScheduler,
) -> regime::SearchRegime {
    regime::SearchRegime::from_bounds_and_metrics(
        incumbent_bound,
        None,
        None,
        m,
        sched.global_consecutive_misses(),
        regime::RegimeConfig::default(),
    )
}

/// Paused node task paired with its partial [`store::StoredNode`] awaiting deterministic resume.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PausedNodeRecord {
    pub(crate) task: store::PausedTask,
    pub(crate) node: store::StoredNode,
}

/// Selects whether an epoch heuristic slot runs one periodic rule or the one-shot deferred root pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum TreeHeurMode {
    #[default]
    SingleSlot,
    DeferredRoot,
}

/// One planned task assigned to a worker slot in a barrier epoch.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct WorkerEpochAssignment {
    pub(crate) worker_id: clock::WorkerId,
    pub(crate) kind: search::EpochTaskKind,
    pub(crate) node: Option<store::StoredNode>,
    pub(crate) tree_heur: Option<heur::RuleFamily>,
    pub(crate) tree_heur_cap_sub_ticks: Option<u64>,
    pub(crate) heur_mode: TreeHeurMode,
    pub(crate) apply_tree_cuts: bool,
    pub(crate) work_cap_sub_ticks: u64,
}

/// Complete immutable plan emitted for one epoch across `0..num_workers`.
#[derive(Clone, Debug)]
pub(crate) struct EpochPlan {
    pub(crate) assignments: Vec<WorkerEpochAssignment>,
}

/// Incumbent, dual bound, and pool count read by [`plan_epoch`].
pub(crate) struct EpochPlanBounds<'a> {
    pub(crate) best_incumbent: Option<&'a search::IncumbentRecord>,
    pub(crate) best_dual_bound: Option<&'a number::Rational>,
    pub(crate) incumbent_pool_len: usize,
}

/// Regime estimate, metrics, scheduler, and snapshot freshness read by [`plan_epoch`].
pub(crate) struct EpochPlanTelemetry<'a> {
    pub(crate) search_regime: regime::SearchRegime,
    pub(crate) search_metrics: &'a metrics::Metrics,
    pub(crate) heur_scheduler: &'a scheduler::HeurScheduler,
    pub(crate) has_fresh_tree_frac_snapshot: bool,
}

/// Bundled deterministic coordinator state consumed by [`plan_epoch`].
pub(crate) struct EpochPlanInput<'a> {
    pub(crate) epoch_index: u64,
    pub(crate) num_workers: usize,
    pub(crate) frontier: &'a mut store::FrontierQueue,
    pub(crate) paused_tasks: &'a mut Vec<PausedNodeRecord>,
    pub(crate) bounds: EpochPlanBounds<'a>,
    pub(crate) telemetry: EpochPlanTelemetry<'a>,
    pub(crate) mip_policy: &'a policy::MipPolicy,
    pub(crate) rule_costs: TreeRuleCosts,
}

/// Evaluates cumulative tree-cut work share eligibility modulated continuously by
/// [`regime::SearchRegime`].
pub(crate) fn tree_cuts_budget_allows_with_regime(
    search_metrics: &metrics::Metrics,
    cuts_policy: &policy::CutsPolicy,
    search_regime: Option<&regime::SearchRegime>,
) -> bool {
    let node_lp_sub = search_metrics.phase_sub_ticks(metrics::Phase::NodeLp);
    let root_lp_sub = search_metrics.phase_sub_ticks(metrics::Phase::RootLp);
    if node_lp_sub == 0 || (root_lp_sub > 0 && node_lp_sub < root_lp_sub / 4) {
        return false;
    }
    let tree_cuts_sub = search_metrics.phase_sub_ticks(metrics::Phase::TreeCuts);
    let allowance = milp_cuts::control::tree_policy::TreeCutPolicy::from_policy(*cuts_policy)
        .total_work_allowance_with_regime(node_lp_sub, search_regime);

    tree_cuts_sub < allowance
}

fn is_tree_node_eligible(
    input: &EpochPlanInput<'_>,
    node: &store::StoredNode,
    tracker: &milp_cuts::control::tree_policy::TreeFamilyTracker,
) -> bool {
    let inc_bound = input.bounds.best_incumbent.map(|i| &i.point.objective);
    let node_lp_sub = input
        .telemetry
        .search_metrics
        .phase_sub_ticks(metrics::Phase::NodeLp);
    let tree_cuts_sub = input
        .telemetry
        .search_metrics
        .phase_sub_ticks(metrics::Phase::TreeCuts);
    let elig_in = milp_cuts::control::tree_policy::TreeCutEligibilityInput::new(
        input.mip_policy.cuts,
        node.tree.depth,
        0,
    )
    .with_bounds(
        node.bound.lower.as_ref(),
        input.bounds.best_dual_bound,
        inc_bound,
    )
    .with_domination_mode(milp_cuts::control::tree_policy::IncumbentDominationMode::StrictOnly)
    .with_work(node_lp_sub, tree_cuts_sub)
    .with_regime(Some(input.telemetry.search_regime));

    milp_cuts::control::CutLoopController::is_node_eligible(&elig_in, tracker).is_eligible()
}

/// Plans one epoch purely from deterministic coordinator state using an empty
/// [`milp_cuts::control::tree_policy::TreeFamilyTracker`] when no persistent worker tracker is available.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "test compatibility entry point")
)]
pub(crate) fn plan_epoch(input: EpochPlanInput<'_>) -> EpochPlan {
    let tracker = milp_cuts::control::tree_policy::TreeFamilyTracker::new();
    plan_epoch_with_tracker(input, &tracker)
}

/// Plans one epoch purely from deterministic coordinator state using the persistent
/// `tree_family_tracker` for per-family cooldown eligibility feedback.
pub(crate) fn plan_epoch_with_tracker(
    input: EpochPlanInput<'_>,
    tree_family_tracker: &milp_cuts::control::tree_policy::TreeFamilyTracker,
) -> EpochPlan {
    input
        .frontier
        .set_incumbent_present(if input.bounds.best_incumbent.is_some() {
            policy::Switch::On
        } else {
            policy::Switch::Off
        });
    let workers = input.num_workers.max(1);
    let mut assignments = Vec::with_capacity(workers);
    let epoch_budget = input
        .mip_policy
        .search
        .epoch
        .epoch_work_budget
        .sub_ticks()
        .max(1);

    let cuts_enabled_in_tree = input.mip_policy.cuts.enabled.is_on()
        && input.mip_policy.cuts.node_rounds.get() > 0
        && tree_cuts_budget_allows_with_regime(
            input.telemetry.search_metrics,
            &input.mip_policy.cuts,
            Some(&input.telemetry.search_regime),
        );

    let node_lp_sub = input
        .telemetry
        .search_metrics
        .phase_sub_ticks(metrics::Phase::NodeLp);
    let root_lp_sub = input
        .telemetry
        .search_metrics
        .phase_sub_ticks(metrics::Phase::RootLp);
    let deferred_gate_sub = (root_lp_sub / 4).max(clock::DetClock::work_units_to_sub_ticks(16_384));
    let cert_pol = cert_policy::CertificationPolicy::from_policy(input.mip_policy.cert);
    let deferred_root_pass = if input.mip_policy.heur.enabled.is_on()
        && !cert_pol.emit_vipr_certificate
        && input.epoch_index > 0
        && input.bounds.best_incumbent.is_none()
        && node_lp_sub >= deferred_gate_sub
        && !input.telemetry.heur_scheduler.is_deferred_root_fired()
    {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let lp_ref = node_lp_sub.saturating_add(root_lp_sub / 2);
        let cap = (lp_ref / 2).clamp(wu(524_288), wu(4_194_304));
        Some((heur::RuleFamily::FeasibilityPump, cap))
    } else {
        None
    };

    let (trailing_heur_rule, trailing_heur_mode, worker0_std_rule) =
        if let Some(pair) = deferred_root_pass {
            (Some(pair), TreeHeurMode::DeferredRoot, None)
        } else if input.mip_policy.heur.enabled.is_on()
            && !cert_pol.emit_vipr_certificate
            && input.epoch_index > 0
        {
            if workers == 1 {
                let single = select_due_tree_rule(&input, None);
                (single, TreeHeurMode::SingleSlot, None)
            } else {
                let lns = select_due_tree_rule(&input, Some(heur::LnsClass::Lns));
                let std = select_due_tree_rule(&input, Some(heur::LnsClass::Standard));
                (lns, TreeHeurMode::SingleSlot, std)
            }
        } else {
            (None, TreeHeurMode::SingleSlot, None)
        };
    let mut trailing_heur_assigned = false;
    let mut std_heur_assigned = false;

    for w in 0..workers {
        let wid = clock::WorkerId::new(u16::try_from(w).unwrap_or(0));

        // 1. Resume worker-owned paused LP/branching task deterministically if present.
        if let Some(pos) = input
            .paused_tasks
            .iter()
            .position(|p| p.task.worker_id == wid)
            .or(if input.paused_tasks.is_empty() {
                None
            } else {
                Some(0)
            })
        {
            let paused = input.paused_tasks.remove(pos);
            let apply_cuts = cuts_enabled_in_tree
                && is_tree_node_eligible(&input, &paused.node, tree_family_tracker);
            assignments.push(WorkerEpochAssignment {
                worker_id: wid,
                kind: search::EpochTaskKind::NodeBatch,
                node: Some(paused.node),
                tree_heur: None,
                tree_heur_cap_sub_ticks: None,
                heur_mode: TreeHeurMode::SingleSlot,
                apply_tree_cuts: apply_cuts,
                work_cap_sub_ticks: epoch_budget,
            });
            continue;
        }

        // 2. Trailing worker executes LNS/deferred-root heuristic rule (or fallback Standard rule)
        // when multiple workers run so Worker 0 never blocks peers on serial LNS.
        if workers > 1 && w + 1 == workers {
            let picked =
                if !trailing_heur_assigned && let Some((rule, heur_cap)) = trailing_heur_rule {
                    trailing_heur_assigned = true;
                    Some((rule, heur_cap, trailing_heur_mode))
                } else if !std_heur_assigned
                    && trailing_heur_rule.is_none()
                    && let Some((rule, heur_cap)) = worker0_std_rule
                {
                    std_heur_assigned = true;
                    Some((rule, heur_cap, TreeHeurMode::SingleSlot))
                } else {
                    None
                };
            if let Some((rule, heur_cap, heur_mode)) = picked {
                assignments.push(WorkerEpochAssignment {
                    worker_id: wid,
                    kind: search::EpochTaskKind::HeuristicRule(rule),
                    node: None,
                    tree_heur: Some(rule),
                    tree_heur_cap_sub_ticks: Some(heur_cap),
                    heur_mode,
                    apply_tree_cuts: false,
                    work_cap_sub_ticks: epoch_budget,
                });
                continue;
            }
        }

        // 3. Pop next frontier node deterministically for NodeBatch / shallow strong-branch probe.
        if let Some(node) = input.frontier.pop_next() {
            let apply_cuts =
                cuts_enabled_in_tree && is_tree_node_eligible(&input, &node, tree_family_tracker);
            let task_kind = if workers > 1 && input.frontier.is_empty() && node.tree.depth < 2 {
                search::EpochTaskKind::StrongBranchProbe
            } else {
                search::EpochTaskKind::NodeBatch
            };
            let (batch_heur, batch_heur_cap, batch_heur_mode) = if workers == 1
                && w == 0
                && !trailing_heur_assigned
                && let Some((rule, heur_cap)) = trailing_heur_rule
            {
                trailing_heur_assigned = true;
                (Some(rule), Some(heur_cap), trailing_heur_mode)
            } else if workers > 1
                && w == 0
                && !std_heur_assigned
                && let Some((rule, heur_cap)) = worker0_std_rule
            {
                std_heur_assigned = true;
                (Some(rule), Some(heur_cap), TreeHeurMode::SingleSlot)
            } else {
                (None, None, TreeHeurMode::SingleSlot)
            };
            assignments.push(WorkerEpochAssignment {
                worker_id: wid,
                kind: task_kind,
                node: Some(node),
                tree_heur: batch_heur,
                tree_heur_cap_sub_ticks: batch_heur_cap,
                heur_mode: batch_heur_mode,
                apply_tree_cuts: apply_cuts,
                work_cap_sub_ticks: epoch_budget,
            });
        } else if workers == 1
            && w == 0
            && !trailing_heur_assigned
            && let Some((rule, heur_cap)) = trailing_heur_rule
        {
            trailing_heur_assigned = true;
            assignments.push(WorkerEpochAssignment {
                worker_id: wid,
                kind: search::EpochTaskKind::HeuristicRule(rule),
                node: None,
                tree_heur: Some(rule),
                tree_heur_cap_sub_ticks: Some(heur_cap),
                heur_mode: trailing_heur_mode,
                apply_tree_cuts: false,
                work_cap_sub_ticks: epoch_budget,
            });
        } else if workers > 1
            && w == 0
            && !std_heur_assigned
            && let Some((rule, heur_cap)) = worker0_std_rule
        {
            std_heur_assigned = true;
            assignments.push(WorkerEpochAssignment {
                worker_id: wid,
                kind: search::EpochTaskKind::HeuristicRule(rule),
                node: None,
                tree_heur: Some(rule),
                tree_heur_cap_sub_ticks: Some(heur_cap),
                heur_mode: TreeHeurMode::SingleSlot,
                apply_tree_cuts: false,
                work_cap_sub_ticks: epoch_budget,
            });
        }
    }

    EpochPlan { assignments }
}

struct EpochTreeCostModel<'a> {
    costs: TreeRuleCosts,
    metrics: &'a metrics::Metrics,
    heur_scheduler: &'a scheduler::HeurScheduler,
    heur_policy: &'a policy::HeurPolicy,
}

impl scheduler::TreeCostModel for EpochTreeCostModel<'_> {
    fn min_useful_sub_ticks(&self, rule: heur::RuleFamily) -> u64 {
        min_useful_tree_cost_sub_ticks(
            rule,
            self.costs,
            self.metrics,
            self.heur_scheduler,
            self.heur_policy,
        )
    }

    fn lns_need_sub_ticks(&self, rule: heur::RuleFamily) -> u64 {
        tree_lns_need_sub_ticks(
            rule,
            self.costs,
            self.metrics,
            self.heur_scheduler,
            &self.heur_policy.submip,
        )
    }
}

fn select_due_tree_rule(
    input: &EpochPlanInput<'_>,
    class_filter: Option<heur::LnsClass>,
) -> Option<(heur::RuleFamily, u64)> {
    let search_regime = input.telemetry.search_regime;
    if search_regime.is_gap_closed() {
        return None;
    }

    let heur_pol = &input.mip_policy.heur;
    let cost_model = EpochTreeCostModel {
        costs: input.rule_costs,
        metrics: input.telemetry.search_metrics,
        heur_scheduler: input.telemetry.heur_scheduler,
        heur_policy: heur_pol,
    };
    let frac_snapshot_freshness = if input.telemetry.has_fresh_tree_frac_snapshot {
        scheduler::SnapshotFreshness::Fresh
    } else {
        scheduler::SnapshotFreshness::Stale
    };

    let req = scheduler::TreeSelectionRequest {
        class_filter,
        node_lp_sub_ticks: input
            .telemetry
            .search_metrics
            .phase_sub_ticks(metrics::Phase::NodeLp),
        root_lp_sub_ticks: input
            .telemetry
            .search_metrics
            .phase_sub_ticks(metrics::Phase::RootLp),
        frac_snapshot_freshness,
        regime: &search_regime,
        heur_policy: heur_pol,
        cost_model: &cost_model,
        incumbent_pool_len: input.bounds.incumbent_pool_len,
    };

    input
        .telemetry
        .heur_scheduler
        .select_best_tree_rule(&req)
        .map(|picked| (picked.rule, picked.cap_sub_ticks))
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::problem;
    use milp_core::space::node as space_node;
    use milp_exact::number;
    use milp_heur as heur;
    use milp_heur::scheduler;
    use milp_model::kernel::{metrics, model};
    use milp_model::policy;

    use crate as search;
    use crate::branch::store;

    fn tree_cuts_budget_allows(
        search_metrics: &metrics::Metrics,
        cuts_policy: &policy::CutsPolicy,
    ) -> bool {
        super::tree_cuts_budget_allows_with_regime(search_metrics, cuts_policy, None)
    }

    /// Builds an `n`-column binary conflict chain (`x_i + x_{i+1} <= 1`, maximize the sum), so
    /// rows, columns, and nonzeros all grow linearly with `n`.
    fn chain_model(n: usize) -> model::Model {
        let mut b = problem::builder::Builder::new();
        let vars: Vec<_> = (0..n).map(|_| b.add_binary().expect("bin")).collect();
        for pair in vars.windows(2) {
            b.add_linear(
                pair.iter().map(|&c| (c, 1_i64)),
                problem::scalar::LinearRange::le(1_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("row");
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            vars.iter().map(|&c| (c, -1_i64)).collect::<Vec<_>>(),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        model::Model::from_problem(&prob).expect("km")
    }

    /// Metrics after `nodes` tree nodes costing `node_lp_wu` work units of LP each.
    fn tree_metrics(nodes: u64, node_lp_wu: u64, tree_heur_sub: u64) -> metrics::Metrics {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let mut m = metrics::Metrics::new();
        m.merge_delta(&metrics::MetricsDelta {
            nodes_processed: nodes,
            ..Default::default()
        });
        m.record_phase(metrics::Phase::NodeLp, wu(node_lp_wu.saturating_mul(nodes)));
        m.record_phase(metrics::Phase::TreeHeuristics, tree_heur_sub);
        m
    }

    fn test_regime(
        inc: Option<&search::IncumbentRecord>,
        lb: Option<&number::Rational>,
        m: &metrics::Metrics,
        sched: &scheduler::HeurScheduler,
    ) -> milp_model::kernel::regime::SearchRegime {
        milp_model::kernel::regime::SearchRegime::from_bounds_and_metrics(
            inc.map(|r| &r.point.objective),
            inc.map(|r| r.found_work_sub_ticks),
            lb,
            m,
            sched.global_consecutive_misses(),
            milp_model::kernel::regime::RegimeConfig::default(),
        )
    }

    fn refreshed_scheduler(
        m: &metrics::Metrics,
        base: &scheduler::HeurScheduler,
        inc: Option<&search::IncumbentRecord>,
        lb: Option<&number::Rational>,
        incumbent_pool_len: usize,
        num_workers: usize,
        mip_policy: &policy::MipPolicy,
    ) -> scheduler::HeurScheduler {
        let mut sched = base.clone();
        let reg = test_regime(inc, lb, m, &sched);
        sched.refresh_credits(
            m,
            &reg,
            &mip_policy.heur,
            0,
            incumbent_pool_len,
            num_workers,
        );
        sched
    }

    /// Standard-rule credit pool before any tree heuristic spending, as planned by
    /// [`milp_heur::scheduler::HeurScheduler`].
    fn no_inc_std_pool(
        m: &metrics::Metrics,
        sched: &scheduler::HeurScheduler,
        mip_policy: &policy::MipPolicy,
    ) -> u64 {
        refreshed_scheduler(m, sched, None, None, 0, 1, mip_policy).std_pool_credit_sub_ticks()
    }

    /// Scheduler past its one-shot deferred root pass, so plans use the periodic tree rules.
    fn tree_scheduler() -> scheduler::HeurScheduler {
        let mut sched = scheduler::HeurScheduler::default();
        sched.mark_deferred_root_fired();
        sched
    }

    fn plan_single_rule(
        m: &metrics::Metrics,
        base_sched: &scheduler::HeurScheduler,
        costs: super::TreeRuleCosts,
        mip_policy: &policy::MipPolicy,
    ) -> Option<(heur::RuleFamily, u64)> {
        let mut frontier = store::FrontierQueue::new(mip_policy.branch.node_selection);
        frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 1), 0));
        let mut paused = Vec::new();
        let sched = refreshed_scheduler(m, base_sched, None, None, 0, 1, mip_policy);
        let plan = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 1,
            num_workers: 1,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            bounds: super::EpochPlanBounds {
                best_incumbent: None,
                best_dual_bound: None,
                incumbent_pool_len: 0,
            },
            telemetry: super::EpochPlanTelemetry {
                search_regime: test_regime(None, None, m, &sched),
                search_metrics: m,
                heur_scheduler: &sched,
                has_fresh_tree_frac_snapshot: false,
            },
            mip_policy,
            rule_costs: costs,
        });
        let assign = plan.assignments.first()?;
        Some((assign.tree_heur?, assign.tree_heur_cap_sub_ticks?))
    }

    #[test]
    fn standard_tree_slot_waits_for_its_useful_floor_across_a_scaling_ladder() {
        let mip_policy = policy::MipPolicy::default();
        let weights = clock::FamilyWeights::default();
        let sched = tree_scheduler();
        let fj = heur::RuleFamily::FeasibilityJump;
        let dive = heur::RuleFamily::Dive(milp_model::kernel::dive::DiveArm::Fractional);
        let mut prev_floors: Option<(u64, u64)> = None;
        for k in [1_u64, 4, 16] {
            let n = usize::try_from(k.saturating_mul(64)).unwrap_or(64);
            let km = chain_model(n);
            let costs = super::TreeRuleCosts::for_model(&km, weights);
            let node_lp_wu = k.saturating_mul(2_048);
            let probe = tree_metrics(40, node_lp_wu, 0);
            let fj_floor =
                super::min_useful_tree_cost_sub_ticks(fj, costs, &probe, &sched, &mip_policy.heur);
            let dive_floor = super::min_useful_tree_cost_sub_ticks(
                dive,
                costs,
                &probe,
                &sched,
                &mip_policy.heur,
            );
            // A pure-integer dive must afford its setup plus the minimum LP steps.
            let steps = milp_heur::dive::min_useful_lp_steps(&mip_policy.heur);
            let lp_steps_sub =
                clock::DetClock::work_units_to_sub_ticks(node_lp_wu).saturating_mul(steps);
            assert!(
                dive_floor > lp_steps_sub,
                "k={k}: {dive_floor} <= {lp_steps_sub}"
            );
            assert!(fj_floor > 0 && fj_floor < dive_floor, "k={k}");
            if let Some((prev_fj, prev_dive)) = prev_floors {
                assert!(
                    fj_floor > prev_fj && dive_floor > prev_dive,
                    "k={k}: floors must grow"
                );
            }
            prev_floors = Some((fj_floor, dive_floor));

            // Identify the top-ranked Standard rule and verify it waits when credit is just short
            // of its floor, then fires when credit meets its floor.
            let pool = no_inc_std_pool(&probe, &sched, &mip_policy);
            let (top_rule, _) =
                plan_single_rule(&probe, &sched, costs, &mip_policy).expect("top rule");
            let top_floor = super::min_useful_tree_cost_sub_ticks(
                top_rule,
                costs,
                &probe,
                &sched,
                &mip_policy.heur,
            );
            let min_std_floor = heur::RuleFamily::ALL
                .iter()
                .copied()
                .filter(|&rule| {
                    rule.lns_class() == heur::LnsClass::Standard
                        && rule != heur::RuleFamily::CutoffJump
                })
                .map(|rule| {
                    super::min_useful_tree_cost_sub_ticks(
                        rule,
                        costs,
                        &probe,
                        &sched,
                        &mip_policy.heur,
                    )
                })
                .min()
                .unwrap_or(1);
            let starved = tree_metrics(40, node_lp_wu, pool.saturating_sub(min_std_floor) + 1);
            assert_eq!(
                plan_single_rule(&starved, &sched, costs, &mip_policy),
                None,
                "k={k}: a pool below every Standard rule floor must keep accruing"
            );
            let funded = tree_metrics(40, node_lp_wu, pool.saturating_sub(top_floor));
            let (rule, cap) =
                plan_single_rule(&funded, &sched, costs, &mip_policy).expect("funded head");
            assert!(cap > 0 && cap <= top_floor, "k={k}: rule={rule:?}");
        }
    }

    #[test]
    fn standard_tree_scheduler_ranks_fresh_rules_and_admits_affordable_without_ring_stall() {
        let mip_policy = policy::MipPolicy::default();
        let km = chain_model(256);
        let costs = super::TreeRuleCosts::for_model(&km, clock::FamilyWeights::default());
        let fj = heur::RuleFamily::FeasibilityJump;
        let probe = tree_metrics(40, 4_096, 0);
        let node_lp_sub = probe.phase_sub_ticks(metrics::Phase::NodeLp);

        // FeasibilityJump is unrun while all other rules ran recently: it ranks first.
        let rounding = heur::RuleFamily::Rounding;
        let mut sched = tree_scheduler();
        for rule in heur::RuleFamily::ALL {
            if rule.lns_class() == heur::LnsClass::Standard && rule != fj {
                let cp = if rule == rounding {
                    node_lp_sub / 2
                } else {
                    node_lp_sub
                };
                sched.record_rule_outcome(
                    heur::ExecutionStage::Tree,
                    Some(rule),
                    scheduler::IncumbentOutcome::NoImprovement,
                    0.0,
                    512,
                    cp,
                );
            }
        }
        let fj_floor =
            super::min_useful_tree_cost_sub_ticks(fj, costs, &probe, &sched, &mip_policy.heur);
        let pool = no_inc_std_pool(&probe, &sched, &mip_policy);
        let (rule, cap) = plan_single_rule(
            &tree_metrics(40, 4_096, pool.saturating_sub(fj_floor)),
            &sched,
            costs,
            &mip_policy,
        )
        .expect("fresh FeasibilityJump funded");
        assert_eq!(rule, fj);
        assert_eq!(cap, fj_floor);

        // Once FeasibilityJump runs and misses, a cheaper due rule (Rounding) can still run when
        // credit covers Rounding's floor without being blocked by an expensive ring head.
        sched.record_rule_outcome(
            heur::ExecutionStage::Tree,
            Some(fj),
            scheduler::IncumbentOutcome::NoImprovement,
            0.0,
            512,
            node_lp_sub,
        );
        let pool_after = no_inc_std_pool(&probe, &sched, &mip_policy);
        let rounding_floor = super::min_useful_tree_cost_sub_ticks(
            rounding,
            costs,
            &probe,
            &sched,
            &mip_policy.heur,
        );
        let (picked_rule, picked_cap) = plan_single_rule(
            &tree_metrics(40, 4_096, pool_after.saturating_sub(rounding_floor)),
            &sched,
            costs,
            &mip_policy,
        )
        .expect("affordable due rule is not starved");
        assert_eq!(picked_rule, rounding);
        assert!(picked_cap <= rounding_floor);
    }

    #[test]
    fn failing_rule_family_floor_doubles_its_mean_call_up_to_the_ceiling() {
        let mip_policy = policy::MipPolicy::default();
        let km = chain_model(256);
        let costs = super::TreeRuleCosts::for_model(&km, clock::FamilyWeights::default());
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let m = tree_metrics(400, 4_096, 0);
        let fractional = heur::RuleFamily::Dive(milp_model::kernel::dive::DiveArm::Fractional);
        let guided = heur::RuleFamily::Dive(milp_model::kernel::dive::DiveArm::Guided);
        let rounding = heur::RuleFamily::Rounding;
        let mut sched = tree_scheduler();
        let base =
            super::min_useful_tree_cost_sub_ticks(fractional, costs, &m, &sched, &mip_policy.heur);
        let rounding_base =
            super::min_useful_tree_cost_sub_ticks(rounding, costs, &m, &sched, &mip_policy.heur);
        let ceiling = super::standard_tree_budget_ceiling(fractional, costs, &m, &mip_policy.heur);
        assert!(base < ceiling);

        // One exhausted Guided dive of `base` raises every dive arm's floor to `2 * base`.
        sched.record_rule_outcome(
            heur::ExecutionStage::Tree,
            Some(guided),
            scheduler::IncumbentOutcome::NoImprovement,
            0.0,
            base,
            0,
        );
        let doubled =
            super::min_useful_tree_cost_sub_ticks(fractional, costs, &m, &sched, &mip_policy.heur);
        assert_eq!(doubled, base.saturating_mul(2).min(ceiling));
        assert_eq!(
            super::min_useful_tree_cost_sub_ticks(rounding, costs, &m, &sched, &mip_policy.heur),
            rounding_base,
            "LP-free rules keep their own history"
        );

        // Growth stops at the per-call ceiling.
        sched.record_rule_outcome(
            heur::ExecutionStage::Tree,
            Some(guided),
            scheduler::IncumbentOutcome::NoImprovement,
            0.0,
            wu(64_000_000),
            0,
        );
        assert_eq!(
            super::min_useful_tree_cost_sub_ticks(fractional, costs, &m, &sched, &mip_policy.heur),
            ceiling
        );
    }

    #[test]
    fn standard_ceiling_is_the_lp_share_bounded_by_the_planning_horizon_across_a_ladder() {
        let mip_policy = policy::MipPolicy::default();
        let heur_pol = &mip_policy.heur;
        let horizon = u64::try_from(milp_heur::dive::planning_depth(heur_pol)).unwrap_or(64);
        let dive = heur::RuleFamily::Dive(milp_model::kernel::dive::DiveArm::Fractional);
        let fj = heur::RuleFamily::FeasibilityJump;
        let mut prev: Option<(u64, u64)> = None;
        for k in [1_u64, 4, 16] {
            let km = chain_model(usize::try_from(k.saturating_mul(64)).unwrap_or(64));
            let costs = super::TreeRuleCosts::for_model(&km, clock::FamilyWeights::default());
            let node_lp_wu = k.saturating_mul(2_048);
            let step = clock::DetClock::work_units_to_sub_ticks(node_lp_wu);

            // Few nodes: the LP share binds.
            let early = tree_metrics(4, node_lp_wu, 0);
            let share = early.phase_sub_ticks(metrics::Phase::NodeLp) / 16;
            assert!(super::standard_tree_budget_ceiling(dive, costs, &early, heur_pol) <= share);

            // Many nodes: the share outgrows one call over the full horizon.
            let late = tree_metrics(4_096, node_lp_wu, 0);
            let dive_ceiling = super::standard_tree_budget_ceiling(dive, costs, &late, heur_pol);
            let fj_ceiling = super::standard_tree_budget_ceiling(fj, costs, &late, heur_pol);
            assert_eq!(
                dive_ceiling,
                costs.setup_sub_ticks + horizon * step,
                "k={k}"
            );
            assert_eq!(
                fj_ceiling,
                costs.setup_sub_ticks + horizon * costs.pass_sub_ticks,
                "k={k}"
            );
            if let Some((prev_dive, prev_fj)) = prev {
                assert!(dive_ceiling > prev_dive && fj_ceiling > prev_fj, "k={k}");
            }
            prev = Some((dive_ceiling, fj_ceiling));
        }
    }

    #[test]
    fn plan_epoch_gates_tree_heuristics_by_lp_interval_and_decouples_submip() {
        let mip_policy = policy::MipPolicy::default();
        let mut frontier = store::FrontierQueue::new(mip_policy.branch.node_selection);
        frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 1), 0));
        let mut paused = Vec::new();
        let mut sched = scheduler::HeurScheduler::default();
        let mut m = metrics::Metrics::new();
        let wu = clock::DetClock::work_units_to_sub_ticks;

        // With 0 NodeLp work, no tree heuristic is due even on epoch > 0.
        let s0 = refreshed_scheduler(&m, &sched, None, None, 0, 1, &mip_policy);
        let plan_zero = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 1,
            num_workers: 1,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            bounds: super::EpochPlanBounds {
                best_incumbent: None,
                best_dual_bound: None,
                incumbent_pool_len: 0,
            },
            telemetry: super::EpochPlanTelemetry {
                search_regime: test_regime(None, None, &m, &s0),
                search_metrics: &m,
                heur_scheduler: &s0,
                has_fresh_tree_frac_snapshot: false,
            },
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        assert!(
            plan_zero
                .assignments
                .first()
                .expect("worker assignment")
                .tree_heur
                .is_none()
        );

        // Saturate TreeHeuristics while leaving SubMip below cap and advancing NodeLp past Rins gate.
        frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 2), 0));
        m.record_phase(metrics::Phase::NodeLp, wu(16_384));
        m.record_phase(metrics::Phase::TreeHeuristics, wu(100_000));
        let inc = crate::test_support::incumbent(
            heur::PrimalCandidate {
                values: Vec::new(),
                objective: number::Rational::from(200_i128),
                source: heur::CandidateSource::Rounding,
                rule: None,
            },
            Vec::new(),
        );
        let lb = number::Rational::from(100_i128);
        let s1 = refreshed_scheduler(&m, &sched, Some(&inc), Some(&lb), 1, 1, &mip_policy);
        let plan_lns = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 2,
            num_workers: 1,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            bounds: super::EpochPlanBounds {
                best_incumbent: Some(&inc),
                best_dual_bound: Some(&lb),
                incumbent_pool_len: 1,
            },
            telemetry: super::EpochPlanTelemetry {
                search_regime: test_regime(Some(&inc), Some(&lb), &m, &s1),
                search_metrics: &m,
                heur_scheduler: &s1,
                has_fresh_tree_frac_snapshot: false,
            },
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        let picked = plan_lns
            .assignments
            .first()
            .expect("worker assignment")
            .tree_heur
            .expect("SubMip rule must not be starved by TreeHeuristics");
        assert_eq!(picked.lns_class(), heur::LnsClass::Lns);

        // Once all LNS rules in WIDE_INC_RULES miss at 16,384 WU, they enter cooldown and are skipped
        // until NodeLp advances by their 2x cooldown (65,536 WU -> 81,920 WU).
        for rule in [
            heur::RuleFamily::Rens,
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
                wu(512),
                wu(16_384),
            );
        }
        frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 3), 0));
        let s2 = refreshed_scheduler(&m, &sched, Some(&inc), Some(&lb), 1, 1, &mip_policy);
        let plan_cooled = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 3,
            num_workers: 1,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            bounds: super::EpochPlanBounds {
                best_incumbent: Some(&inc),
                best_dual_bound: Some(&lb),
                incumbent_pool_len: 1,
            },
            telemetry: super::EpochPlanTelemetry {
                search_regime: test_regime(Some(&inc), Some(&lb), &m, &s2),
                search_metrics: &m,
                heur_scheduler: &s2,
                has_fresh_tree_frac_snapshot: false,
            },
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        assert!(
            plan_cooled
                .assignments
                .first()
                .expect("worker assignment")
                .tree_heur
                .is_none()
        );
    }

    #[test]
    fn select_due_tree_slot_clamps_lns_cap_to_remaining_max_lns_heur() {
        let mip_policy = policy::MipPolicy::default();
        let mut frontier = store::FrontierQueue::new(mip_policy.branch.node_selection);
        let mut paused = Vec::new();
        let sched = tree_scheduler();
        let mut m = metrics::Metrics::new();
        let wu = clock::DetClock::work_units_to_sub_ticks;

        // NodeLp = 32,768 WU, RootLp = 0, NoIncumbent -> lp_ref = 32,768 WU.
        m.record_phase(metrics::Phase::NodeLp, wu(32_768));
        m.record_phase(metrics::Phase::TreeHeuristics, wu(100_000));
        m.record_phase(metrics::Phase::SubMip, wu(18_000));
        frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 10), 0));

        let s1 = refreshed_scheduler(&m, &sched, None, None, 0, 1, &mip_policy);
        let expected_rem_lns = s1.lns_pool_credit_sub_ticks();

        let plan = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 3,
            num_workers: 1,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            bounds: super::EpochPlanBounds {
                best_incumbent: None,
                best_dual_bound: None,
                incumbent_pool_len: 0,
            },
            telemetry: super::EpochPlanTelemetry {
                search_regime: test_regime(None, None, &m, &s1),
                search_metrics: &m,
                heur_scheduler: &s1,
                has_fresh_tree_frac_snapshot: true,
            },
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        let assign = plan.assignments.first().expect("worker assignment");
        let picked = assign.tree_heur.expect("LNS rule due below max_lns_heur");
        assert_eq!(picked.lns_class(), heur::LnsClass::Lns);
        assert_eq!(assign.tree_heur_cap_sub_ticks, Some(expected_rem_lns));

        // Once remaining SubMip credit drops below 32,768 WU, no further LNS stub is scheduled.
        m.record_phase(
            metrics::Phase::SubMip,
            expected_rem_lns.saturating_sub(wu(16_384)),
        );
        frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 11), 0));
        let s2 = refreshed_scheduler(&m, &sched, None, None, 0, 1, &mip_policy);
        let plan_capped = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 3,
            num_workers: 1,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            bounds: super::EpochPlanBounds {
                best_incumbent: None,
                best_dual_bound: None,
                incumbent_pool_len: 0,
            },
            telemetry: super::EpochPlanTelemetry {
                search_regime: test_regime(None, None, &m, &s2),
                search_metrics: &m,
                heur_scheduler: &s2,
                has_fresh_tree_frac_snapshot: false,
            },
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        assert!(
            plan_capped
                .assignments
                .first()
                .expect("worker assignment")
                .tree_heur
                .is_none()
        );
    }

    #[test]
    fn wide_gap_incumbent_ring_includes_rens_and_exploratory_dives() {
        let mip_policy = policy::MipPolicy::default();
        let mut frontier = store::FrontierQueue::new(mip_policy.branch.node_selection);
        let mut paused = Vec::new();
        let mut sched = scheduler::HeurScheduler::default();
        let mut m = metrics::Metrics::new();
        let wu = clock::DetClock::work_units_to_sub_ticks;

        m.record_phase(metrics::Phase::NodeLp, wu(16_384));
        m.record_phase(metrics::Phase::TreeHeuristics, wu(100_000));
        // Put Nominal INC_RULES LNS rules on cooldown so only Wide-gap Rens remains due.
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
                wu(512),
                wu(16_384),
            );
        }

        let inc = crate::test_support::incumbent(
            heur::PrimalCandidate {
                values: Vec::new(),
                objective: number::Rational::from(200_i128),
                source: heur::CandidateSource::Rounding,
                rule: None,
            },
            Vec::new(),
        );
        let lb = number::Rational::from(100_i128);
        frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 20), 0));
        let s1 = refreshed_scheduler(&m, &sched, Some(&inc), Some(&lb), 1, 1, &mip_policy);
        let plan = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 1,
            num_workers: 1,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            bounds: super::EpochPlanBounds {
                best_incumbent: Some(&inc),
                best_dual_bound: Some(&lb),
                incumbent_pool_len: 1,
            },
            telemetry: super::EpochPlanTelemetry {
                search_regime: test_regime(Some(&inc), Some(&lb), &m, &s1),
                search_metrics: &m,
                heur_scheduler: &s1,
                has_fresh_tree_frac_snapshot: true,
            },
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        assert_eq!(
            plan.assignments
                .first()
                .expect("worker assignment")
                .tree_heur,
            Some(heur::RuleFamily::Rens),
            "wide gap regime must allow Rens in tree incumbent ring"
        );
    }

    #[test]
    fn tree_cuts_budget_gates_on_node_lp_to_root_lp_ratio() {
        let mip_policy = policy::MipPolicy::default();
        let mut m = metrics::Metrics::new();
        let wu = clock::DetClock::work_units_to_sub_ticks;
        m.record_phase(metrics::Phase::RootLp, wu(400_000));
        assert!(!tree_cuts_budget_allows(&m, &mip_policy.cuts));

        m.record_phase(metrics::Phase::NodeLp, wu(50_000));
        assert!(
            !tree_cuts_budget_allows(&m, &mip_policy.cuts),
            "tree cuts must wait until NodeLp >= RootLp / 4"
        );

        m.record_phase(metrics::Phase::NodeLp, wu(50_000));
        assert!(tree_cuts_budget_allows(&m, &mip_policy.cuts));
    }

    #[test]
    fn deferred_root_fires_once_after_node_lp_ratio_without_incumbent() {
        let mip_policy = policy::MipPolicy::default();
        let mut frontier = store::FrontierQueue::new(mip_policy.branch.node_selection);
        let mut paused = Vec::new();
        let mut sched = scheduler::HeurScheduler::default();
        let mut m = metrics::Metrics::new();
        let wu = clock::DetClock::work_units_to_sub_ticks;

        m.record_phase(metrics::Phase::RootLp, wu(4_000_000));
        m.record_phase(metrics::Phase::NodeLp, wu(500_000));

        frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 1), 0));
        let s0 = refreshed_scheduler(&m, &sched, None, None, 0, 1, &mip_policy);
        let plan_before = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 2,
            num_workers: 1,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            bounds: super::EpochPlanBounds {
                best_incumbent: None,
                best_dual_bound: None,
                incumbent_pool_len: 0,
            },
            telemetry: super::EpochPlanTelemetry {
                search_regime: test_regime(None, None, &m, &s0),
                search_metrics: &m,
                heur_scheduler: &s0,
                has_fresh_tree_frac_snapshot: false,
            },
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        assert_eq!(
            plan_before.assignments.first().expect("assign").heur_mode,
            super::TreeHeurMode::SingleSlot
        );

        // Advancing NodeLp to RootLp / 4 (1_000_000 WU) activates DeferredRoot cleanly.
        m.record_phase(metrics::Phase::NodeLp, wu(500_000));
        frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 2), 0));
        let s1 = refreshed_scheduler(&m, &sched, None, None, 0, 1, &mip_policy);
        let plan_fire = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 3,
            num_workers: 1,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            bounds: super::EpochPlanBounds {
                best_incumbent: None,
                best_dual_bound: None,
                incumbent_pool_len: 0,
            },
            telemetry: super::EpochPlanTelemetry {
                search_regime: test_regime(None, None, &m, &s1),
                search_metrics: &m,
                heur_scheduler: &s1,
                has_fresh_tree_frac_snapshot: false,
            },
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        let assign = plan_fire.assignments.first().expect("assign");
        assert_eq!(assign.heur_mode, super::TreeHeurMode::DeferredRoot);
        let expected_lp_ref = wu(1_000_000).saturating_add(wu(4_000_000) / 2);
        assert_eq!(assign.tree_heur_cap_sub_ticks, Some(expected_lp_ref / 2));

        sched.mark_deferred_root_fired();
        frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 3), 0));
        let s2 = refreshed_scheduler(&m, &sched, None, None, 0, 1, &mip_policy);
        let plan_after = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 4,
            num_workers: 1,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            bounds: super::EpochPlanBounds {
                best_incumbent: None,
                best_dual_bound: None,
                incumbent_pool_len: 0,
            },
            telemetry: super::EpochPlanTelemetry {
                search_regime: test_regime(None, None, &m, &s2),
                search_metrics: &m,
                heur_scheduler: &s2,
                has_fresh_tree_frac_snapshot: false,
            },
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        assert_eq!(
            plan_after.assignments.first().expect("assign").heur_mode,
            super::TreeHeurMode::SingleSlot
        );
    }

    #[test]
    fn tree_lns_readiness_anchors_to_node_plus_half_root_lp() {
        let mip_policy = policy::MipPolicy::default();
        let mut frontier = store::FrontierQueue::new(mip_policy.branch.node_selection);
        frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 1), 0));
        let mut paused = Vec::new();
        let base_sched = scheduler::HeurScheduler::default();
        let mut m = metrics::Metrics::new();
        let wu = clock::DetClock::work_units_to_sub_ticks;
        m.record_phase(metrics::Phase::RootLp, wu(64_000));

        let inc = crate::test_support::incumbent(
            heur::PrimalCandidate {
                values: Vec::new(),
                objective: number::Rational::from(200_i128),
                source: heur::CandidateSource::Rounding,
                rule: None,
            },
            Vec::new(),
        );
        let lb = number::Rational::from(100_i128);
        let sched = refreshed_scheduler(&m, &base_sched, Some(&inc), Some(&lb), 1, 1, &mip_policy);
        let plan = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 1,
            num_workers: 1,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            bounds: super::EpochPlanBounds {
                best_incumbent: Some(&inc),
                best_dual_bound: Some(&lb),
                incumbent_pool_len: 1,
            },
            telemetry: super::EpochPlanTelemetry {
                search_regime: test_regime(Some(&inc), Some(&lb), &m, &sched),
                search_metrics: &m,
                heur_scheduler: &sched,
                has_fresh_tree_frac_snapshot: true,
            },
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        let picked = plan
            .assignments
            .first()
            .expect("worker assignment")
            .tree_heur
            .expect("LNS tree rule should be due from root_lp / 2 with zero NodeLp");
        assert_eq!(picked.lns_class(), heur::LnsClass::Lns);
    }

    #[test]
    fn tree_rens_paces_by_fresh_snapshot_and_exponential_ledger_cooldown() {
        let mip_policy = policy::MipPolicy::default();
        let mut frontier = store::FrontierQueue::new(mip_policy.branch.node_selection);
        frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 1), 0));
        let mut paused = Vec::new();
        let mut sched = tree_scheduler();
        let mut m = metrics::Metrics::new();
        let wu = clock::DetClock::work_units_to_sub_ticks;
        m.record_phase(metrics::Phase::RootLp, wu(2_000_000));
        m.record_phase(metrics::Phase::NodeLp, wu(400_000));

        assert_eq!(
            super::tree_lp_axis_sub_ticks(true, wu(100_000), wu(200_000)),
            wu(200_000)
        );
        assert_eq!(
            super::tree_lp_axis_sub_ticks(false, wu(100_000), wu(200_000)),
            wu(100_000)
        );

        let rens_rule = heur::RuleFamily::Rens;
        // A root-stage sample prices one useful call well inside the tree LNS pool.
        sched.record_submip_reach(
            rens_rule,
            wu(64_000),
            heur::submip::SubMipReach::RootSolved {
                after_root_sub_ticks: wu(32_000),
                to_first_leaf_sub_ticks: Some(wu(32_000)),
                expired: false,
            },
        );
        // Without a fresh tree relaxation snapshot, tree Rens is skipped to avoid duplicating Stage 4.
        let s_stale = refreshed_scheduler(&m, &sched, None, None, 0, 2, &mip_policy);
        let plan_stale = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 3,
            num_workers: 2,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            bounds: super::EpochPlanBounds {
                best_incumbent: None,
                best_dual_bound: None,
                incumbent_pool_len: 0,
            },
            telemetry: super::EpochPlanTelemetry {
                search_regime: test_regime(None, None, &m, &s_stale),
                search_metrics: &m,
                heur_scheduler: &s_stale,
                has_fresh_tree_frac_snapshot: false,
            },
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        assert_ne!(
            plan_stale.assignments.last().and_then(|a| a.tree_heur),
            Some(rens_rule),
            "stale snapshot must not dispatch tree Rens"
        );

        for _ in 0..3 {
            sched.record_rule_outcome(
                heur::ExecutionStage::Tree,
                Some(rens_rule),
                scheduler::IncumbentOutcome::NoImprovement,
                0.0,
                wu(32_768),
                0,
            );
        }
        // Even after 3 prior calls, once fresh snapshot + cooldown allow, Rens remains eligible
        // (no hard count wall), and recording a tree LP checkpoint enforces exponential backoff.
        frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 2), 0));
        frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 20), 0));
        let s_allowed = refreshed_scheduler(&m, &sched, None, None, 0, 2, &mip_policy);
        let plan_allowed = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 3,
            num_workers: 2,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            bounds: super::EpochPlanBounds {
                best_incumbent: None,
                best_dual_bound: None,
                incumbent_pool_len: 0,
            },
            telemetry: super::EpochPlanTelemetry {
                search_regime: test_regime(None, None, &m, &s_allowed),
                search_metrics: &m,
                heur_scheduler: &s_allowed,
                has_fresh_tree_frac_snapshot: true,
            },
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        assert_eq!(
            plan_allowed.assignments.last().and_then(|a| a.tree_heur),
            Some(rens_rule),
            "fresh snapshot and elapsed cooldown must allow tree Rens without hard count cliff"
        );

        sched.record_rule_outcome(
            heur::ExecutionStage::Tree,
            Some(rens_rule),
            scheduler::IncumbentOutcome::NoImprovement,
            0.0,
            wu(1),
            wu(1_400_000),
        );
        frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 3), 0));
        frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 30), 0));
        let s_cooled = refreshed_scheduler(&m, &sched, None, None, 0, 2, &mip_policy);
        let plan_cooled = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 3,
            num_workers: 2,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            bounds: super::EpochPlanBounds {
                best_incumbent: None,
                best_dual_bound: None,
                incumbent_pool_len: 0,
            },
            telemetry: super::EpochPlanTelemetry {
                search_regime: test_regime(None, None, &m, &s_cooled),
                search_metrics: &m,
                heur_scheduler: &s_cooled,
                has_fresh_tree_frac_snapshot: true,
            },
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        assert_ne!(
            plan_cooled.assignments.last().and_then(|a| a.tree_heur),
            Some(rens_rule),
            "exponential miss backoff must pace subsequent tree Rens until NodeLp advances"
        );
    }

    #[test]
    fn multi_worker_decouples_standard_on_worker0_and_lns_on_trailing_worker() {
        let mip_policy = policy::MipPolicy::default();
        let mut frontier = store::FrontierQueue::new(mip_policy.branch.node_selection);
        for seq in 1..=4 {
            frontier.push(store::StoredNode::root(space_node::NodeId::new(0, seq), 0));
        }
        let mut paused = Vec::new();
        let base_sched = tree_scheduler();
        let mut m = metrics::Metrics::new();
        let wu = clock::DetClock::work_units_to_sub_ticks;
        m.merge_delta(&metrics::MetricsDelta {
            nodes_processed: 64,
            ..Default::default()
        });
        m.record_phase(metrics::Phase::RootLp, wu(64_000));
        m.record_phase(metrics::Phase::NodeLp, wu(64_000));

        // Epoch 1 starts on a Standard rule, while Rens/Rins (Lns) is also due.
        // Multi-worker planning must give Worker 0 a Standard rule on NodeBatch AND
        // trailing Worker 3 an LNS HeuristicRule without Worker 0 stealing LNS.
        let sched = refreshed_scheduler(&m, &base_sched, None, None, 0, 4, &mip_policy);
        let plan = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 1,
            num_workers: 4,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            bounds: super::EpochPlanBounds {
                best_incumbent: None,
                best_dual_bound: None,
                incumbent_pool_len: 0,
            },
            telemetry: super::EpochPlanTelemetry {
                search_regime: test_regime(None, None, &m, &sched),
                search_metrics: &m,
                heur_scheduler: &sched,
                has_fresh_tree_frac_snapshot: true,
            },
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        assert_eq!(plan.assignments.len(), 4);
        let w0 = plan.assignments.first().expect("w0");
        assert_eq!(w0.kind, search::EpochTaskKind::NodeBatch);
        let w0_heur = w0.tree_heur.expect("Worker 0 takes due Standard rule");
        assert_eq!(w0_heur.lns_class(), heur::LnsClass::Standard);

        let w3 = plan.assignments.get(3).expect("w3");
        match w3.kind {
            search::EpochTaskKind::HeuristicRule(rule) => {
                assert_eq!(rule.lns_class(), heur::LnsClass::Lns);
                assert_eq!(w3.tree_heur, Some(rule));
            }
            other => panic!("trailing worker must run LNS HeuristicRule, got {other:?}"),
        }

        // When only 1 frontier node exists and LNS is due, Worker 0 must not steal LNS.
        let mut single_frontier = store::FrontierQueue::new(mip_policy.branch.node_selection);
        let mut deep_node = store::StoredNode::root(space_node::NodeId::new(0, 10), 0);
        deep_node.tree.depth = 3;
        single_frontier.push(deep_node);
        let plan_one = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 3,
            num_workers: 4,
            frontier: &mut single_frontier,
            paused_tasks: &mut paused,
            bounds: super::EpochPlanBounds {
                best_incumbent: None,
                best_dual_bound: None,
                incumbent_pool_len: 0,
            },
            telemetry: super::EpochPlanTelemetry {
                search_regime: test_regime(None, None, &m, &sched),
                search_metrics: &m,
                heur_scheduler: &sched,
                has_fresh_tree_frac_snapshot: true,
            },
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        assert_eq!(
            plan_one.assignments.len(),
            2,
            "Worker 0 takes NodeBatch and trailing Worker 3 takes HeuristicRule"
        );
        let w0_one = plan_one.assignments.first().expect("w0");
        assert_eq!(w0_one.kind, search::EpochTaskKind::NodeBatch);
        if let Some(rule) = w0_one.tree_heur {
            assert_eq!(rule.lns_class(), heur::LnsClass::Standard);
        }
        let trailing = plan_one.assignments.get(1).expect("w3");
        assert_eq!(trailing.worker_id, clock::WorkerId::new(3));
        assert_eq!(
            trailing.kind,
            search::EpochTaskKind::HeuristicRule(heur::RuleFamily::Rens)
        );
    }

    #[test]
    fn strong_branch_probe_on_shallow_single_node_retains_worker0_standard_slot() {
        let mip_policy = policy::MipPolicy::default();
        let mut frontier = store::FrontierQueue::new(mip_policy.branch.node_selection);
        frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 1), 0));
        let mut paused = Vec::new();
        let base_sched = tree_scheduler();
        let mut m = metrics::Metrics::new();
        let wu = clock::DetClock::work_units_to_sub_ticks;
        m.merge_delta(&metrics::MetricsDelta {
            nodes_processed: 64,
            ..Default::default()
        });
        m.record_phase(metrics::Phase::RootLp, wu(64_000));
        m.record_phase(metrics::Phase::NodeLp, wu(64_000));

        let sched = refreshed_scheduler(&m, &base_sched, None, None, 0, 4, &mip_policy);
        let plan = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 1,
            num_workers: 4,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            bounds: super::EpochPlanBounds {
                best_incumbent: None,
                best_dual_bound: None,
                incumbent_pool_len: 0,
            },
            telemetry: super::EpochPlanTelemetry {
                search_regime: test_regime(None, None, &m, &sched),
                search_metrics: &m,
                heur_scheduler: &sched,
                has_fresh_tree_frac_snapshot: true,
            },
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        let w0 = plan.assignments.first().expect("w0");
        assert_eq!(w0.kind, search::EpochTaskKind::StrongBranchProbe);
        let w0_heur = w0
            .tree_heur
            .expect("Worker 0 must retain Standard heuristic rule during StrongBranchProbe");
        assert_eq!(w0_heur.lns_class(), heur::LnsClass::Standard);
    }

    /// Tree LNS admission follows one measured useful call with no fixed floor: across sub-MIP
    /// costs from far below to far above the old floor and node LP scales, the planner admits an
    /// LNS rule exactly when the LNS pool covers the cheapest due rule's call, and grants at least it.
    #[test]
    fn tree_lns_admission_tracks_measured_useful_call_across_a_ladder() {
        let mip_policy = policy::MipPolicy::default();
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let inc = crate::test_support::incumbent(
            heur::PrimalCandidate {
                values: Vec::new(),
                objective: number::Rational::from(200_i128),
                source: heur::CandidateSource::Rounding,
                rule: None,
            },
            Vec::new(),
        );
        let lb = number::Rational::from(100_i128);
        let lns_rules = [
            heur::RuleFamily::Rens,
            heur::RuleFamily::Rins,
            heur::RuleFamily::Crossover,
            heur::RuleFamily::Dins,
            heur::RuleFamily::LocalBranching,
            heur::RuleFamily::Proximity,
        ];
        let mut admitted = [false; 2];
        for call_wu in [500_u64, 4_000, 32_768, 250_000, 2_000_000] {
            for node_lp_wu in [10_000_u64, 100_000, 4_000_000] {
                let mut base_sched = tree_scheduler();
                for rule in lns_rules {
                    base_sched.record_submip_reach(
                        rule,
                        wu(call_wu),
                        heur::submip::SubMipReach::RootSolved {
                            after_root_sub_ticks: wu(call_wu / 2),
                            to_first_leaf_sub_ticks: Some(wu(call_wu / 2)),
                            expired: false,
                        },
                    );
                }
                let mut m = metrics::Metrics::new();
                m.record_phase(metrics::Phase::RootLp, wu(node_lp_wu));
                m.record_phase(metrics::Phase::NodeLp, wu(node_lp_wu));
                let sched =
                    refreshed_scheduler(&m, &base_sched, Some(&inc), Some(&lb), 1, 1, &mip_policy);
                let need = lns_rules
                    .iter()
                    .map(|&r| {
                        super::tree_lns_need_sub_ticks(
                            r,
                            super::TreeRuleCosts::default(),
                            &m,
                            &sched,
                            &mip_policy.heur.submip,
                        )
                    })
                    .min()
                    .unwrap_or(0);
                assert_eq!(need, wu(call_wu));
                let mut frontier = store::FrontierQueue::new(mip_policy.branch.node_selection);
                frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 1), 0));
                let mut paused = Vec::new();
                let input = super::EpochPlanInput {
                    epoch_index: 2,
                    num_workers: 1,
                    frontier: &mut frontier,
                    paused_tasks: &mut paused,
                    bounds: super::EpochPlanBounds {
                        best_incumbent: Some(&inc),
                        best_dual_bound: Some(&lb),
                        incumbent_pool_len: 1,
                    },
                    telemetry: super::EpochPlanTelemetry {
                        search_regime: test_regime(Some(&inc), Some(&lb), &m, &sched),
                        search_metrics: &m,
                        heur_scheduler: &sched,
                        has_fresh_tree_frac_snapshot: true,
                    },
                    mip_policy: &mip_policy,
                    rule_costs: super::TreeRuleCosts::default(),
                };
                let lns = super::select_due_tree_rule(&input, Some(heur::LnsClass::Lns));
                let pool = sched.lns_pool_credit_sub_ticks();
                match lns {
                    Some((_, cap)) => {
                        assert!(
                            pool >= need,
                            "admitted beyond the pool ({call_wu}, {node_lp_wu})"
                        );
                        assert!(cap >= need);
                        admitted[0] = true;
                    }
                    None => {
                        assert!(
                            pool < need,
                            "starved an affordable call ({call_wu}, {node_lp_wu})"
                        );
                        admitted[1] = true;
                    }
                }
            }
        }
        assert_eq!(
            admitted,
            [true, true],
            "the ladder covers both sides of the rule"
        );
    }

    #[test]
    fn tree_lns_nominal_gap_respects_min_floor_before_and_after_first_miss() {
        let mip_policy = policy::MipPolicy::default();
        let mut frontier = store::FrontierQueue::new(mip_policy.branch.node_selection);
        frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 1), 0));
        let mut paused = Vec::new();
        let mut sched = tree_scheduler();
        let mut m = metrics::Metrics::new();
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let rins = heur::RuleFamily::Rins;
        let need = |m: &metrics::Metrics, s: &scheduler::HeurScheduler| {
            super::tree_lns_need_sub_ticks(
                rins,
                super::TreeRuleCosts::default(),
                m,
                s,
                &mip_policy.heur.submip,
            )
        };

        m.record_phase(metrics::Phase::RootLp, wu(64_000));
        m.record_phase(metrics::Phase::NodeLp, wu(64_000));

        let inc = crate::test_support::incumbent(
            heur::PrimalCandidate {
                values: Vec::new(),
                objective: number::Rational::from(110_i128),
                source: heur::CandidateSource::Rounding,
                rule: None,
            },
            Vec::new(),
        );
        let lb = number::Rational::from(100_i128);
        // Root-stage samples seed the tree's useful-call cost.
        sched.record_submip_reach(
            rins,
            wu(48_000),
            heur::submip::SubMipReach::RootSolved {
                after_root_sub_ticks: wu(16_000),
                to_first_leaf_sub_ticks: Some(wu(16_000)),
                expired: false,
            },
        );
        let min_lns = need(&m, &sched);
        assert_eq!(min_lns, wu(48_000));

        // Initial Nominal-gap attempt must select Rins with at least one useful call.
        let s0 = refreshed_scheduler(&m, &sched, Some(&inc), Some(&lb), 1, 2, &mip_policy);
        let plan_initial = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 1,
            num_workers: 2,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            bounds: super::EpochPlanBounds {
                best_incumbent: Some(&inc),
                best_dual_bound: Some(&lb),
                incumbent_pool_len: 1,
            },
            telemetry: super::EpochPlanTelemetry {
                search_regime: test_regime(Some(&inc), Some(&lb), &m, &s0),
                search_metrics: &m,
                heur_scheduler: &s0,
                has_fresh_tree_frac_snapshot: true,
            },
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        let w1_init = plan_initial.assignments.last().expect("w1_init");
        assert_eq!(w1_init.tree_heur, Some(rins));
        assert!(w1_init.tree_heur_cap_sub_ticks >= Some(min_lns));

        // Record 1st miss on Rins (while putting peer LNS rules on cooldown) and advance NodeLp.
        for rule in [
            rins,
            heur::RuleFamily::Rens,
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
                wu(32_768),
                wu(96_000),
            );
        }
        m.record_phase(metrics::Phase::NodeLp, wu(100_000));

        frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 2), 0));
        let s1 = refreshed_scheduler(&m, &sched, Some(&inc), Some(&lb), 1, 2, &mip_policy);
        let plan_after_miss = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 1,
            num_workers: 2,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            bounds: super::EpochPlanBounds {
                best_incumbent: Some(&inc),
                best_dual_bound: Some(&lb),
                incumbent_pool_len: 1,
            },
            telemetry: super::EpochPlanTelemetry {
                search_regime: test_regime(Some(&inc), Some(&lb), &m, &s1),
                search_metrics: &m,
                heur_scheduler: &s1,
                has_fresh_tree_frac_snapshot: true,
            },
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        let picked_after = plan_after_miss
            .assignments
            .last()
            .expect("w1_after")
            .tree_heur;
        if let Some((_, cap)) = plan_after_miss
            .assignments
            .last()
            .and_then(|a| a.tree_heur.zip(a.tree_heur_cap_sub_ticks))
        {
            assert!(
                cap >= need(&m, &s1),
                "epoch planner must never schedule an LNS rule below one useful call"
            );
        } else {
            assert!(picked_after.is_none());
        }

        // Once LP scales and cooldown elapses, Rins is eligible again.
        m.record_phase(metrics::Phase::RootLp, wu(336_000));
        m.record_phase(metrics::Phase::NodeLp, wu(236_000));
        frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 3), 0));
        let s2 = refreshed_scheduler(&m, &sched, Some(&inc), Some(&lb), 1, 2, &mip_policy);
        let plan_high_lp = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 1,
            num_workers: 2,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            bounds: super::EpochPlanBounds {
                best_incumbent: Some(&inc),
                best_dual_bound: Some(&lb),
                incumbent_pool_len: 1,
            },
            telemetry: super::EpochPlanTelemetry {
                search_regime: test_regime(Some(&inc), Some(&lb), &m, &s2),
                search_metrics: &m,
                heur_scheduler: &s2,
                has_fresh_tree_frac_snapshot: true,
            },
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        assert_eq!(
            plan_high_lp.assignments.last().expect("w1_high").tree_heur,
            Some(rins)
        );
    }

    #[test]
    fn scheduler_removes_static_no_inc_ring_restriction_and_is_prefix_deterministic() {
        let mip_policy = policy::MipPolicy::default();
        let mut base_sched = tree_scheduler();
        let mut m = metrics::Metrics::new();
        let wu = clock::DetClock::work_units_to_sub_ticks;
        m.merge_delta(&metrics::MetricsDelta {
            nodes_processed: 64,
            ..Default::default()
        });
        m.record_phase(metrics::Phase::RootLp, wu(64_000));
        m.record_phase(metrics::Phase::NodeLp, wu(64_000));

        // Give Dive(BasisRoom) a verified hit and put other Standard rules behind.
        let basis_room = heur::RuleFamily::Dive(milp_model::kernel::dive::DiveArm::BasisRoom);
        for rule in heur::RuleFamily::ALL {
            if rule.lns_class() == heur::LnsClass::Standard && rule != basis_room {
                base_sched.record_rule_outcome(
                    heur::ExecutionStage::Tree,
                    Some(rule),
                    scheduler::IncumbentOutcome::NoImprovement,
                    0.0,
                    wu(512),
                    0,
                );
            }
        }
        base_sched.record_rule_outcome(
            heur::ExecutionStage::Tree,
            Some(basis_room),
            scheduler::IncumbentOutcome::FoundIncumbent,
            0.5,
            wu(512),
            0,
        );

        let mut f1 = store::FrontierQueue::new(mip_policy.branch.node_selection);
        f1.push(store::StoredNode::root(space_node::NodeId::new(0, 1), 0));
        let mut f2 = f1.clone();
        let mut p1 = Vec::new();
        let mut p2 = Vec::new();

        let s1 = refreshed_scheduler(&m, &base_sched, None, None, 0, 1, &mip_policy);
        let plan1 = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 1,
            num_workers: 1,
            frontier: &mut f1,
            paused_tasks: &mut p1,
            bounds: super::EpochPlanBounds {
                best_incumbent: None,
                best_dual_bound: None,
                incumbent_pool_len: 0,
            },
            telemetry: super::EpochPlanTelemetry {
                search_regime: test_regime(None, None, &m, &s1),
                search_metrics: &m,
                heur_scheduler: &s1,
                has_fresh_tree_frac_snapshot: false,
            },
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        assert_eq!(
            plan1.assignments.first().and_then(|a| a.tree_heur),
            Some(basis_room),
            "all Standard rules compete via ROI"
        );

        let mut high_limit_policy = mip_policy;
        high_limit_policy.execution.work_limit =
            Some(policy::DetBudget::from_sub_ticks(wu(10_000_000)));
        let s2 = refreshed_scheduler(&m, &base_sched, None, None, 0, 1, &high_limit_policy);
        let plan2 = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 1,
            num_workers: 1,
            frontier: &mut f2,
            paused_tasks: &mut p2,
            bounds: super::EpochPlanBounds {
                best_incumbent: None,
                best_dual_bound: None,
                incumbent_pool_len: 0,
            },
            telemetry: super::EpochPlanTelemetry {
                search_regime: test_regime(None, None, &m, &s2),
                search_metrics: &m,
                heur_scheduler: &s2,
                has_fresh_tree_frac_snapshot: false,
            },
            mip_policy: &high_limit_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        assert_eq!(plan1.assignments, plan2.assignments);
    }

    #[test]
    fn tree_cuts_budget_honors_cut_strategy_and_custom_work_cap_floor_in_plan_epoch() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let mut m = metrics::Metrics::new();
        m.record_phase(metrics::Phase::RootLp, wu(100_000));
        m.record_phase(metrics::Phase::NodeLp, wu(400_000));
        // 40,000 WU spent with 400,000 WU NodeLp and wide-gap regime weighting:
        // Conservative (4% * ~0.68 + 16,384 ~= 27,200) -> denied;
        // Aggressive (12.5% * ~0.68 + 16,384 ~= 50,300) -> allowed;
        // Conservative + custom work_cap_floor (256 ticks => 65,536 WU floor) -> allowed.
        m.record_phase(metrics::Phase::TreeCuts, wu(40_000));
        let base_sched = tree_scheduler();
        let lb = number::Rational::from(100_i128);
        let inc = crate::test_support::incumbent(
            heur::PrimalCandidate {
                values: Vec::new(),
                objective: number::Rational::from(200_i128),
                source: heur::CandidateSource::Rounding,
                rule: None,
            },
            Vec::new(),
        );
        let reg = test_regime(Some(&inc), Some(&lb), &m, &base_sched);

        let plan_with_policy = |cuts: policy::CutsPolicy, depth: u32| {
            let mut mip_policy = policy::MipPolicy::default();
            mip_policy.cuts = cuts;
            let sched =
                refreshed_scheduler(&m, &base_sched, Some(&inc), Some(&lb), 1, 1, &mip_policy);
            let mut frontier = store::FrontierQueue::new(mip_policy.branch.node_selection);
            let mut node = store::StoredNode::root(space_node::NodeId::new(0, 1), 0);
            node.tree.depth = depth;
            node.bound.lower = Some(lb.clone());
            frontier.push(node);
            let mut paused = Vec::new();
            let plan = super::plan_epoch(super::EpochPlanInput {
                epoch_index: 2,
                num_workers: 1,
                frontier: &mut frontier,
                paused_tasks: &mut paused,
                bounds: super::EpochPlanBounds {
                    best_incumbent: Some(&inc),
                    best_dual_bound: Some(&lb),
                    incumbent_pool_len: 1,
                },
                telemetry: super::EpochPlanTelemetry {
                    search_regime: reg,
                    search_metrics: &m,
                    heur_scheduler: &sched,
                    has_fresh_tree_frac_snapshot: false,
                },
                mip_policy: &mip_policy,
                rule_costs: super::TreeRuleCosts::default(),
            });
            plan.assignments.first().expect("w0").apply_tree_cuts
        };

        let mut cons = policy::CutsPolicy::default();
        cons.strategy = policy::CutStrategy::Conservative;
        let mut aggr = policy::CutsPolicy::default();
        aggr.strategy = policy::CutStrategy::Aggressive;
        let mut custom_floor = cons;
        custom_floor.budget.work_cap_floor = policy::DetBudget::from_ticks(256);

        assert!(!plan_with_policy(cons, 12));
        assert!(plan_with_policy(aggr, 12));
        assert!(plan_with_policy(custom_floor, 12));
        assert!(plan_with_policy(aggr, 24));
    }

    #[test]
    fn crossover_is_gated_by_incumbent_pool_len_in_plan_epoch() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let mip_policy = policy::MipPolicy::default();
        let mut base_sched = tree_scheduler();
        let mut m = metrics::Metrics::new();
        m.record_phase(metrics::Phase::RootLp, wu(100_000));
        m.record_phase(metrics::Phase::NodeLp, wu(100_000));
        let lb = number::Rational::from(100_i128);
        let inc = crate::test_support::incumbent(
            heur::PrimalCandidate {
                values: Vec::new(),
                objective: number::Rational::from(150_i128),
                source: heur::CandidateSource::Rounding,
                rule: None,
            },
            Vec::new(),
        );
        let reg = test_regime(Some(&inc), Some(&lb), &m, &base_sched);

        for rule in heur::RuleFamily::ALL {
            if rule.lns_class() == heur::LnsClass::Lns && rule != heur::RuleFamily::Crossover {
                base_sched.record_rule_outcome(
                    heur::ExecutionStage::Tree,
                    Some(rule),
                    scheduler::IncumbentOutcome::NoImprovement,
                    0.0,
                    wu(1),
                    wu(150_000),
                );
            }
        }

        let plan_for_pool = |pool_len: usize| {
            let sched = refreshed_scheduler(
                &m,
                &base_sched,
                Some(&inc),
                Some(&lb),
                pool_len,
                2,
                &mip_policy,
            );
            let mut frontier = store::FrontierQueue::new(mip_policy.branch.node_selection);
            frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 1), 0));
            let mut paused = Vec::new();
            let plan = super::plan_epoch(super::EpochPlanInput {
                epoch_index: 2,
                num_workers: 2,
                frontier: &mut frontier,
                paused_tasks: &mut paused,
                bounds: super::EpochPlanBounds {
                    best_incumbent: Some(&inc),
                    best_dual_bound: Some(&lb),
                    incumbent_pool_len: pool_len,
                },
                telemetry: super::EpochPlanTelemetry {
                    search_regime: reg,
                    search_metrics: &m,
                    heur_scheduler: &sched,
                    has_fresh_tree_frac_snapshot: true,
                },
                mip_policy: &mip_policy,
                rule_costs: super::TreeRuleCosts::default(),
            });
            plan.assignments.last().and_then(|a| a.tree_heur)
        };

        assert_ne!(plan_for_pool(0), Some(heur::RuleFamily::Crossover));
        assert_ne!(plan_for_pool(1), Some(heur::RuleFamily::Crossover));
        assert_eq!(plan_for_pool(2), Some(heur::RuleFamily::Crossover));
    }

    #[test]
    fn heur_scheduler_credit_continuity_and_non_default_configs() {
        use milp_heur::scheduler;
        use milp_model::kernel::regime;

        struct StaticCostModel(u64, u64);

        impl scheduler::TreeCostModel for StaticCostModel {
            fn min_useful_sub_ticks(&self, _rule: heur::RuleFamily) -> u64 {
                self.0
            }

            fn lns_need_sub_ticks(&self, _rule: heur::RuleFamily) -> u64 {
                self.1
            }
        }

        let wu = clock::DetClock::work_units_to_sub_ticks;
        let cfg = scheduler::SchedulerConfig::default();
        let hp = policy::HeurPolicy::default();
        let r_open = regime::SearchRegime::default();

        // 1. Prefix determinism and proportional LP replenishment.
        for l_wu in [4_096_u64, 16_384, 65_536] {
            let mut two = scheduler::HeurScheduler::new(cfg);
            let _ = two.grant_live_dive_credit(wu(l_wu), &r_open, &hp);
            let g_two = two.grant_live_dive_credit(wu(l_wu.saturating_mul(2)), &r_open, &hp);

            let mut one = scheduler::HeurScheduler::new(cfg);
            let _ = one.grant_live_dive_credit(0, &r_open, &hp);
            let g_one = one.grant_live_dive_credit(wu(l_wu.saturating_mul(2)), &r_open, &hp);
            assert_eq!(g_two.map(|g| g.arm), g_one.map(|g| g.arm));

            let mut m = metrics::Metrics::new();
            m.record_phase(metrics::Phase::NodeLp, wu(l_wu));
            let mut s = scheduler::HeurScheduler::new(cfg);
            s.refresh_credits(&m, &r_open, &hp, 0, 0, 1);
            assert!(s.std_pool_credit_sub_ticks() > cfg.std_initial_credit_sub_ticks);
            assert!(s.lns_pool_credit_sub_ticks() > cfg.lns_initial_credit_sub_ticks);
        }

        // 2. Smooth miss throttling without zeroing out past K calls.
        let mut sched_m = scheduler::HeurScheduler::default();
        let r_abs = regime::SearchRegime::from_f64_bounds_and_metrics(
            None,
            None,
            Some(10.0),
            &metrics::Metrics::new(),
            0,
            regime::RegimeConfig::default(),
        );
        let rule = heur::RuleFamily::FeasibilityJump;
        let ctx_at = |lp_wu: u64| scheduler::RuleScoreContext {
            lp_axis_sub_ticks: wu(lp_wu),
            cooldown_sub_ticks: wu(16_384),
            expected_cost_sub_ticks: wu(1_024),
        };
        let mut prev_score = sched_m.score_rule(rule, &r_abs, ctx_at(16_384));
        for k in 1_u64..=12 {
            sched_m.record_rule_outcome(
                heur::ExecutionStage::Tree,
                Some(rule),
                scheduler::IncumbentOutcome::NoImprovement,
                0.0,
                wu(1_024),
                wu(16_384 * k),
            );
            let score = sched_m.score_rule(rule, &r_abs, ctx_at(16_384 * k));
            assert!(score > 0.0 && score < prev_score);
            prev_score = score;
        }

        // 3. Continuous pool credits across Absent -> Wide -> Tight gap transition.
        let mut m_gap = metrics::Metrics::new();
        m_gap.record_phase(metrics::Phase::RootLp, wu(32_768));
        m_gap.record_phase(metrics::Phase::NodeLp, wu(32_768));
        let mk_sched = |ub: Option<f64>, c: scheduler::SchedulerConfig| {
            let r = regime::SearchRegime::from_f64_bounds_and_metrics(
                ub,
                ub.map(|_| 0),
                Some(100.0),
                &m_gap,
                0,
                regime::RegimeConfig::default(),
            );
            let mut s = scheduler::HeurScheduler::new(c);
            s.refresh_credits(&m_gap, &r, &hp, 0, 1, 1);
            (r, s)
        };
        let (_, s_absent) = mk_sched(None, cfg);
        let (_, s_wide) = mk_sched(Some(10_000.0), cfg);
        assert!(
            s_wide.lns_pool_credit_sub_ticks() * 10 >= s_absent.lns_pool_credit_sub_ticks() * 9
        );
        let cost_model = StaticCostModel(wu(1_024), wu(16_384));
        let mut prev_lns = s_absent.lns_pool_credit_sub_ticks();
        for ub in [10_000.0_f64, 500.0, 200.0, 120.0, 102.0, 100.1] {
            let (r, s) = mk_sched(Some(ub), cfg);
            assert!(s.lns_pool_credit_sub_ticks() <= prev_lns);
            prev_lns = s.lns_pool_credit_sub_ticks();
            let picked = s.select_best_tree_rule(&scheduler::TreeSelectionRequest {
                class_filter: Some(heur::LnsClass::Lns),
                node_lp_sub_ticks: wu(32_768),
                root_lp_sub_ticks: wu(32_768),
                frac_snapshot_freshness: scheduler::SnapshotFreshness::Fresh,
                regime: &r,
                heur_policy: &hp,
                cost_model: &cost_model,
                incumbent_pool_len: 1,
            });
            assert!(picked.is_some());
        }

        // 4. Non-default SchedulerConfig exercise across ALL 13 fields.
        let cfg_hi = scheduler::SchedulerConfig {
            std_lp_share_min: 0.15,
            std_lp_share_max: 0.45,
            lns_lp_share_min: 0.25,
            lns_lp_share_max: 0.55,
            std_initial_credit_sub_ticks: wu(50_000),
            lns_initial_credit_sub_ticks: wu(400_000),
            live_dive_lp_share: 0.40,
            live_dive_min_sub_ticks: wu(4_096),
            live_dive_max_sub_ticks: wu(12_000),
            roi_ema_alpha: 0.90,
            gap_decay_rate: 4.00,
            max_miss_backoff_shift: 1,
            max_lns_backoff_shift: 1,
        };
        let (_, s_def_o) = mk_sched(None, cfg);
        let (_, s_hi_o) = mk_sched(None, cfg_hi);
        let (r_tight, s_def_t) = mk_sched(Some(101.0), cfg);
        let (_, s_hi_t) = mk_sched(Some(101.0), cfg_hi);
        assert!(s_hi_o.std_pool_credit_sub_ticks() > s_def_o.std_pool_credit_sub_ticks());
        assert!(s_hi_o.lns_pool_credit_sub_ticks() > s_def_o.lns_pool_credit_sub_ticks());
        assert!(s_hi_t.std_pool_credit_sub_ticks() > s_def_t.std_pool_credit_sub_ticks());
        assert!(s_hi_t.lns_pool_credit_sub_ticks() > s_def_t.lns_pool_credit_sub_ticks());

        let mut s_dive = s_hi_o;
        let gd = s_dive
            .grant_live_dive_credit(wu(200_000), &r_abs, &hp)
            .expect("gd");
        assert!(
            (cfg_hi.live_dive_min_sub_ticks..=cfg_hi.live_dive_max_sub_ticks)
                .contains(&gd.budget_sub_ticks)
        );

        let rule_lns = heur::RuleFamily::Rins;
        let mut s_fast = scheduler::HeurScheduler::new(cfg_hi);
        let mut s_slow = scheduler::HeurScheduler::new(scheduler::SchedulerConfig {
            roi_ema_alpha: 0.05,
            gap_decay_rate: 0.25,
            max_miss_backoff_shift: 6,
            max_lns_backoff_shift: 5,
            ..cfg
        });
        s_fast.record_rule_outcome(
            heur::ExecutionStage::Tree,
            Some(rule),
            scheduler::IncumbentOutcome::FoundIncumbent,
            1.0,
            wu(1_024),
            wu(1_024),
        );
        s_slow.record_rule_outcome(
            heur::ExecutionStage::Tree,
            Some(rule),
            scheduler::IncumbentOutcome::FoundIncumbent,
            1.0,
            wu(1_024),
            wu(1_024),
        );
        assert!(s_fast.account(rule).ema_roi > s_slow.account(rule).ema_roi);
        let ctx = ctx_at(10_000);
        assert!(s_slow.score_rule(rule, &r_tight, ctx) > s_fast.score_rule(rule, &r_tight, ctx));
        for _ in 0..5 {
            for r in [rule, rule_lns] {
                s_fast.record_rule_outcome(
                    heur::ExecutionStage::Tree,
                    Some(r),
                    scheduler::IncumbentOutcome::NoImprovement,
                    0.0,
                    wu(1_024),
                    wu(10_000),
                );
                s_slow.record_rule_outcome(
                    heur::ExecutionStage::Tree,
                    Some(r),
                    scheduler::IncumbentOutcome::NoImprovement,
                    0.0,
                    wu(1_024),
                    wu(10_000),
                );
            }
        }
        assert!(s_fast.score_rule(rule, &r_abs, ctx) > s_slow.score_rule(rule, &r_abs, ctx));
        assert!(
            s_fast.score_rule(rule_lns, &r_tight, ctx) > s_slow.score_rule(rule_lns, &r_tight, ctx)
        );
    }
}
