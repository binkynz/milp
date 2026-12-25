//! Pure deterministic barrier epoch planning matching `specs/EpochCoordinator.tla`.

use milp_core::clock;
use milp_core::util;
use milp_exact::number;
use milp_heur::{self as heur, dive, scheduler, verify};
use milp_model::kernel::{cert_policy, metrics, model, propagation, regime};
use milp_model::policy;

use crate as search;
use crate::branch::{store, trail};
use crate::commit::open_work;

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
    let horizon = util::sat_u64(dive::planning_depth(heur_pol));

    (lp_ref / 16).min(costs.call_sub_ticks(rule, horizon, search_metrics))
}

/// Independent baseline floor (sub-ticks) for the strong-branching work share subtracted when
/// computing [`matched_lns_sub_ticks`]. Kept separate from strong-branching warmup policy so
/// changes to branching budgets cannot silently alter LNS sub-MIP grants.
const LNS_SB_BASELINE_FLOOR_SUB_TICKS: u64 = clock::DetClock::work_units_to_sub_ticks(16_384);

/// Independent baseline strong-branching work (sub-ticks) before excess is matched by LNS:
/// one quarter of the sum of tree LP work (root LP counted at most once over) and
/// [`LNS_SB_BASELINE_FLOOR_SUB_TICKS`].
#[must_use]
pub(super) fn lns_sb_baseline_sub_ticks(search_metrics: &metrics::Metrics) -> u64 {
    let root_lp_sub = search_metrics.phase_sub_ticks(metrics::Phase::RootLp);
    let node_lp_sub = search_metrics.phase_sub_ticks(metrics::Phase::NodeLp);
    let effective_lp_sub = node_lp_sub
        .saturating_add(root_lp_sub.min(node_lp_sub))
        .saturating_add(LNS_SB_BASELINE_FLOOR_SUB_TICKS);

    (effective_lp_sub / 4).max(1)
}

/// Work (sub-ticks) granted to tree sub-MIPs on top of their LP-work share: the strong-branching
/// work beyond [`lns_sb_baseline_sub_ticks`], weighted by `1 - normalized_gap`. The weight is `0`
/// without an incumbent or dual bound and nears `1` as the gap closes. The LP share shrinks with
/// the gap, so a search that branches expensively under a nearly tight bound would otherwise barely
/// look for the better incumbent that closes it.
///
/// This is a ceiling on work over the level's lifetime, not a per-epoch grant: each barrier
/// recomputes it from the level's cumulative counters, so a tick of excess is matched at most once.
#[must_use]
pub(crate) fn matched_lns_sub_ticks(
    search_metrics: &metrics::Metrics,
    search_regime: &regime::SearchRegime,
) -> u64 {
    let excess = search_metrics
        .phase_sub_ticks(metrics::Phase::StrongBranching)
        .saturating_sub(lns_sb_baseline_sub_ticks(search_metrics));
    let weight = (1.0 - search_regime.normalized_gap()).clamp(0.0, 1.0);

    util::f64_to_u64_clamped((excess as f64 * weight).round()).min(excess)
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

impl PausedNodeRecord {
    /// Pauses `node` in `kind`, checkpointing its current bound, depth and generation.
    pub(crate) fn from_node(
        worker_id: clock::WorkerId,
        node: store::StoredNode,
        kind: store::PausedTaskKind,
    ) -> Self {
        Self {
            task: store::PausedTask::new(
                worker_id,
                node.id,
                node.bound.lower.clone(),
                node.tree.depth,
                node.tree.generation,
                kind,
            ),
            node,
        }
    }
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

/// Incumbent, dual bound, and pool count read by [`plan_epoch_with_tracker`].
pub(crate) struct EpochPlanBounds<'a> {
    pub(crate) best_incumbent: Option<&'a search::IncumbentRecord>,
    pub(crate) best_dual_bound: Option<&'a number::Rational>,
    pub(crate) incumbent_pool_len: usize,
}

/// Regime estimate, metrics, scheduler, and snapshot freshness read by [`plan_epoch_with_tracker`].
pub(crate) struct EpochPlanTelemetry<'a> {
    pub(crate) search_regime: regime::SearchRegime,
    pub(crate) search_metrics: &'a metrics::Metrics,
    pub(crate) heur_scheduler: &'a scheduler::HeurScheduler,
    pub(crate) has_fresh_tree_frac_snapshot: bool,
}

/// Bundled deterministic coordinator state consumed by [`plan_epoch_with_tracker`].
pub(crate) struct EpochPlanInput<'a> {
    pub(crate) epoch_index: u64,
    pub(crate) num_workers: usize,
    pub(crate) open: &'a mut open_work::OpenWork,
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

/// Plans one epoch purely from deterministic coordinator state using the persistent
/// `tree_family_tracker` for per-family cooldown eligibility feedback.
pub(crate) fn plan_epoch_with_tracker(
    input: EpochPlanInput<'_>,
    tree_family_tracker: &milp_cuts::control::tree_policy::TreeFamilyTracker,
) -> EpochPlan {
    input
        .open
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
        if let Some(paused) = input.open.take_paused_for(wid) {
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
        if let Some(node) = input.open.pop_queued() {
            let apply_cuts =
                cuts_enabled_in_tree && is_tree_node_eligible(&input, &node, tree_family_tracker);
            let task_kind = if workers > 1 && input.open.queued_len() == 0 && node.tree.depth < 2 {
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
mod tests;
