//! Pure deterministic barrier epoch planning matching `specs/EpochCoordinator.tla`.

use milp_core::clock;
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

/// Prior cost (sub-ticks) of one useful tree call of `rule` before empirical samples exist:
/// setup plus [`dive::min_useful_lp_steps`] LP steps (LP-backed) or one sweep (LP-free).
/// After the first non-zero-work call, the scheduler's unified allowance formula replaces this
/// prior with `2 * w_spent / n`.
#[must_use]
pub(crate) fn min_useful_tree_cost_sub_ticks(
    rule: heur::RuleFamily,
    costs: TreeRuleCosts,
    search_metrics: &metrics::Metrics,
    heur_pol: &policy::HeurPolicy,
) -> u64 {
    let steps = if is_lp_backed(rule) {
        dive::min_useful_lp_steps(heur_pol)
    } else {
        1
    };

    costs.call_sub_ticks(rule, steps, search_metrics).max(1)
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
    /// Root-stage `Phase::SubMip` work exempt from the tree global-cap numerator.
    pub(crate) exempt_sub_mip_sub_ticks: u64,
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

/// A tree rule picked for one slot, with its work cap and how the slot runs it.
type HeurPick = (heur::RuleFamily, u64, TreeHeurMode);

/// The tree heuristics due this epoch, each handed out at most once.
struct DueTreeRules {
    /// LNS or deferred-root rule of the trailing worker, or of a lone worker.
    trailing: Option<HeurPick>,
    trailing_assigned: bool,
    /// Standard rule of worker 0 when several workers run.
    standard: Option<HeurPick>,
    standard_assigned: bool,
}

/// Numerator of the global tree-heuristic-to-LP work ratio cap (`K_NUM / K_DEN`).
pub(super) const GLOBAL_TREE_HEUR_CAP_NUM: u128 = 1;
/// Denominator of the global tree-heuristic-to-LP work ratio cap (`K_NUM / K_DEN`).
pub(super) const GLOBAL_TREE_HEUR_CAP_DEN: u128 = 2;

/// Remaining global tree-heuristic admission headroom (sub-ticks) against
/// `(tree_heur + (sub_mip - exempt_sub_mip)) <= (K_NUM / K_DEN) * (root_lp + node_lp)`.
///
/// This is an admission gate evaluated at epoch planning, not a hard cumulative bound:
/// in-flight work, live dives, completion headroom, and post-search polish can exceed it.
/// `exempt_sub_mip_sub_ticks` excludes root-stage `Phase::SubMip` spend captured on tree entry
/// (`RootCarryover::sub_mip_sub_ticks`) and accumulated across root restarts. Post-search polish
/// (`commit::polish`) also records `Phase::SubMip` after the tree loop exits, so it is not
/// charged during tree epochs.
pub(crate) fn global_tree_heur_headroom_sub_ticks(
    search_metrics: &metrics::Metrics,
    exempt_sub_mip_sub_ticks: u64,
) -> u64 {
    let total_lp = search_metrics
        .phase_sub_ticks(metrics::Phase::RootLp)
        .saturating_add(search_metrics.phase_sub_ticks(metrics::Phase::NodeLp));
    let tree_sub_mip = search_metrics
        .phase_sub_ticks(metrics::Phase::SubMip)
        .saturating_sub(exempt_sub_mip_sub_ticks);
    let total_tree_heur = search_metrics
        .phase_sub_ticks(metrics::Phase::TreeHeuristics)
        .saturating_add(tree_sub_mip);
    let cap =
        u64::try_from((u128::from(total_lp) * GLOBAL_TREE_HEUR_CAP_NUM) / GLOBAL_TREE_HEUR_CAP_DEN)
            .unwrap_or(u64::MAX);
    cap.saturating_sub(total_tree_heur)
}

impl DueTreeRules {
    fn select(input: &EpochPlanInput<'_>, workers: usize) -> Self {
        let single_slot = |(rule, cap)| (rule, cap, TreeHeurMode::SingleSlot);
        let (trailing, standard) = if input.mip_policy.heur.enabled.is_off()
            || cert_policy::CertificationPolicy::from_policy(input.mip_policy.cert)
                .emit_vipr_certificate
            || input.epoch_index == 0
        {
            (None, None)
        } else if let Some(cap) = deferred_root_cap_sub_ticks(input) {
            let rule = heur::RuleFamily::FeasibilityPump;
            (Some((rule, cap, TreeHeurMode::DeferredRoot)), None)
        } else if workers == 1 {
            (select_due_tree_rule(input, None).map(single_slot), None)
        } else {
            // In multi-worker epochs, LNS is selected first for the trailing worker using
            // `headroom`. If the winning LNS rule exceeds `headroom` (`BlockedByHeadroom`),
            // `std_headroom` becomes `0` so Standard rules cannot drain the reserved headroom on
            // `--threads >= 2` either. When no LNS rule is due (`NoneDue`), Standard keeps the
            // full headroom.
            let headroom = global_tree_heur_headroom_sub_ticks(
                input.telemetry.search_metrics,
                input.telemetry.exempt_sub_mip_sub_ticks,
            );
            let (lns, std_headroom) = match select_due_tree_rule_with_headroom(
                input,
                Some(heur::LnsClass::Lns),
                headroom,
            ) {
                HeadroomPick::Selected(rule, cap) => {
                    (Some(single_slot((rule, cap))), headroom.saturating_sub(cap))
                }
                HeadroomPick::BlockedByHeadroom => (None, 0),
                HeadroomPick::NoneDue => (None, headroom),
            };
            let standard = match select_due_tree_rule_with_headroom(
                input,
                Some(heur::LnsClass::Standard),
                std_headroom,
            ) {
                HeadroomPick::Selected(rule, cap) => Some(single_slot((rule, cap))),
                HeadroomPick::BlockedByHeadroom | HeadroomPick::NoneDue => None,
            };
            (lns, standard)
        };

        Self {
            trailing,
            trailing_assigned: false,
            standard,
            standard_assigned: false,
        }
    }

    fn take_trailing(&mut self) -> Option<HeurPick> {
        if self.trailing_assigned {
            return None;
        }
        self.trailing_assigned = self.trailing.is_some();

        self.trailing
    }

    fn take_standard(&mut self) -> Option<HeurPick> {
        if self.standard_assigned {
            return None;
        }
        self.standard_assigned = self.standard.is_some();

        self.standard
    }

    /// Rule for the trailing one of several workers: its own, else the Standard rule when no
    /// trailing rule is due at all.
    fn for_trailing_worker(&mut self) -> Option<HeurPick> {
        if self.trailing.is_some() {
            self.take_trailing()
        } else {
            self.take_standard()
        }
    }

    /// Rule that worker `w` of `workers` runs beside or instead of a node batch.
    fn for_batch_worker(&mut self, w: usize, workers: usize) -> Option<HeurPick> {
        match (w, workers) {
            (0, 1) => self.take_trailing(),
            (0, _) => self.take_standard(),
            _ => None,
        }
    }
}

/// Work cap of the one-shot deferred root pass, once enough node LP work ran without an incumbent.
fn deferred_root_cap_sub_ticks(input: &EpochPlanInput<'_>) -> Option<u64> {
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let search_metrics = input.telemetry.search_metrics;
    let node_lp_sub = search_metrics.phase_sub_ticks(metrics::Phase::NodeLp);
    let root_lp_sub = search_metrics.phase_sub_ticks(metrics::Phase::RootLp);
    let deferred_gate_sub = (root_lp_sub / 4).max(wu(16_384));
    if input.bounds.best_incumbent.is_some()
        || node_lp_sub < deferred_gate_sub
        || input.telemetry.heur_scheduler.is_deferred_root_fired()
    {
        return None;
    }
    let lp_ref = node_lp_sub.saturating_add(root_lp_sub / 2);

    Some((lp_ref / 2).clamp(wu(524_288), wu(4_194_304)))
}

impl WorkerEpochAssignment {
    fn node_batch(
        worker_id: clock::WorkerId,
        node: store::StoredNode,
        apply_tree_cuts: bool,
        work_cap_sub_ticks: u64,
    ) -> Self {
        Self {
            worker_id,
            kind: search::EpochTaskKind::NodeBatch,
            node: Some(node),
            tree_heur: None,
            tree_heur_cap_sub_ticks: None,
            heur_mode: TreeHeurMode::SingleSlot,
            apply_tree_cuts,
            work_cap_sub_ticks,
        }
    }

    fn heuristic(
        worker_id: clock::WorkerId,
        (rule, heur_cap, heur_mode): HeurPick,
        work_cap_sub_ticks: u64,
    ) -> Self {
        Self {
            worker_id,
            kind: search::EpochTaskKind::HeuristicRule(rule),
            node: None,
            tree_heur: Some(rule),
            tree_heur_cap_sub_ticks: Some(heur_cap),
            heur_mode,
            apply_tree_cuts: false,
            work_cap_sub_ticks,
        }
    }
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
    let mut due = DueTreeRules::select(&input, workers);

    for w in 0..workers {
        let wid = clock::WorkerId::new(u16::try_from(w).unwrap_or(0));

        // 1. Resume worker-owned paused LP/branching task deterministically if present.
        if let Some(paused) = input.open.take_paused_for(wid) {
            let apply_cuts = cuts_enabled_in_tree
                && is_tree_node_eligible(&input, &paused.node, tree_family_tracker);
            assignments.push(WorkerEpochAssignment::node_batch(
                wid,
                paused.node,
                apply_cuts,
                epoch_budget,
            ));
            continue;
        }

        // 2. Trailing worker executes LNS/deferred-root heuristic rule (or fallback Standard rule)
        // when multiple workers run so Worker 0 never blocks peers on serial LNS.
        if workers > 1
            && w + 1 == workers
            && let Some(pick) = due.for_trailing_worker()
        {
            assignments.push(WorkerEpochAssignment::heuristic(wid, pick, epoch_budget));
            continue;
        }

        // 3. Pop next frontier node deterministically for NodeBatch / shallow strong-branch probe.
        let Some(node) = input.open.pop_queued() else {
            if let Some(pick) = due.for_batch_worker(w, workers) {
                assignments.push(WorkerEpochAssignment::heuristic(wid, pick, epoch_budget));
            }
            continue;
        };
        let apply_cuts =
            cuts_enabled_in_tree && is_tree_node_eligible(&input, &node, tree_family_tracker);
        let is_probe = workers > 1 && input.open.queued_len() == 0 && node.tree.depth < 2;
        let mut assignment = WorkerEpochAssignment::node_batch(wid, node, apply_cuts, epoch_budget);
        if is_probe {
            assignment.kind = search::EpochTaskKind::StrongBranchProbe;
        }
        if let Some((rule, heur_cap, heur_mode)) = due.for_batch_worker(w, workers) {
            assignment.tree_heur = Some(rule);
            assignment.tree_heur_cap_sub_ticks = Some(heur_cap);
            assignment.heur_mode = heur_mode;
        }
        assignments.push(assignment);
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
        min_useful_tree_cost_sub_ticks(rule, self.costs, self.metrics, self.heur_policy)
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

/// Distinguishes a due winner blocked by tight global headroom from no due rule at all so
/// multi-worker selection can reserve headroom for a blocked LNS winner instead of letting
/// Standard rules drain it.
enum HeadroomPick {
    Selected(heur::RuleFamily, u64),
    BlockedByHeadroom,
    NoneDue,
}

fn select_due_tree_rule(
    input: &EpochPlanInput<'_>,
    class_filter: Option<heur::LnsClass>,
) -> Option<(heur::RuleFamily, u64)> {
    let headroom = global_tree_heur_headroom_sub_ticks(
        input.telemetry.search_metrics,
        input.telemetry.exempt_sub_mip_sub_ticks,
    );
    match select_due_tree_rule_with_headroom(input, class_filter, headroom) {
        HeadroomPick::Selected(rule, cap) => Some((rule, cap)),
        HeadroomPick::BlockedByHeadroom | HeadroomPick::NoneDue => None,
    }
}

fn select_due_tree_rule_with_headroom(
    input: &EpochPlanInput<'_>,
    class_filter: Option<heur::LnsClass>,
    global_headroom: u64,
) -> HeadroomPick {
    let search_regime = input.telemetry.search_regime;
    if search_regime.is_gap_closed() || global_headroom == 0 {
        return HeadroomPick::NoneDue;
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

    let Some(picked) = input.telemetry.heur_scheduler.select_best_tree_rule(&req) else {
        return HeadroomPick::NoneDue;
    };
    // Intentionally reserve headroom when the top-ranked winner exceeds it: skipping an expensive
    // LNS winner lets cheap LP-free Standard rules continuously drain the shared global cap and
    // starve LNS.
    if global_headroom < picked.min_useful_sub_ticks {
        return HeadroomPick::BlockedByHeadroom;
    }

    HeadroomPick::Selected(picked.rule, picked.cap_sub_ticks.min(global_headroom))
}

#[cfg(test)]
mod tests;
