//! Pure deterministic barrier epoch planning matching `specs/EpochCoordinator.tla`.

use milp_core::clock;
use milp_exact::number;

use crate::branch::store;
use crate::heur;
use crate::heur::{dive, verify};
use crate::kernel::{metrics, model, propagation};
use crate::policy;
use crate::search;

pub(crate) use heur::ledger::tree_lp_axis_sub_ticks;

/// Work (sub-ticks) of one useful tree call of the LNS `rule`, within the per-call cap: the
/// ledger's measured entry and dive, priced before samples by [`heur::ledger::LnsCostPrior::for_tree`].
#[must_use]
pub(crate) fn tree_lns_need_sub_ticks(
    rule: heur::ledger::RuleFamily,
    costs: TreeRuleCosts,
    search_metrics: &metrics::Metrics,
    ledger: &heur::HeuristicLedger,
    submip: &policy::SubMipPolicy,
) -> u64 {
    let prior =
        heur::ledger::LnsCostPrior::for_tree(costs.lns_setup_sub_ticks, costs.nnz, search_metrics);

    heur::ledger::capped_lns_useful(ledger.lns_useful_cost_sub_ticks(rule, prior), submip)
}

/// Model-size prices (in sub-ticks) of one tree heuristic call's fixed setup and step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TreeRuleCosts {
    /// Propagator, trail and objective setup (Scan work).
    setup_sub_ticks: u64,
    /// One fixpoint sweep from the full root queue: the step of an LP-free rule.
    pass_sub_ticks: u64,
    /// Percent of an LP-backed frame left to search after the completion reserve.
    search_share_percent: u64,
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
        let search_share_percent = if verify::has_continuous_columns(km) {
            100_u64.saturating_sub(dive::DEFERRED_COMPLETION_RESERVE_PERCENT)
        } else {
            100
        };
        Self {
            setup_sub_ticks: weights.charge_for(clock::CounterFamily::Scan, setup_ops),
            pass_sub_ticks: weights.charge_for(
                clock::CounterFamily::Propagation,
                propagation::Propagation::sweep_ops_for(km),
            ),
            search_share_percent,
            lns_setup_sub_ticks: heur::ledger::LnsCostPrior::for_model(&weights, km, 0)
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
        rule: heur::ledger::RuleFamily,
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
        search_need
            .saturating_mul(100)
            .checked_div(self.search_share_percent)
            .unwrap_or(search_need)
    }
}

const fn is_lp_backed(rule: heur::ledger::RuleFamily) -> bool {
    matches!(
        rule,
        heur::ledger::RuleFamily::Dive(_) | heur::ledger::RuleFamily::FeasibilityPump
    )
}

/// Smallest useful tree budget (sub-ticks) of `rule`: setup plus
/// [`dive::min_useful_lp_steps`] LP steps (LP-backed) or one sweep (LP-free), raised to twice
/// the family's mean tree call up to [`standard_tree_budget_ceiling`], so a rule that keeps
/// exhausting its budget gets doubling calls at halving frequency.
#[must_use]
pub(crate) fn min_useful_tree_cost_sub_ticks(
    rule: heur::ledger::RuleFamily,
    costs: TreeRuleCosts,
    search_metrics: &metrics::Metrics,
    ledger: &heur::HeuristicLedger,
    heur_pol: &policy::HeurPolicy,
) -> u64 {
    let steps = if is_lp_backed(rule) {
        dive::min_useful_lp_steps(heur_pol)
    } else {
        1
    };
    let estimate = costs.call_sub_ticks(rule, steps, search_metrics);
    let doubled_history = ledger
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
    rule: heur::ledger::RuleFamily,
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
    pub(crate) tree_heur: Option<policy::HeuristicSlot>,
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

/// Bundled deterministic coordinator state consumed by [`plan_epoch`].
pub(crate) struct EpochPlanInput<'a> {
    pub(crate) epoch_index: u64,
    pub(crate) num_workers: usize,
    pub(crate) frontier: &'a mut store::FrontierQueue,
    pub(crate) paused_tasks: &'a mut Vec<PausedNodeRecord>,
    pub(crate) best_incumbent: Option<&'a search::IncumbentRecord>,
    pub(crate) best_dual_bound: Option<&'a number::Rational>,
    pub(crate) search_metrics: &'a metrics::Metrics,
    pub(crate) heur_ledger: &'a heur::HeuristicLedger,
    pub(crate) root_sub_mip_sub_ticks: u64,
    pub(crate) has_fresh_tree_frac_snapshot: bool,
    pub(crate) mip_policy: &'a policy::MipPolicy,
    pub(crate) rule_costs: TreeRuleCosts,
}

pub(crate) fn tree_cuts_budget_allows(
    search_metrics: &metrics::Metrics,
    cuts_policy: &policy::CutsPolicy,
) -> bool {
    let node_lp_sub = search_metrics.phase_sub_ticks(metrics::Phase::NodeLp);
    let root_lp_sub = search_metrics.phase_sub_ticks(metrics::Phase::RootLp);
    if node_lp_sub == 0 || (root_lp_sub > 0 && node_lp_sub < root_lp_sub / 4) {
        return false;
    }
    let tree_cuts_sub = search_metrics.phase_sub_ticks(metrics::Phase::TreeCuts);
    let lp_floor = clock::DetClock::work_units_to_sub_ticks(16_384);
    let work_floor = clock::DetClock::work_units_to_sub_ticks(16_384);
    let _ = cuts_policy;

    tree_cuts_sub <= (node_lp_sub.max(lp_floor) / 8).saturating_add(work_floor)
}

/// Plans one epoch purely from deterministic coordinator state (`FrontierQueue`, `PausedTasks`,
/// `Metrics`, `HeuristicLedger`, `MipPolicy`), assigning at most one task per worker slot in
/// canonical `WorkerId` order.
pub(crate) fn plan_epoch(input: EpochPlanInput<'_>) -> EpochPlan {
    input
        .frontier
        .set_incumbent_present(if input.best_incumbent.is_some() {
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
        && input.mip_policy.cuts.node_max_depth.get() > 0
        && tree_cuts_budget_allows(input.search_metrics, &input.mip_policy.cuts);

    let node_lp_sub = input.search_metrics.phase_sub_ticks(metrics::Phase::NodeLp);
    let root_lp_sub = input.search_metrics.phase_sub_ticks(metrics::Phase::RootLp);
    let deferred_gate_sub = (root_lp_sub / 4).max(clock::DetClock::work_units_to_sub_ticks(16_384));
    let deferred_root_pass = if input.mip_policy.heur.enabled.is_on()
        && input.mip_policy.cert.mode != policy::CertifiedMode::Vipr
        && input.epoch_index > 0
        && input.best_incumbent.is_none()
        && node_lp_sub >= deferred_gate_sub
        && !input.heur_ledger.is_deferred_root_fired()
    {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let lp_ref = node_lp_sub.saturating_add(root_lp_sub / 2);
        let cap = (lp_ref / 2).clamp(wu(524_288), wu(4_194_304));
        Some((heur::ledger::RuleFamily::FeasibilityPump.slot(), cap))
    } else {
        None
    };

    let (trailing_heur_slot, trailing_heur_mode, worker0_std_slot) =
        if let Some(pair) = deferred_root_pass {
            (Some(pair), TreeHeurMode::DeferredRoot, None)
        } else if input.mip_policy.heur.enabled.is_on()
            && input.mip_policy.cert.mode != policy::CertifiedMode::Vipr
            && input.epoch_index > 0
        {
            if workers == 1 {
                let single = select_due_tree_slot(&input, None);
                (single, TreeHeurMode::SingleSlot, None)
            } else {
                let lns = select_due_tree_slot(&input, Some(heur::LnsClass::Lns));
                let std = select_due_tree_slot(&input, Some(heur::LnsClass::Standard));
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
                && paused.node.tree.depth <= input.mip_policy.cuts.node_max_depth.get();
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

        // 2. Trailing worker executes LNS/deferred-root heuristic slot (or fallback Standard slot)
        // when multiple workers run so Worker 0 never blocks peers on serial LNS.
        if workers > 1 && w + 1 == workers {
            let picked =
                if !trailing_heur_assigned && let Some((slot, heur_cap)) = trailing_heur_slot {
                    trailing_heur_assigned = true;
                    Some((slot, heur_cap, trailing_heur_mode))
                } else if !std_heur_assigned
                    && trailing_heur_slot.is_none()
                    && let Some((slot, heur_cap)) = worker0_std_slot
                {
                    std_heur_assigned = true;
                    Some((slot, heur_cap, TreeHeurMode::SingleSlot))
                } else {
                    None
                };
            if let Some((slot, heur_cap, heur_mode)) = picked {
                assignments.push(WorkerEpochAssignment {
                    worker_id: wid,
                    kind: search::EpochTaskKind::HeuristicSlot(slot),
                    node: None,
                    tree_heur: Some(slot),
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
            let apply_cuts = cuts_enabled_in_tree
                && node.tree.depth <= input.mip_policy.cuts.node_max_depth.get();
            let task_kind = if workers > 1 && input.frontier.is_empty() && node.tree.depth < 2 {
                search::EpochTaskKind::StrongBranchProbe
            } else {
                search::EpochTaskKind::NodeBatch
            };
            let (batch_heur, batch_heur_cap, batch_heur_mode) = if workers == 1
                && w == 0
                && !trailing_heur_assigned
                && let Some((slot, heur_cap)) = trailing_heur_slot
            {
                trailing_heur_assigned = true;
                (Some(slot), Some(heur_cap), trailing_heur_mode)
            } else if workers > 1
                && w == 0
                && !std_heur_assigned
                && let Some((slot, heur_cap)) = worker0_std_slot
            {
                std_heur_assigned = true;
                (Some(slot), Some(heur_cap), TreeHeurMode::SingleSlot)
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
            && let Some((slot, heur_cap)) = trailing_heur_slot
        {
            trailing_heur_assigned = true;
            assignments.push(WorkerEpochAssignment {
                worker_id: wid,
                kind: search::EpochTaskKind::HeuristicSlot(slot),
                node: None,
                tree_heur: Some(slot),
                tree_heur_cap_sub_ticks: Some(heur_cap),
                heur_mode: trailing_heur_mode,
                apply_tree_cuts: false,
                work_cap_sub_ticks: epoch_budget,
            });
        } else if workers > 1
            && w == 0
            && !std_heur_assigned
            && let Some((slot, heur_cap)) = worker0_std_slot
        {
            std_heur_assigned = true;
            assignments.push(WorkerEpochAssignment {
                worker_id: wid,
                kind: search::EpochTaskKind::HeuristicSlot(slot),
                node: None,
                tree_heur: Some(slot),
                tree_heur_cap_sub_ticks: Some(heur_cap),
                heur_mode: TreeHeurMode::SingleSlot,
                apply_tree_cuts: false,
                work_cap_sub_ticks: epoch_budget,
            });
        }
    }

    EpochPlan { assignments }
}

fn select_due_tree_slot(
    input: &EpochPlanInput<'_>,
    class_filter: Option<heur::LnsClass>,
) -> Option<(policy::HeuristicSlot, u64)> {
    let epoch_index = input.epoch_index;
    let ledger = input.heur_ledger;
    let best_incumbent = input.best_incumbent;
    let best_dual_bound = input.best_dual_bound;
    let metrics = input.search_metrics;
    let root_sub_mip_sub_ticks = input.root_sub_mip_sub_ticks;
    let has_fresh_tree_frac_snapshot = input.has_fresh_tree_frac_snapshot;
    let heur_pol = &input.mip_policy.heur;

    use crate::heur::ledger as h_ledger;

    const NO_INC_RULES: &[h_ledger::RuleFamily] = &[
        h_ledger::RuleFamily::Rounding,
        h_ledger::RuleFamily::FeasibilityJump,
        h_ledger::RuleFamily::Dive(h_ledger::DiveArm::Fractional),
        h_ledger::RuleFamily::Rens,
        h_ledger::RuleFamily::Dive(h_ledger::DiveArm::Linesearch),
        h_ledger::RuleFamily::FeasibilityPump,
        h_ledger::RuleFamily::Dive(h_ledger::DiveArm::Coefficient),
        h_ledger::RuleFamily::Shift,
        h_ledger::RuleFamily::Dive(h_ledger::DiveArm::Guided),
        h_ledger::RuleFamily::SetCover,
        h_ledger::RuleFamily::Dive(h_ledger::DiveArm::Pseudocost),
        h_ledger::RuleFamily::LockFixing,
    ];
    const INC_RULES: &[h_ledger::RuleFamily] = &[
        h_ledger::RuleFamily::Rounding,
        h_ledger::RuleFamily::Rins,
        h_ledger::RuleFamily::CutoffJump,
        h_ledger::RuleFamily::Dive(h_ledger::DiveArm::Guided),
        h_ledger::RuleFamily::Crossover,
        h_ledger::RuleFamily::Dive(h_ledger::DiveArm::Pseudocost),
        h_ledger::RuleFamily::Dins,
        h_ledger::RuleFamily::LocalBranching,
        h_ledger::RuleFamily::Proximity,
    ];
    const WIDE_INC_RULES: &[h_ledger::RuleFamily] = &[
        h_ledger::RuleFamily::Rounding,
        h_ledger::RuleFamily::Rens,
        h_ledger::RuleFamily::Dive(h_ledger::DiveArm::Fractional),
        h_ledger::RuleFamily::Rins,
        h_ledger::RuleFamily::CutoffJump,
        h_ledger::RuleFamily::Dive(h_ledger::DiveArm::Linesearch),
        h_ledger::RuleFamily::Dive(h_ledger::DiveArm::Guided),
        h_ledger::RuleFamily::Crossover,
        h_ledger::RuleFamily::Dive(h_ledger::DiveArm::Coefficient),
        h_ledger::RuleFamily::Dive(h_ledger::DiveArm::Pseudocost),
        h_ledger::RuleFamily::Dins,
        h_ledger::RuleFamily::LocalBranching,
        h_ledger::RuleFamily::Proximity,
    ];

    let (gap, tight_gap) = match (best_incumbent, best_dual_bound) {
        (None, _) => (heur::GapStatus::NoIncumbent, false),
        (Some(inc), Some(lb)) => {
            let gap_val = &inc.point.objective - lb;
            let denom = inc.point.objective.abs().max(lb.abs());
            if gap_val <= number::Rational::zero() {
                (heur::GapStatus::ClosedOrOverSatisfied, true)
            } else if denom <= number::Rational::zero() {
                (heur::GapStatus::Wide, false)
            } else {
                let rel_f = (gap_val.to_f64_lossy() / denom.to_f64_lossy().max(1e-9)) * 1_000.0;
                (
                    heur::GapStatus::from_signed_gap_per_mille(
                        rel_f.round() as i64,
                        &heur_pol.ledger,
                    ),
                    rel_f < 50.0,
                )
            }
        }
        (Some(_), None) => (heur::GapStatus::Wide, false),
    };

    let tree_heur_sub = metrics.phase_sub_ticks(metrics::Phase::TreeHeuristics);
    let tree_sub_mip_sub = metrics
        .phase_sub_ticks(metrics::Phase::SubMip)
        .saturating_sub(root_sub_mip_sub_ticks);
    let node_lp_sub = metrics.phase_sub_ticks(metrics::Phase::NodeLp);
    let root_lp_sub = metrics.phase_sub_ticks(metrics::Phase::RootLp);
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let lp_ref = match gap {
        heur::GapStatus::ClosedOrOverSatisfied => return None,
        heur::GapStatus::NoIncumbent | heur::GapStatus::Wide => {
            node_lp_sub.saturating_add(root_lp_sub / 2)
        }
        heur::GapStatus::Nominal => node_lp_sub.saturating_add(root_lp_sub / 4),
    };
    let lns_inc_or_wide = (lp_ref.saturating_mul(15) / 100).saturating_add(wu(131_072));
    let (max_std_heur, max_lns_heur) = match gap {
        heur::GapStatus::ClosedOrOverSatisfied => return None,
        heur::GapStatus::NoIncumbent => (
            (lp_ref / 5).saturating_add(wu(16_384)),
            (lp_ref / 4).saturating_add(wu(262_144)),
        ),
        heur::GapStatus::Wide => ((lp_ref / 8).saturating_add(wu(8_192)), lns_inc_or_wide),
        heur::GapStatus::Nominal if tight_gap => {
            ((lp_ref / 16).saturating_add(wu(4_096)), lns_inc_or_wide)
        }
        heur::GapStatus::Nominal => ((lp_ref / 12).saturating_add(wu(8_192)), lns_inc_or_wide),
    };
    let allow_std = tree_heur_sub < max_std_heur;
    let allow_lns = tree_sub_mip_sub < max_lns_heur;
    if !allow_std && !allow_lns {
        return None;
    }

    let has_incumbent = best_incumbent.is_some();
    let ring = if !has_incumbent {
        NO_INC_RULES
    } else if gap == heur::GapStatus::Wide {
        WIDE_INC_RULES
    } else {
        INC_RULES
    };
    // LNS rules are admitted first-fit in ring order. Standard rules are served
    // least-recently-run first; an unfunded head blocks cheaper rules so they cannot starve it.
    let start_idx = (epoch_index as usize) % ring.len();
    let mut lns_pick: Option<(usize, policy::HeuristicSlot, u64)> = None;
    let mut std_head: Option<StdHead> = None;
    for offset in 0..ring.len() {
        let Some(rule) = ring.get((start_idx + offset) % ring.len()).copied() else {
            continue;
        };
        let slot = rule.slot();
        if rule == h_ledger::RuleFamily::Rens
            && (!has_incumbent || epoch_index == 1)
            && !has_fresh_tree_frac_snapshot
        {
            continue;
        }
        let lns_class = h_ledger::slot_lns_class(slot);
        if class_filter.is_some_and(|filter| lns_class != filter) {
            continue;
        }
        let phase_allowed = match lns_class {
            heur::LnsClass::Lns => allow_lns && lns_pick.is_none(),
            heur::LnsClass::Standard => allow_std,
        };
        let due_lp_sub =
            tree_lp_axis_sub_ticks(lns_class == heur::LnsClass::Lns, node_lp_sub, root_lp_sub);
        if !phase_allowed
            || !ledger.is_tree_slot_due(slot, due_lp_sub, has_incumbent, &heur_pol.ledger)
        {
            continue;
        }
        let lns_need = if lns_class == heur::LnsClass::Lns {
            tree_lns_need_sub_ticks(rule, input.rule_costs, metrics, ledger, &heur_pol.submip)
        } else {
            0
        };
        let allowance = ledger.stage_allowance(
            heur::AllowanceRequest {
                slot,
                stage: heur::ExecutionStage::Tree,
                gap,
                total_node_work_sub_ticks: metrics.search_phase_sub_ticks(),
                cumulative_lp_work_sub_ticks: node_lp_sub.saturating_add(root_lp_sub),
                tree_nodes_explored: metrics.nodes_processed(),
                integer_density_per_mille: policy::PerMille::default(),
                dual_stagnated: heur::DualStagnationState::Nominal,
                lns_class,
                lns_useful_sub_ticks: lns_need,
                tree_lp_axis_sub_ticks: due_lp_sub,
            },
            heur_pol,
        );
        match lns_class {
            heur::LnsClass::Lns => {
                let remaining_cap = max_lns_heur.saturating_sub(tree_sub_mip_sub);
                if allowance.sub_ticks() >= lns_need && remaining_cap >= lns_need {
                    lns_pick = Some((offset, slot, remaining_cap));
                }
            }
            heur::LnsClass::Standard => {
                let idle_lp_sub = due_lp_sub.saturating_sub(ledger.tree_lp_checkpoint(slot));
                if std_head.is_none_or(|head| idle_lp_sub > head.idle_lp_sub) {
                    std_head = Some(StdHead {
                        offset,
                        rule,
                        idle_lp_sub,
                        allowance_sub_ticks: allowance.sub_ticks(),
                    });
                }
            }
        }
    }

    let std_pick = std_head.and_then(|head| {
        let remaining_cap = max_std_heur.saturating_sub(tree_heur_sub);
        let floor =
            min_useful_tree_cost_sub_ticks(head.rule, input.rule_costs, metrics, ledger, heur_pol);
        (remaining_cap >= floor).then(|| {
            (
                head.offset,
                head.rule.slot(),
                remaining_cap.min(head.allowance_sub_ticks.max(floor)),
            )
        })
    });

    match (lns_pick, std_pick) {
        (Some(lns), Some(std)) => Some(if lns.0 < std.0 { lns } else { std }),
        (pick, None) | (None, pick) => pick,
    }
    .map(|(_, slot, cap)| (slot, cap))
}

/// Least-recently-run due Standard rule considered by [`select_due_tree_slot`].
#[derive(Clone, Copy)]
struct StdHead {
    offset: usize,
    rule: heur::ledger::RuleFamily,
    idle_lp_sub: u64,
    allowance_sub_ticks: u64,
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::problem;
    use milp_core::space::node as space_node;
    use milp_exact::number;

    use crate::branch::store;
    use crate::heur;
    use crate::heur::ledger as h_ledger;
    use crate::kernel::{metrics, model};
    use crate::policy;
    use crate::search;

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

    /// Standard-rule pool `lp_ref / 5 + 16k` before any incumbent, as planned by
    /// [`super::select_due_tree_slot`].
    fn no_inc_std_pool(m: &metrics::Metrics) -> u64 {
        let lp_ref = m
            .phase_sub_ticks(metrics::Phase::NodeLp)
            .saturating_add(m.phase_sub_ticks(metrics::Phase::RootLp) / 2);
        (lp_ref / 5).saturating_add(clock::DetClock::work_units_to_sub_ticks(16_384))
    }

    /// Ledger past its one-shot deferred root pass, so plans use the periodic tree slots.
    fn tree_ledger() -> heur::HeuristicLedger {
        let mut ledger = heur::HeuristicLedger::new();
        ledger.mark_deferred_root_fired();
        ledger
    }

    fn plan_single_slot(
        m: &metrics::Metrics,
        ledger: &heur::HeuristicLedger,
        costs: super::TreeRuleCosts,
        mip_policy: &policy::MipPolicy,
    ) -> Option<(policy::HeuristicSlot, u64)> {
        let mut frontier = store::FrontierQueue::new(mip_policy.branch.node_selection);
        frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 1), 0));
        let mut paused = Vec::new();
        let plan = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 1,
            num_workers: 1,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            best_incumbent: None,
            best_dual_bound: None,
            search_metrics: m,
            heur_ledger: ledger,
            root_sub_mip_sub_ticks: 0,
            has_fresh_tree_frac_snapshot: false,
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
        let ledger = tree_ledger();
        let fj = h_ledger::RuleFamily::FeasibilityJump;
        let dive = h_ledger::RuleFamily::Dive(h_ledger::DiveArm::Fractional);
        let mut prev_floors: Option<(u64, u64)> = None;
        for k in [1_u64, 4, 16] {
            let n = usize::try_from(k.saturating_mul(64)).unwrap_or(64);
            let km = chain_model(n);
            let costs = super::TreeRuleCosts::for_model(&km, weights);
            let node_lp_wu = k.saturating_mul(2_048);
            let probe = tree_metrics(40, node_lp_wu, 0);
            let fj_floor =
                super::min_useful_tree_cost_sub_ticks(fj, costs, &probe, &ledger, &mip_policy.heur);
            let dive_floor = super::min_useful_tree_cost_sub_ticks(
                dive,
                costs,
                &probe,
                &ledger,
                &mip_policy.heur,
            );
            // A pure-integer dive must afford its setup plus the minimum LP steps.
            let steps = crate::heur::dive::min_useful_lp_steps(&mip_policy.heur);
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

            // Epoch 1 starts the ring at FeasibilityJump and all rules tie, so it is the head.
            let pool = no_inc_std_pool(&probe);
            let starved = tree_metrics(40, node_lp_wu, pool.saturating_sub(fj_floor) + 1);
            assert_eq!(
                plan_single_slot(&starved, &ledger, costs, &mip_policy),
                None,
                "k={k}: a pool below the head's floor must keep accruing"
            );
            let funded = tree_metrics(40, node_lp_wu, pool.saturating_sub(fj_floor));
            let (slot, cap) =
                plan_single_slot(&funded, &ledger, costs, &mip_policy).expect("funded head");
            assert_eq!(slot, fj.slot(), "k={k}");
            assert_eq!(
                cap, fj_floor,
                "k={k}: the pool holds exactly the head's floor"
            );
        }
    }

    #[test]
    fn standard_tree_head_blocks_cheaper_rules_until_funded() {
        let mip_policy = policy::MipPolicy::default();
        let km = chain_model(256);
        let costs = super::TreeRuleCosts::for_model(&km, clock::FamilyWeights::default());
        let fj = h_ledger::RuleFamily::FeasibilityJump;
        let dive = h_ledger::RuleFamily::Dive(h_ledger::DiveArm::Fractional);
        let probe = tree_metrics(40, 4_096, 0);
        let node_lp_sub = probe.phase_sub_ticks(metrics::Phase::NodeLp);

        // FeasibilityJump never ran while the rest ran at half the LP work: it is the head.
        let mut ledger = tree_ledger();
        for rule in [
            h_ledger::RuleFamily::Rounding,
            dive,
            h_ledger::RuleFamily::Dive(h_ledger::DiveArm::Linesearch),
            h_ledger::RuleFamily::FeasibilityPump,
            h_ledger::RuleFamily::Dive(h_ledger::DiveArm::Coefficient),
            h_ledger::RuleFamily::Shift,
            h_ledger::RuleFamily::Dive(h_ledger::DiveArm::Guided),
            h_ledger::RuleFamily::SetCover,
            h_ledger::RuleFamily::Dive(h_ledger::DiveArm::Pseudocost),
            h_ledger::RuleFamily::LockFixing,
        ] {
            ledger.record_tree_lp_checkpoint(rule.slot(), node_lp_sub / 2);
        }
        let fj_floor =
            super::min_useful_tree_cost_sub_ticks(fj, costs, &probe, &ledger, &mip_policy.heur);
        let pool = no_inc_std_pool(&probe);
        let (slot, _) = plan_single_slot(
            &tree_metrics(40, 4_096, pool.saturating_sub(fj_floor)),
            &ledger,
            costs,
            &mip_policy,
        )
        .expect("head funded");
        assert_eq!(slot, fj.slot());

        // After FeasibilityJump runs the dive is the head; a pool short of its floor runs nothing.
        ledger.record_tree_lp_checkpoint(fj.slot(), node_lp_sub);
        let rounding_floor = super::min_useful_tree_cost_sub_ticks(
            h_ledger::RuleFamily::Rounding,
            costs,
            &probe,
            &ledger,
            &mip_policy.heur,
        );
        let dive_floor =
            super::min_useful_tree_cost_sub_ticks(dive, costs, &probe, &ledger, &mip_policy.heur);
        assert!(rounding_floor < dive_floor);
        assert_eq!(
            plan_single_slot(
                &tree_metrics(40, 4_096, pool.saturating_sub(rounding_floor)),
                &ledger,
                costs,
                &mip_policy,
            ),
            None,
            "a cheaper rule must not jump the unfunded head"
        );
        let (slot, cap) = plan_single_slot(
            &tree_metrics(40, 4_096, pool.saturating_sub(dive_floor)),
            &ledger,
            costs,
            &mip_policy,
        )
        .expect("head funded");
        assert_eq!(
            slot,
            dive.slot(),
            "ties on idle LP work follow the rotated ring"
        );
        assert!(cap >= dive_floor);
    }

    #[test]
    fn failing_rule_family_floor_doubles_its_mean_call_up_to_the_ceiling() {
        let mip_policy = policy::MipPolicy::default();
        let km = chain_model(256);
        let costs = super::TreeRuleCosts::for_model(&km, clock::FamilyWeights::default());
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let m = tree_metrics(400, 4_096, 0);
        let fractional = h_ledger::RuleFamily::Dive(h_ledger::DiveArm::Fractional);
        let guided = h_ledger::RuleFamily::Dive(h_ledger::DiveArm::Guided);
        let rounding = h_ledger::RuleFamily::Rounding;
        let mut ledger = tree_ledger();
        let base =
            super::min_useful_tree_cost_sub_ticks(fractional, costs, &m, &ledger, &mip_policy.heur);
        let rounding_base =
            super::min_useful_tree_cost_sub_ticks(rounding, costs, &m, &ledger, &mip_policy.heur);
        let ceiling = super::standard_tree_budget_ceiling(fractional, costs, &m, &mip_policy.heur);
        assert!(base < ceiling);

        // One exhausted Guided dive of `base` raises every dive arm's floor to `2 * base`.
        ledger.record_tree_call(guided.slot(), base);
        let doubled =
            super::min_useful_tree_cost_sub_ticks(fractional, costs, &m, &ledger, &mip_policy.heur);
        assert_eq!(doubled, base.saturating_mul(2).min(ceiling));
        assert_eq!(
            super::min_useful_tree_cost_sub_ticks(rounding, costs, &m, &ledger, &mip_policy.heur),
            rounding_base,
            "LP-free rules keep their own history"
        );

        // Growth stops at the per-call ceiling.
        ledger.record_tree_call(guided.slot(), wu(64_000_000));
        assert_eq!(
            super::min_useful_tree_cost_sub_ticks(fractional, costs, &m, &ledger, &mip_policy.heur),
            ceiling
        );
    }

    #[test]
    fn standard_ceiling_is_the_lp_share_bounded_by_the_planning_horizon_across_a_ladder() {
        let mip_policy = policy::MipPolicy::default();
        let heur_pol = &mip_policy.heur;
        let horizon = u64::try_from(crate::heur::dive::planning_depth(heur_pol)).unwrap_or(64);
        let dive = h_ledger::RuleFamily::Dive(h_ledger::DiveArm::Fractional);
        let fj = h_ledger::RuleFamily::FeasibilityJump;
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
        let mut ledger = heur::HeuristicLedger::new();
        let mut m = metrics::Metrics::new();
        let wu = clock::DetClock::work_units_to_sub_ticks;

        // With 0 NodeLp work, no tree heuristic is due even on epoch > 0.
        let plan_zero = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 1,
            num_workers: 1,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            best_incumbent: None,
            best_dual_bound: None,
            search_metrics: &m,
            heur_ledger: &ledger,
            root_sub_mip_sub_ticks: 0,
            has_fresh_tree_frac_snapshot: false,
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
        let inc = search::IncumbentRecord::for_test(
            heur::PrimalCandidate {
                values: Vec::new(),
                objective: number::Rational::from(200_i128),
                source: heur::CandidateSource::Rounding,
                slot: policy::HeuristicSlot::GLOBAL,
            },
            Vec::new(),
        );
        let lb = number::Rational::from(100_i128);
        let plan_lns = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 2,
            num_workers: 1,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            best_incumbent: Some(&inc),
            best_dual_bound: Some(&lb),
            search_metrics: &m,
            heur_ledger: &ledger,
            root_sub_mip_sub_ticks: 0,
            has_fresh_tree_frac_snapshot: false,
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        let picked = plan_lns
            .assignments
            .first()
            .expect("worker assignment")
            .tree_heur
            .expect("SubMip slot must not be starved by TreeHeuristics");
        assert_eq!(h_ledger::slot_lns_class(picked), heur::LnsClass::Lns);

        // Once all LNS slots in WIDE_INC_RULES miss at 16,384 WU, they enter cooldown and are skipped
        // until NodeLp advances by their 2x cooldown (65,536 WU -> 81,920 WU).
        for rule in [
            h_ledger::RuleFamily::Rens,
            h_ledger::RuleFamily::Rins,
            h_ledger::RuleFamily::Crossover,
            h_ledger::RuleFamily::Dins,
            h_ledger::RuleFamily::LocalBranching,
            h_ledger::RuleFamily::Proximity,
        ] {
            let s = rule.slot();
            ledger.record(heur::LedgerDelta::new(
                s,
                wu(512),
                heur::SlotOutcome::NoSolution,
                0,
            ));
            ledger.record_tree_lp_checkpoint(s, wu(16_384));
        }
        frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 3), 0));
        let plan_cooled = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 3,
            num_workers: 1,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            best_incumbent: Some(&inc),
            best_dual_bound: Some(&lb),
            search_metrics: &m,
            heur_ledger: &ledger,
            root_sub_mip_sub_ticks: 0,
            has_fresh_tree_frac_snapshot: false,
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
        let mut ledger = heur::HeuristicLedger::new();
        ledger.mark_deferred_root_fired();
        let mut m = metrics::Metrics::new();
        let wu = clock::DetClock::work_units_to_sub_ticks;

        // NodeLp = 32,768 WU, RootLp = 0, NoIncumbent -> lp_ref = 32,768 WU -> max_lns_heur = 32,768 / 4 + 262,144 = 270,336 WU.
        // With 18,000 WU SubMip spent, remaining cap must be strictly clamped to 252,336 WU.
        m.record_phase(metrics::Phase::NodeLp, wu(32_768));
        m.record_phase(metrics::Phase::TreeHeuristics, wu(100_000));
        m.record_phase(metrics::Phase::SubMip, wu(18_000));
        frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 10), 0));

        let plan = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 3,
            num_workers: 1,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            best_incumbent: None,
            best_dual_bound: None,
            search_metrics: &m,
            heur_ledger: &ledger,
            root_sub_mip_sub_ticks: 0,
            has_fresh_tree_frac_snapshot: true,
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        let assign = plan.assignments.first().expect("worker assignment");
        let picked = assign.tree_heur.expect("LNS slot due below max_lns_heur");
        assert_eq!(h_ledger::slot_lns_class(picked), heur::LnsClass::Lns);
        let expected_max_lns = (wu(32_768) / 4).saturating_add(wu(262_144));
        assert_eq!(
            assign.tree_heur_cap_sub_ticks,
            Some(expected_max_lns.saturating_sub(wu(18_000)))
        );

        // Once remaining SubMip budget drops below 32,768 WU, no further LNS stub is scheduled.
        m.record_phase(
            metrics::Phase::SubMip,
            expected_max_lns
                .saturating_sub(wu(18_000))
                .saturating_sub(wu(16_384)),
        );
        frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 11), 0));
        let plan_capped = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 3,
            num_workers: 1,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            best_incumbent: None,
            best_dual_bound: None,
            search_metrics: &m,
            heur_ledger: &ledger,
            root_sub_mip_sub_ticks: 0,
            has_fresh_tree_frac_snapshot: false,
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
        let mut ledger = heur::HeuristicLedger::new();
        let mut m = metrics::Metrics::new();
        let wu = clock::DetClock::work_units_to_sub_ticks;

        m.record_phase(metrics::Phase::NodeLp, wu(16_384));
        m.record_phase(metrics::Phase::TreeHeuristics, wu(100_000));
        // Put Nominal INC_RULES LNS slots on cooldown so only Wide-gap Rens remains due.
        for rule in [
            h_ledger::RuleFamily::Rins,
            h_ledger::RuleFamily::Crossover,
            h_ledger::RuleFamily::Dins,
            h_ledger::RuleFamily::LocalBranching,
            h_ledger::RuleFamily::Proximity,
        ] {
            let s = rule.slot();
            ledger.record(heur::LedgerDelta::new(
                s,
                wu(512),
                heur::SlotOutcome::NoSolution,
                0,
            ));
            ledger.record_tree_lp_checkpoint(s, wu(16_384));
        }

        let inc = search::IncumbentRecord::for_test(
            heur::PrimalCandidate {
                values: Vec::new(),
                objective: number::Rational::from(200_i128),
                source: heur::CandidateSource::Rounding,
                slot: policy::HeuristicSlot::GLOBAL,
            },
            Vec::new(),
        );
        let lb = number::Rational::from(100_i128);
        frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 20), 0));
        let plan = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 1,
            num_workers: 1,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            best_incumbent: Some(&inc),
            best_dual_bound: Some(&lb),
            search_metrics: &m,
            heur_ledger: &ledger,
            root_sub_mip_sub_ticks: 0,
            has_fresh_tree_frac_snapshot: true,
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        assert_eq!(
            plan.assignments
                .first()
                .expect("worker assignment")
                .tree_heur,
            Some(h_ledger::RuleFamily::Rens.slot()),
            "GapStatus::Wide must allow Rens in tree incumbent ring"
        );
    }

    #[test]
    fn tree_cuts_budget_gates_on_node_lp_to_root_lp_ratio() {
        let mip_policy = policy::MipPolicy::default();
        let mut m = metrics::Metrics::new();
        let wu = clock::DetClock::work_units_to_sub_ticks;
        m.record_phase(metrics::Phase::RootLp, wu(400_000));
        assert!(!super::tree_cuts_budget_allows(&m, &mip_policy.cuts));

        m.record_phase(metrics::Phase::NodeLp, wu(50_000));
        assert!(
            !super::tree_cuts_budget_allows(&m, &mip_policy.cuts),
            "tree cuts must wait until NodeLp >= RootLp / 4"
        );

        m.record_phase(metrics::Phase::NodeLp, wu(50_000));
        assert!(super::tree_cuts_budget_allows(&m, &mip_policy.cuts));
    }

    #[test]
    fn deferred_root_fires_once_after_node_lp_ratio_without_incumbent() {
        let mip_policy = policy::MipPolicy::default();
        let mut frontier = store::FrontierQueue::new(mip_policy.branch.node_selection);
        let mut paused = Vec::new();
        let mut ledger = heur::HeuristicLedger::new();
        let mut m = metrics::Metrics::new();
        let wu = clock::DetClock::work_units_to_sub_ticks;

        m.record_phase(metrics::Phase::RootLp, wu(4_000_000));
        m.record_phase(metrics::Phase::NodeLp, wu(500_000));

        frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 1), 0));
        let plan_before = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 2,
            num_workers: 1,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            best_incumbent: None,
            best_dual_bound: None,
            search_metrics: &m,
            heur_ledger: &ledger,
            root_sub_mip_sub_ticks: 0,
            has_fresh_tree_frac_snapshot: false,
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
        let plan_fire = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 3,
            num_workers: 1,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            best_incumbent: None,
            best_dual_bound: None,
            search_metrics: &m,
            heur_ledger: &ledger,
            root_sub_mip_sub_ticks: 0,
            has_fresh_tree_frac_snapshot: false,
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        let assign = plan_fire.assignments.first().expect("assign");
        assert_eq!(assign.heur_mode, super::TreeHeurMode::DeferredRoot);
        let expected_lp_ref = wu(1_000_000).saturating_add(wu(4_000_000) / 2);
        assert_eq!(assign.tree_heur_cap_sub_ticks, Some(expected_lp_ref / 2));

        ledger.mark_deferred_root_fired();
        frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 3), 0));
        let plan_after = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 4,
            num_workers: 1,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            best_incumbent: None,
            best_dual_bound: None,
            search_metrics: &m,
            heur_ledger: &ledger,
            root_sub_mip_sub_ticks: 0,
            has_fresh_tree_frac_snapshot: false,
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
        let ledger = heur::HeuristicLedger::new();
        let mut m = metrics::Metrics::new();
        let wu = clock::DetClock::work_units_to_sub_ticks;
        m.record_phase(metrics::Phase::RootLp, wu(64_000));

        let inc = search::IncumbentRecord::for_test(
            heur::PrimalCandidate {
                values: Vec::new(),
                objective: number::Rational::from(200_i128),
                source: heur::CandidateSource::Rounding,
                slot: policy::HeuristicSlot::GLOBAL,
            },
            Vec::new(),
        );
        let lb = number::Rational::from(100_i128);
        let plan = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 1,
            num_workers: 1,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            best_incumbent: Some(&inc),
            best_dual_bound: Some(&lb),
            search_metrics: &m,
            heur_ledger: &ledger,
            root_sub_mip_sub_ticks: 0,
            has_fresh_tree_frac_snapshot: true,
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        let picked = plan
            .assignments
            .first()
            .expect("worker assignment")
            .tree_heur
            .expect("LNS tree slot should be due from root_lp / 2 with zero NodeLp");
        assert_eq!(h_ledger::slot_lns_class(picked), heur::LnsClass::Lns);
    }

    #[test]
    fn tree_rens_paces_by_fresh_snapshot_and_exponential_ledger_cooldown() {
        let mip_policy = policy::MipPolicy::default();
        let mut frontier = store::FrontierQueue::new(mip_policy.branch.node_selection);
        frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 1), 0));
        let mut paused = Vec::new();
        let mut ledger = heur::HeuristicLedger::new();
        ledger.mark_deferred_root_fired();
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

        let rens_slot = h_ledger::RuleFamily::Rens.slot();
        // A root-stage sample prices one useful call well inside the tree LNS pool.
        ledger.record_submip_reach(
            rens_slot,
            wu(64_000),
            heur::submip::SubMipReach::RootSolved {
                after_root_sub_ticks: wu(32_000),
                to_first_leaf_sub_ticks: Some(wu(32_000)),
                expired: false,
            },
        );
        // Without a fresh tree relaxation snapshot, tree Rens is skipped to avoid duplicating Stage 4.
        let plan_stale = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 3,
            num_workers: 1,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            best_incumbent: None,
            best_dual_bound: None,
            search_metrics: &m,
            heur_ledger: &ledger,
            root_sub_mip_sub_ticks: 0,
            has_fresh_tree_frac_snapshot: false,
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        assert_ne!(
            plan_stale.assignments.first().and_then(|a| a.tree_heur),
            Some(rens_slot),
            "stale snapshot must not dispatch tree Rens"
        );

        for _ in 0..3 {
            ledger.record(heur::LedgerDelta::new(
                rens_slot,
                wu(32_768),
                heur::SlotOutcome::NoSolution,
                0,
            ));
        }
        // Even after 3 prior calls, once fresh snapshot + cooldown allow, Rens remains eligible
        // (no hard count wall), and recording a tree LP checkpoint enforces exponential backoff.
        frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 2), 0));
        let plan_allowed = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 3,
            num_workers: 1,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            best_incumbent: None,
            best_dual_bound: None,
            search_metrics: &m,
            heur_ledger: &ledger,
            root_sub_mip_sub_ticks: 0,
            has_fresh_tree_frac_snapshot: true,
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        assert_eq!(
            plan_allowed.assignments.first().and_then(|a| a.tree_heur),
            Some(rens_slot),
            "fresh snapshot and elapsed cooldown must allow tree Rens without hard count cliff"
        );

        ledger.record_tree_lp_checkpoint(rens_slot, wu(1_400_000));
        frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 3), 0));
        let plan_cooled = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 3,
            num_workers: 1,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            best_incumbent: None,
            best_dual_bound: None,
            search_metrics: &m,
            heur_ledger: &ledger,
            root_sub_mip_sub_ticks: 0,
            has_fresh_tree_frac_snapshot: true,
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        assert_ne!(
            plan_cooled.assignments.first().and_then(|a| a.tree_heur),
            Some(rens_slot),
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
        let mut ledger = heur::HeuristicLedger::new();
        ledger.mark_deferred_root_fired();
        let mut m = metrics::Metrics::new();
        let wu = clock::DetClock::work_units_to_sub_ticks;
        m.record_phase(metrics::Phase::RootLp, wu(64_000));
        m.record_phase(metrics::Phase::NodeLp, wu(64_000));

        // Epoch 1 starts on a Standard rule, while Rens/Rins (Lns) is also due.
        // Multi-worker planning must give Worker 0 a Standard rule on NodeBatch AND
        // trailing Worker 3 an LNS HeuristicSlot without Worker 0 stealing LNS.
        let plan = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 1,
            num_workers: 4,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            best_incumbent: None,
            best_dual_bound: None,
            search_metrics: &m,
            heur_ledger: &ledger,
            root_sub_mip_sub_ticks: 0,
            has_fresh_tree_frac_snapshot: true,
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        assert_eq!(plan.assignments.len(), 4);
        let w0 = plan.assignments.first().expect("w0");
        assert_eq!(w0.kind, search::EpochTaskKind::NodeBatch);
        let w0_heur = w0.tree_heur.expect("Worker 0 takes due Standard slot");
        assert_eq!(h_ledger::slot_lns_class(w0_heur), heur::LnsClass::Standard);

        let w3 = plan.assignments.get(3).expect("w3");
        match w3.kind {
            search::EpochTaskKind::HeuristicSlot(slot) => {
                assert_eq!(h_ledger::slot_lns_class(slot), heur::LnsClass::Lns);
                assert_eq!(w3.tree_heur, Some(slot));
            }
            other => panic!("trailing worker must run LNS HeuristicSlot, got {other:?}"),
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
            best_incumbent: None,
            best_dual_bound: None,
            search_metrics: &m,
            heur_ledger: &ledger,
            root_sub_mip_sub_ticks: 0,
            has_fresh_tree_frac_snapshot: true,
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        assert_eq!(
            plan_one.assignments.len(),
            2,
            "Worker 0 takes NodeBatch and trailing Worker 3 takes HeuristicSlot"
        );
        let w0_one = plan_one.assignments.first().expect("w0");
        assert_eq!(w0_one.kind, search::EpochTaskKind::NodeBatch);
        if let Some(slot) = w0_one.tree_heur {
            assert_eq!(h_ledger::slot_lns_class(slot), heur::LnsClass::Standard);
        }
        let trailing = plan_one.assignments.get(1).expect("w3");
        assert_eq!(trailing.worker_id, clock::WorkerId::new(3));
        assert_eq!(
            trailing.kind,
            search::EpochTaskKind::HeuristicSlot(h_ledger::RuleFamily::Rens.slot())
        );
    }

    #[test]
    fn strong_branch_probe_on_shallow_single_node_retains_worker0_standard_slot() {
        let mip_policy = policy::MipPolicy::default();
        let mut frontier = store::FrontierQueue::new(mip_policy.branch.node_selection);
        frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 1), 0));
        let mut paused = Vec::new();
        let mut ledger = heur::HeuristicLedger::new();
        ledger.mark_deferred_root_fired();
        let mut m = metrics::Metrics::new();
        let wu = clock::DetClock::work_units_to_sub_ticks;
        m.record_phase(metrics::Phase::RootLp, wu(64_000));
        m.record_phase(metrics::Phase::NodeLp, wu(64_000));

        let plan = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 1,
            num_workers: 4,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            best_incumbent: None,
            best_dual_bound: None,
            search_metrics: &m,
            heur_ledger: &ledger,
            root_sub_mip_sub_ticks: 0,
            has_fresh_tree_frac_snapshot: true,
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        let w0 = plan.assignments.first().expect("w0");
        assert_eq!(w0.kind, search::EpochTaskKind::StrongBranchProbe);
        let w0_heur = w0
            .tree_heur
            .expect("Worker 0 must retain Standard heuristic slot during StrongBranchProbe");
        assert_eq!(h_ledger::slot_lns_class(w0_heur), heur::LnsClass::Standard);
    }

    /// Tree LNS admission follows one measured useful call with no fixed floor: across sub-MIP
    /// costs from far below to far above the old floor and node LP scales, the planner admits an
    /// LNS slot exactly when the LNS pool covers the cheapest due rule's call, and grants at least it.
    #[test]
    fn tree_lns_admission_tracks_measured_useful_call_across_a_ladder() {
        let mip_policy = policy::MipPolicy::default();
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let inc = search::IncumbentRecord::for_test(
            heur::PrimalCandidate {
                values: Vec::new(),
                objective: number::Rational::from(200_i128),
                source: heur::CandidateSource::Rounding,
                slot: policy::HeuristicSlot::GLOBAL,
            },
            Vec::new(),
        );
        let lb = number::Rational::from(100_i128);
        let lns_rules = [
            h_ledger::RuleFamily::Rins,
            h_ledger::RuleFamily::Crossover,
            h_ledger::RuleFamily::Dins,
            h_ledger::RuleFamily::LocalBranching,
            h_ledger::RuleFamily::Proximity,
        ];
        let mut admitted = [false; 2];
        for call_wu in [500_u64, 4_000, 32_768, 250_000, 2_000_000] {
            for node_lp_wu in [10_000_u64, 100_000, 4_000_000] {
                let mut ledger = heur::HeuristicLedger::new();
                ledger.mark_deferred_root_fired();
                for rule in lns_rules {
                    ledger.record_submip_reach(
                        rule.slot(),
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
                let need = lns_rules
                    .iter()
                    .map(|&r| {
                        super::tree_lns_need_sub_ticks(
                            r,
                            super::TreeRuleCosts::default(),
                            &m,
                            &ledger,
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
                    best_incumbent: Some(&inc),
                    best_dual_bound: Some(&lb),
                    search_metrics: &m,
                    heur_ledger: &ledger,
                    root_sub_mip_sub_ticks: 0,
                    has_fresh_tree_frac_snapshot: true,
                    mip_policy: &mip_policy,
                    rule_costs: super::TreeRuleCosts::default(),
                };
                let lns = super::select_due_tree_slot(&input, Some(heur::LnsClass::Lns));
                // Wide gap: the pool is 15% of the LP reference plus its seed.
                let lp_ref = wu(node_lp_wu) + wu(node_lp_wu) / 2;
                let pool = lp_ref * 15 / 100 + wu(131_072);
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
        let mut ledger = heur::HeuristicLedger::new();
        ledger.mark_deferred_root_fired();
        let mut m = metrics::Metrics::new();
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let rins = h_ledger::RuleFamily::Rins;
        let need = |m: &metrics::Metrics, l: &heur::HeuristicLedger| {
            super::tree_lns_need_sub_ticks(
                rins,
                super::TreeRuleCosts::default(),
                m,
                l,
                &mip_policy.heur.submip,
            )
        };

        m.record_phase(metrics::Phase::RootLp, wu(64_000));
        m.record_phase(metrics::Phase::NodeLp, wu(64_000));

        // 9.1% gap maps to GapStatus::Nominal under default LedgerPolicy.
        let inc = search::IncumbentRecord::for_test(
            heur::PrimalCandidate {
                values: Vec::new(),
                objective: number::Rational::from(110_i128),
                source: heur::CandidateSource::Rounding,
                slot: policy::HeuristicSlot::GLOBAL,
            },
            Vec::new(),
        );
        let lb = number::Rational::from(100_i128);
        let rins_slot = rins.slot();
        // Root-stage samples seed the tree's useful-call cost.
        ledger.record_submip_reach(
            rins_slot,
            wu(48_000),
            heur::submip::SubMipReach::RootSolved {
                after_root_sub_ticks: wu(16_000),
                to_first_leaf_sub_ticks: Some(wu(16_000)),
                expired: false,
            },
        );
        let min_lns = need(&m, &ledger);
        assert_eq!(min_lns, wu(48_000));

        // Initial Nominal-gap attempt must select Rins with at least one useful call.
        let plan_initial = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 1,
            num_workers: 1,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            best_incumbent: Some(&inc),
            best_dual_bound: Some(&lb),
            search_metrics: &m,
            heur_ledger: &ledger,
            root_sub_mip_sub_ticks: 0,
            has_fresh_tree_frac_snapshot: true,
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        let w0_init = plan_initial.assignments.first().expect("w0_init");
        assert_eq!(w0_init.tree_heur, Some(rins_slot));
        assert!(w0_init.tree_heur_cap_sub_ticks >= Some(min_lns));

        // Record 1st miss on Rins and advance NodeLp past its 2x cooldown (65,536 WU).
        ledger.record(heur::LedgerDelta::new(
            rins_slot,
            wu(32_768),
            heur::SlotOutcome::NoSolution,
            0,
        ));
        ledger.record_tree_lp_checkpoint(rins_slot, wu(96_000));
        m.record_phase(metrics::Phase::NodeLp, wu(100_000));

        let rins_req = heur::AllowanceRequest {
            slot: rins_slot,
            stage: heur::ExecutionStage::Tree,
            gap: heur::GapStatus::Nominal,
            total_node_work_sub_ticks: m.total_phase_sub_ticks(),
            cumulative_lp_work_sub_ticks: wu(228_000),
            tree_nodes_explored: m.nodes_processed(),
            integer_density_per_mille: policy::PerMille::default(),
            dual_stagnated: heur::DualStagnationState::Nominal,
            lns_class: heur::LnsClass::Lns,
            lns_useful_sub_ticks: need(&m, &ledger),
            tree_lp_axis_sub_ticks: super::tree_lp_axis_sub_ticks(
                true,
                m.phase_sub_ticks(metrics::Phase::NodeLp),
                m.phase_sub_ticks(metrics::Phase::RootLp),
            ),
        };
        let rins_allowance = ledger.stage_allowance(rins_req, &mip_policy.heur);
        frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 2), 0));
        let plan_after_miss = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 1,
            num_workers: 1,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            best_incumbent: Some(&inc),
            best_dual_bound: Some(&lb),
            search_metrics: &m,
            heur_ledger: &ledger,
            root_sub_mip_sub_ticks: 0,
            has_fresh_tree_frac_snapshot: true,
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        let picked_after = plan_after_miss
            .assignments
            .first()
            .expect("w0_after")
            .tree_heur;
        if rins_allowance.sub_ticks() < need(&m, &ledger) {
            assert_ne!(
                picked_after,
                Some(rins_slot),
                "epoch planner must never schedule a Nominal LNS slot below one useful call"
            );
        } else {
            assert_eq!(picked_after, Some(rins_slot));
        }

        // Once cumulative LP scales so 1st-miss Nominal allowance meets min_lns, Rins is eligible again.
        m.record_phase(metrics::Phase::RootLp, wu(336_000));
        m.record_phase(metrics::Phase::NodeLp, wu(236_000));
        frontier.push(store::StoredNode::root(space_node::NodeId::new(0, 3), 0));
        let plan_high_lp = super::plan_epoch(super::EpochPlanInput {
            epoch_index: 1,
            num_workers: 1,
            frontier: &mut frontier,
            paused_tasks: &mut paused,
            best_incumbent: Some(&inc),
            best_dual_bound: Some(&lb),
            search_metrics: &m,
            heur_ledger: &ledger,
            root_sub_mip_sub_ticks: 0,
            has_fresh_tree_frac_snapshot: true,
            mip_policy: &mip_policy,
            rule_costs: super::TreeRuleCosts::default(),
        });
        assert_eq!(
            plan_high_lp.assignments.first().expect("w0_high").tree_heur,
            Some(rins_slot)
        );
    }
}
