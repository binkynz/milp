//! Pure deterministic barrier epoch planning matching `specs/EpochCoordinator.tla`.

use milp_core::clock;
use milp_exact::number;

use crate::branch::store;
use crate::heur;
use crate::kernel::metrics;
use crate::policy;
use crate::search;

/// Paused node task paired with its partial [`store::StoredNode`] awaiting deterministic resume.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PausedNodeRecord {
    pub(crate) task: store::PausedTask,
    pub(crate) node: store::StoredNode,
}

/// One planned task assigned to a worker slot in a barrier epoch.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct WorkerEpochAssignment {
    pub(crate) worker_id: clock::WorkerId,
    pub(crate) kind: search::EpochTaskKind,
    pub(crate) node: Option<store::StoredNode>,
    pub(crate) tree_heur: Option<policy::HeuristicSlot>,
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
    pub(crate) mip_policy: &'a policy::MipPolicy,
}

pub(crate) fn tree_cuts_budget_allows(
    search_metrics: &metrics::Metrics,
    cuts_policy: &policy::CutsPolicy,
) -> bool {
    let nodes = search_metrics.nodes_processed();
    if nodes < 8 {
        return false;
    }
    let tree_cuts_sub = search_metrics.phase_sub_ticks(metrics::Phase::TreeCuts);
    let node_lp_sub = search_metrics.phase_sub_ticks(metrics::Phase::NodeLp);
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

    let due_heur_slot = if input.mip_policy.heur.enabled.is_on()
        && input.mip_policy.cert.mode != policy::CertifiedMode::Vipr
        && input.epoch_index > 0
    {
        select_due_tree_slot(
            input.epoch_index,
            input.heur_ledger,
            input.best_incumbent,
            input.best_dual_bound,
            input.search_metrics,
            &input.mip_policy.heur,
        )
    } else {
        None
    };
    let mut heur_assigned = false;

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
                apply_tree_cuts: apply_cuts,
                work_cap_sub_ticks: epoch_budget,
            });
            continue;
        }

        // 2. Trailing worker executes periodic tree heuristic slot when multiple workers run.
        if workers > 1
            && w + 1 == workers
            && !heur_assigned
            && let Some(slot) = due_heur_slot
        {
            heur_assigned = true;
            assignments.push(WorkerEpochAssignment {
                worker_id: wid,
                kind: search::EpochTaskKind::HeuristicSlot(slot),
                node: None,
                tree_heur: Some(slot),
                apply_tree_cuts: false,
                work_cap_sub_ticks: epoch_budget,
            });
            continue;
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
            let batch_heur =
                if !heur_assigned && w == 0 && task_kind == search::EpochTaskKind::NodeBatch {
                    heur_assigned = due_heur_slot.is_some();
                    due_heur_slot
                } else {
                    None
                };
            assignments.push(WorkerEpochAssignment {
                worker_id: wid,
                kind: task_kind,
                node: Some(node),
                tree_heur: batch_heur,
                apply_tree_cuts: apply_cuts,
                work_cap_sub_ticks: epoch_budget,
            });
        } else if !heur_assigned
            && w == 0
            && let Some(slot) = due_heur_slot
        {
            heur_assigned = true;
            assignments.push(WorkerEpochAssignment {
                worker_id: wid,
                kind: search::EpochTaskKind::HeuristicSlot(slot),
                node: None,
                tree_heur: Some(slot),
                apply_tree_cuts: false,
                work_cap_sub_ticks: epoch_budget,
            });
        }
    }

    EpochPlan { assignments }
}

fn select_due_tree_slot(
    epoch_index: u64,
    ledger: &heur::HeuristicLedger,
    best_incumbent: Option<&search::IncumbentRecord>,
    best_dual_bound: Option<&number::Rational>,
    metrics: &metrics::Metrics,
    heur_pol: &policy::HeurPolicy,
) -> Option<policy::HeuristicSlot> {
    use crate::heur::ledger as h_ledger;

    const NO_INC_RULES: &[h_ledger::RuleFamily] = &[
        h_ledger::RuleFamily::Rounding,
        h_ledger::RuleFamily::FeasibilityJump,
        h_ledger::RuleFamily::Dive(h_ledger::DiveArm::Fractional),
        h_ledger::RuleFamily::Rens,
        h_ledger::RuleFamily::Dive(h_ledger::DiveArm::Linesearch),
        h_ledger::RuleFamily::FeasibilityPump,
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
    let sub_mip_sub = metrics.phase_sub_ticks(metrics::Phase::SubMip);
    let node_lp_sub = metrics.phase_sub_ticks(metrics::Phase::NodeLp);
    let root_lp_sub = metrics.phase_sub_ticks(metrics::Phase::RootLp);
    let lp_ref = node_lp_sub.saturating_add(
        root_lp_sub.min(node_lp_sub.max(clock::DetClock::work_units_to_sub_ticks(16_384))),
    );
    let (max_std_heur, max_lns_heur) = match gap {
        heur::GapStatus::ClosedOrOverSatisfied => return None,
        heur::GapStatus::NoIncumbent => (
            (lp_ref / 5).saturating_add(clock::DetClock::work_units_to_sub_ticks(16_384)),
            (lp_ref / 6).saturating_add(clock::DetClock::work_units_to_sub_ticks(16_384)),
        ),
        heur::GapStatus::Wide => (
            (lp_ref / 8).saturating_add(clock::DetClock::work_units_to_sub_ticks(8_192)),
            (lp_ref / 8).saturating_add(clock::DetClock::work_units_to_sub_ticks(8_192)),
        ),
        heur::GapStatus::Nominal if tight_gap => (
            (lp_ref / 16).saturating_add(clock::DetClock::work_units_to_sub_ticks(4_096)),
            (lp_ref / 16).saturating_add(clock::DetClock::work_units_to_sub_ticks(4_096)),
        ),
        heur::GapStatus::Nominal => (
            (lp_ref / 12).saturating_add(clock::DetClock::work_units_to_sub_ticks(8_192)),
            (lp_ref / 10).saturating_add(clock::DetClock::work_units_to_sub_ticks(8_192)),
        ),
    };
    let allow_std = tree_heur_sub <= max_std_heur;
    let allow_lns = sub_mip_sub <= max_lns_heur;
    if !allow_std && !allow_lns {
        return None;
    }

    let has_incumbent = best_incumbent.is_some();
    let ring = if has_incumbent {
        INC_RULES
    } else {
        NO_INC_RULES
    };
    let start_idx = (epoch_index as usize) % ring.len();
    for offset in 0..ring.len() {
        let Some(rule) = ring.get((start_idx + offset) % ring.len()).copied() else {
            continue;
        };
        let slot = rule.slot();
        let lns_class = h_ledger::slot_lns_class(slot);
        let phase_allowed = match lns_class {
            heur::LnsClass::Lns => allow_lns,
            heur::LnsClass::Standard => allow_std,
        };
        if !phase_allowed
            || !ledger.is_tree_slot_due(slot, node_lp_sub, has_incumbent, &heur_pol.ledger)
        {
            continue;
        }
        let allowance = ledger.compute_allowance(
            heur::AllowanceRequest {
                slot,
                stage: heur::ExecutionStage::Tree,
                gap,
                total_node_work_sub_ticks: metrics.total_phase_sub_ticks(),
                cumulative_lp_work_sub_ticks: node_lp_sub,
                tree_nodes_explored: metrics.nodes_processed(),
                integer_density_per_mille: policy::PerMille::default(),
                dual_stagnated: heur::DualStagnationState::Nominal,
                lns_class,
            },
            heur_pol,
        );
        if allowance.sub_ticks() > 0 {
            return Some(slot);
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::space::node as space_node;
    use milp_exact::number;

    use crate::branch::store;
    use crate::heur;
    use crate::heur::ledger as h_ledger;
    use crate::kernel::metrics;
    use crate::policy;
    use crate::search;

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
            mip_policy: &mip_policy,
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
        let inc = search::IncumbentRecord {
            point: heur::PrimalCandidate {
                values: Vec::new(),
                objective: number::Rational::from(200_i128),
                source: heur::CandidateSource::Rounding,
                slot: policy::HeuristicSlot::GLOBAL,
            },
            found_at_node: 0,
            found_work_sub_ticks: 0,
            rank_objectives: Vec::new(),
        };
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
            mip_policy: &mip_policy,
        });
        let picked = plan_lns
            .assignments
            .first()
            .expect("worker assignment")
            .tree_heur
            .expect("SubMip slot must not be starved by TreeHeuristics");
        assert_eq!(h_ledger::slot_lns_class(picked), heur::LnsClass::Lns);

        // Once all LNS slots in INC_RULES miss at 16,384 WU, they enter cooldown and are skipped
        // until NodeLp advances by their 2x cooldown (65,536 WU -> 81,920 WU).
        for rule in [
            h_ledger::RuleFamily::Rins,
            h_ledger::RuleFamily::Crossover,
            h_ledger::RuleFamily::Dins,
            h_ledger::RuleFamily::LocalBranching,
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
            mip_policy: &mip_policy,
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
}
