//! Pure deterministic barrier epoch planning matching `specs/EpochCoordinator.tla`.

use milp_core::clock;
use milp_exact::number;

use crate::branch::store;
use crate::heur;
use crate::kernel::metrics;
use crate::policy;
use crate::search;

/// Returns the unified minimum deterministic work threshold (in sub-ticks) required before
/// launching an LNS sub-MIP pass in tree search or Stage 4.
#[must_use]
pub(crate) const fn min_tree_lns_budget_sub_ticks(submip: &policy::SubMipPolicy) -> u64 {
    heur::ledger::min_tree_lns_budget_sub_ticks(submip)
}

/// Returns the deterministic LP-work axis (in sub-ticks) used identically for both tree slot
/// readiness checks and post-execution checkpoint recording.
#[must_use]
pub(crate) const fn tree_lp_axis_sub_ticks(
    is_lns: bool,
    node_lp_sub: u64,
    root_lp_sub: u64,
) -> u64 {
    if is_lns {
        node_lp_sub.saturating_add(root_lp_sub / 2)
    } else {
        node_lp_sub
    }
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
    let start_idx = (epoch_index as usize) % ring.len();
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
            heur::LnsClass::Lns => allow_lns,
            heur::LnsClass::Standard => allow_std,
        };
        let due_lp_sub =
            tree_lp_axis_sub_ticks(lns_class == heur::LnsClass::Lns, node_lp_sub, root_lp_sub);
        if !phase_allowed
            || !ledger.is_tree_slot_due(slot, due_lp_sub, has_incumbent, &heur_pol.ledger)
        {
            continue;
        }
        let allowance = ledger.stage_allowance(
            heur::AllowanceRequest {
                slot,
                stage: heur::ExecutionStage::Tree,
                gap,
                total_node_work_sub_ticks: metrics.total_phase_sub_ticks(),
                cumulative_lp_work_sub_ticks: node_lp_sub.saturating_add(root_lp_sub),
                tree_nodes_explored: metrics.nodes_processed(),
                integer_density_per_mille: policy::PerMille::default(),
                dual_stagnated: heur::DualStagnationState::Nominal,
                lns_class,
            },
            heur_pol,
        );
        let remaining_cap = match lns_class {
            heur::LnsClass::Lns => max_lns_heur.saturating_sub(tree_sub_mip_sub),
            heur::LnsClass::Standard => max_std_heur.saturating_sub(tree_heur_sub),
        };
        let min_cap_required = if lns_class == heur::LnsClass::Lns {
            min_tree_lns_budget_sub_ticks(&heur_pol.submip)
        } else {
            1
        };
        if allowance.sub_ticks() >= min_cap_required && remaining_cap >= min_cap_required {
            return Some((slot, remaining_cap));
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
            root_sub_mip_sub_ticks: 0,
            has_fresh_tree_frac_snapshot: false,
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
            root_sub_mip_sub_ticks: 0,
            has_fresh_tree_frac_snapshot: false,
            mip_policy: &mip_policy,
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
        });
        let w0 = plan.assignments.first().expect("w0");
        assert_eq!(w0.kind, search::EpochTaskKind::StrongBranchProbe);
        let w0_heur = w0
            .tree_heur
            .expect("Worker 0 must retain Standard heuristic slot during StrongBranchProbe");
        assert_eq!(h_ledger::slot_lns_class(w0_heur), heur::LnsClass::Standard);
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
        let min_lns = super::min_tree_lns_budget_sub_ticks(&mip_policy.heur.submip);

        m.record_phase(metrics::Phase::RootLp, wu(64_000));
        m.record_phase(metrics::Phase::NodeLp, wu(64_000));

        // 9.1% gap maps to GapStatus::Nominal under default LedgerPolicy.
        let inc = search::IncumbentRecord {
            point: heur::PrimalCandidate {
                values: Vec::new(),
                objective: number::Rational::from(110_i128),
                source: heur::CandidateSource::Rounding,
                slot: policy::HeuristicSlot::GLOBAL,
            },
            found_at_node: 0,
            found_work_sub_ticks: 0,
            rank_objectives: Vec::new(),
        };
        let lb = number::Rational::from(100_i128);
        let rins_slot = h_ledger::RuleFamily::Rins.slot();

        // Initial Nominal-gap attempt must select Rins with at least min_lns budget.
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
        });
        let picked_after = plan_after_miss
            .assignments
            .first()
            .expect("w0_after")
            .tree_heur;
        if rins_allowance.sub_ticks() < min_lns {
            assert_ne!(
                picked_after,
                Some(rins_slot),
                "epoch planner must never schedule a Nominal LNS slot below min_tree_lns"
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
        });
        assert_eq!(
            plan_high_lp.assignments.first().expect("w0_high").tree_heur,
            Some(rins_slot)
        );
    }
}
