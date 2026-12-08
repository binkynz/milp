//! Per-epoch slot assignment, tree heuristic triggering, cut gating, and node selection policy.
//!
//! # References
//!
//! - Timo Berthold (2006). Primal heuristics for mixed integer programs. Diploma thesis,
//!   Technische Universität Berlin.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.
//! - Emilie Danna, Edward Rothberg, Claude Le Pape (2005). Exploring relaxation induced
//!   neighborhoods to improve MIP solutions. Mathematical Programming 102(1):71-90.
//! - Gregor Hendel (2022). Adaptive large neighborhood search for mixed integer programming.
//!   Mathematical Programming Computation 14(2):185-221.

use num_traits::ToPrimitive as _;

use milp_core::clock;
use milp_exact::number;

use crate::config;
use crate::metrics;
use crate::node::{state, store};
use crate::primal::submip;
use crate::schedule::{self, heuristics};

const SUBMIP_SHARE_DENOM: u64 = 1_000;
const TIGHT_GAP_SUBMIP_SHARE_PM: u64 = 62;
const INCUMBENT_SUBMIP_SHARE_PM: u64 = 125;

/// Scheduling action assigned to a single worker slot in an epoch plan.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum SlotPlan {
    /// Resume the worker's already-paused strong-branching parent node.
    ResumePaused {
        /// Worker owning the paused record.
        worker: clock::WorkerId,
        /// Scheduled heuristic (always `None` for resumed parents).
        tree_cuts: schedule::TreeCutDirective,
        /// Shallow strong-branching eligibility for this resumed node.
        shallow_sb: schedule::ShallowSbDirective,
    },
    /// Continue an in-progress chunked sub-MIP session already paused on this worker slot.
    ContinueSubMip {
        /// Grain-scaled continuation chunk budget.
        budget_raw: u64,
        /// Optional objective cutoff.
        cutoff: Option<i64>,
    },
    /// Start a newly scheduled large-neighborhood sub-MIP session on this slot.
    StartSubMip {
        /// Full sub-MIP task specification.
        spec: schedule::SubMipTaskSpec,
        /// Optional objective cutoff.
        cutoff: Option<i64>,
    },
    /// Pop the next open node from [`store::NodeStore`] using the planned pop strategy.
    PopFrontier {
        /// Scheduled tree heuristic candidate if due, applied prior to popping node metadata if needed.
        tree_heur: Option<heuristics::HeuristicId>,
        /// Shallow strong-branching eligibility for this worker.
        shallow_sb: schedule::ShallowSbDirective,
    },
    /// Leave this worker idle in this epoch.
    Idle,
}

/// Whether a worker slot holds a paused shallow strong-branching parent node.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PausedSbState {
    /// Worker slot holds no paused strong-branching parent node.
    #[default]
    None,
    /// Worker slot holds a paused strong-branching parent node awaiting resumption.
    Paused,
}

/// Whether a worker slot holds a paused chunked sub-MIP session.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PausedSubMipState {
    /// Worker slot holds no paused sub-MIP session.
    #[default]
    None,
    /// Worker slot holds an in-progress sub-MIP session awaiting continuation.
    Paused,
}

/// Complete data-only epoch schedule returned by [`plan_epoch`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct EpochPlan {
    /// Global epoch selection, diving, shallow strong branching, and cut-sync directives.
    pub directives: schedule::EpochDirectives,
    /// Ordered per-worker policy slots (`0..num_workers`).
    pub slots: Vec<SlotPlan>,
    /// Next round-robin tree-heuristic cursor after assigning this epoch's tree heuristics.
    pub next_heur_idx: usize,
    /// Whether in-tree cutting planes are eligible during this epoch.
    pub tree_cuts: schedule::TreeCutDirective,
}

/// Read-only runtime availability flags supplied by the coordinator to [`plan_epoch`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct EpochAvailability<'a> {
    /// Logical worker pool size (`>= 1`).
    pub num_workers: usize,
    /// Number of currently paused intra-epoch strong-branching nodes across workers.
    pub paused_count: usize,
    /// Per-worker paused strong-branching parent state.
    pub worker_has_paused_sb: &'a [PausedSbState],
    /// Per-worker paused chunked sub-MIP session state.
    pub worker_has_paused_submip: &'a [PausedSubMipState],
    /// Most recent resolved node LP relaxation primals for tree `Rins`, if available.
    pub local_primals: Option<&'a [f64]>,
}

/// Relaxation primal points supplied to [`maybe_make_submip_task`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default)]
pub struct SubMipPrimals<'a> {
    /// Root relaxation primal values (`Rens`).
    pub root: Option<&'a [f64]>,
    /// Latest tree-node relaxation primal values (`Rins`).
    pub local: Option<&'a [f64]>,
}

/// Pure-policy epoch planner inspecting `&PolicyState`, `&state::SharedState`,
/// `&metrics::SearchMetrics`, and runtime availability without mutating solver state.
#[must_use]
pub fn plan_epoch(
    policy: &schedule::PolicyState,
    shared: &state::SharedState,
    metrics_state: &metrics::SearchMetrics,
    ctx: &state::LevelContext,
    cfg: &config::EngineConfig,
    root_primals: Option<&Vec<f64>>,
    avail: EpochAvailability<'_>,
) -> EpochPlan {
    let root_point = if root_primals.is_some() {
        heuristics::RootPointStatus::Available
    } else {
        heuristics::RootPointStatus::Absent
    };
    let incumbent = if shared.incumbent.is_some() {
        heuristics::IncumbentPresence::Present
    } else {
        heuristics::IncumbentPresence::Absent
    };
    let dive_strategy =
        policy
            .dive_bandit
            .select(root_point, metrics_state.nodes_processed(), incumbent);
    let pop_strategy = select_pop_strategy_for_workers(shared, metrics_state, avail.num_workers);
    let allow_shallow_sb = if avail.num_workers > 1
        && avail.paused_count == 0
        && shared.tree.node_store.frontier_len() <= 1
    {
        schedule::ShallowSbDirective::Eligible
    } else {
        schedule::ShallowSbDirective::Disabled
    };
    let tree_cuts = if cfg.relaxation.cuts.policy.enabled.is_on()
        && !cfg.runtime.certified.is_on()
        && metrics_state.nodes_processed() >= cfg.relaxation.cuts.schedule.node_min_processed.get()
    {
        schedule::TreeCutDirective::Separate
    } else {
        schedule::TreeCutDirective::Skip
    };

    let mut sb_assigned = false;
    let mut heurs_assigned: usize = 0;
    let max_heurs_per_epoch = if shared.incumbent.is_none() {
        avail.num_workers
    } else {
        1
    };
    let mut submip_active = avail
        .worker_has_paused_submip
        .contains(&PausedSubMipState::Paused);
    let mut heur_cursor = policy.heuristics.next_heur_idx;
    let mut slots = Vec::with_capacity(avail.num_workers);
    let mut remaining_frontier = shared.tree.node_store.frontier_len();
    let cutoff = shared
        .incumbent_objective()
        .and_then(|inc| ctx.objective.cutoff_config.safe_lp_cutoff(inc));

    for w in 0..avail.num_workers {
        let wid = clock::WorkerId::new(u16::try_from(w).unwrap_or(0));
        if avail.worker_has_paused_sb.get(w).copied() == Some(PausedSbState::Paused) {
            let give_sb =
                allow_shallow_sb == schedule::ShallowSbDirective::Eligible && !sb_assigned;
            if give_sb {
                sb_assigned = true;
            }
            slots.push(SlotPlan::ResumePaused {
                worker: wid,
                tree_cuts: schedule::TreeCutDirective::Skip,
                shallow_sb: if give_sb {
                    schedule::ShallowSbDirective::Eligible
                } else {
                    schedule::ShallowSbDirective::Disabled
                },
            });
            continue;
        }

        if avail.worker_has_paused_submip.get(w).copied() == Some(PausedSubMipState::Paused) {
            slots.push(SlotPlan::ContinueSubMip {
                budget_raw: cfg.control.work.slice.grain.get().saturating_mul(4),
                cutoff: None,
            });
            continue;
        }

        let can_try_submip = !submip_active
            && !cfg.runtime.certified.is_on()
            && metrics_state.epochs() >= 1
            && ((avail.num_workers == 1
                && remaining_frontier > 0
                && (shared.incumbent.is_some() || root_primals.is_some()))
                || (avail.num_workers > 1
                    && w + 1 == avail.num_workers
                    && shared.incumbent.is_some()));
        let scheduled_submip = if can_try_submip {
            let primals = SubMipPrimals {
                root: root_primals.map(Vec::as_slice),
                local: avail.local_primals,
            };
            maybe_make_submip_task(policy, shared, metrics_state, ctx, cfg, primals)
        } else {
            None
        };

        if let Some(spec) = scheduled_submip {
            submip_active = true;
            slots.push(SlotPlan::StartSubMip { spec, cutoff });
            continue;
        }

        if remaining_frontier > 0 {
            remaining_frontier -= 1;
            let tree_heur = if heurs_assigned < max_heurs_per_epoch {
                let picked = pick_due_tree_heuristic(
                    &policy.heur_mgr,
                    shared,
                    metrics_state,
                    cfg,
                    &mut heur_cursor,
                );
                if picked.is_some() {
                    heurs_assigned += 1;
                }
                picked
            } else {
                None
            };
            let give_sb =
                allow_shallow_sb == schedule::ShallowSbDirective::Eligible && !sb_assigned;
            if give_sb {
                sb_assigned = true;
            }
            slots.push(SlotPlan::PopFrontier {
                tree_heur,
                shallow_sb: if give_sb {
                    schedule::ShallowSbDirective::Eligible
                } else {
                    schedule::ShallowSbDirective::Disabled
                },
            });
        } else if !submip_active
            && !cfg.runtime.certified.is_on()
            && (shared.incumbent.is_some() || root_primals.is_some())
            && w > 0
        {
            let primals = SubMipPrimals {
                root: root_primals.map(Vec::as_slice),
                local: avail.local_primals,
            };
            if let Some(spec) =
                maybe_make_submip_task(policy, shared, metrics_state, ctx, cfg, primals)
            {
                submip_active = true;
                slots.push(SlotPlan::StartSubMip { spec, cutoff });
            } else {
                slots.push(SlotPlan::Idle);
            }
        } else {
            slots.push(SlotPlan::Idle);
        }
    }

    EpochPlan {
        directives: schedule::EpochDirectives {
            pop_strategy,
            dive_strategy,
            allow_shallow_sb,
            cut_sync: schedule::CutSyncDirective::Sync,
        },
        slots,
        next_heur_idx: heur_cursor,
        tree_cuts,
    }
}

/// Evaluates whether a tree node at `depth` should run in-tree cutting-plane separation.
#[must_use]
pub fn should_run_tree_cuts(
    cfg: &config::EngineConfig,
    metrics_state: &metrics::SearchMetrics,
    depth: u32,
) -> bool {
    should_run_tree_cuts_with_counts(
        cfg,
        metrics_state.phase_raw(metrics::Phase::TreeCuts),
        metrics_state.node_lp_raw(),
        metrics_state.nodes_processed(),
        depth,
    )
}

pub(crate) fn should_run_tree_cuts_with_counts(
    cfg: &config::EngineConfig,
    tree_cuts_raw: u64,
    node_lp_raw: u64,
    nodes_processed: u64,
    depth: u32,
) -> bool {
    let cut_sched = &cfg.relaxation.cuts.schedule;
    let lp_ref = node_lp_raw.max(cfg.search.heur.pace.lp_floor.get());
    let max_depth = cut_sched.node_max_depth.get();
    let epoch_depth_cap = max_depth.saturating_mul(cut_sched.node_epoch_depth_factor.get());
    let epoch_stride = cut_sched.node_epoch_depth_stride.get();
    let depth_ok = depth <= max_depth
        || (max_depth > 0
            && depth <= epoch_depth_cap
            && epoch_stride > 0
            && depth.is_multiple_of(epoch_stride));
    let work_denom = u64::from(cut_sched.node_work_share_denom.get());
    let work_floor = cut_sched.node_work_floor.get();

    cfg.relaxation.cuts.policy.enabled.is_on()
        && !cfg.runtime.certified.is_on()
        && cut_sched.node_rounds.get() > 0
        && depth_ok
        && nodes_processed >= cut_sched.node_min_processed.get()
        && tree_cuts_raw <= (lp_ref / work_denom).saturating_add(work_floor)
}

/// Selects the frontier node selection rule (`BestBound`, `Plunge`, or `PlungeUp`) cleanly
/// from incumbent state, processed epochs, and node-LP work blocks.
#[must_use]
pub fn select_pop_strategy(
    shared: &state::SharedState,
    metrics_state: &metrics::SearchMetrics,
) -> store::PopStrategy {
    select_pop_strategy_for_workers(shared, metrics_state, 1)
}

/// Selects the frontier node selection rule (`BestBound`, `Plunge`, or `PlungeUp`) cleanly
/// from incumbent state, processed epochs, node-LP work blocks, and worker pool size.
#[must_use]
pub fn select_pop_strategy_for_workers(
    shared: &state::SharedState,
    metrics_state: &metrics::SearchMetrics,
    num_workers: usize,
) -> store::PopStrategy {
    if shared.incumbent.is_none() {
        let epoch_idx = metrics_state.epochs();
        let work_block =
            metrics_state.phase_raw(metrics::Phase::NodeLp) / schedule::NODE_PLUNGE_BLOCK_RAW;
        let workers = u64::try_from(num_workers).unwrap_or(1).max(1);
        let policy_epoch_mod = if num_workers > 1 {
            (schedule::NO_INC_POLICY_EPOCH_MODULO / workers).max(4)
        } else {
            schedule::NO_INC_POLICY_EPOCH_MODULO
        };
        let use_policy = epoch_idx.is_multiple_of(policy_epoch_mod)
            || work_block % schedule::NO_INC_POLICY_BLOCK_MODULO
                == schedule::NO_INC_POLICY_BLOCK_MODULO - 1;
        if use_policy {
            store::PopStrategy::Policy
        } else if work_block.is_multiple_of(2) {
            store::PopStrategy::Plunge
        } else {
            store::PopStrategy::PlungeUp
        }
    } else if num_workers > 1 {
        if metrics_state.epochs().is_multiple_of(4) {
            store::PopStrategy::Plunge
        } else {
            store::PopStrategy::Policy
        }
    } else if !metrics_state.epochs().is_multiple_of(2) {
        store::PopStrategy::Plunge
    } else {
        store::PopStrategy::Policy
    }
}

/// Returns `true` when both an incumbent and a dual bound exist and the relative optimality gap is
/// below `schedule::TIGHT_GAP_THRESHOLD` (`1.0%`).
#[must_use]
pub fn has_tight_gap(shared: &state::SharedState, metrics_state: &metrics::SearchMetrics) -> bool {
    let Some(inc) = shared.incumbent_objective() else {
        return false;
    };
    let Some(lb) = shared
        .tree
        .node_store
        .global_lower_bound()
        .or_else(|| metrics_state.dual_bound().cloned())
    else {
        return false;
    };
    let gap = inc.clone() - lb;
    let Some(gap_f) = gap.to_big_rational().to_f64() else {
        return false;
    };
    let Some(inc_f) = inc.to_big_rational().to_f64() else {
        return false;
    };
    let denom = inc_f.abs().max(1.0);

    gap_f >= 0.0 && (gap_f / denom) < schedule::TIGHT_GAP_THRESHOLD
}

/// Picks the next due tree-stage primal heuristic in rotating canonical candidate order.
pub fn pick_due_tree_heuristic(
    heur_mgr: &heuristics::HeuristicManager,
    shared: &state::SharedState,
    metrics_state: &metrics::SearchMetrics,
    cfg: &config::EngineConfig,
    cursor: &mut usize,
) -> Option<heuristics::HeuristicId> {
    if cfg.runtime.certified.is_on() {
        return None;
    }
    let tree_heur_raw = metrics_state.phase_raw(metrics::Phase::TreeHeuristics);
    let lp_ref = metrics_state
        .node_lp_raw()
        .max(cfg.search.heur.pace.lp_floor.get());
    let has_inc = shared.incumbent.is_some();
    let inc_presence = if has_inc {
        heuristics::IncumbentPresence::Present
    } else {
        heuristics::IncumbentPresence::Absent
    };
    let tight_gap = has_tight_gap(shared, metrics_state);
    let max_heur = if tight_gap {
        lp_ref / 16 + schedule::TREE_HEUR_TIGHT_GAP_FLOOR
    } else if has_inc {
        lp_ref / 8 + schedule::TREE_HEUR_INC_FLOOR
    } else {
        lp_ref / 2 + schedule::TREE_HEUR_NO_INC_FLOOR
    };
    if tree_heur_raw > max_heur {
        return None;
    }

    let nodes = metrics_state.nodes_processed();
    let candidates: &[heuristics::HeuristicId] = if has_inc {
        &[
            heuristics::HeuristicId::Rounding,
            heuristics::HeuristicId::Diving,
            heuristics::HeuristicId::CutoffJump,
            heuristics::HeuristicId::Breakout,
        ]
    } else if nodes <= schedule::TREE_HEUR_EARLY_NODE_WINDOW {
        if cfg.search.dive.pass.cadence.period.get() > 0
            && (nodes <= cfg.search.dive.pass.cadence.early.get()
                || nodes.is_multiple_of(schedule::EARLY_TREE_DIVE_MODULO))
            && heur_mgr.is_due(
                heuristics::HeuristicId::Diving,
                metrics_state,
                inc_presence,
                &cfg.search.heur,
            )
        {
            return Some(heuristics::HeuristicId::Diving);
        }
        &[
            heuristics::HeuristicId::Rounding,
            heuristics::HeuristicId::FeasibilityJump,
            heuristics::HeuristicId::Diving,
            heuristics::HeuristicId::Breakout,
            heuristics::HeuristicId::ShiftPropagate,
        ]
    } else {
        &[
            heuristics::HeuristicId::Rounding,
            heuristics::HeuristicId::FeasibilityJump,
            heuristics::HeuristicId::Diving,
            heuristics::HeuristicId::Breakout,
        ]
    };

    for offset in 0..candidates.len() {
        let idx = (*cursor + offset) % candidates.len();
        let Some(&hid) = candidates.get(idx) else {
            continue;
        };
        if heur_mgr.is_due(hid, metrics_state, inc_presence, &cfg.search.heur) {
            *cursor = (idx + 1) % candidates.len();
            return Some(hid);
        }
    }

    None
}

/// Evaluates whether a background/periodic sub-MIP LNS pass (`Rins`, `Rens`, `LocalBranching`, or
/// `Proximity`) is due and constructs its [`schedule::SubMipTaskSpec`].
#[must_use]
pub fn maybe_make_submip_task(
    policy: &schedule::PolicyState,
    shared: &state::SharedState,
    metrics_state: &metrics::SearchMetrics,
    ctx: &state::LevelContext,
    cfg: &config::EngineConfig,
    primals: SubMipPrimals<'_>,
) -> Option<schedule::SubMipTaskSpec> {
    let has_inc = shared.incumbent.is_some();
    let submip_raw = metrics_state.phase_raw(metrics::Phase::SubMip);
    let lp_ref = metrics_state
        .node_lp_raw()
        .max(cfg.search.heur.pace.lp_floor.get());
    let inc_presence = if has_inc {
        heuristics::IncumbentPresence::Present
    } else {
        heuristics::IncumbentPresence::Absent
    };
    let base_share = u64::from(cfg.search.heur.submip.budget.share_per_mille.get());
    let share_pm = if has_tight_gap(shared, metrics_state) {
        base_share.min(TIGHT_GAP_SUBMIP_SHARE_PM)
    } else if has_inc {
        base_share.min(INCUMBENT_SUBMIP_SHARE_PM)
    } else {
        base_share
    };
    let max_submip =
        lp_ref.saturating_mul(share_pm) / SUBMIP_SHARE_DENOM + schedule::SUBMIP_BUDGET_FLOOR;
    let rem_submip = max_submip.saturating_sub(submip_raw);
    let grain = cfg.control.work.slice.grain.get();
    if rem_submip < grain {
        return None;
    }

    let max_rens_runs = u64::from(cfg.search.heur.tree_rens.max_runs.get());
    let rens_fresh = max_rens_runs > 0
        && policy
            .heur_mgr
            .ledger(heuristics::HeuristicId::Rens)
            .calls()
            < max_rens_runs;

    let rins_ready_for_explore = cfg.search.heur.submip.rins.enabled.is_off()
        || policy
            .heur_mgr
            .ledger(heuristics::HeuristicId::Rins)
            .counts
            .tree_calls
            >= 1;
    let kind = if has_inc
        && cfg.search.heur.submip.rins.enabled.is_on()
        && primals.local.or(primals.root).is_some()
        && policy.heur_mgr.is_due(
            heuristics::HeuristicId::Rins,
            metrics_state,
            inc_presence,
            &cfg.search.heur,
        ) {
        submip::SubMipKind::Rins
    } else if !has_inc
        && primals.root.is_some()
        && rens_fresh
        && policy.heur_mgr.is_due(
            heuristics::HeuristicId::Rens,
            metrics_state,
            inc_presence,
            &cfg.search.heur,
        )
    {
        submip::SubMipKind::Rens
    } else if has_inc
        && rins_ready_for_explore
        && cfg
            .search
            .heur
            .submip
            .neighborhood
            .local_branching_enabled
            .is_on()
        && policy.heur_mgr.is_due(
            heuristics::HeuristicId::LocalBranching,
            metrics_state,
            inc_presence,
            &cfg.search.heur,
        )
    {
        submip::SubMipKind::LocalBranching
    } else if has_inc
        && rins_ready_for_explore
        && cfg
            .search
            .heur
            .submip
            .neighborhood
            .proximity_enabled
            .is_on()
        && policy.heur_mgr.is_due(
            heuristics::HeuristicId::Proximity,
            metrics_state,
            inc_presence,
            &cfg.search.heur,
        )
    {
        submip::SubMipKind::Proximity
    } else {
        return None;
    };

    let inc_vals = shared.incumbent.as_ref().map(|inc| {
        ctx.problems
            .problem
            .columns()
            .iter()
            .map(|(cid, _)| {
                ctx.problems
                    .postsolve
                    .original(cid)
                    .and_then(|orig_c| inc.candidate.values.get(orig_c.slot()))
                    .and_then(number::Rational::as_i128)
                    .map_or(0, |v| {
                        i64::try_from(v.clamp(i128::from(i64::MIN), i128::from(i64::MAX)))
                            .unwrap_or(0)
                    })
            })
            .collect()
    });
    let hid = match kind {
        submip::SubMipKind::Rins => heuristics::HeuristicId::Rins,
        submip::SubMipKind::Rens | submip::SubMipKind::Fixing => heuristics::HeuristicId::Rens,
        submip::SubMipKind::LocalBranching => heuristics::HeuristicId::LocalBranching,
        submip::SubMipKind::Proximity => heuristics::HeuristicId::Proximity,
    };
    let raw_cap = policy
        .heur_mgr
        .budget_cap(hid, metrics_state, grain, &cfg.search.heur);
    let mut budget_raw = raw_cap.min(rem_submip).max(grain);
    if matches!(
        kind,
        submip::SubMipKind::LocalBranching | submip::SubMipKind::Proximity
    ) && policy.heur_mgr.ledger(hid).counts.successes == 0
    {
        let exp_cap = cfg
            .search
            .heur
            .roi
            .exploratory_submip_cap
            .get()
            .min((rem_submip / 2).max(grain));
        budget_raw = budget_raw.min(exp_cap).max(grain);
    }
    let relaxed = match kind {
        submip::SubMipKind::Rins => primals.local.or(primals.root).map(<[f64]>::to_vec),
        _ => primals.root.map(<[f64]>::to_vec),
    };

    Some(schedule::SubMipTaskSpec {
        kind,
        relaxed,
        incumbent: inc_vals,
        budget_raw,
    })
}
