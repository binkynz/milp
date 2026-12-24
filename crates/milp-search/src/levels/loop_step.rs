//! Per-level block-pass scheduling and execution for the lexicographic driver.

#[cfg(feature = "vipr")]
use milp_cert as cert;
use milp_core::{clock, exec, problem, proof, space};
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::{estimate, metrics};
use milp_model::policy;

use super::decompose;
use super::reassemble;
use crate as search;
use crate::branch::close_reason;
use crate::{coordinator, holds, level_events, restart, vipr_bridge};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BlockPass {
    RootInit,
    TreeQuantum(Option<u64>),
}

// Fixed work-limit-independent RootInit + geometric tree quantum schedule across decoupled
// blocks ensures strict L / 2*L / Unlimited prefix determinism without starving later blocks.
const MULTI_BLOCK_PASSES: [BlockPass; 11] = [
    BlockPass::RootInit,
    BlockPass::TreeQuantum(Some(4)),
    BlockPass::TreeQuantum(Some(8)),
    BlockPass::TreeQuantum(Some(16)),
    BlockPass::TreeQuantum(Some(32)),
    BlockPass::TreeQuantum(Some(64)),
    BlockPass::TreeQuantum(Some(128)),
    BlockPass::TreeQuantum(Some(256)),
    BlockPass::TreeQuantum(Some(512)),
    BlockPass::TreeQuantum(Some(1_024)),
    BlockPass::TreeQuantum(None),
];
const SINGLE_BLOCK_PASSES: [BlockPass; 1] = [BlockPass::TreeQuantum(None)];

pub(super) struct LevelRunContext<'a> {
    pub(super) mip_policy: &'a policy::MipPolicy,
    pub(super) level_policy: &'a policy::MipPolicy,
    pub(super) execution: &'a exec::Execution,
    pub(super) cancel: Option<&'a clock::CancelToken>,
    pub(super) lvl_idx: usize,
    pub(super) lvl_id: problem::objective::LevelId,
    pub(super) fixed_offset_here: i128,
    pub(super) initial_prep_sub_ticks: u64,
    pub(super) single_unmapped_parent: bool,
}

pub(super) struct LevelAccumulators {
    pub(super) cumulative_sub_ticks: u64,
    pub(super) cumulative_stats: clock::UnweightedStats,
    pub(super) total_metrics: metrics::Metrics,
    pub(super) total_closes: close_reason::CloseCounts,
    pub(super) total_heur: heur::scheduler::HeurScheduler,
    pub(super) final_ray: Option<proof::Ray>,
    pub(super) final_opt: Option<proof::Optimality>,
    pub(super) final_vipr_status: crate::ViprStatus,
    #[cfg(feature = "vipr")]
    pub(super) final_vipr_proof: Option<cert::EmittedProof>,
    #[cfg(feature = "vipr")]
    pub(super) level_vipr_proofs: Vec<(
        problem::objective::LevelId,
        crate::ViprStatus,
        Option<cert::EmittedProof>,
    )>,
}

pub(super) enum LevelPassStatus {
    AllOptimal,
    Infeasible,
    Unbounded {
        stop_reason: Option<clock::StopReason>,
    },
    InfeasibleOrUnbounded {
        stop_reason: Option<clock::StopReason>,
    },
    Stopped {
        reason: clock::StopReason,
    },
}

impl LevelPassStatus {
    pub(super) const fn is_all_optimal(&self) -> bool {
        matches!(self, Self::AllOptimal)
    }

    pub(super) const fn stop_reason(&self) -> Option<clock::StopReason> {
        match *self {
            Self::AllOptimal | Self::Infeasible => None,
            Self::Unbounded { stop_reason } | Self::InfeasibleOrUnbounded { stop_reason } => {
                stop_reason
            }
            Self::Stopped { reason } => Some(reason),
        }
    }
}

pub(super) struct LevelPassResult {
    pub(super) block_readings: Vec<Option<number::Rational>>,
    pub(super) block_duals: Vec<Option<number::Rational>>,
    pub(super) block_unbounded: Vec<bool>,
    pub(super) status: LevelPassStatus,
    pub(super) level_nodes: u64,
    pub(super) level_work: u64,
}

pub(super) fn run_level_block_passes(
    ctx: &LevelRunContext<'_>,
    blocks: &mut [super::ActiveBlock],
    acc: &mut LevelAccumulators,
    observer: &mut dyn search::SearchObserver,
) -> Result<LevelPassResult, search::SearchError> {
    let num_blocks = blocks.len();
    let mut block_readings: Vec<Option<number::Rational>> = vec![None; num_blocks];
    let mut block_duals: Vec<Option<number::Rational>> = vec![None; num_blocks];
    let mut level_infeasible = false;
    let mut level_unbounded = false;
    let mut level_inf_or_unb = false;
    let mut level_stop_reason: Option<clock::StopReason> = None;
    let mut level_nodes = 0_u64;
    let mut level_work = if ctx.lvl_idx == 0 {
        ctx.initial_prep_sub_ticks
    } else {
        0_u64
    };

    let mut level_events =
        level_events::LevelEvents::new(ctx.lvl_id, ctx.fixed_offset_here, num_blocks);
    level_events.settle_fixed(observer, acc.cumulative_sub_ticks);

    let level_start_sub_ticks = acc.cumulative_sub_ticks;
    let level_cap_sub = ctx
        .level_policy
        .search
        .budgets
        .level_work_limit
        .map(|lim| level_start_sub_ticks.saturating_add(lim.sub_ticks()));
    let exec_cap_sub = match (
        ctx.mip_policy.execution.work_limit,
        ctx.level_policy.execution.work_limit,
    ) {
        (Some(a), Some(b)) => Some(a.sub_ticks().min(b.sub_ticks())),
        (Some(a), None) => Some(a.sub_ticks()),
        (None, Some(b)) => Some(b.sub_ticks()),
        (None, None) => None,
    };
    let hard_cap_sub = match (exec_cap_sub, level_cap_sub) {
        (Some(e), Some(l)) => Some(e.min(l)),
        (Some(e), None) => Some(e),
        (None, Some(l)) => Some(l),
        (None, None) => None,
    };

    for block in blocks.iter_mut() {
        block.settled_optimal = false;
        block.last_reading = None;
        block.last_postsolve = None;
        block.last_reduced_costs = None;
        block.cached_reduced = None;
        block.resumable = None;
    }

    let passes: &[BlockPass] = if num_blocks > 1 {
        &MULTI_BLOCK_PASSES
    } else {
        &SINGLE_BLOCK_PASSES
    };

    let mut closed_tree_progress: Option<estimate::TreeProgress> = None;
    let mut block_unbounded = vec![false; num_blocks];
    let mut block_inf_or_unb = vec![false; num_blocks];

    for &pass in passes {
        let mut fatal_stop = false;

        for b_idx in 0..num_blocks {
            let Some(block) = blocks.get_mut(b_idx) else {
                continue;
            };
            if block.settled_optimal
                || block_unbounded.get(b_idx).copied().unwrap_or(false)
                || block_inf_or_unb.get(b_idx).copied().unwrap_or(false)
            {
                continue;
            }

            if clock::CancelToken::any_cancelled(ctx.cancel) {
                level_stop_reason = Some(clock::StopReason::Cancelled);
                fatal_stop = true;
                break;
            }
            let hard_reached_before =
                search::execution_limit_reached(ctx.mip_policy, acc.cumulative_sub_ticks)
                    || search::execution_limit_reached(ctx.level_policy, acc.cumulative_sub_ticks)
                    || level_cap_sub.is_some_and(|cap| acc.cumulative_sub_ticks >= cap);
            if hard_reached_before {
                level_stop_reason = level_stop_reason.or(Some(clock::StopReason::WorkLimit));
                fatal_stop = true;
                break;
            }

            let (phase_mode, slice_policy, hard_hit_possible) = slice_policy_for_pass(
                pass,
                block,
                ctx.level_policy,
                acc.cumulative_sub_ticks,
                exec_cap_sub,
                level_cap_sub,
                hard_cap_sub,
            );

            let held_limits: Vec<space::hold::Hold> = block
                .local_exact_holds
                .iter()
                .map(|&(id, ref lim)| {
                    holds::rational_to_core_value(lim).map(|val| space::hold::Hold::new(id, val))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let exact_held: Vec<number::Rational> = block
                .local_exact_holds
                .iter()
                .map(|(_, lim)| lim.clone())
                .collect();

            let input = coordinator::SingleLevelInput {
                projected_basis: None,
                clone_state: block.working.clone(),
                active_level: ctx.lvl_id,
                held_limits,
                exact_held,
                warm_start_points: block.warm_starts.clone(),
                historical_sub_ticks: acc.cumulative_sub_ticks,
                historical_stats: acc.cumulative_stats,
                ablation: acc.total_heur.ablation_overrides().clone(),
            };

            let controlled = coordinator::solve_single_level_with_control(
                input,
                coordinator::SliceControl {
                    mode: phase_mode,
                    cached_reduced: block.cached_reduced.take(),
                    table_retention: restart::finalize::TableRetention::PreserveWorkingSpace,
                    resumable: block.resumable.take(),
                },
                &slice_policy,
                ctx.execution,
                ctx.cancel,
                &mut level_events.scope(&mut *observer, b_idx),
            )?;
            block.resumable = controlled.resumable;
            let res = controlled.result;
            let hard_reached =
                search::execution_limit_reached(ctx.mip_policy, res.telemetry.cumulative_sub_ticks)
                    || search::execution_limit_reached(
                        ctx.level_policy,
                        res.telemetry.cumulative_sub_ticks,
                    )
                    || level_cap_sub.is_some_and(|cap| res.telemetry.cumulative_sub_ticks >= cap);
            let stopped_by_hard_limit = matches!(
                res.outcome.status,
                search::SolveStatus::FeasibleStopped {
                    reason: clock::StopReason::WorkLimit
                } | search::SolveStatus::UnsettledStopped {
                    reason: clock::StopReason::WorkLimit
                }
            ) && (hard_reached || hard_hit_possible);
            if stopped_by_hard_limit {
                level_events.record_bound_quiet(b_idx, res.outcome.best_dual_bound.as_ref());
            } else {
                level_events.record_bound(
                    b_idx,
                    res.outcome.best_dual_bound.as_ref(),
                    observer,
                    res.telemetry.cumulative_sub_ticks,
                );
            }
            acc.cumulative_sub_ticks = res.telemetry.cumulative_sub_ticks;
            acc.cumulative_stats = res.telemetry.cumulative_stats;
            let delta = metrics::MetricsDelta {
                phase_sub_ticks: *res.telemetry.metrics.all_phase_sub_ticks(),
                heur_lp_sub_ticks: res.telemetry.metrics.heur_lp_sub_ticks(),
                node_lp_sub_ticks: res.telemetry.metrics.node_lp_sub_ticks(),
                nodes_processed: res.telemetry.metrics.nodes_processed(),
                lp_solves: res.telemetry.metrics.lp_solves(),
                simplex_pivots: res.telemetry.metrics.simplex_pivots(),
                cuts_applied: res.telemetry.metrics.cuts_applied(),
                clauses_learned: res.telemetry.metrics.clauses_learned(),
                tightenings: res.telemetry.metrics.tightenings(),
                restarts: res.telemetry.metrics.restarts(),
            };
            acc.total_metrics.merge_delta(&delta);
            acc.total_closes.merge(&res.telemetry.closes);
            let tp = res.telemetry.metrics.tree_progress();
            if tp.is_closed() {
                closed_tree_progress = Some(tp);
            } else {
                acc.total_metrics.record_tree_progress(tp);
            }
            acc.total_heur.merge_delta(&res.heur_delta);
            level_nodes = level_nodes.saturating_add(res.outcome.nodes_explored);
            level_work = level_work.saturating_add(res.outcome.work_spent_sub_ticks);

            block.working.carried_basis = res.carryover.final_basis;
            block.working.carried_cuts = res.carryover.surviving_cuts;
            block.working.cuts_in_working_space = false;
            block.working.carried_below = res.carryover.carried_below;
            block.working.carried_clauses = res.carryover.surviving_clauses;
            block.working.carried_fixings = res.carryover.surviving_fixings;
            block.working.carried_pseudocosts = res.carryover.surviving_pseudocosts;
            block.cached_reduced = res.carryover.cached_reduced;
            if res.incumbent.is_some() {
                block.working.carried_incumbent = res.incumbent;
            }
            if ctx.single_unmapped_parent && res.optimality.is_some() {
                acc.final_opt = res.optimality;
            }
            acc.final_vipr_status =
                vipr_bridge::combine_vipr_status(acc.final_vipr_status, res.cert.vipr_status);
            #[cfg(feature = "vipr")]
            {
                if res.cert.vipr_proof.is_some() {
                    acc.final_vipr_proof = res.cert.vipr_proof.clone();
                }
                vipr_bridge::record_level_vipr(
                    &mut acc.level_vipr_proofs,
                    ctx.lvl_id,
                    res.cert.vipr_status,
                    res.cert.vipr_proof,
                );
            }

            if let Some(ref inc) = res.outcome.best_incumbent
                && let Some(slot) = block_readings.get_mut(b_idx)
                && slot.as_ref().is_none_or(|old| inc < old)
            {
                *slot = Some(inc.clone());
                block.last_reading = Some(inc.clone());
            }
            if res.carryover.root_postsolve.is_some() {
                block.last_postsolve = res.carryover.root_postsolve;
            }
            if res.carryover.root_reduced_costs.is_some() {
                block.last_reduced_costs = res.carryover.root_reduced_costs;
            }
            if let Some(ref db) = res.outcome.best_dual_bound
                && let Some(slot) = block_duals.get_mut(b_idx)
                && slot.as_ref().is_none_or(|old| db > old)
            {
                *slot = Some(db.clone());
            }

            match res.outcome.status {
                search::SolveStatus::Optimal => {
                    block.settled_optimal = true;
                }
                search::SolveStatus::Infeasible => {
                    level_infeasible = true;
                    fatal_stop = true;
                    break;
                }
                search::SolveStatus::Unbounded => {
                    level_unbounded = true;
                    if let Some(slot) = block_unbounded.get_mut(b_idx) {
                        *slot = true;
                    }
                    if acc.final_ray.is_none() || level_inf_or_unb {
                        acc.final_ray =
                            reassemble::parent_ray(res.ray, block.orig_col_map.as_deref());
                    }
                }
                search::SolveStatus::InfeasibleOrUnbounded => {
                    level_inf_or_unb = true;
                    if let Some(slot) = block_inf_or_unb.get_mut(b_idx) {
                        *slot = true;
                    }
                    if acc.final_ray.is_none() {
                        acc.final_ray =
                            reassemble::parent_ray(res.ray, block.orig_col_map.as_deref());
                    }
                }
                search::SolveStatus::FeasibleStopped { reason }
                | search::SolveStatus::UnsettledStopped { reason } => {
                    let hard_reached =
                        search::execution_limit_reached(ctx.mip_policy, acc.cumulative_sub_ticks)
                            || search::execution_limit_reached(
                                ctx.level_policy,
                                acc.cumulative_sub_ticks,
                            )
                            || level_cap_sub.is_some_and(|cap| acc.cumulative_sub_ticks >= cap);
                    let continue_next_slice = match pass {
                        BlockPass::RootInit => {
                            matches!(reason, clock::StopReason::WorkLimit) && !hard_reached
                        }
                        BlockPass::TreeQuantum(Some(_)) => {
                            matches!(reason, clock::StopReason::WorkLimit)
                                && !hard_hit_possible
                                && !hard_reached
                        }
                        BlockPass::TreeQuantum(None) => false,
                    };
                    if !continue_next_slice {
                        level_stop_reason = Some(reason);
                        fatal_stop = true;
                        break;
                    }
                }
            }
        }

        if fatal_stop
            || blocks.iter().enumerate().all(|(i, b)| {
                b.settled_optimal
                    || block_unbounded.get(i).copied().unwrap_or(false)
                    || block_inf_or_unb.get(i).copied().unwrap_or(false)
            })
        {
            break;
        }
    }

    let status = if level_infeasible {
        LevelPassStatus::Infeasible
    } else if level_unbounded {
        LevelPassStatus::Unbounded {
            stop_reason: level_stop_reason,
        }
    } else if level_inf_or_unb {
        LevelPassStatus::InfeasibleOrUnbounded {
            stop_reason: level_stop_reason,
        }
    } else if let Some(reason) = level_stop_reason {
        LevelPassStatus::Stopped { reason }
    } else if blocks.iter().all(|b| b.settled_optimal) {
        LevelPassStatus::AllOptimal
    } else {
        LevelPassStatus::Stopped {
            reason: clock::StopReason::WorkLimit,
        }
    };
    if matches!(
        status,
        LevelPassStatus::AllOptimal | LevelPassStatus::Infeasible
    ) && let Some(tp) = closed_tree_progress
    {
        acc.total_metrics.record_tree_progress(tp);
    }

    Ok(LevelPassResult {
        block_readings,
        block_duals,
        block_unbounded,
        status,
        level_nodes,
        level_work,
    })
}

fn slice_policy_for_pass(
    pass: BlockPass,
    block: &super::ActiveBlock,
    level_policy: &policy::MipPolicy,
    cumulative_sub_ticks: u64,
    exec_cap_sub: Option<u64>,
    level_cap_sub: Option<u64>,
    hard_cap_sub: Option<u64>,
) -> (coordinator::SolvePhaseMode, policy::MipPolicy, bool) {
    match pass {
        BlockPass::RootInit => {
            let mut p = *level_policy;
            p.execution.work_limit = exec_cap_sub.map(policy::DetBudget::from_sub_ticks);
            p.search.budgets.level_work_limit = level_cap_sub.map(|cap| {
                policy::DetBudget::from_sub_ticks(cap.saturating_sub(cumulative_sub_ticks).max(1))
            });
            (
                coordinator::SolvePhaseMode::RootInit,
                p,
                hard_cap_sub.is_some(),
            )
        }
        BlockPass::TreeQuantum(Some(q_ticks)) => {
            let block_nnz = decompose::problem_nnz(&block.working.current_problem);
            let base_quantum_sub = policy::DetBudget::from_ticks(q_ticks).sub_ticks();
            let quantum_sub = base_quantum_sub.max(clock::DetClock::work_units_to_sub_ticks(
                block_nnz.saturating_mul(q_ticks),
            ));
            let target_sub = cumulative_sub_ticks.saturating_add(quantum_sub);
            let hit_possible = hard_cap_sub.is_some_and(|cap| target_sub >= cap);
            let exec_bounded = exec_cap_sub.map_or(target_sub, |cap| target_sub.min(cap));
            let mut p = *level_policy;
            p.execution.work_limit = Some(policy::DetBudget::from_sub_ticks(exec_bounded));
            p.search.budgets.level_work_limit = level_cap_sub.map(|cap| {
                policy::DetBudget::from_sub_ticks(cap.saturating_sub(cumulative_sub_ticks).max(1))
            });
            (coordinator::SolvePhaseMode::TreeQuantum, p, hit_possible)
        }
        BlockPass::TreeQuantum(None) => {
            let mut p = *level_policy;
            p.execution.work_limit = exec_cap_sub.map(policy::DetBudget::from_sub_ticks);
            p.search.budgets.level_work_limit = level_cap_sub.map(|cap| {
                policy::DetBudget::from_sub_ticks(cap.saturating_sub(cumulative_sub_ticks).max(1))
            });
            (coordinator::SolvePhaseMode::Full, p, hard_cap_sub.is_some())
        }
    }
}
