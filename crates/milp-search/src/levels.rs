//! Multi-level lexicographic orchestrator with component analysis, optimal-face fixings,
//! dynamic inter-level decomposition, and fail-closed cancel reassembly.

use std::sync::Arc;

use milp_core::{clock, exec, problem, space};
use milp_cuts::pool;
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::{conflict, estimate, metrics};
use milp_model::{ablation, policy};
use milp_presolve::postsolve;

use self::decompose::{
    SplitAction, SplitContext, build_initial_blocks, can_auto_split_from,
    collect_split_face_fixings, policy_for_level, problem_nnz, try_split_block_after_level,
};
use self::project::set_local_hold;
use self::reassemble::{
    collect_parent_tie_fixings, combine_with_fixed_offset, level_incumbent_trail,
    map_fixings_to_working, merge_transition_clock, parent_ray, reassemble_parent_incumbent,
};
use crate as search;
use crate::branch::reduced_costs;
use crate::{
    commit, coordinator, holds, holds_apply, level_events, restart, tie_passes, vipr_bridge,
};

mod decompose;
mod project;
mod reassemble;

/// Decomposed or full-problem block tracked across all objective levels.
pub(super) struct ActiveBlock {
    orig_col_map: Option<Vec<problem::column::Id>>,
    working: holds::LexWorkingClone,
    warm_starts: Vec<Vec<number::Rational>>,
    local_exact_holds: Vec<(problem::objective::LevelId, number::Rational)>,
    last_postsolve: Option<Arc<postsolve::Postsolve>>,
    last_reduced_costs: Option<reduced_costs::SafeReducedCostTable>,
    last_reading: Option<number::Rational>,
    cached_reduced: Option<coordinator::CachedReducedState>,
    resumable: Option<coordinator::ResumableBlockState>,
    settled_optimal: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BlockPass {
    RootInit,
    TreeQuantum(Option<u64>),
}

pub(super) enum InitialBlocks {
    Infeasible,
    Ready {
        blocks: Vec<ActiveBlock>,
        fixed_parent_cols: Vec<Option<i64>>,
        all_fixed_obj_offsets: Vec<i128>,
        prep_sub_ticks: u64,
        prep_stats: clock::UnweightedStats,
    },
}

/// Orchestrates all declared lexicographic objective levels on `problem` applying independent
/// per-level [`policy::MipPolicy`] overrides keyed by [`problem::objective::LevelId`] without
/// cross-level squashing.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "test compatibility entry point")
)]
pub(crate) fn solve_all_levels_with_overrides(
    problem: &problem::Problem,
    mip_policy: &policy::MipPolicy,
    level_overrides: &[(problem::objective::LevelId, policy::MipPolicy)],
    execution: &exec::Execution,
    warm_starts: &[Vec<number::Rational>],
    cancel: Option<&clock::CancelToken>,
    observer: &mut dyn search::SearchObserver,
) -> Result<search::SolveOutcome, search::SearchError> {
    solve_all_levels_with_ablation(
        problem,
        mip_policy,
        level_overrides,
        &ablation::AblationOverrides::default(),
        execution,
        warm_starts,
        cancel,
        observer,
    )
}

/// Orchestrates all declared lexicographic objective levels honoring per-component
/// [`ablation::AblationOverrides`].
#[expect(clippy::too_many_arguments, reason = "internal orchestrator boundary")]
pub(crate) fn solve_all_levels_with_ablation(
    problem: &problem::Problem,
    mip_policy_in: &policy::MipPolicy,
    level_overrides_in: &[(problem::objective::LevelId, policy::MipPolicy)],
    ablation_ov: &ablation::AblationOverrides,
    execution: &exec::Execution,
    warm_starts: &[Vec<number::Rational>],
    cancel: Option<&clock::CancelToken>,
    observer: &mut dyn search::SearchObserver,
) -> Result<search::SolveOutcome, search::SearchError> {
    let (base_policy, eff_overrides) =
        vipr_bridge::apply_symmetry_ablation(mip_policy_in, level_overrides_in, ablation_ov);
    let mip_policy = &base_policy;
    let level_overrides = eff_overrides.as_slice();
    let level_defs: Vec<(problem::objective::LevelId, problem::objective::Level)> = problem
        .objectives()
        .levels()
        .map(|(id, lvl)| (id, *lvl))
        .collect();
    if level_defs.is_empty() {
        return Err(search::SearchError::Model {
            detail: "problem contains zero objective levels".to_owned(),
        });
    }

    let first_id = level_defs
        .first()
        .map_or_else(|| problem::objective::LevelId::new(0), |(id, _)| *id);
    if clock::CancelToken::any_cancelled(cancel) {
        return Ok(level_events::cancelled_early_outcome(first_id));
    }

    let num_levels = level_defs.len();
    let global_lex_pol = &mip_policy.search.lex_hold;
    let first_policy = policy_for_level(mip_policy, level_overrides, first_id);

    let (
        mut blocks,
        mut fixed_parent_cols,
        mut all_fixed_obj_offsets,
        mut cumulative_sub_ticks,
        mut cumulative_stats,
    ) = match build_initial_blocks(problem, &level_defs, first_policy, warm_starts) {
        InitialBlocks::Infeasible => {
            return Ok(level_events::infeasible_outcome(first_id, 0, 0));
        }
        InitialBlocks::Ready {
            blocks,
            fixed_parent_cols,
            all_fixed_obj_offsets,
            prep_sub_ticks,
            prep_stats,
        } => (
            blocks,
            fixed_parent_cols,
            all_fixed_obj_offsets,
            prep_sub_ticks,
            prep_stats,
        ),
    };

    let initial_prep_sub_ticks = cumulative_sub_ticks;
    let mut hold_table = holds::HoldTable::new(num_levels, 1);
    let mut level_outcomes = Vec::with_capacity(num_levels);
    let mut total_metrics = metrics::Metrics::new();
    if initial_prep_sub_ticks > 0 {
        total_metrics.record_phase(metrics::Phase::Presolve, initial_prep_sub_ticks);
    }
    let mut total_heur = heur::scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
    total_heur.set_ablation_overrides(ablation_ov.clone());
    let mut lex_coordinator = holds::LexLevelCoordinator::new(first_id);

    let mut final_status = search::SolveStatus::Optimal;
    let mut first_unsettled_reason: Option<clock::StopReason> = None;
    let mut final_ray = None;
    let mut final_opt = None;
    let mut final_vipr_status = crate::ViprStatus::NotRequested;
    #[cfg(feature = "vipr")]
    let mut final_vipr_proof = None;
    #[cfg(feature = "vipr")]
    let mut level_vipr_proofs = Vec::with_capacity(num_levels);
    let mut pending_infeasible_next_level = false;

    for (lvl_idx, &(lvl_id, lvl_def)) in level_defs.iter().enumerate() {
        let is_last = lvl_idx + 1 == num_levels;
        let level_policy = policy_for_level(mip_policy, level_overrides, lvl_id);
        let lex_pol = &level_policy.search.lex_hold;
        if lvl_idx > 0 && !lex_pol.quiet_sublevel_logs.is_on() {
            observer.on_event(&search::SearchEvent::StageEntered {
                stage: search::DriverStage::LexHoldTransition,
                level: lvl_id,
            });
        }

        if pending_infeasible_next_level {
            let lo = search::LevelOutcome {
                level: lvl_id,
                status: search::SolveStatus::Infeasible,
                best_dual_bound: None,
                best_incumbent: None,
                hold_state: search::HoldState::None,
                nodes_explored: 0,
                work_spent_sub_ticks: 0,
                incumbent_trail: search::IncumbentTrail::default(),
            };
            observer.on_event(&search::SearchEvent::LexLevelSettled {
                outcome: lo.clone(),
            });
            level_outcomes.push(lo);
            final_status = search::SolveStatus::Infeasible;
            break;
        }

        if lvl_idx > 0 {
            // Telemetry only: the carried point is this level's first incumbent.
            for b in &mut blocks {
                b.working.carried_incumbent = b
                    .working
                    .carried_incumbent
                    .take()
                    .map(search::IncumbentRecord::with_fresh_lineage);
            }
        }

        blocks.sort_by_key(|b| {
            let p = &b.working.current_problem;
            let first_col = b
                .orig_col_map
                .as_ref()
                .and_then(|m| m.first().map(|c| c.slot()))
                .unwrap_or(0);
            (p.constraints().len(), p.columns().len(), first_col)
        });

        let num_blocks = blocks.len();
        let mut block_readings: Vec<Option<number::Rational>> = vec![None; num_blocks];
        let mut block_duals: Vec<Option<number::Rational>> = vec![None; num_blocks];
        let mut level_all_optimal = true;
        let mut level_infeasible = false;
        let mut level_unbounded = false;
        let mut level_inf_or_unb = false;
        let mut level_stop_reason: Option<clock::StopReason> = None;
        let mut level_nodes = 0_u64;
        let mut level_work = if lvl_idx == 0 {
            initial_prep_sub_ticks
        } else {
            0_u64
        };

        let fixed_offset_here = all_fixed_obj_offsets.get(lvl_idx).copied().unwrap_or(0);
        let mut level_events =
            level_events::LevelEvents::new(lvl_id, fixed_offset_here, num_blocks);
        level_events.settle_fixed(observer, cumulative_sub_ticks);
        let single_unmapped_parent = num_blocks == 1
            && blocks.first().is_some_and(|b| b.orig_col_map.is_none())
            && fixed_parent_cols.iter().all(Option::is_none);

        let level_start_sub_ticks = cumulative_sub_ticks;
        let level_cap_sub = level_policy
            .search
            .budgets
            .level_work_limit
            .map(|lim| level_start_sub_ticks.saturating_add(lim.sub_ticks()));
        let exec_cap_sub = match (
            mip_policy.execution.work_limit,
            level_policy.execution.work_limit,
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

        for block in &mut blocks {
            block.settled_optimal = false;
            block.last_reading = None;
            block.last_postsolve = None;
            block.last_reduced_costs = None;
            block.cached_reduced = None;
            block.resumable = None;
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

                if clock::CancelToken::any_cancelled(cancel) {
                    level_stop_reason = Some(clock::StopReason::Cancelled);
                    fatal_stop = true;
                    break;
                }
                let hard_reached_before =
                    search::execution_limit_reached(mip_policy, cumulative_sub_ticks)
                        || search::execution_limit_reached(level_policy, cumulative_sub_ticks)
                        || level_cap_sub.is_some_and(|cap| cumulative_sub_ticks >= cap);
                if hard_reached_before {
                    level_stop_reason = level_stop_reason.or(Some(clock::StopReason::WorkLimit));
                    fatal_stop = true;
                    break;
                }

                let (phase_mode, slice_policy, hard_hit_possible) = match pass {
                    BlockPass::RootInit => {
                        let mut p = *level_policy;
                        p.execution.work_limit =
                            exec_cap_sub.map(policy::DetBudget::from_sub_ticks);
                        p.search.budgets.level_work_limit = level_cap_sub.map(|cap| {
                            policy::DetBudget::from_sub_ticks(
                                cap.saturating_sub(cumulative_sub_ticks).max(1),
                            )
                        });
                        (
                            coordinator::SolvePhaseMode::RootInit,
                            p,
                            hard_cap_sub.is_some(),
                        )
                    }
                    BlockPass::TreeQuantum(Some(q_ticks)) => {
                        let block_nnz = problem_nnz(&block.working.current_problem);
                        let base_quantum_sub = policy::DetBudget::from_ticks(q_ticks).sub_ticks();
                        let quantum_sub =
                            base_quantum_sub.max(clock::DetClock::work_units_to_sub_ticks(
                                block_nnz.saturating_mul(q_ticks),
                            ));
                        let target_sub = cumulative_sub_ticks.saturating_add(quantum_sub);
                        let hit_possible = hard_cap_sub.is_some_and(|cap| target_sub >= cap);
                        let exec_bounded =
                            exec_cap_sub.map_or(target_sub, |cap| target_sub.min(cap));
                        let mut p = *level_policy;
                        p.execution.work_limit =
                            Some(policy::DetBudget::from_sub_ticks(exec_bounded));
                        p.search.budgets.level_work_limit = level_cap_sub.map(|cap| {
                            policy::DetBudget::from_sub_ticks(
                                cap.saturating_sub(cumulative_sub_ticks).max(1),
                            )
                        });
                        (coordinator::SolvePhaseMode::TreeQuantum, p, hit_possible)
                    }
                    BlockPass::TreeQuantum(None) => {
                        let mut p = *level_policy;
                        p.execution.work_limit =
                            exec_cap_sub.map(policy::DetBudget::from_sub_ticks);
                        p.search.budgets.level_work_limit = level_cap_sub.map(|cap| {
                            policy::DetBudget::from_sub_ticks(
                                cap.saturating_sub(cumulative_sub_ticks).max(1),
                            )
                        });
                        (coordinator::SolvePhaseMode::Full, p, hard_cap_sub.is_some())
                    }
                };

                let held_limits: Vec<space::hold::Hold> = block
                    .local_exact_holds
                    .iter()
                    .map(|&(id, ref lim)| {
                        holds::rational_to_core_value(lim)
                            .map(|val| space::hold::Hold::new(id, val))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let exact_held: Vec<number::Rational> = block
                    .local_exact_holds
                    .iter()
                    .map(|(_, lim)| lim.clone())
                    .collect();

                let input = coordinator::SingleLevelInput {
                    clone_state: block.working.clone(),
                    active_level: lvl_id,
                    held_limits,
                    exact_held,
                    warm_start_points: block.warm_starts.clone(),
                    historical_sub_ticks: cumulative_sub_ticks,
                    historical_stats: cumulative_stats,
                };

                let controlled = coordinator::solve_single_level_with_control(
                    input,
                    coordinator::SliceControl {
                        mode: phase_mode,
                        cached_reduced: block.cached_reduced.take(),
                        table_retention: restart::TableRetention::PreserveWorkingSpace,
                        resumable: block.resumable.take(),
                    },
                    &slice_policy,
                    execution,
                    cancel,
                    &mut level_events.scope(&mut *observer, b_idx),
                )?;
                block.resumable = controlled.resumable;
                let res = controlled.result;
                let hard_reached =
                    search::execution_limit_reached(mip_policy, res.telemetry.cumulative_sub_ticks)
                        || search::execution_limit_reached(
                            level_policy,
                            res.telemetry.cumulative_sub_ticks,
                        )
                        || level_cap_sub
                            .is_some_and(|cap| res.telemetry.cumulative_sub_ticks >= cap);
                let stopped_by_hard_limit = matches!(
                    res.outcome.status,
                    search::SolveStatus::FeasibleStopped {
                        reason: clock::StopReason::WorkLimit
                    } | search::SolveStatus::UnsettledStopped {
                        reason: clock::StopReason::WorkLimit
                    }
                ) && hard_reached;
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
                cumulative_sub_ticks = res.telemetry.cumulative_sub_ticks;
                cumulative_stats = res.telemetry.cumulative_stats;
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
                total_metrics.merge_delta(&delta);
                let tp = res.telemetry.metrics.tree_progress();
                if tp.is_closed() {
                    closed_tree_progress = Some(tp);
                } else {
                    total_metrics.record_tree_progress(tp);
                }
                total_heur.merge_delta(&res.heur_delta);
                level_nodes = level_nodes.saturating_add(res.outcome.nodes_explored);
                level_work = level_work.saturating_add(res.outcome.work_spent_sub_ticks);

                block.working.carried_basis = res.carryover.final_basis;
                block.working.carried_cuts = res.carryover.surviving_cuts;
                block.working.carried_clauses = res.carryover.surviving_clauses;
                block.working.carried_fixings = res.carryover.surviving_fixings;
                block.working.carried_pseudocosts = res.carryover.surviving_pseudocosts;
                block.cached_reduced = res.carryover.cached_reduced;
                if res.incumbent.is_some() {
                    block.working.carried_incumbent = res.incumbent;
                }
                if single_unmapped_parent && res.optimality.is_some() {
                    final_opt = res.optimality;
                }
                final_vipr_status =
                    vipr_bridge::combine_vipr_status(final_vipr_status, res.cert.vipr_status);
                #[cfg(feature = "vipr")]
                {
                    if res.cert.vipr_proof.is_some() {
                        final_vipr_proof = res.cert.vipr_proof.clone();
                    }
                    vipr_bridge::record_level_vipr(
                        &mut level_vipr_proofs,
                        lvl_id,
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
                        if final_ray.is_none() || level_inf_or_unb {
                            final_ray = parent_ray(res.ray, block.orig_col_map.as_deref());
                        }
                    }
                    search::SolveStatus::InfeasibleOrUnbounded => {
                        level_inf_or_unb = true;
                        if let Some(slot) = block_inf_or_unb.get_mut(b_idx) {
                            *slot = true;
                        }
                        if final_ray.is_none() {
                            final_ray = parent_ray(res.ray, block.orig_col_map.as_deref());
                        }
                    }
                    search::SolveStatus::FeasibleStopped { reason }
                    | search::SolveStatus::UnsettledStopped { reason } => {
                        let hard_reached =
                            search::execution_limit_reached(mip_policy, cumulative_sub_ticks)
                                || search::execution_limit_reached(
                                    level_policy,
                                    cumulative_sub_ticks,
                                )
                                || level_cap_sub.is_some_and(|cap| cumulative_sub_ticks >= cap);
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

        if level_infeasible
            || level_unbounded
            || level_inf_or_unb
            || !blocks.iter().all(|b| b.settled_optimal)
        {
            level_all_optimal = false;
        }
        if (level_all_optimal || level_infeasible)
            && let Some(tp) = closed_tree_progress
        {
            total_metrics.record_tree_progress(tp);
        }

        let comb_inc =
            combine_with_fixed_offset(fixed_offset_here, &block_readings, blocks.is_empty());
        let comb_dual =
            combine_with_fixed_offset(fixed_offset_here, &block_duals, blocks.is_empty());
        let level_trail = level_incumbent_trail(
            &blocks,
            level_outcomes
                .last()
                .and_then(|l: &search::LevelOutcome| l.incumbent_trail.last),
        );

        if level_infeasible {
            let lo = search::LevelOutcome {
                level: lvl_id,
                status: search::SolveStatus::Infeasible,
                best_dual_bound: None,
                best_incumbent: None,
                hold_state: search::HoldState::None,
                nodes_explored: level_nodes,
                work_spent_sub_ticks: level_work,
                incumbent_trail: search::IncumbentTrail::default(),
            };
            observer.on_event(&search::SearchEvent::LexLevelSettled {
                outcome: lo.clone(),
            });
            level_outcomes.push(lo);
            final_status = search::SolveStatus::Infeasible;
            break;
        }
        if level_unbounded || level_inf_or_unb {
            let all_blocks_known_feasible = (0..num_blocks).all(|i| {
                blocks
                    .get(i)
                    .is_some_and(|b| b.settled_optimal || b.working.carried_incumbent.is_some())
                    || block_unbounded.get(i).copied().unwrap_or(false)
                    || block_readings.get(i).is_some_and(Option::is_some)
            });
            let st = if level_unbounded && all_blocks_known_feasible {
                search::SolveStatus::Unbounded
            } else if level_stop_reason.is_some()
                && (final_ray.is_none()
                    || blocks.iter().any(|b| {
                        search::recession::has_unfixed_indicators_or_families(
                            &b.working.current_problem,
                        )
                    }))
            {
                let reason = level_stop_reason.unwrap_or(clock::StopReason::WorkLimit);
                search::SolveStatus::UnsettledStopped { reason }
            } else {
                search::SolveStatus::InfeasibleOrUnbounded
            };
            let lo = search::LevelOutcome {
                level: lvl_id,
                status: st,
                best_dual_bound: comb_dual,
                best_incumbent: comb_inc,
                hold_state: search::HoldState::None,
                nodes_explored: level_nodes,
                work_spent_sub_ticks: level_work,
                incumbent_trail: level_trail,
            };
            observer.on_event(&search::SearchEvent::LexLevelSettled {
                outcome: lo.clone(),
            });
            level_outcomes.push(lo);
            final_status = st;
            break;
        }

        let level_status = if level_all_optimal {
            search::SolveStatus::Optimal
        } else {
            let reason = level_stop_reason.unwrap_or(clock::StopReason::WorkLimit);
            if first_unsettled_reason.is_none() {
                first_unsettled_reason = Some(reason);
            }
            let all_have_inc = blocks.iter().all(|b| b.working.carried_incumbent.is_some());
            if all_have_inc {
                search::SolveStatus::FeasibleStopped { reason }
            } else {
                search::SolveStatus::UnsettledStopped { reason }
            }
        };

        let global_stopped = search::execution_limit_reached(mip_policy, cumulative_sub_ticks)
            || search::execution_limit_reached(level_policy, cumulative_sub_ticks)
            || matches!(
                level_stop_reason,
                Some(clock::StopReason::Cancelled | clock::StopReason::MemoryLimit)
            );
        let mut hold_state_reported = search::HoldState::None;
        let advance_to_next = !is_last
            && !global_stopped
            && (level_all_optimal
                || lex_pol.unsettled_exact == policy::UnsettledExactMode::DropHold);
        if advance_to_next {
            let kind = hold_table.install_level(
                lvl_idx,
                lvl_def.rule(),
                holds::Combination::Sum,
                level_all_optimal,
                std::slice::from_ref(&comb_inc),
                lex_pol,
            )?;
            hold_state_reported = match kind {
                holds::HoldKind::None => search::HoldState::None,
                holds::HoldKind::Exact | holds::HoldKind::Relative => match comb_inc {
                    Some(ref b) => search::HoldState::Enforced {
                        level: lvl_id,
                        bound: b.clone(),
                    },
                    None => search::HoldState::None,
                },
                holds::HoldKind::Dropped => search::HoldState::DroppedUnsettled { level: lvl_id },
            };

            if !blocks.is_empty() {
                let next_lvl_idx = lvl_idx + 1;
                let next_lvl_id = level_defs.get(next_lvl_idx).map_or(
                    problem::objective::LevelId::new(u32::try_from(next_lvl_idx).unwrap_or(0)),
                    |(id, _)| *id,
                );
                let next_level_policy = policy_for_level(mip_policy, level_overrides, next_lvl_id);
                let next_lex_pol = &next_level_policy.search.lex_hold;
                let installed_parent_lim = hold_table
                    .exact_holds_for_component(0, next_lvl_idx)
                    .into_iter()
                    .find(|(id, _)| *id == lvl_id)
                    .map(|(_, lim)| lim);
                let mut trans_clk = clock::DetClock::new(
                    clock::WorkerId::MAIN,
                    next_level_policy.execution.family_weights(),
                );
                let can_split_next = !hold_table.has_dropped()
                    && can_auto_split_from(problem, &level_defs, next_level_policy, next_lvl_idx);
                let single_block_mode = blocks.len() == 1;
                let mut next_blocks = Vec::with_capacity(blocks.len());

                for mut block in blocks {
                    if let Some(resumable) = block.resumable.take() {
                        resumable
                            .extract_working_tables(&mut block.working, &mut block.cached_reduced);
                    }
                    let level_postsolve = block
                        .cached_reduced
                        .as_ref()
                        .map(|cached| Arc::clone(&cached.ctx.problems.postsolve))
                        .or_else(|| block.last_postsolve.clone());
                    let postsolve_is_identity =
                        level_postsolve.as_ref().is_none_or(|ps| ps.is_identity());
                    block.cached_reduced = None;
                    let next_limit = if single_block_mode {
                        installed_parent_lim
                            .as_ref()
                            .map(|lim| lim - &number::Rational::from(fixed_offset_here))
                    } else if !matches!(kind, holds::HoldKind::Dropped) && block.settled_optimal {
                        block.last_reading.clone()
                    } else {
                        None
                    };
                    if let Some(ref block_lim) = next_limit {
                        set_local_hold(&mut block.local_exact_holds, lvl_id, block_lim.clone());
                    }

                    let exact_hold_satisfied = level_all_optimal
                        && !hold_table.has_dropped()
                        && block.settled_optimal
                        && if single_block_mode {
                            matches!(lvl_def.rule(), problem::objective::HoldRule::Exact)
                                || matches!(
                                    (&installed_parent_lim, &comb_inc),
                                    (Some(lim), Some(opt)) if lim <= opt
                                )
                        } else {
                            true
                        };

                    let face_fixings = if !hold_table.has_dropped()
                        && let Some(ref reading) = block.last_reading
                        && block.settled_optimal
                    {
                        holds_apply::extract_optimal_face_fixings(
                            holds_apply::FaceExtractionInput {
                                problem: &block.working.current_problem,
                                active_level: lvl_id,
                                exact_hold_satisfied,
                                postsolve: block.last_postsolve.as_deref(),
                                safe_rc: block.last_reduced_costs.as_ref(),
                                incumbent: reading,
                            },
                        )
                    } else {
                        Vec::new()
                    };

                    if !postsolve_is_identity {
                        let ps_ref = level_postsolve.as_deref();
                        if !ps_ref.is_some_and(coordinator::is_column_identity) {
                            block.working.carried_basis = None;
                        }
                        block.working.carried_pseudocosts = block
                            .working
                            .carried_pseudocosts
                            .take()
                            .and_then(|pending| {
                                let ps = ps_ref?;
                                if ps.is_identity() {
                                    Some(pending)
                                } else {
                                    coordinator::remap_pending_pseudocosts(pending, |col| {
                                        ps.unmerged_original_column(col)
                                    })
                                }
                            });
                        block.working.carried_fixings =
                            map_fixings_to_working(&block.working.carried_fixings, ps_ref);
                        block.working.carried_clauses =
                            conflict::ConflictStore::from_policy(&next_level_policy.kernel);
                        block.working.carried_cuts = pool::CutPool::with_capacity(
                            usize::try_from(next_level_policy.cuts.pool_capacity.get())
                                .unwrap_or(4_096),
                        );
                    }
                    block
                        .working
                        .filter_for_next_level(next_lvl_id, &hold_table, next_lex_pol);

                    if can_split_next {
                        // Apply ONLY face fixings and prior column tightenings onto the hold-free
                        // `base_problem` before splitting so dense objective hold rows never couple
                        // independent components; lower `local_exact_holds` onto children afterward.
                        let split_fixings = collect_split_face_fixings(
                            &block.working.base_problem,
                            &block.working.current_problem,
                            &face_fixings,
                        );
                        let base_ok = match holds_apply::apply_exact_holds_and_face_fixings(
                            &block.working.base_problem,
                            &[],
                            &split_fixings,
                            next_lvl_id,
                            &mut trans_clk,
                        )? {
                            holds_apply::HoldApplyOutcome::Applied(rebuilt) => {
                                block.working.base_problem = *rebuilt;
                                true
                            }
                            holds_apply::HoldApplyOutcome::Infeasible => false,
                        };
                        if !base_ok {
                            pending_infeasible_next_level = true;
                            next_blocks.push(block);
                            continue;
                        }

                        let split_ctx = SplitContext {
                            lvl_id,
                            next_lvl_idx,
                            exact_hold_satisfied,
                            mip_policy: next_level_policy,
                        };
                        match try_split_block_after_level(
                            block,
                            &split_ctx,
                            &mut fixed_parent_cols,
                            &mut all_fixed_obj_offsets,
                            &mut trans_clk,
                        ) {
                            SplitAction::Infeasible => {
                                pending_infeasible_next_level = true;
                            }
                            SplitAction::Unsplit(mut unsplit_block) => {
                                let consistent = unsplit_block.working.tighten_holds_with_fixings(
                                    &unsplit_block.local_exact_holds,
                                    &face_fixings,
                                    next_lvl_id,
                                    next_lex_pol,
                                    &mut trans_clk,
                                )?;
                                if !consistent {
                                    pending_infeasible_next_level = true;
                                }
                                next_blocks.push(*unsplit_block);
                            }
                            SplitAction::Children(children) => {
                                for mut child in children {
                                    let consistent = child.working.tighten_holds_with_fixings(
                                        &child.local_exact_holds,
                                        &[],
                                        next_lvl_id,
                                        next_lex_pol,
                                        &mut trans_clk,
                                    )?;
                                    if !consistent {
                                        pending_infeasible_next_level = true;
                                    }
                                    next_blocks.push(child);
                                }
                            }
                        }
                    } else {
                        if !face_fixings.is_empty()
                            && let holds_apply::HoldApplyOutcome::Applied(rebuilt) =
                                holds_apply::apply_exact_holds_and_face_fixings(
                                    &block.working.base_problem,
                                    &[],
                                    &face_fixings,
                                    next_lvl_id,
                                    &mut trans_clk,
                                )?
                        {
                            block.working.base_problem = *rebuilt;
                        }
                        let consistent = block.working.tighten_holds_with_fixings(
                            &block.local_exact_holds,
                            &face_fixings,
                            next_lvl_id,
                            next_lex_pol,
                            &mut trans_clk,
                        )?;
                        if !consistent {
                            pending_infeasible_next_level = true;
                        }
                        next_blocks.push(block);
                    }
                }
                blocks = next_blocks;
                let trans_sub = merge_transition_clock(
                    next_level_policy,
                    &mut cumulative_sub_ticks,
                    &mut cumulative_stats,
                    trans_clk.take_delta(),
                );
                if trans_sub > 0 {
                    total_metrics.record_phase(metrics::Phase::RestartLexHandoff, trans_sub);
                    level_work = level_work.saturating_add(trans_sub);
                }
            }
        }

        let lo = search::LevelOutcome {
            level: lvl_id,
            status: level_status,
            best_dual_bound: comb_dual,
            best_incumbent: comb_inc,
            hold_state: hold_state_reported,
            nodes_explored: level_nodes,
            work_spent_sub_ticks: level_work,
            incumbent_trail: level_trail,
        };
        if level_all_optimal || lex_pol.unsettled_exact == policy::UnsettledExactMode::DropHold {
            search::LevelCoordinator::advance_level(&mut lex_coordinator, lo.clone(), lex_pol)?;
        }
        observer.on_event(&search::SearchEvent::LexLevelSettled {
            outcome: lo.clone(),
        });
        level_outcomes.push(lo);

        if !level_all_optimal
            && (lex_pol.unsettled_exact == policy::UnsettledExactMode::Stop || global_stopped)
        {
            final_status = level_status;
            break;
        }
    }

    let mut assembled_incumbent = reassemble_parent_incumbent(
        problem,
        &blocks,
        &fixed_parent_cols,
        global_lex_pol.fail_closed_cancel_reassembly.is_on(),
        level_outcomes
            .last()
            .map(|l: &search::LevelOutcome| l.incumbent_trail)
            .unwrap_or_default(),
    );

    if final_status == search::SolveStatus::Optimal
        && let Some(unsettled_reason) = first_unsettled_reason
    {
        final_status = if assembled_incumbent.is_some() {
            search::SolveStatus::FeasibleStopped {
                reason: unsettled_reason,
            }
        } else {
            search::SolveStatus::UnsettledStopped {
                reason: unsettled_reason,
            }
        };
        final_opt = None;
    }

    if final_status == search::SolveStatus::Optimal
        && let Some(inc) = assembled_incumbent.take()
    {
        let last_lvl_id = level_defs
            .last()
            .map_or_else(|| problem::objective::LevelId::new(0), |(id, _)| *id);
        let exact_all = hold_table.exact_holds_for_component(0, num_levels);
        let tie_fixings = collect_parent_tie_fixings(
            &blocks,
            &fixed_parent_cols,
            last_lvl_id,
            !hold_table.has_dropped(),
        );
        let (tied_inc, tie_stop) =
            tie_passes::resolve_optimal_face_ties(tie_passes::TiePassRequest {
                base_problem: problem,
                exact_holds: &exact_all,
                face_fixings: &tie_fixings,
                current_incumbent: inc,
                mip_policy,
                execution,
                cancel,
                cumulative_sub_ticks: &mut cumulative_sub_ticks,
                cumulative_stats: &mut cumulative_stats,
                metrics_acc: &mut total_metrics,
                heur_acc: &mut total_heur,
            })?;
        assembled_incumbent = Some(tied_inc);
        if let Some(reason) = tie_stop {
            final_status = search::SolveStatus::FeasibleStopped { reason };
            final_opt = None;
        } else if final_opt.is_none() || !problem.tie().entries().is_empty() {
            final_opt = assembled_incumbent
                .as_ref()
                .and_then(|rec| commit::build_opt_witness(problem, rec, last_lvl_id));
        }
    }

    // Strict anytime contract: NEVER report Optimal or FeasibleStopped without a verified incumbent.
    final_status = match final_status {
        search::SolveStatus::FeasibleStopped { reason } if assembled_incumbent.is_none() => {
            search::SolveStatus::UnsettledStopped { reason }
        }
        search::SolveStatus::Optimal if assembled_incumbent.is_none() => {
            search::SolveStatus::Infeasible
        }
        other => other,
    };

    Ok(search::SolveOutcome {
        status: final_status,
        incumbent: assembled_incumbent,
        levels: level_outcomes,
        metrics: total_metrics,
        heuristics: total_heur,
        witnesses: search::SolveWitnesses {
            optimality: final_opt,
            infeasibility_ray: final_ray,
            vipr_status: final_vipr_status,
            #[cfg(feature = "vipr")]
            vipr_proof: final_vipr_proof,
            #[cfg(feature = "vipr")]
            level_vipr_proofs,
        },
    })
}

#[cfg(test)]
mod tests {
    use milp_core::problem::{builder, objective};
    use milp_core::{domain, exec};
    use milp_exact::number;
    use milp_model::policy;

    use crate as search;

    fn solve_all_levels(
        problem: &milp_core::problem::Problem,
        mip_policy: &policy::MipPolicy,
        execution: &exec::Execution,
        warm_starts: &[Vec<number::Rational>],
        cancel: Option<&milp_core::clock::CancelToken>,
        observer: &mut dyn search::SearchObserver,
    ) -> Result<search::SolveOutcome, search::SearchError> {
        super::solve_all_levels_with_overrides(
            problem,
            mip_policy,
            &[],
            execution,
            warm_starts,
            cancel,
            observer,
        )
    }

    struct NoopObserver;

    impl search::SearchObserver for NoopObserver {
        fn on_event(&mut self, _event: &search::SearchEvent) {}
    }

    #[test]
    fn root_and_inter_level_component_decomposition_solve_decoupled_blocks_exact() {
        let mut mb = builder::Builder::new();
        let u = mb.add_binary().unwrap();
        let x_a = mb.add_binary().unwrap();
        let x_b = mb.add_binary().unwrap();

        let tag = milp_core::problem::constraint::Tag::new(0);
        // u >= x_a and u >= x_b couple both blocks ONLY while u is unfixed.
        let _ = mb
            .add_linear_domain(
                vec![(x_a, 1), (u, -1)],
                domain::Range::AtMost(0),
                milp_core::problem::constraint::Origin::Model(tag),
            )
            .unwrap();
        let _ = mb
            .add_linear_domain(
                vec![(x_b, 1), (u, -1)],
                domain::Range::AtMost(0),
                milp_core::problem::constraint::Origin::Model(tag),
            )
            .unwrap();
        // Level 0 minimizes u -> forces u = 0, then x_a and x_b decouple on Level 1.
        let _ = mb
            .add_level(
                objective::Sense::Minimize,
                vec![(u, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let _ = mb
            .add_level(
                objective::Sense::Minimize,
                vec![(x_a, -1), (x_b, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = mb.build().unwrap();

        let mip_policy = policy::MipPolicy::default();
        let execution = exec::Execution::Inline;
        let mut obs = NoopObserver;
        let outcome = solve_all_levels(&prob, &mip_policy, &execution, &[], None, &mut obs)
            .expect("lex solve succeeds");

        assert_eq!(outcome.status, search::SolveStatus::Optimal);
        let inc = outcome.incumbent.expect("optimal incumbent");
        assert_eq!(
            inc.rank_objectives.first().cloned(),
            Some(number::Rational::from(0_i64))
        );
        assert_eq!(
            inc.rank_objectives.get(1).cloned(),
            Some(number::Rational::from(0_i64))
        );
        assert_eq!(
            inc.point.values.get(u.slot()).cloned(),
            Some(number::Rational::from(0_i64))
        );
        assert_eq!(
            inc.point.values.get(x_a.slot()).cloned(),
            Some(number::Rational::from(0_i64))
        );
        assert_eq!(
            inc.point.values.get(x_b.slot()).cloned(),
            Some(number::Rational::from(0_i64))
        );
    }

    #[test]
    fn folded_unconstrained_offset_preserves_single_block_next_level_hold() {
        let mut mb = builder::Builder::new();
        let x_free = mb.add_binary().unwrap();
        let x_a = mb.add_binary().unwrap();
        let x_b = mb.add_binary().unwrap();
        let tag = milp_core::problem::constraint::Tag::new(0);
        // Couple x_a + x_b == 1 while leaving x_free unconstrained with non-zero Level 0 coeff.
        let _ = mb
            .add_linear_domain(
                vec![(x_a, 1), (x_b, 1)],
                domain::Range::Equal(1),
                milp_core::problem::constraint::Origin::Model(tag),
            )
            .unwrap();
        let _ = mb
            .add_level(
                objective::Sense::Minimize,
                vec![(x_free, -10), (x_a, -5), (x_b, -5)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let _ = mb
            .add_level(
                objective::Sense::Minimize,
                vec![(x_free, 3), (x_a, 1), (x_b, 7)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = mb.build().unwrap();

        let mip_policy = policy::MipPolicy::default();
        let execution = exec::Execution::Inline;
        let mut obs = NoopObserver;
        let outcome = solve_all_levels(&prob, &mip_policy, &execution, &[], None, &mut obs)
            .expect("lex solve succeeds");

        assert_eq!(outcome.status, search::SolveStatus::Optimal);
        let inc = outcome.incumbent.expect("optimal incumbent");
        assert_eq!(
            inc.point.values,
            vec![
                number::Rational::from(1_i64),
                number::Rational::from(1_i64),
                number::Rational::from(0_i64),
            ]
        );
        let orig_objs = milp_core::check::check_problem_original(
            &prob,
            &inc.point.values,
            milp_core::check::CheckMode::Integral,
        )
        .expect("feasible");
        assert_eq!(
            orig_objs,
            vec![
                number::Rational::from(-15_i64),
                number::Rational::from(4_i64)
            ]
        );
    }

    #[test]
    fn component_decomposition_off_solves_decoupled_blocks_and_respects_restart_rule_off() {
        let mut mb = builder::Builder::new();
        let a0 = mb.add_binary().unwrap();
        let a1 = mb.add_binary().unwrap();
        let b0 = mb.add_binary().unwrap();
        let b1 = mb.add_binary().unwrap();
        let tag = milp_core::problem::constraint::Tag::new(0);
        mb.add_linear_domain(
            vec![(a0, 1), (a1, 1)],
            domain::Range::AtLeast(1),
            milp_core::problem::constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(b0, 1), (b1, 1)],
            domain::Range::AtLeast(1),
            milp_core::problem::constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(a0, 2), (a1, 5), (b0, 3), (b1, 4)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();

        let mut mip_policy = policy::MipPolicy::default();
        mip_policy.search.epoch.component_decomposition = policy::Switch::Off;
        mip_policy.execution.restart_rule = policy::RestartRule::Off;
        let execution = exec::Execution::Inline;
        let mut obs = NoopObserver;
        let outcome = solve_all_levels(&prob, &mip_policy, &execution, &[], None, &mut obs)
            .expect("solve with component_decomposition=Off succeeds");
        assert_eq!(outcome.status, search::SolveStatus::Optimal);
        let inc = outcome.incumbent.expect("incumbent");
        assert_eq!(
            inc.rank_objectives.first().cloned(),
            Some(number::Rational::from(5_i64))
        );
    }

    #[test]
    fn unconstrained_later_level_folding_preserves_prior_exact_hold() {
        // Reproduce a 3-level problem where the main coupled block has unconstrained later-level
        // columns that fold away after level 0, leaving only 1 surviving block:
        // Level 0 must keep exact hold -10 through level 2 (must NOT relax to -5!).
        let mut mb = builder::Builder::new();
        let x = mb.add_integer(0, 2).unwrap();
        let y = mb.add_integer(0, 2).unwrap();
        let z0 = mb.add_binary().unwrap();
        let z1 = mb.add_binary().unwrap();
        let tag = milp_core::problem::constraint::Tag::new(0);
        // Coupling constraint: x + y <= 2
        mb.add_linear_domain(
            vec![(x, 1), (y, 1)],
            domain::Range::AtMost(2),
            milp_core::problem::constraint::Origin::Model(tag),
        )
        .unwrap();
        // Level 0: min -5*x - 5*y => min is -10 when x+y=2 (either (2,0) or (1,1) or (0,2))
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x, -5), (y, -5)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        // Level 1: min -10*z0 + x + y => z0=1 optimal (-8), x+y=2 fixed after hold
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x, 1), (y, 1), (z0, -10)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        // Level 2: min x - 20*y + z1 => prefers y=2, x=0 (not x=0, y=0!) and z1=0 -> -40
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x, 1), (y, -20), (z1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();

        let mip_on = policy::MipPolicy::default();
        let mut mip_off = policy::MipPolicy::default();
        mip_off.search.epoch.component_decomposition = policy::Switch::Off;
        let execution = exec::Execution::Inline;
        let mut obs = NoopObserver;

        let out_on = solve_all_levels(&prob, &mip_on, &execution, &[], None, &mut obs)
            .expect("decomp on succeeds");
        let out_off = solve_all_levels(&prob, &mip_off, &execution, &[], None, &mut obs)
            .expect("decomp off succeeds");
        assert_eq!(out_on.status, search::SolveStatus::Optimal);
        assert_eq!(out_off.status, search::SolveStatus::Optimal);
        assert_eq!(
            out_on.incumbent.as_ref().unwrap().rank_objectives,
            out_off.incumbent.as_ref().unwrap().rank_objectives
        );
        let inc = out_on.incumbent.as_ref().unwrap();
        let orig_objs = milp_core::check::check_problem_original(
            &prob,
            &inc.point.values,
            milp_core::check::CheckMode::Integral,
        )
        .expect("feasible");
        assert_eq!(
            orig_objs,
            vec![
                number::Rational::from(-10_i64),
                number::Rational::from(-8_i64),
                number::Rational::from(-40_i64),
            ]
        );
    }

    struct RecordingObserver {
        events: Vec<search::SearchEvent>,
    }

    impl RecordingObserver {
        fn new() -> Self {
            Self { events: Vec::new() }
        }
    }

    impl search::SearchObserver for RecordingObserver {
        fn on_event(&mut self, event: &search::SearchEvent) {
            self.events.push(event.clone());
        }
    }

    fn build_disjoint_odd_cycle_blocks(
        num_blocks: usize,
        cycle_len: usize,
        num_levels: usize,
    ) -> milp_core::problem::Problem {
        let mut mb = builder::Builder::new();
        let tag = milp_core::problem::constraint::Tag::new(0);
        let mut obj0_terms = Vec::new();
        let mut obj1_terms = Vec::new();

        for b in 0..num_blocks {
            let mut vars = Vec::with_capacity(cycle_len);
            for _ in 0..cycle_len {
                vars.push(mb.add_binary().unwrap());
            }
            let fixed_aux = mb.add_binary().unwrap();
            // Force non-identity presolve reduction per block (`fixed_aux == 0`).
            mb.add_linear_domain(
                vec![(fixed_aux, 1)],
                domain::Range::AtMost(0),
                milp_core::problem::constraint::Origin::Model(tag),
            )
            .unwrap();

            for i in 0..cycle_len {
                let u = vars.get(i).copied().unwrap();
                let v = vars.get((i + 1) % cycle_len).copied().unwrap();
                let terms = if i == 0 {
                    vec![(u, 1), (v, 1), (fixed_aux, 1)]
                } else {
                    vec![(u, 1), (v, 1)]
                };
                mb.add_linear_domain(
                    terms,
                    domain::Range::AtLeast(1),
                    milp_core::problem::constraint::Origin::Model(tag),
                )
                .unwrap();
            }

            for (i, &v) in vars.iter().enumerate() {
                obj0_terms.push((v, 2));
                let tie_w = if i % 2 == 0 { 1 } else { 3 };
                obj1_terms.push((v, tie_w + i64::try_from(b % 2).unwrap_or(0)));
            }
            obj0_terms.push((fixed_aux, 1));
        }

        mb.add_level(
            objective::Sense::Minimize,
            obj0_terms,
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        if num_levels > 1 {
            mb.add_level(
                objective::Sense::Minimize,
                obj1_terms,
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        }
        mb.build().unwrap()
    }

    #[test]
    fn multi_block_root_init_evaluates_all_blocks_without_starvation() {
        for num_blocks in [12_usize, 16_usize] {
            let prob = build_disjoint_odd_cycle_blocks(num_blocks, 5, 1);
            let mut mip_policy = policy::MipPolicy::default();
            // Tight budget that would starve later blocks under large Pass-0 quanta, yet lets
            // RootInit evaluate root bounds and incumbents across every disjoint block.
            mip_policy.execution.work_limit = Some(policy::DetBudget::from_ticks(16));
            let execution = exec::Execution::Inline;
            let mut obs = NoopObserver;

            let outcome = solve_all_levels(&prob, &mip_policy, &execution, &[], None, &mut obs)
                .expect("tight multi-block solve succeeds");

            let lvl0 = outcome.levels.first().expect("level 0 outcome");
            assert!(
                lvl0.best_dual_bound.is_some(),
                "all {num_blocks} blocks must produce root dual bounds without starving later blocks"
            );
            assert!(
                outcome.incumbent.is_some() && lvl0.best_incumbent.is_some(),
                "all {num_blocks} blocks must produce initial incumbents for fail-closed reassembly"
            );
        }
    }

    #[test]
    fn multi_block_root_init_runs_the_pre_lp_gate_across_a_block_ladder() {
        // The root-init slice resumes past the gate, so its stage-4 sentinel cap must not starve
        // the gate: the first incumbent comes from the pre-LP pipeline.
        for num_blocks in [2_usize, 3, 4] {
            for cycle_len in [5_usize, 1_001, 3_001] {
                let prob = build_disjoint_odd_cycle_blocks(num_blocks, cycle_len, 1);
                let mut mip_policy = policy::MipPolicy::default();
                mip_policy.execution.work_limit = Some(policy::DetBudget::from_ticks(2_048));
                let mut obs = NoopObserver;
                let outcome = solve_all_levels(
                    &prob,
                    &mip_policy,
                    &exec::Execution::Inline,
                    &[],
                    None,
                    &mut obs,
                )
                .expect("multi-block solve succeeds");
                let inc = outcome.incumbent.unwrap_or_else(|| {
                    panic!("no incumbent: blocks={num_blocks} cycle={cycle_len}")
                });
                assert_eq!(
                    inc.first_found().discovery.stage,
                    milp_heur::ExecutionStage::PreLp,
                    "blocks={num_blocks} cycle={cycle_len}"
                );
            }
        }
    }

    #[test]
    fn multi_block_quantum_passes_preserve_strict_prefix_determinism() {
        let prob = build_disjoint_odd_cycle_blocks(12, 7, 1);
        let mut base_policy = policy::MipPolicy::default();
        // Force branching across quantum slices with non-identity presolve reductions active.
        base_policy.cuts.enabled = policy::Switch::Off;
        base_policy.execution.restart_rule = policy::RestartRule::Off;

        let mut pol_l = base_policy;
        pol_l.execution.work_limit = Some(policy::DetBudget::from_ticks(12));
        let mut pol_2l = base_policy;
        pol_2l.execution.work_limit = Some(policy::DetBudget::from_ticks(24));
        let pol_unlim = base_policy;

        let execution = exec::Execution::Inline;
        let mut obs_l = RecordingObserver::new();
        let mut obs_2l = RecordingObserver::new();
        let mut obs_unlim = RecordingObserver::new();

        let out_l = solve_all_levels(&prob, &pol_l, &execution, &[], None, &mut obs_l)
            .expect("L solve succeeds");
        let out_2l = solve_all_levels(&prob, &pol_2l, &execution, &[], None, &mut obs_2l)
            .expect("2L solve succeeds");
        let out_unlim = solve_all_levels(&prob, &pol_unlim, &execution, &[], None, &mut obs_unlim)
            .expect("unlimited solve succeeds");

        let prefix_len = obs_l
            .events
            .iter()
            .position(|e| matches!(e, search::SearchEvent::LexLevelSettled { .. }))
            .unwrap_or(obs_l.events.len());
        assert!(prefix_len > 0, "expected pre-stop search events under L");
        assert!(
            obs_2l.events.len() >= prefix_len && obs_unlim.events.len() >= prefix_len,
            "2L and unlimited must cover L prefix"
        );
        assert_eq!(
            obs_l.events.get(..prefix_len),
            obs_2l.events.get(..prefix_len),
            "2L diverged from L prefix"
        );
        assert_eq!(
            obs_l.events.get(..prefix_len),
            obs_unlim.events.get(..prefix_len),
            "Unlimited diverged from L prefix"
        );
        assert_eq!(out_unlim.status, search::SolveStatus::Optimal);
        let opt_inc = out_unlim.incumbent.expect("optimal incumbent");
        // Each 7-cycle block has IP vertex cover size 4 with coeff 2 -> 8 per block -> 96 total.
        assert_eq!(
            opt_inc.rank_objectives.first().cloned(),
            Some(number::Rational::from(96_i64))
        );
        let _ = out_l;
        let _ = out_2l;
    }

    #[test]
    fn multi_block_suspend_resume_avoids_root_thrashing_and_quantum_polish() {
        let num_blocks = 12_usize;
        let prob = build_disjoint_odd_cycle_blocks(num_blocks, 7, 1);
        let mut base_policy = policy::MipPolicy::default();
        // Enable PolishMode::On to prove quantum slice timeouts never invoke maybe_run_polish.
        base_policy.search.epoch.polish = policy::PolishPolicy::On {
            budget: policy::PolishPolicy::DEFAULT_BUDGET,
        };
        base_policy.execution.restart_rule = policy::RestartRule::Off;

        let mut pol_l = base_policy;
        pol_l.execution.work_limit = Some(policy::DetBudget::from_ticks(6));
        let mut pol_2l = base_policy;
        pol_2l.execution.work_limit = Some(policy::DetBudget::from_ticks(12));
        let pol_unlim = base_policy;

        let execution = exec::Execution::Inline;
        let mut obs_l = RecordingObserver::new();
        let mut obs_2l = RecordingObserver::new();
        let mut obs_unlim = RecordingObserver::new();

        let out_l = solve_all_levels(&prob, &pol_l, &execution, &[], None, &mut obs_l)
            .expect("L solve succeeds");
        let out_2l = solve_all_levels(&prob, &pol_2l, &execution, &[], None, &mut obs_2l)
            .expect("2L solve succeeds");
        let out_unlim = solve_all_levels(&prob, &pol_unlim, &execution, &[], None, &mut obs_unlim)
            .expect("unlimited solve succeeds");

        let prefix_len = obs_l
            .events
            .iter()
            .position(|e| matches!(e, search::SearchEvent::LexLevelSettled { .. }))
            .unwrap_or(obs_l.events.len());
        assert!(prefix_len > 0);
        assert_eq!(
            obs_l.events.get(..prefix_len),
            obs_2l.events.get(..prefix_len)
        );
        assert_eq!(
            obs_l.events.get(..prefix_len),
            obs_unlim.events.get(..prefix_len)
        );

        let par_root_count = obs_unlim
            .events
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    search::SearchEvent::StageEntered {
                        stage: search::DriverStage::ParRoot,
                        ..
                    }
                )
            })
            .count();
        assert!(
            par_root_count <= num_blocks,
            "ParRoot re-entered across quantum slices: {par_root_count} > {num_blocks}"
        );

        let polish_in_l = obs_l
            .events
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    search::SearchEvent::StageEntered {
                        stage: search::DriverStage::Polish,
                        ..
                    }
                )
            })
            .count();
        assert_eq!(
            polish_in_l, 0,
            "TreeQuantum slice timeout must never run maybe_run_polish"
        );
        assert_eq!(out_unlim.status, search::SolveStatus::Optimal);
        let _ = out_l;
        let _ = out_2l;
    }

    #[test]
    fn multi_block_level_work_limit_does_not_reset_per_slice() {
        let prob = build_disjoint_odd_cycle_blocks(12, 7, 2);
        let mut mip_policy = policy::MipPolicy::default();
        mip_policy.cuts.enabled = policy::Switch::Off;
        mip_policy.search.budgets.level_work_limit = Some(policy::DetBudget::from_ticks(16));
        let execution = exec::Execution::Inline;
        let mut obs = NoopObserver;

        let outcome = solve_all_levels(&prob, &mip_policy, &execution, &[], None, &mut obs)
            .expect("level_work_limit multi-block solve succeeds");
        let lvl0 = outcome.levels.first().expect("level 0");
        // Level 0 must stop near level_work_limit rather than multiplying it by 12+ slices.
        let max_expected_sub = policy::DetBudget::from_ticks(32).sub_ticks();
        assert!(
            lvl0.work_spent_sub_ticks <= max_expected_sub,
            "level_work_limit leaked across block slices: spent {} sub-ticks (limit {})",
            lvl0.work_spent_sub_ticks,
            max_expected_sub
        );
    }

    #[test]
    fn multi_block_root_cuts_execute_on_resumed_tree_quantum_and_close_at_node_zero() {
        let num_blocks = 4_usize;
        let prob = build_disjoint_odd_cycle_blocks(num_blocks, 5, 2);
        let mut mip_policy = policy::MipPolicy::default();
        mip_policy.execution.restart_rule = policy::RestartRule::Off;
        let execution = exec::Execution::Inline;
        let mut obs = RecordingObserver::new();

        let outcome = solve_all_levels(&prob, &mip_policy, &execution, &[], None, &mut obs)
            .expect("multi-block solve succeeds");
        assert_eq!(outcome.status, search::SolveStatus::Optimal);
        assert!(
            outcome
                .metrics
                .phase_sub_ticks(milp_model::kernel::metrics::Phase::RootCuts)
                > 0,
            "RootCuts must execute on resumed TreeQuantum slices instead of being skipped by RootInit"
        );
        let par_root_count = obs
            .events
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    search::SearchEvent::StageEntered {
                        stage: search::DriverStage::ParRoot,
                        ..
                    }
                )
            })
            .count();
        assert!(
            par_root_count <= num_blocks * 2,
            "ParRoot re-entered across quantum slices: {par_root_count}"
        );
        let tree_entries = obs
            .events
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    search::SearchEvent::StageEntered {
                        stage: search::DriverStage::EpochTreeSearch,
                        ..
                    }
                )
            })
            .count();
        assert_eq!(
            tree_entries, 0,
            "expected resumed RootCuts to close all 5-cycle blocks at Node 0 without entering tree search"
        );
    }

    #[test]
    fn inter_level_split_projects_exact_holds_after_face_fixings_across_eight_levels() {
        let mut mb = builder::Builder::new();
        let tag = milp_core::problem::constraint::Tag::new(0);
        let a0 = mb.add_binary().unwrap();
        let a1 = mb.add_binary().unwrap();
        let a2 = mb.add_binary().unwrap();
        let a3 = mb.add_binary().unwrap();
        let a4 = mb.add_binary().unwrap();
        let a5 = mb.add_binary().unwrap();
        let b0 = mb.add_binary().unwrap();
        let b1 = mb.add_binary().unwrap();
        let b2 = mb.add_binary().unwrap();
        let b3 = mb.add_binary().unwrap();
        let b4 = mb.add_binary().unwrap();
        let b5 = mb.add_binary().unwrap();
        let u = mb.add_binary().unwrap();

        // Couple block A and block B via u (with both positive and negative locks so presolve
        // cannot dual-fix u; u + a1 + b1 <= 5 always has positive slack so rc(u) > 0 fixes u = 0
        // after level 0, decoupling 5-cycle blocks A and B across levels 1..=7).
        mb.add_linear_domain(
            vec![(a0, 1), (u, -1)],
            domain::Range::AtMost(0),
            milp_core::problem::constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(b0, 1), (u, -1)],
            domain::Range::AtMost(0),
            milp_core::problem::constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(u, 1), (a1, 1), (b1, 1)],
            domain::Range::AtMost(5),
            milp_core::problem::constraint::Origin::Model(tag),
        )
        .unwrap();
        // Block A: 5-cycle on (a1..=a5) + a0 + a5 >= 1.
        for &(x, y) in &[(a1, a2), (a2, a3), (a3, a4), (a4, a5), (a5, a1)] {
            mb.add_linear_domain(
                vec![(x, 1), (y, 1)],
                domain::Range::AtLeast(1),
                milp_core::problem::constraint::Origin::Model(tag),
            )
            .unwrap();
        }
        mb.add_linear_domain(
            vec![(a0, 1), (a5, 1)],
            domain::Range::AtLeast(1),
            milp_core::problem::constraint::Origin::Model(tag),
        )
        .unwrap();
        // Block B: 5-cycle on (b1..=b5) + b0 + b5 >= 1.
        for &(x, y) in &[(b1, b2), (b2, b3), (b3, b4), (b4, b5), (b5, b1)] {
            mb.add_linear_domain(
                vec![(x, 1), (y, 1)],
                domain::Range::AtLeast(1),
                milp_core::problem::constraint::Origin::Model(tag),
            )
            .unwrap();
        }
        mb.add_linear_domain(
            vec![(b0, 1), (b5, 1)],
            domain::Range::AtLeast(1),
            milp_core::problem::constraint::Origin::Model(tag),
        )
        .unwrap();

        // Level 0 has dense terms across u, block A, and block B.
        mb.add_level(
            objective::Sense::Minimize,
            vec![
                (u, 20),
                (a0, 1),
                (a1, 2),
                (a2, 2),
                (a3, 2),
                (a4, 2),
                (a5, 2),
                (b0, 1),
                (b1, 3),
                (b2, 3),
                (b3, 3),
                (b4, 3),
                (b5, 3),
            ],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        for lvl_idx in 1..8_i64 {
            let s = if lvl_idx % 2 == 0 { 1 } else { -1 };
            mb.add_level(
                objective::Sense::Minimize,
                vec![
                    (a1, s * lvl_idx),
                    (a2, -s),
                    (a3, s),
                    (a4, -s),
                    (b1, -s * lvl_idx),
                    (b2, s),
                    (b3, -s),
                    (b4, s),
                ],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        }
        let prob = mb.build().unwrap();

        let mip_on = policy::MipPolicy::default();
        let mut mip_off = policy::MipPolicy::default();
        mip_off.search.epoch.component_decomposition = policy::Switch::Off;
        let execution = exec::Execution::Inline;
        let mut obs_on = RecordingObserver::new();
        let mut obs_off = NoopObserver;

        let out_on = solve_all_levels(&prob, &mip_on, &execution, &[], None, &mut obs_on)
            .expect("split solve succeeds");
        let out_off = solve_all_levels(&prob, &mip_off, &execution, &[], None, &mut obs_off)
            .expect("unsplit solve succeeds");

        assert_eq!(out_on.status, search::SolveStatus::Optimal);
        assert_eq!(out_off.status, search::SolveStatus::Optimal);
        let inc_on = out_on.incumbent.expect("inc on");
        let inc_off = out_off.incumbent.expect("inc off");
        assert_eq!(inc_on.rank_objectives, inc_off.rank_objectives);

        let lvl1_id = milp_core::problem::objective::LevelId::new(1);
        let lvl1_roots = obs_on
            .events
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    search::SearchEvent::StageEntered {
                        stage: search::DriverStage::ParRoot,
                        level,
                    } if *level == lvl1_id
                )
            })
            .count();
        assert!(
            lvl1_roots >= 2,
            "expected block to split into >= 2 components by level 1, got {lvl1_roots} ParRoot entries"
        );
    }

    #[test]
    fn build_initial_blocks_always_decomposes_independent_components_without_dimension_cutoff() {
        let mut mb = builder::Builder::new();
        let tag = milp_core::problem::constraint::Tag::new(0);
        let mut obj_terms = Vec::new();
        // Block A: 130 binary columns and 130 constraints (no arbitrary 128x128 cutoff).
        let mut block_a = Vec::with_capacity(130);
        for _ in 0..130 {
            let v = mb.add_binary().unwrap();
            obj_terms.push((v, 1));
            block_a.push(v);
        }
        for i in 0..130 {
            let u = block_a.get(i).copied().unwrap();
            let v = block_a.get((i + 1) % 130).copied().unwrap();
            mb.add_linear_domain(
                vec![(u, 1), (v, 1)],
                domain::Range::AtLeast(1),
                milp_core::problem::constraint::Origin::Model(tag),
            )
            .unwrap();
        }
        // Block B: small 5-cycle component.
        let mut block_b = Vec::with_capacity(5);
        for _ in 0..5 {
            let v = mb.add_binary().unwrap();
            obj_terms.push((v, 1));
            block_b.push(v);
        }
        for i in 0..5 {
            let u = block_b.get(i).copied().unwrap();
            let v = block_b.get((i + 1) % 5).copied().unwrap();
            mb.add_linear_domain(
                vec![(u, 1), (v, 1)],
                domain::Range::AtLeast(1),
                milp_core::problem::constraint::Origin::Model(tag),
            )
            .unwrap();
        }
        mb.add_level(
            objective::Sense::Minimize,
            obj_terms,
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let mip_policy = policy::MipPolicy::default();
        let level_defs: Vec<_> = prob.objectives().levels().map(|(id, l)| (id, *l)).collect();

        let super::InitialBlocks::Ready { blocks, .. } =
            super::build_initial_blocks(&prob, &level_defs, &mip_policy, &[])
        else {
            panic!("expected Ready initial blocks");
        };
        assert_eq!(
            blocks.len(),
            2,
            "independent components must decompose regardless of row/column dimensions"
        );
    }

    #[test]
    fn solve_all_levels_with_overrides_applies_independent_per_level_policies() {
        let mut mb = builder::Builder::new();
        let tag = milp_core::problem::constraint::Tag::new(0);
        let x0 = mb.add_binary().unwrap();
        let mut clique_vars = Vec::with_capacity(8);
        for _ in 0..8 {
            clique_vars.push(mb.add_binary().unwrap());
        }
        for i in 0..8 {
            for j in (i + 1)..8 {
                let u = clique_vars.get(i).copied().unwrap();
                let v = clique_vars.get(j).copied().unwrap();
                mb.add_linear_domain(
                    vec![(u, 1), (v, 1)],
                    domain::Range::AtMost(1),
                    milp_core::problem::constraint::Origin::Model(tag),
                )
                .unwrap();
            }
        }
        let y2 = mb.add_binary().unwrap();

        let l0 = mb
            .add_level(
                objective::Sense::Minimize,
                vec![(x0, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let l1 = mb
            .add_level(
                objective::Sense::Minimize,
                clique_vars
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (v, -10_i64 - i64::try_from(i).unwrap_or(0))),
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let l2 = mb
            .add_level(
                objective::Sense::Minimize,
                vec![(y2, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = mb.build().unwrap();

        // Level 0 settles Optimal and requests DropHold; Level 1 has tight node/work cap and
        // Stop mode: Level 0's DropHold must NOT leak into Level 1 and force advancing to Level 2.
        let mut base = policy::MipPolicy::default();
        base.cuts.enabled = policy::Switch::Off;
        base.search.par_root.enabled = policy::Switch::Off;
        base.heur.enabled = policy::Switch::Off;
        base.presolve.enabled = policy::Switch::Off;

        let mut pol_l0 = base;
        pol_l0.search.lex_hold.unsettled_exact = policy::UnsettledExactMode::DropHold;
        pol_l0.search.budgets.level_work_limit = Some(policy::DetBudget::from_ticks(16));

        let mut pol_l1 = base;
        pol_l1.search.lex_hold.unsettled_exact = policy::UnsettledExactMode::Stop;
        pol_l1.search.budgets.level_work_limit = Some(policy::DetBudget::from_ticks(1));
        pol_l1.search.budgets.node_limit =
            Some(policy::PositiveU64::new(1, "node_limit").expect("positive"));

        let pol_l2 = base;
        let overrides = vec![(l0, pol_l0), (l1, pol_l1), (l2, pol_l2)];
        let execution = exec::Execution::Inline;
        let mut obs = NoopObserver;
        let out = super::solve_all_levels_with_overrides(
            &prob,
            &base,
            &overrides,
            &execution,
            &[],
            None,
            &mut obs,
        )
        .expect("lex solve with overrides succeeds");
        assert_eq!(
            out.levels.len(),
            2,
            "Stop on unsettled level 1 must halt before level 2: {:?}",
            out.levels
        );
        assert_eq!(
            out.levels.first().map(|l| l.status),
            Some(search::SolveStatus::Optimal)
        );
        assert!(
            matches!(
                out.levels.get(1).map(|l| l.status),
                Some(
                    search::SolveStatus::FeasibleStopped { .. }
                        | search::SolveStatus::UnsettledStopped { .. }
                )
            ),
            "level 1 should hit its independent tight budget, got {:?}",
            out.levels.get(1).map(|l| l.status)
        );
    }

    #[test]
    fn drop_hold_unsettled_level_allows_unbounded_later_mip_level_in_par_root() {
        let mut mb = builder::Builder::new();
        let tag = milp_core::problem::constraint::Tag::new(0);
        let y0 = mb.add_binary().unwrap();
        let y1 = mb.add_binary().unwrap();
        let y2 = mb.add_binary().unwrap();
        let c = mb
            .add_column(
                milp_core::problem::column::Column::sided(
                    milp_core::problem::column::Side::Finite(0),
                    milp_core::problem::column::Side::Free,
                    milp_core::problem::column::Integrality::Continuous,
                )
                .unwrap(),
            )
            .unwrap();
        mb.add_linear_domain(
            vec![(y0, 2), (y1, 2), (y2, 2)],
            domain::Range::AtLeast(3),
            milp_core::problem::constraint::Origin::Model(tag),
        )
        .unwrap();
        // Level 0 minimizes `5*y0 + 7*y1 + 9*y2 + c`, which would bound `c` if held.
        let l0 = mb
            .add_level(
                objective::Sense::Minimize,
                vec![(y0, 5), (y1, 7), (y2, 9), (c, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        // Level 1 maximizes `c` (`Minimize -c`); once Level 0 drops unsettled, ParRoot sees `c`
        // unbounded along `+e_c` using `HeldLevels::Only(&[])`.
        let l1 = mb
            .add_level(
                objective::Sense::Minimize,
                vec![(c, -1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = mb.build().unwrap();

        let base = policy::MipPolicy::default();
        let mut pol_l0 = base;
        pol_l0.presolve.enabled = policy::Switch::Off;
        pol_l0.cuts.enabled = policy::Switch::Off;
        pol_l0.heur.enabled = policy::Switch::Off;
        pol_l0.search.before_lp_gate.enabled = policy::Switch::Off;
        pol_l0.search.lex_hold.unsettled_exact = policy::UnsettledExactMode::DropHold;
        pol_l0.search.budgets.level_work_limit = Some(policy::DetBudget::from_sub_ticks(1));

        let mut pol_l1 = base;
        pol_l1.presolve.enabled = policy::Switch::Off;
        pol_l1.search.par_root.enabled = policy::Switch::On;

        let overrides = vec![(l0, pol_l0), (l1, pol_l1)];
        let execution = exec::Execution::Inline;
        let mut obs = NoopObserver;
        let out = super::solve_all_levels_with_overrides(
            &prob,
            &base,
            &overrides,
            &execution,
            &[],
            None,
            &mut obs,
        )
        .expect("lex solve with dropped hold succeeds");
        assert!(matches!(
            out.levels.first().map(|l| &l.hold_state),
            Some(search::HoldState::DroppedUnsettled { .. })
        ));
        assert_eq!(
            out.levels.get(1).map(|l| l.status),
            Some(search::SolveStatus::Unbounded),
            "level 1 must detect unboundedness when unsettled level 0 hold was dropped: {:?}",
            out.levels
        );
    }

    #[test]
    fn lex_coordinator_advance_level_propagates_error_on_unsettled_stop() {
        let l0 = milp_core::problem::objective::LevelId::new(0);
        let mut coord = crate::holds::LexLevelCoordinator::new(l0);
        let outcome = search::LevelOutcome {
            level: l0,
            status: search::SolveStatus::UnsettledStopped {
                reason: milp_core::clock::StopReason::WorkLimit,
            },
            best_dual_bound: None,
            best_incumbent: None,
            hold_state: search::HoldState::None,
            nodes_explored: 1,
            work_spent_sub_ticks: 10,
            incumbent_trail: search::IncumbentTrail::default(),
        };
        let mut pol = policy::LexHoldPolicy::default();
        pol.unsettled_exact = policy::UnsettledExactMode::Stop;
        let err = search::LevelCoordinator::advance_level(&mut coord, outcome.clone(), &pol)
            .expect_err("advance_level must return Err on unsettled stop");
        assert!(matches!(err, search::SearchError::Verify { .. }));

        pol.unsettled_exact = policy::UnsettledExactMode::DropHold;
        assert!(search::LevelCoordinator::advance_level(&mut coord, outcome, &pol).is_ok());
    }
}
