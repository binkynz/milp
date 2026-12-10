//! Multi-level lexicographic orchestrator with component analysis and fail-closed cancel reassembly.

use milp_core::{check, clock, exec, problem};
use milp_exact::number;

use crate::heur;
use crate::kernel::metrics;
use crate::policy;
use crate::search;
use crate::search::{coordinator, holds, tie_passes};

/// Decomposed or full-problem block tracked across all objective levels.
struct ActiveBlock {
    col_map: Option<Vec<problem::column::Id>>,
    working: holds::LexWorkingClone,
    warm_starts: Vec<Vec<number::Rational>>,
}

/// Orchestrates all declared lexicographic objective levels on `problem` using persistent
/// [`holds::LexWorkingClone`], component analysis, strict hold verification, optimal-face tie
/// resolution, and fail-closed multi-parent cancel reassembly.
pub(crate) fn solve_all_levels(
    problem: &problem::Problem,
    mip_policy: &policy::MipPolicy,
    execution: &exec::Execution,
    warm_starts: &[Vec<number::Rational>],
    cancel: Option<&clock::CancelToken>,
    observer: &mut dyn search::SearchObserver,
) -> Result<search::SolveOutcome, search::SearchError> {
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

    let num_levels = level_defs.len();
    let lex_pol = &mip_policy.search.lex_hold;

    let (mut blocks, prep_metrics, mut cumulative_sub_ticks, mut cumulative_stats) =
        build_initial_blocks(problem, mip_policy, warm_starts);

    let num_blocks = blocks.len();
    let mut hold_table = holds::HoldTable::new(num_levels, num_blocks);
    let mut level_outcomes = Vec::with_capacity(num_levels);
    let mut total_metrics = prep_metrics;
    let mut total_heur = heur::HeuristicLedger::new();
    let mut lex_coordinator = holds::LexLevelCoordinator::new(
        level_defs
            .first()
            .map_or(problem::objective::LevelId::new(0), |(id, _)| *id),
    );

    let mut final_status = search::SolveStatus::Optimal;
    let mut first_unsettled_reason: Option<clock::StopReason> = None;
    let mut final_ray = None;
    let mut final_opt = None;
    let mut final_vipr_status = crate::cert::ViprStatus::NotRequested;
    #[cfg(feature = "vipr")]
    let mut final_vipr_proof = None;

    for (lvl_idx, &(lvl_id, lvl_def)) in level_defs.iter().enumerate() {
        let is_last = lvl_idx + 1 == num_levels;
        if lvl_idx > 0 && !lex_pol.quiet_sublevel_logs.is_on() {
            observer.on_event(&search::SearchEvent::StageEntered {
                stage: search::DriverStage::LexHoldTransition,
                level: lvl_id,
            });
        }

        let mut block_readings: Vec<Option<number::Rational>> = Vec::with_capacity(blocks.len());
        let mut block_duals: Vec<Option<number::Rational>> = Vec::with_capacity(blocks.len());
        let mut level_all_optimal = true;
        let mut level_infeasible = false;
        let mut level_unbounded = false;
        let mut level_inf_or_unb = false;
        let mut level_stop_reason: Option<clock::StopReason> = None;
        let mut level_nodes = 0_u64;
        let mut level_work = 0_u64;

        for (b_idx, block) in blocks.iter_mut().enumerate() {
            let held_limits = hold_table.active_holds_for_component(b_idx, lvl_idx);
            let exact_held: Vec<number::Rational> = hold_table
                .exact_holds_for_component(b_idx, lvl_idx)
                .into_iter()
                .map(|(_, lim)| lim)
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

            let res =
                coordinator::solve_single_level(input, mip_policy, execution, cancel, observer)?;
            cumulative_sub_ticks = res.cumulative_sub_ticks;
            cumulative_stats = res.cumulative_stats;
            let delta = metrics::MetricsDelta {
                phase_sub_ticks: *res.metrics.all_phase_sub_ticks(),
                nodes_processed: res.metrics.nodes_processed(),
                lp_solves: res.metrics.lp_solves(),
                simplex_pivots: res.metrics.simplex_pivots(),
                cuts_applied: res.metrics.cuts_applied(),
                clauses_learned: res.metrics.clauses_learned(),
                tightenings: res.metrics.tightenings(),
                restarts: res.metrics.restarts(),
            };
            total_metrics.merge_delta(&delta);
            total_heur.merge_barrier_delta(&res.heuristics);
            level_nodes = level_nodes.saturating_add(res.outcome.nodes_explored);
            level_work = level_work.saturating_add(res.outcome.work_spent_sub_ticks);

            block.working.carried_basis = res.final_basis;
            block.working.carried_cuts = res.surviving_cuts;
            block.working.carried_clauses = res.surviving_clauses;
            block.working.carried_fixings = res.surviving_fixings;
            block.working.carried_pseudocosts = res.surviving_pseudocosts;
            if res.incumbent.is_some() {
                block.working.carried_incumbent = res.incumbent;
            }
            if b_idx == 0 && res.optimality.is_some() {
                final_opt = res.optimality;
            }
            final_vipr_status = res.vipr_status;
            #[cfg(feature = "vipr")]
            if res.vipr_proof.is_some() {
                final_vipr_proof = res.vipr_proof;
            }

            block_duals.push(res.outcome.best_dual_bound.clone());
            block_readings.push(res.outcome.best_incumbent.clone());

            match res.outcome.status {
                search::SolveStatus::Optimal => {}
                search::SolveStatus::Infeasible => {
                    level_infeasible = true;
                    level_all_optimal = false;
                    break;
                }
                search::SolveStatus::Unbounded => {
                    level_unbounded = true;
                    level_all_optimal = false;
                    final_ray = res.ray;
                    break;
                }
                search::SolveStatus::InfeasibleOrUnbounded => {
                    level_inf_or_unb = true;
                    level_all_optimal = false;
                    final_ray = res.ray;
                    break;
                }
                search::SolveStatus::FeasibleStopped { reason }
                | search::SolveStatus::UnsettledStopped { reason } => {
                    level_all_optimal = false;
                    level_stop_reason = Some(reason);
                    break;
                }
            }
        }

        let comb_inc = combine_opt_rationals(&block_readings);
        let comb_dual = combine_opt_rationals(&block_duals);

        if level_infeasible {
            let lo = search::LevelOutcome {
                level: lvl_id,
                status: search::SolveStatus::Infeasible,
                best_dual_bound: None,
                best_incumbent: None,
                hold_state: search::HoldState::None,
                nodes_explored: level_nodes,
                work_spent_sub_ticks: level_work,
            };
            observer.on_event(&search::SearchEvent::LexLevelSettled {
                outcome: lo.clone(),
            });
            level_outcomes.push(lo);
            final_status = search::SolveStatus::Infeasible;
            break;
        }
        if level_unbounded || level_inf_or_unb {
            let st = if level_unbounded {
                search::SolveStatus::Unbounded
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
                &block_readings,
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

            let next_lvl_id = level_defs.get(lvl_idx + 1).map_or(
                problem::objective::LevelId::new(u32::try_from(lvl_idx + 1).unwrap_or(0)),
                |(id, _)| *id,
            );
            for (b_idx, block) in blocks.iter_mut().enumerate() {
                let exact_h = hold_table.exact_holds_for_component(b_idx, lvl_idx + 1);
                block.working.tighten_holds(&exact_h, lex_pol)?;
                block
                    .working
                    .filter_for_next_level(next_lvl_id, &hold_table, lex_pol);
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
        };
        if level_all_optimal || lex_pol.unsettled_exact == policy::UnsettledExactMode::DropHold {
            let _ =
                search::LevelCoordinator::advance_level(&mut lex_coordinator, lo.clone(), lex_pol);
        }
        observer.on_event(&search::SearchEvent::LexLevelSettled {
            outcome: lo.clone(),
        });
        level_outcomes.push(lo);

        if (!level_all_optimal && lex_pol.unsettled_exact == policy::UnsettledExactMode::Stop)
            || (!level_all_optimal && global_stopped)
        {
            final_status = level_status;
            break;
        }
    }

    let mut assembled_incumbent = reassemble_parent_incumbent(
        problem,
        &blocks,
        lex_pol.fail_closed_cancel_reassembly.is_on(),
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
        let exact_all = hold_table.exact_holds_for_component(0, num_levels);
        let (tied_inc, tie_stop) =
            tie_passes::resolve_optimal_face_ties(tie_passes::TiePassRequest {
                base_problem: problem,
                exact_holds: &exact_all,
                current_incumbent: inc,
                mip_policy,
                execution,
                cancel,
                cumulative_sub_ticks: &mut cumulative_sub_ticks,
                cumulative_stats: &mut cumulative_stats,
                metrics_acc: &mut total_metrics,
                heur_acc: &mut total_heur,
                observer,
            })?;
        assembled_incumbent = Some(tied_inc);
        if let Some(reason) = tie_stop {
            final_status = search::SolveStatus::FeasibleStopped { reason };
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
        },
    })
}

fn build_initial_blocks(
    problem: &problem::Problem,
    mip_policy: &policy::MipPolicy,
    warm_starts: &[Vec<number::Rational>],
) -> (
    Vec<ActiveBlock>,
    metrics::Metrics,
    u64,
    clock::UnweightedStats,
) {
    let block = ActiveBlock {
        col_map: None,
        working: holds::LexWorkingClone::new(problem.clone(), mip_policy),
        warm_starts: warm_starts.to_vec(),
    };

    (
        vec![block],
        metrics::Metrics::new(),
        0,
        clock::UnweightedStats::default(),
    )
}

fn reassemble_parent_incumbent(
    parent_problem: &problem::Problem,
    blocks: &[ActiveBlock],
    fail_closed: bool,
) -> Option<search::IncumbentRecord> {
    if blocks.len() == 1
        && let Some(only) = blocks.first()
        && only.col_map.is_none()
    {
        return only.working.carried_incumbent.clone();
    }

    let n_cols = parent_problem.columns().len();
    let mut full = vec![number::Rational::zero(); n_cols];
    let mut seen = vec![false; n_cols];

    for b in blocks {
        let Some(ref inc) = b.working.carried_incumbent else {
            if fail_closed {
                return None;
            }
            continue;
        };
        match &b.col_map {
            Some(map) => {
                for (l_idx, &orig_col) in map.iter().enumerate() {
                    if let Some(val) = inc.point.values.get(l_idx)
                        && let Some(dst) = full.get_mut(orig_col.slot())
                        && let Some(flag) = seen.get_mut(orig_col.slot())
                    {
                        *dst = val.clone();
                        *flag = true;
                    }
                }
            }
            None => {
                for (idx, val) in inc.point.values.iter().enumerate() {
                    if let Some(dst) = full.get_mut(idx)
                        && let Some(flag) = seen.get_mut(idx)
                    {
                        *dst = val.clone();
                        *flag = true;
                    }
                }
            }
        }
    }

    if fail_closed && !seen.into_iter().all(|s| s) {
        return None;
    }

    let lvls = check::check_problem(parent_problem, &full, check::CheckMode::Integral).ok()?;
    let active_obj = lvls.last().cloned().unwrap_or_else(number::Rational::zero);

    Some(search::IncumbentRecord {
        point: heur::PrimalCandidate {
            values: full,
            objective: active_obj,
            source: heur::CandidateSource::PreLpTrivial,
            slot: policy::HeuristicSlot::GLOBAL,
        },
        found_at_node: 0,
        found_work_sub_ticks: 0,
        rank_objectives: lvls,
    })
}

fn combine_opt_rationals(vals: &[Option<number::Rational>]) -> Option<number::Rational> {
    if vals.is_empty() || vals.iter().any(Option::is_none) {
        return None;
    }
    let mut sum = number::Rational::zero();
    for v in vals.iter().flatten() {
        sum = sum + v;
    }
    Some(sum)
}
