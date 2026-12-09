//! Multi-level lexicographic scheduling, hold tightening, dynamic component decomposition, and
//! component outcome aggregation.

use std::cmp::Ordering;
use std::sync::Arc;

use milp_core::model::{column, level, problem};
use milp_core::space::hold;
use milp_core::{certificate, check, clock, domain, exec, raw, scale};
use milp_exact::number;
use milp_lp::solver as lp_solver;
use milp_presolve::{component, postsolve};

use crate::config;
use crate::metrics;
use crate::node::{candidate, state};
use crate::solve::{self, holds, tie_passes};
#[cfg(feature = "vipr")]
use crate::vipr;

const ROOT_LARGE_COMPONENT_COLS: usize = 128;
const ROOT_LARGE_COMPONENT_ROWS: usize = 128;

struct ActiveBlock {
    parent_idx: usize,
    participation: holds::Participation,
    problem: problem::MipProblem,
    local_to_parent: Option<Vec<column::Id>>,
    pending_holds: Vec<(level::Id, number::Rational)>,
    exact_holds: Vec<(level::Id, number::Rational)>,
    face_fixings: Vec<(column::Id, domain::Side, i64)>,
    last_face_fixings: Vec<(column::Id, domain::Side, i64)>,
    incumbent: Option<state::IncumbentState>,
    handoff: holds::WarmStartHandoff,
    tie_already_settled: bool,
}

struct SolverWorkspace {
    blocks: Vec<ActiveBlock>,
    parent_fixed: Vec<Vec<(column::Id, i64)>>,
    settled_offsets: Vec<Vec<i128>>,
}

impl SolverWorkspace {
    fn new(
        components: &[holds::ComponentInput],
        num_levels: usize,
        initial_incumbent: Option<&state::IncumbentState>,
        auto_split_root: bool,
        prep_clock: &mut clock::WorkClock,
    ) -> Result<Result<Self, Vec<usize>>, solve::LexError> {
        let num_parents = components.len();
        let mut parent_fixed = vec![Vec::new(); num_parents];
        let mut settled_offsets = vec![vec![0_i128; num_levels]; num_parents];
        let mut blocks = Vec::with_capacity(num_parents);
        let mut infeasible_parents = Vec::new();

        for (p_idx, comp) in components.iter().enumerate() {
            let parent_init = (num_parents == 1).then_some(initial_incumbent).flatten();
            if auto_split_root {
                match component::decompose(&comp.problem, prep_clock) {
                    component::Decomposition::Infeasible => {
                        infeasible_parents.push(p_idx);
                        continue;
                    }
                    component::Decomposition::AllFixed { fixed_values } => {
                        if let Some(offsets) =
                            eval_fixed_offsets(&comp.problem, &fixed_values, num_levels)
                        {
                            if let Some(dst) = parent_fixed.get_mut(p_idx) {
                                dst.extend(fixed_values);
                            }
                            if let Some(off_dst) = settled_offsets.get_mut(p_idx) {
                                for (dst, val) in off_dst.iter_mut().zip(offsets) {
                                    *dst = dst.saturating_add(val);
                                }
                            }
                            continue;
                        }
                    }
                    component::Decomposition::Components {
                        fixed_values,
                        components: slices,
                    } => {
                        let unchanged = slices.len() == 1
                            && fixed_values.is_empty()
                            && slices
                                .first()
                                .is_some_and(|s| s.orig_rows.len() == comp.problem.rows().len());
                        let has_heavy_block = slices.len() > 1
                            && slices.iter().any(|s| {
                                s.orig_cols.len() > ROOT_LARGE_COMPONENT_COLS
                                    && s.active_rows > ROOT_LARGE_COMPONENT_ROWS
                            });
                        if !unchanged && !has_heavy_block {
                            if let Some(dst) = parent_fixed.get_mut(p_idx) {
                                dst.extend(fixed_values);
                            }
                            for slice in slices {
                                let child_inc = parent_init.and_then(|inc| {
                                    project_incumbent_to_problem(
                                        &slice.problem,
                                        &slice.orig_cols,
                                        inc,
                                        prep_clock,
                                    )
                                });
                                blocks.push(ActiveBlock {
                                    parent_idx: p_idx,
                                    participation: comp.participation,
                                    problem: slice.problem,
                                    local_to_parent: Some(slice.orig_cols),
                                    pending_holds: Vec::new(),
                                    exact_holds: Vec::new(),
                                    face_fixings: Vec::new(),
                                    last_face_fixings: Vec::new(),
                                    incumbent: child_inc,
                                    handoff: holds::WarmStartHandoff::new(),
                                    tie_already_settled: false,
                                });
                            }
                            continue;
                        }
                    }
                    component::Decomposition::Bypassed | _ => {}
                }
            }

            blocks.push(ActiveBlock {
                parent_idx: p_idx,
                participation: comp.participation,
                problem: (*comp.problem).clone(),
                local_to_parent: None,
                pending_holds: Vec::new(),
                exact_holds: Vec::new(),
                face_fixings: Vec::new(),
                last_face_fixings: Vec::new(),
                incumbent: parent_init.cloned(),
                handoff: holds::WarmStartHandoff::new(),
                tie_already_settled: false,
            });
        }

        if !infeasible_parents.is_empty() {
            return Ok(Err(infeasible_parents));
        }

        Ok(Ok(Self {
            blocks,
            parent_fixed,
            settled_offsets,
        }))
    }
}

struct BlockSolveContext<'a> {
    components: &'a [holds::ComponentInput],
    lvl_idx: usize,
    lvl_id: level::Id,
    is_last: bool,
    hold_table: &'a holds::HoldTable,
    global_cfg: &'a config::EngineConfig,
    level_cfg: &'a config::EngineConfig,
    level_start_raw: u64,
    opts: &'a solve::SolveOptions,
    base_execution: &'a exec::Execution,
    solve_id: exec::SolveId,
    coordinator_drv: &'a solve::EpochCoordinator,
    can_elide_and_sweep: bool,
}

struct SolvedBlock {
    parent_idx: usize,
    res: solve::LevelResult,
    tie_settled: bool,
}

enum BlockOutcome {
    Solved(Box<SolvedBlock>),
    Infeasible,
}

pub(crate) fn solve_components_with_observer(
    components: &[holds::ComponentInput],
    cfg: &config::EngineConfig,
    opts: &solve::SolveOptions,
    mut observer: Option<&mut dyn solve::ProgressObserver>,
) -> Result<solve::SolveOutcome, solve::LexError> {
    let first_comp = components
        .first()
        .ok_or(solve::LexError::InvalidComponents)?;
    let level_defs: Vec<(level::Id, level::Level)> = first_comp
        .problem
        .objectives()
        .levels()
        .map(|(id, lvl)| (id, *lvl))
        .collect();
    if level_defs.is_empty() {
        return Err(solve::LexError::NoLevels);
    }
    for comp in components {
        if comp.problem.objectives().levels().count() != level_defs.len() {
            return Err(solve::LexError::InvalidComponents);
        }
    }

    let base_execution = match &opts.runtime.execution {
        Some(ex) => ex.clone(),
        None => cfg
            .runtime
            .execution
            .to_core_execution()
            .map_err(solve::SolveError::from)?,
    };
    let solve_id = match &base_execution {
        exec::Execution::Pool { pool, .. } => pool.next_solve_id(),
        _ => exec::SolveId::new(1),
    };

    let num_parents = components.len();
    let num_levels = level_defs.len();
    let mut hold_table = holds::HoldTable::new(num_levels, num_parents);
    let mut level_records = Vec::with_capacity(num_levels);
    let mut dual_bounds = Vec::with_capacity(num_levels);
    let mut agg_metrics = metrics::SearchMetrics::new(
        cfg.control.work.family_weights(),
        cfg.search.heur.pace.lp_floor.get(),
    );
    let mut level0_root_dual: Option<number::Rational> = None;

    #[cfg(feature = "vipr")]
    let mut last_vipr_proof: Option<Vec<u8>> = None;

    let can_elide_and_sweep =
        !cfg.runtime.certified.is_on() && cfg.relaxation.presolve.enabled.is_on();
    let auto_split_root = can_auto_split_from(&level_defs, opts, cfg, components, 0);
    let mut init_clk =
        clock::WorkClock::new(clock::WorkerId::MAIN, cfg.control.work.family_weights());
    let workspace_res = SolverWorkspace::new(
        components,
        num_levels,
        opts.runtime.initial_incumbent.as_ref(),
        auto_split_root,
        &mut init_clk,
    )?;
    let init_delta = init_clk.take_delta();
    merge_clock_delta(&mut agg_metrics, init_delta);
    let mut pending_init_delta = Some(init_delta);

    let mut ws = match workspace_res {
        Ok(ws) => ws,
        Err(_) => {
            if let Some(&(lvl_id, _)) = level_defs.first() {
                if let Some(obs) = observer.as_deref_mut() {
                    obs.on_event(&solve::ProgressEvent::LevelStarted { level: lvl_id });
                    obs.on_event(&solve::ProgressEvent::LevelFinished {
                        level: lvl_id,
                        verdict: solve::LevelVerdict::Infeasible,
                        work_units: agg_metrics.total_raw(),
                    });
                }
                level_records.push(solve::LevelOutcomeRecord::new(
                    solve::LevelRecordStatus {
                        level: lvl_id,
                        verdict: solve::LevelVerdict::Infeasible,
                        stop_reason: solve::StopReason::Completed,
                        hold_kind: holds::HoldKind::None,
                    },
                    solve::LevelRecordBounds {
                        objective_value: None,
                        dual_bound: None,
                    },
                    agg_metrics.clone(),
                ));
                dual_bounds.push(None);
            }
            return Ok(solve::SolveOutcome {
                status: solve::SolveStatus {
                    verdict: solve::LevelVerdict::Infeasible,
                    stop_reason: solve::StopReason::Completed,
                },
                levels: solve::OutcomeLevels {
                    level_values: Vec::new(),
                    dual_bounds,
                    records: level_records,
                },
                witnesses: solve::OutcomeWitnesses {
                    incumbent: None,
                    component_incumbents: vec![None; num_parents],
                    ray: None,
                    #[cfg(feature = "vipr")]
                    vipr_proof: last_vipr_proof,
                },
                metrics: agg_metrics,
            });
        }
    };

    let coordinator_drv = solve::EpochCoordinator::new();
    let mut final_verdict = solve::LevelVerdict::Optimal;
    let mut final_stop = solve::StopReason::Completed;
    let mut final_ray: Option<solve::RayWitness> = None;
    let mut any_unsettled = false;
    let mut first_unsettled_stop: Option<solve::StopReason> = None;

    for (lvl_idx, &(lvl_id, lvl_def)) in level_defs.iter().enumerate() {
        let is_last = lvl_idx + 1 == num_levels;
        let level_start_raw = agg_metrics.total_raw();
        let level_override = opts.level_overrides.get(&lvl_id);
        let level_work_limit = level_override.and_then(holds::LevelOptions::work_limit);
        let mut level_cfg = level_override.map_or(*cfg, |ov| ov.apply_to(cfg));
        let remaining_global = cfg
            .control
            .work
            .work_limit
            .map(|global_limit| global_limit.saturating_sub(level_start_raw));
        if remaining_global == Some(0) {
            final_stop = first_unsettled_stop.unwrap_or(solve::StopReason::WorkLimit);
            final_verdict = if parents_all_have_incumbents(num_parents, &ws.blocks) {
                solve::LevelVerdict::Feasible
            } else {
                solve::LevelVerdict::Unknown
            };
            break;
        }
        if let Some(remaining) = remaining_global {
            level_cfg.control.work.work_limit =
                Some(level_work_limit.map_or(remaining, |l| l.min(remaining)));
        }
        let combine = opts
            .level_combinations
            .get(&lvl_id)
            .copied()
            .unwrap_or(holds::Combination::Sum);

        if let Some(obs) = observer.as_deref_mut() {
            obs.on_event(&solve::ProgressEvent::LevelStarted { level: lvl_id });
        }

        let mut prep_delta_for_level: Option<clock::ClockDelta> = None;
        if lvl_idx > 0 && can_elide_and_sweep {
            let auto_split_now = can_auto_split_from(&level_defs, opts, cfg, components, lvl_idx);
            let mut prep_clk = clock::WorkClock::new(
                clock::WorkerId::MAIN,
                level_cfg.control.work.family_weights(),
            );
            let prep_res =
                prepare_blocks_for_level(&mut ws, lvl_idx, auto_split_now, &mut prep_clk);
            let prep_delta = prep_clk.take_delta();
            merge_clock_delta(&mut agg_metrics, prep_delta);
            prep_delta_for_level = Some(prep_delta);
            if let Err(holds::HoldError::Infeasible) = prep_res {
                let mut level_metrics = metrics::SearchMetrics::new(
                    cfg.control.work.family_weights(),
                    cfg.search.heur.pace.lp_floor.get(),
                );
                if let Some(d) = prep_delta_for_level.take() {
                    merge_clock_delta(&mut level_metrics, d);
                }
                level_metrics.update_bounds(None, None);
                level_records.push(solve::LevelOutcomeRecord::new(
                    solve::LevelRecordStatus {
                        level: lvl_id,
                        verdict: solve::LevelVerdict::Infeasible,
                        stop_reason: solve::StopReason::Completed,
                        hold_kind: holds::HoldKind::None,
                    },
                    solve::LevelRecordBounds {
                        objective_value: None,
                        dual_bound: None,
                    },
                    level_metrics,
                ));
                dual_bounds.push(None);
                if let Some(obs) = observer.as_deref_mut() {
                    obs.on_event(&solve::ProgressEvent::LevelFinished {
                        level: lvl_id,
                        verdict: solve::LevelVerdict::Infeasible,
                        work_units: agg_metrics.total_raw(),
                    });
                }
                final_verdict = solve::LevelVerdict::Infeasible;
                final_stop = solve::StopReason::Completed;
                break;
            }
            prep_res?;
        }

        let mut block_results: Vec<(usize, solve::LevelResult)> =
            Vec::with_capacity(ws.blocks.len());
        let mut any_infeasible = false;
        let mut any_unbounded = false;
        let mut any_inf_or_unb = false;
        let mut level_stop = solve::StopReason::Completed;
        let mut all_optimal = true;
        #[cfg(feature = "vipr")]
        let mut level_vipr_proof: Option<Vec<u8>> = None;
        #[cfg(feature = "vipr")]
        let mut level_vipr_status = vipr::ViprStatus::NotRequested;

        let total_blocks = ws.blocks.len();
        let ctx = BlockSolveContext {
            components,
            lvl_idx,
            lvl_id,
            is_last,
            hold_table: &hold_table,
            global_cfg: cfg,
            level_cfg: &level_cfg,
            level_start_raw,
            opts,
            base_execution: &base_execution,
            solve_id,
            coordinator_drv: &coordinator_drv,
            can_elide_and_sweep,
        };

        for block_idx in 0..total_blocks {
            if let Some(0) = effective_remaining_budget(&ctx, &agg_metrics) {
                level_stop = solve::StopReason::WorkLimit;
                all_optimal = false;
                break;
            }
            let forward_obs = if num_parents == 1 && total_blocks == 1 {
                observer.as_deref_mut()
            } else {
                None
            };
            let Some(block) = ws.blocks.get_mut(block_idx) else {
                continue;
            };
            let outcome = solve_one_block(&ctx, block, total_blocks, &agg_metrics, forward_obs)?;
            let BlockOutcome::Solved(solved) = outcome else {
                any_infeasible = true;
                break;
            };
            let parent_idx = solved.parent_idx;
            let mut res = solved.res;
            let tie_settled = solved.tie_settled;

            if tie_settled {
                block.tie_already_settled = true;
            }

            #[cfg(feature = "vipr")]
            {
                if num_parents == 1 && total_blocks == 1 {
                    level_vipr_status = res.vipr_status;
                }
                if let Some(bytes) = res.vipr_proof.take() {
                    if num_parents == 1 && total_blocks == 1 {
                        level_vipr_proof = Some(bytes.clone());
                    }
                    last_vipr_proof = Some(bytes);
                }
            }

            agg_metrics.merge_delta(metrics_to_delta(&res.metrics));

            match res.verdict {
                solve::LevelVerdict::Optimal => {}
                solve::LevelVerdict::Feasible | solve::LevelVerdict::Unknown => {
                    all_optimal = false;
                }
                solve::LevelVerdict::Infeasible => {
                    all_optimal = false;
                    any_infeasible = true;
                }
                solve::LevelVerdict::Unbounded => {
                    all_optimal = false;
                    any_unbounded = true;
                    let lifted = res.witnesses.ray.clone().and_then(|r| {
                        let parent_prob = &components.get(parent_idx)?.problem;
                        lift_ray_to_parent(parent_prob, lvl_id, block.local_to_parent.as_deref(), r)
                    });
                    final_ray = lifted.map(|ray| solve::RayWitness { ray, level: lvl_id });
                }
                solve::LevelVerdict::InfeasibleOrUnbounded => {
                    all_optimal = false;
                    any_inf_or_unb = true;
                    let lifted = res.witnesses.ray.clone().and_then(|r| {
                        let parent_prob = &components.get(parent_idx)?.problem;
                        lift_ray_to_parent(parent_prob, lvl_id, block.local_to_parent.as_deref(), r)
                    });
                    final_ray = lifted.map(|ray| solve::RayWitness { ray, level: lvl_id });
                }
            }
            if res.stop_reason != solve::StopReason::Completed {
                level_stop = res.stop_reason;
            }
            if res.verdict == solve::LevelVerdict::Optimal {
                let face = std::mem::take(&mut res.witnesses.warm_start.optimal_face_fixings);
                if is_last {
                    block.last_face_fixings = face;
                } else {
                    block.face_fixings = face;
                }
            }
            block_results.push((parent_idx, res));
            if any_infeasible {
                break;
            }
        }

        let agg_parent = aggregate_parent_readings(&ws, components, &block_results, lvl_idx);
        let readings = agg_parent.readings;

        if lvl_idx == 0 {
            level0_root_dual = combine_opt_rationals(combine, &agg_parent.root_duals);
        }
        let level_dual = combine_opt_rationals(combine, &agg_parent.duals);
        dual_bounds.push(level_dual.clone());
        let level_obj_val = combine_incumbent_values(combine, &readings);
        let global_budget_exhausted = cfg
            .control
            .work
            .work_limit
            .is_some_and(|global_limit| agg_metrics.total_raw() >= global_limit);
        let level_work_cap_hit = level_stop == solve::StopReason::WorkLimit
            && !global_budget_exhausted
            && level_work_limit.is_some_and(|cap| remaining_global.is_none_or(|rem| cap < rem));
        let unsettled_exact_policy = level_override.map_or(
            holds::UnsettledExactPolicy::Stop,
            holds::LevelOptions::unsettled_exact,
        );
        let allow_unsettled_for_rule = !matches!(lvl_def.rule(), level::Rule::Exact)
            || unsettled_exact_policy == holds::UnsettledExactPolicy::DropHold;
        let can_advance_unsettled = !is_last
            && !any_infeasible
            && !any_unbounded
            && !any_inf_or_unb
            && level_work_cap_hit
            && allow_unsettled_for_rule;

        let level_rescale = components.iter().find_map(|c| {
            c.rescale
                .as_deref()
                .and_then(|rs| rs.objectives().get(lvl_idx))
        });

        let (level_verdict, hold_kind, advanced_unsettled) = if any_infeasible {
            (
                solve::LevelVerdict::Infeasible,
                holds::HoldKind::None,
                false,
            )
        } else if any_unbounded {
            (solve::LevelVerdict::Unbounded, holds::HoldKind::None, false)
        } else if any_inf_or_unb {
            (
                solve::LevelVerdict::InfeasibleOrUnbounded,
                holds::HoldKind::None,
                false,
            )
        } else if all_optimal {
            let hk = if !is_last {
                hold_table
                    .install_hold(
                        lvl_idx,
                        lvl_def.rule(),
                        holds::LevelStatus::Optimal,
                        combine,
                        &readings,
                        level_rescale,
                    )?
                    .kind
            } else {
                holds::HoldKind::None
            };
            (solve::LevelVerdict::Optimal, hk, false)
        } else if can_advance_unsettled {
            let all_vals = readings.iter().all(|(v, _)| v.is_some());
            if !matches!(lvl_def.rule(), level::Rule::Exact) && all_vals {
                let rec = hold_table.install_hold(
                    lvl_idx,
                    lvl_def.rule(),
                    holds::LevelStatus::Feasible,
                    combine,
                    &readings,
                    level_rescale,
                )?;
                (solve::LevelVerdict::Feasible, rec.kind, true)
            } else {
                hold_table.mark_dropped(lvl_idx);
                let v = if level_obj_val.is_some() {
                    solve::LevelVerdict::Feasible
                } else {
                    solve::LevelVerdict::Unknown
                };
                (v, holds::HoldKind::Drop, true)
            }
        } else if level_obj_val.is_some() {
            (solve::LevelVerdict::Feasible, holds::HoldKind::None, false)
        } else {
            (solve::LevelVerdict::Unknown, holds::HoldKind::None, false)
        };

        let mut post_delta_for_level: Option<clock::ClockDelta> = None;
        if !any_infeasible
            && !any_unbounded
            && !any_inf_or_unb
            && !is_last
            && matches!(
                hold_kind,
                holds::HoldKind::Exact | holds::HoldKind::Relative
            )
        {
            let mut post_clk = clock::WorkClock::new(
                clock::WorkerId::MAIN,
                level_cfg.control.work.family_weights(),
            );
            let split_next = hold_kind == holds::HoldKind::Exact
                && can_auto_split_from(&level_defs, opts, cfg, components, lvl_idx + 1);
            let adv = AdvanceContext {
                lvl_idx,
                lvl_id,
                hold_kind,
                combine,
                caller_hold_table: &hold_table,
                split_next,
                can_elide_and_sweep,
            };
            advance_blocks_after_level(&mut ws, &adv, &mut post_clk);
            let post_delta = post_clk.take_delta();
            merge_clock_delta(&mut agg_metrics, post_delta);
            post_delta_for_level = Some(post_delta);
        }

        let mut level_metrics = metrics::SearchMetrics::new(
            cfg.control.work.family_weights(),
            cfg.search.heur.pace.lp_floor.get(),
        );
        if lvl_idx == 0
            && let Some(d) = pending_init_delta.take()
        {
            merge_clock_delta(&mut level_metrics, d);
        }
        if let Some(d) = prep_delta_for_level.take() {
            merge_clock_delta(&mut level_metrics, d);
        }
        for (_, r) in &block_results {
            level_metrics.merge_delta(metrics_to_delta(&r.metrics));
        }
        if let Some(d) = post_delta_for_level.take() {
            merge_clock_delta(&mut level_metrics, d);
        }
        level_metrics.update_bounds(level_dual.clone(), level_obj_val.clone());
        if lvl_idx == 0
            && let Some(ref rd) = level0_root_dual
        {
            level_metrics.set_root_dual_bound(rd.clone());
        }
        let level_rec = solve::LevelOutcomeRecord::new(
            solve::LevelRecordStatus {
                level: lvl_id,
                verdict: level_verdict,
                stop_reason: level_stop,
                hold_kind,
            },
            solve::LevelRecordBounds {
                objective_value: level_obj_val,
                dual_bound: level_dual,
            },
            level_metrics,
        );
        #[cfg(feature = "vipr")]
        let level_rec = level_rec.with_vipr_outcome(level_vipr_status, level_vipr_proof);
        level_records.push(level_rec);

        if let Some(obs) = observer.as_deref_mut() {
            obs.on_event(&solve::ProgressEvent::LevelFinished {
                level: lvl_id,
                verdict: level_verdict,
                work_units: agg_metrics.total_raw(),
            });
        }

        if any_infeasible {
            final_verdict = solve::LevelVerdict::Infeasible;
            final_stop = solve::StopReason::Completed;
            break;
        }
        if any_unbounded {
            final_verdict = solve::LevelVerdict::Unbounded;
            final_stop = solve::StopReason::Completed;
            break;
        }
        if any_inf_or_unb {
            final_verdict = solve::LevelVerdict::InfeasibleOrUnbounded;
            final_stop = solve::StopReason::Completed;
            break;
        }
        if advanced_unsettled {
            any_unsettled = true;
            if first_unsettled_stop.is_none() {
                first_unsettled_stop = Some(level_stop);
            }
            continue;
        }
        if level_stop != solve::StopReason::Completed || !all_optimal {
            final_stop = if level_stop == solve::StopReason::Completed {
                first_unsettled_stop.unwrap_or(level_stop)
            } else {
                level_stop
            };
            final_verdict = if parents_all_have_incumbents(num_parents, &ws.blocks) {
                solve::LevelVerdict::Feasible
            } else {
                solve::LevelVerdict::Unknown
            };
            break;
        }
        if any_unsettled && is_last {
            final_verdict = if parents_all_have_incumbents(num_parents, &ws.blocks) {
                solve::LevelVerdict::Feasible
            } else {
                solve::LevelVerdict::Unknown
            };
            if let Some(stop) = first_unsettled_stop {
                final_stop = stop;
            }
        }
    }

    if final_verdict == solve::LevelVerdict::Optimal {
        for block in &mut ws.blocks {
            if block.tie_already_settled || block.problem.tie().entries().is_empty() {
                continue;
            }
            let block_problem_arc = Arc::new(block.problem.clone());
            let mut block_comp = holds::ComponentInput::new(block_problem_arc);
            if block.local_to_parent.is_none()
                && let Some(parent_comp) = components.get(block.parent_idx)
                && let (Some(rm), Some(rs)) = (&parent_comp.raw_model, &parent_comp.rescale)
            {
                block_comp = block_comp.with_raw(Arc::clone(rm), Arc::clone(rs));
            }
            let block_ht =
                build_single_block_hold_table(num_levels, &block.exact_holds, &hold_table);
            let mut single_inc = vec![block.incumbent.clone()];
            let ctx = tie_passes::TiePassContext {
                comp_idx: 0,
                comp: &block_comp,
                level_defs: &level_defs,
                hold_table: &block_ht,
                last_level_face_fixings: &block.last_face_fixings,
                cfg,
                opts,
                base_execution: &base_execution,
                solve_id,
            };
            let outcome =
                tie_passes::resolve_component_ties(&ctx, &mut single_inc, &mut agg_metrics)?;
            block.incumbent = single_inc.into_iter().next().flatten();
            if !outcome.settled {
                final_verdict = solve::LevelVerdict::Feasible;
                final_stop = outcome.stop_reason;
                break;
            }
        }
    }

    let comp_incumbents = reassemble_all_parent_incumbents(
        components,
        &ws,
        cfg,
        opts.runtime.cancel.as_ref(),
        &mut agg_metrics,
    );
    let single_incumbent = if num_parents == 1 {
        comp_incumbents.first().cloned().flatten()
    } else {
        None
    };
    let level_values = if let Some(ref inc) = single_incumbent {
        inc.candidate.level_values.clone()
    } else {
        level_records
            .iter()
            .filter_map(|r| r.bounds.objective_value.clone())
            .collect()
    };

    if let Some(root_dual) =
        level0_root_dual.or_else(|| dual_bounds.first().and_then(|o| o.clone()))
    {
        agg_metrics.set_root_dual_bound(root_dual);
    }
    agg_metrics.update_bounds(
        dual_bounds.first().and_then(|o| o.clone()),
        level_values.first().cloned(),
    );

    Ok(solve::SolveOutcome {
        status: solve::SolveStatus {
            verdict: final_verdict,
            stop_reason: final_stop,
        },
        levels: solve::OutcomeLevels {
            level_values,
            dual_bounds,
            records: level_records,
        },
        witnesses: solve::OutcomeWitnesses {
            incumbent: single_incumbent,
            component_incumbents: comp_incumbents,
            ray: final_ray,
            #[cfg(feature = "vipr")]
            vipr_proof: last_vipr_proof,
        },
        metrics: agg_metrics,
    })
}

fn can_auto_split_from(
    level_defs: &[(level::Id, level::Level)],
    opts: &solve::SolveOptions,
    cfg: &config::EngineConfig,
    components: &[holds::ComponentInput],
    start_lvl: usize,
) -> bool {
    let num_levels = level_defs.len();
    if start_lvl + 1 >= num_levels
        || cfg.runtime.certified.is_on()
        || !cfg.relaxation.presolve.enabled.is_on()
        || components.iter().any(|c| !c.problem.families().is_empty())
    {
        return false;
    }

    for (idx, &(lvl_id, lvl_def)) in level_defs.iter().enumerate().skip(start_lvl) {
        let combine = opts
            .level_combinations
            .get(&lvl_id)
            .copied()
            .unwrap_or(holds::Combination::Sum);
        if combine != holds::Combination::Sum {
            return false;
        }
        if let Some(ov) = opts.level_overrides.get(&lvl_id)
            && ov.resources.presolve.is_some_and(|p| !p.enabled.is_on())
        {
            return false;
        }
        if idx + 1 < num_levels {
            if lvl_def.rule() != level::Rule::Exact {
                return false;
            }
            if let Some(ov) = opts.level_overrides.get(&lvl_id)
                && ov.work_limit().is_some()
                && ov.unsettled_exact() == holds::UnsettledExactPolicy::DropHold
            {
                return false;
            }
        }
    }

    true
}

fn prepare_blocks_for_level(
    ws: &mut SolverWorkspace,
    lvl_idx: usize,
    auto_split: bool,
    prep_clock: &mut clock::WorkClock,
) -> Result<(), holds::HoldError> {
    let mut next_blocks = Vec::with_capacity(ws.blocks.len());
    for block in std::mem::take(&mut ws.blocks) {
        if block.pending_holds.is_empty() && block.face_fixings.is_empty() {
            next_blocks.push(block);
            continue;
        }
        let prepared = holds::apply_exact_holds_and_face_fixings(
            &block.problem,
            &block.pending_holds,
            &block.face_fixings,
            prep_clock,
        )?;
        let prev_cols = block.problem.columns().len();
        let next_cols = prepared.columns().len();
        let updated = ActiveBlock {
            problem: prepared,
            pending_holds: Vec::new(),
            face_fixings: Vec::new(),
            handoff: if prev_cols == next_cols {
                block.handoff
            } else {
                holds::WarmStartHandoff::new()
            },
            ..block
        };
        if auto_split {
            decompose_already_baked_block(ws, updated, lvl_idx, prep_clock, &mut next_blocks)?;
        } else {
            next_blocks.push(updated);
        }
    }
    ws.blocks = next_blocks;

    Ok(())
}

fn decompose_already_baked_block(
    ws: &mut SolverWorkspace,
    block: ActiveBlock,
    lvl_idx: usize,
    prep_clock: &mut clock::WorkClock,
    out_blocks: &mut Vec<ActiveBlock>,
) -> Result<(), holds::HoldError> {
    let p_idx = block.parent_idx;
    let num_levels = block.problem.objectives().levels().count();

    match component::decompose(&block.problem, prep_clock) {
        component::Decomposition::Infeasible => Err(holds::HoldError::Infeasible),
        component::Decomposition::AllFixed { fixed_values } => {
            let Some(offsets) = eval_fixed_offsets(&block.problem, &fixed_values, num_levels)
            else {
                out_blocks.push(block);
                return Ok(());
            };
            for &(h, ref lim) in &block.exact_holds {
                if let Some(&val) = offsets.get(h.slot())
                    && &number::Rational::from(val) > lim
                {
                    return Err(holds::HoldError::Infeasible);
                }
            }
            push_mapped_fixed(
                &mut ws.parent_fixed,
                p_idx,
                block.local_to_parent.as_deref(),
                &fixed_values,
            );
            if let Some(dst) = ws.settled_offsets.get_mut(p_idx) {
                for (d, val) in dst.iter_mut().zip(offsets) {
                    *d = d.saturating_add(val);
                }
            }
            Ok(())
        }
        component::Decomposition::Components {
            fixed_values,
            components: slices,
        } => {
            let unchanged = slices.len() == 1
                && fixed_values.is_empty()
                && slices
                    .first()
                    .is_some_and(|s| s.orig_rows.len() == block.problem.rows().len());
            if unchanged {
                out_blocks.push(block);
                return Ok(());
            }

            let Some(projected_holds) = project_earlier_holds_to_slices(
                &block.problem,
                &block.exact_holds,
                &slices,
                &fixed_values,
                lvl_idx,
            ) else {
                out_blocks.push(block);
                return Ok(());
            };

            push_mapped_fixed(
                &mut ws.parent_fixed,
                p_idx,
                block.local_to_parent.as_deref(),
                &fixed_values,
            );
            for (slice, child_holds) in slices.into_iter().zip(projected_holds) {
                let child_map = compose_col_map(block.local_to_parent.as_deref(), &slice.orig_cols);
                let child_inc = block.incumbent.as_ref().and_then(|inc| {
                    project_incumbent_to_problem(&slice.problem, &slice.orig_cols, inc, prep_clock)
                });
                out_blocks.push(ActiveBlock {
                    parent_idx: p_idx,
                    participation: block.participation,
                    problem: slice.problem,
                    local_to_parent: Some(child_map),
                    pending_holds: Vec::new(),
                    exact_holds: child_holds,
                    face_fixings: Vec::new(),
                    last_face_fixings: Vec::new(),
                    incumbent: child_inc,
                    handoff: holds::WarmStartHandoff::new(),
                    tie_already_settled: false,
                });
            }

            Ok(())
        }
        component::Decomposition::Bypassed | _ => {
            out_blocks.push(block);
            Ok(())
        }
    }
}

struct AdvanceContext<'a> {
    lvl_idx: usize,
    lvl_id: level::Id,
    hold_kind: holds::HoldKind,
    combine: holds::Combination,
    caller_hold_table: &'a holds::HoldTable,
    split_next: bool,
    can_elide_and_sweep: bool,
}

fn advance_blocks_after_level(
    ws: &mut SolverWorkspace,
    adv: &AdvanceContext<'_>,
    post_clock: &mut clock::WorkClock,
) {
    let mut next_blocks = Vec::with_capacity(ws.blocks.len());
    for mut block in std::mem::take(&mut ws.blocks) {
        if adv.hold_kind != holds::HoldKind::Exact || adv.combine != holds::Combination::Sum {
            block.face_fixings.clear();
            if let Some(lim) = adv
                .caller_hold_table
                .get(adv.lvl_idx)
                .and_then(|rec| rec.limits.get(block.parent_idx))
                .cloned()
            {
                block.pending_holds.push((adv.lvl_id, lim.clone()));
                block.exact_holds.push((adv.lvl_id, lim));
            }
            next_blocks.push(block);
            continue;
        }

        let Some(block_val) = block
            .incumbent
            .as_ref()
            .and_then(|i| i.candidate.level_values.get(adv.lvl_id.slot()).cloned())
        else {
            next_blocks.push(block);
            continue;
        };

        if !adv.can_elide_and_sweep {
            block.face_fixings.clear();
            block.pending_holds.push((adv.lvl_id, block_val.clone()));
            block.exact_holds.push((adv.lvl_id, block_val));
            next_blocks.push(block);
            continue;
        }

        let face_swept = if block.face_fixings.is_empty() {
            Ok(block.problem.clone())
        } else {
            holds::apply_exact_holds_and_face_fixings(
                &block.problem,
                &[],
                &block.face_fixings,
                post_clock,
            )
        };
        let Ok(swept_prob) = face_swept else {
            block.face_fixings.clear();
            block.pending_holds.push((adv.lvl_id, block_val.clone()));
            block.exact_holds.push((adv.lvl_id, block_val));
            next_blocks.push(block);
            continue;
        };
        block.face_fixings.clear();

        if !adv.split_next {
            let same_cols = swept_prob.columns().len() == block.problem.columns().len();
            block.problem = swept_prob;
            block.pending_holds.push((adv.lvl_id, block_val.clone()));
            block.exact_holds.push((adv.lvl_id, block_val));
            if !same_cols {
                block.handoff = holds::WarmStartHandoff::new();
            }
            next_blocks.push(block);
            continue;
        }

        try_split_block_after_level(
            ws,
            block,
            swept_prob,
            adv,
            &block_val,
            post_clock,
            &mut next_blocks,
        );
    }
    ws.blocks = next_blocks;
}

fn try_split_block_after_level(
    ws: &mut SolverWorkspace,
    mut block: ActiveBlock,
    swept_prob: problem::MipProblem,
    adv: &AdvanceContext<'_>,
    block_val: &number::Rational,
    post_clock: &mut clock::WorkClock,
    out_blocks: &mut Vec<ActiveBlock>,
) {
    let p_idx = block.parent_idx;
    let num_levels = swept_prob.objectives().levels().count();

    match component::decompose(&swept_prob, post_clock) {
        component::Decomposition::AllFixed { fixed_values } => {
            if let Some(offsets) = eval_fixed_offsets(&swept_prob, &fixed_values, num_levels) {
                push_mapped_fixed(
                    &mut ws.parent_fixed,
                    p_idx,
                    block.local_to_parent.as_deref(),
                    &fixed_values,
                );
                if let Some(dst) = ws.settled_offsets.get_mut(p_idx) {
                    for (d, val) in dst.iter_mut().zip(offsets) {
                        *d = d.saturating_add(val);
                    }
                }
                return;
            }
        }
        component::Decomposition::Components {
            fixed_values,
            components: slices,
        } => {
            let unchanged = slices.len() == 1
                && fixed_values.is_empty()
                && slices
                    .first()
                    .is_some_and(|s| s.orig_rows.len() == swept_prob.rows().len());
            if !unchanged
                && let Some(parent_inc) = block.incumbent.as_ref()
                && let Some(earlier_projected) = project_earlier_holds_to_slices(
                    &swept_prob,
                    &block.exact_holds,
                    &slices,
                    &fixed_values,
                    adv.lvl_idx,
                )
            {
                let mut child_incs = Vec::with_capacity(slices.len());
                let mut child_cur_vals = Vec::with_capacity(slices.len());
                let mut sum_cur = number::Rational::zero();
                let mut split_ok = true;

                for slice in &slices {
                    let Some(child_inc) = project_incumbent_to_problem(
                        &slice.problem,
                        &slice.orig_cols,
                        parent_inc,
                        post_clock,
                    ) else {
                        split_ok = false;
                        break;
                    };
                    let Some(val) = child_inc
                        .candidate
                        .level_values
                        .get(adv.lvl_id.slot())
                        .cloned()
                    else {
                        split_ok = false;
                        break;
                    };
                    sum_cur = sum_cur + &val;
                    child_cur_vals.push(val);
                    child_incs.push(child_inc);
                }

                if split_ok && &sum_cur == block_val {
                    push_mapped_fixed(
                        &mut ws.parent_fixed,
                        p_idx,
                        block.local_to_parent.as_deref(),
                        &fixed_values,
                    );
                    for ((slice, child_inc), (child_val, mut child_holds)) in slices
                        .into_iter()
                        .zip(child_incs)
                        .zip(child_cur_vals.into_iter().zip(earlier_projected))
                    {
                        let child_map =
                            compose_col_map(block.local_to_parent.as_deref(), &slice.orig_cols);
                        child_holds.push((adv.lvl_id, child_val.clone()));
                        out_blocks.push(ActiveBlock {
                            parent_idx: p_idx,
                            participation: block.participation,
                            problem: slice.problem,
                            local_to_parent: Some(child_map),
                            pending_holds: vec![(adv.lvl_id, child_val)],
                            exact_holds: child_holds,
                            face_fixings: Vec::new(),
                            last_face_fixings: Vec::new(),
                            incumbent: Some(child_inc),
                            handoff: holds::WarmStartHandoff::new(),
                            tie_already_settled: false,
                        });
                    }
                    return;
                }
            }
        }
        component::Decomposition::Infeasible | component::Decomposition::Bypassed | _ => {}
    }

    let same_cols = swept_prob.columns().len() == block.problem.columns().len();
    block.problem = swept_prob;
    block.pending_holds.push((adv.lvl_id, block_val.clone()));
    block.exact_holds.push((adv.lvl_id, block_val.clone()));
    if !same_cols {
        block.handoff = holds::WarmStartHandoff::new();
    }
    out_blocks.push(block);
}

fn effective_remaining_budget(
    ctx: &BlockSolveContext<'_>,
    agg_metrics: &metrics::SearchMetrics,
) -> Option<u64> {
    let total_raw = agg_metrics.total_raw();
    let spent_in_level = total_raw.saturating_sub(ctx.level_start_raw);
    let global_rem = ctx
        .global_cfg
        .control
        .work
        .work_limit
        .map(|limit| limit.saturating_sub(total_raw));
    let level_rem = ctx
        .level_cfg
        .control
        .work
        .work_limit
        .map(|limit| limit.saturating_sub(spent_in_level));

    match (global_rem, level_rem) {
        (Some(g), Some(l)) => Some(g.min(l)),
        (Some(g), None) => Some(g),
        (None, Some(l)) => Some(l),
        (None, None) => None,
    }
}

fn solve_one_block<'a, 'b>(
    ctx: &BlockSolveContext<'_>,
    block: &mut ActiveBlock,
    total_blocks: usize,
    agg_metrics: &metrics::SearchMetrics,
    forward_obs: Option<&'a mut (dyn solve::ProgressObserver + 'b)>,
) -> Result<BlockOutcome, solve::LexError> {
    let parent_idx = block.parent_idx;
    let mut comp_cfg = *ctx.level_cfg;
    comp_cfg.control.work.work_limit = effective_remaining_budget(ctx, agg_metrics);

    let exact_held_limits = block.exact_holds.clone();
    let held_limits: Vec<hold::Hold> = exact_held_limits
        .iter()
        .map(|(lvl, lim)| hold::Hold::new(*lvl, holds::rational_to_core_value_ceil_pub(lim)))
        .collect();

    let held_problem_with_tie = if block.pending_holds.is_empty() && block.face_fixings.is_empty() {
        block.problem.clone()
    } else if ctx.can_elide_and_sweep {
        let mut prep_clk = clock::WorkClock::new(
            clock::WorkerId::MAIN,
            comp_cfg.control.work.family_weights(),
        );
        match holds::apply_exact_holds_and_face_fixings(
            &block.problem,
            &block.pending_holds,
            &block.face_fixings,
            &mut prep_clk,
        ) {
            Ok(p) => p,
            Err(holds::HoldError::Infeasible) => return Ok(BlockOutcome::Infeasible),
            Err(err) => return Err(err.into()),
        }
    } else {
        match holds::apply_exact_holds_to_problem(&block.problem, &exact_held_limits) {
            Ok(p) => p,
            Err(holds::HoldError::Infeasible) => return Ok(BlockOutcome::Infeasible),
            Err(err) => return Err(err.into()),
        }
    };
    let held_problem = if held_problem_with_tie.tie().entries().is_empty() {
        Arc::new(held_problem_with_tie.clone())
    } else {
        Arc::new(tie_passes::strip_tie_order(&held_problem_with_tie)?)
    };

    let mut parent_comp_raw: Option<(&Arc<raw::RawModel>, &Arc<scale::Rescale>)> = None;
    if block.local_to_parent.is_none()
        && let Some(parent_comp) = ctx.components.get(parent_idx)
        && let (Some(rm), Some(rs)) = (&parent_comp.raw_model, &parent_comp.rescale)
    {
        parent_comp_raw = Some((rm, rs));
    }

    let (warm_basis, warm_cross) = block.handoff.for_level(ctx.hold_table, ctx.lvl_id);
    let (carried_inc, eval_delta) = if ctx.lvl_idx == 0 {
        (block.incumbent.clone(), None)
    } else if let Some(prev_inc) = block.incumbent.as_ref() {
        let eval_prob = if ctx.is_last {
            &held_problem_with_tie
        } else {
            &held_problem
        };
        let mut tmp_comp = holds::ComponentInput::new(Arc::new(block.problem.clone()));
        if let Some((rm, rs)) = parent_comp_raw {
            tmp_comp = tmp_comp.with_raw(Arc::clone(rm), Arc::clone(rs));
        }
        reevaluate_incumbent_for_level(
            ReevalEnv {
                comp: &tmp_comp,
                held_problem: eval_prob,
                lvl_id: ctx.lvl_id,
                held_limits: &held_limits,
                exact_held_limits: &exact_held_limits,
                cfg: &comp_cfg,
                cancel: ctx.opts.runtime.cancel.as_ref(),
            },
            prev_inc,
        )
    } else {
        (None, None)
    };

    if let Some((mut trivial_res, tie_settled)) = try_solve_trivial_block(&TrivialBlockEnv {
        ctx,
        comp_cfg: &comp_cfg,
        held_problem_with_tie: &held_problem_with_tie,
        held_problem: &held_problem,
        held_limits: &held_limits,
        exact_held_limits: &exact_held_limits,
        parent_comp_raw,
        carried_inc: carried_inc.as_ref(),
    }) {
        if let Some(delta) = eval_delta
            && delta.raw_units() > 0
        {
            let mut d = metrics::MetricsDelta::new(clock::WorkerId::MAIN);
            d.work.clock_delta = Some(delta);
            trivial_res.metrics.merge_delta(d);
        }
        if let Some(ref mut inc) = trivial_res.witnesses.incumbent {
            update_block_incumbent(
                block,
                inc,
                &held_problem_with_tie,
                &exact_held_limits,
                ctx.lvl_id,
                false,
            );
        }
        let b_val = ctx.hold_table.level_entry_validity(ctx.lvl_id);
        block.handoff.capture(None, b_val, None);
        return Ok(BlockOutcome::Solved(Box::new(SolvedBlock {
            parent_idx,
            res: trivial_res,
            tie_settled,
        })));
    }

    let eval_raw = eval_delta.as_ref().map_or(0, clock::ClockDelta::raw_units);
    let spec_cfg_arc = if eval_raw > 0
        && let Some(limit) = comp_cfg.control.work.work_limit
    {
        let mut adjusted = comp_cfg;
        adjusted.control.work.work_limit = Some(limit.saturating_sub(eval_raw));
        Arc::new(adjusted)
    } else {
        Arc::new(comp_cfg)
    };

    let mut spec = solve::LevelSpec::from_request(
        &solve::SolveRequest::new(Arc::clone(&held_problem), ctx.lvl_id)
            .with_held(held_limits)
            .with_exact_held(exact_held_limits.clone())
            .with_warm_start(warm_basis, warm_cross),
        spec_cfg_arc,
        ctx.base_execution.clone(),
        ctx.solve_id,
    )
    .with_hold_table(ctx.hold_table.clone())
    .with_holds_lowered(solve::HoldLowering::Lowered)
    .with_initial_incumbent(carried_inc.clone());
    if let Some((rm, rs)) = parent_comp_raw {
        spec.raw.raw_model = Some(Arc::clone(rm));
        spec.raw.rescale = Some(Arc::clone(rs));
    }

    let prior_work = agg_metrics.total_raw().saturating_add(eval_raw);
    let runtime_obs = if total_blocks == 1 { forward_obs } else { None };
    let mut res = ctx.coordinator_drv.solve_level(
        spec,
        solve::LevelRuntime::new(ctx.opts.runtime.cancel.as_ref())
            .with_prior_work(prior_work)
            .with_observer(runtime_obs),
    )?;
    if let Some(delta) = eval_delta
        && delta.raw_units() > 0
    {
        let mut d = metrics::MetricsDelta::new(clock::WorkerId::MAIN);
        d.work.clock_delta = Some(delta);
        res.metrics.merge_delta(d);
    }

    if res.verdict == solve::LevelVerdict::Infeasible
        && let Some(inc) = &res.witnesses.incumbent
        && check::check_problem(
            &held_problem,
            &inc.candidate.values,
            check::CheckMode::Integral,
        )
        .is_ok()
    {
        res.verdict = solve::LevelVerdict::Feasible;
    }
    if matches!(
        res.verdict,
        solve::LevelVerdict::Unbounded | solve::LevelVerdict::InfeasibleOrUnbounded
    ) {
        if let Some(ref ray) = res.witnesses.ray
            && ray.check(&held_problem, ctx.lvl_id, &[], &[]).is_err()
        {
            res.witnesses.ray = None;
        }
        if res.verdict == solve::LevelVerdict::InfeasibleOrUnbounded {
            let rem_budget = comp_cfg
                .control
                .work
                .work_limit
                .map(|lim| lim.saturating_sub(res.metrics.total_raw()));
            let (is_feas_opt, twin_delta) = twin_check_lp_feasible(
                &held_problem,
                &comp_cfg,
                rem_budget,
                ctx.opts.runtime.cancel.as_ref(),
            )?;
            let twin_raw = twin_delta.raw_units();
            let mut d = metrics::MetricsDelta::new(clock::WorkerId::MAIN);
            d.record_phase(metrics::Phase::RootLp, twin_raw);
            d.work.node_lp_raw = twin_raw;
            d.work.clock_delta = Some(twin_delta);
            res.metrics.merge_delta(d);
            if let Some(is_feas) = is_feas_opt {
                if !is_feas {
                    res.verdict = solve::LevelVerdict::Infeasible;
                    res.witnesses.ray = None;
                } else if res.witnesses.ray.is_some() && res.witnesses.incumbent.is_some() {
                    res.verdict = solve::LevelVerdict::Unbounded;
                }
            }
        }
    }

    if let Some(ref mut inc) = res.witnesses.incumbent {
        update_block_incumbent(
            block,
            inc,
            &held_problem,
            &exact_held_limits,
            ctx.lvl_id,
            false,
        );
    } else if let Some(ref carried) = carried_inc
        && incumbent_satisfies_holds(&held_problem, &carried.candidate.values, &exact_held_limits)
        && res.verdict != solve::LevelVerdict::Infeasible
        && res.verdict == solve::LevelVerdict::Unknown
    {
        res.witnesses.incumbent = Some(carried.clone());
        block.incumbent = Some(carried.clone());
        res.verdict = solve::LevelVerdict::Feasible;
    }

    let b_val = ctx.hold_table.level_entry_validity(ctx.lvl_id);
    block.handoff.capture(
        res.witnesses.warm_start.basis.clone(),
        b_val,
        res.witnesses.warm_start.crossover,
    );

    Ok(BlockOutcome::Solved(Box::new(SolvedBlock {
        parent_idx,
        res,
        tie_settled: false,
    })))
}

fn update_block_incumbent(
    block: &mut ActiveBlock,
    inc: &mut state::IncumbentState,
    held_problem: &problem::MipProblem,
    exact_held_limits: &[(level::Id, number::Rational)],
    lvl_id: level::Id,
    force_replace: bool,
) {
    let wrapped = state::IncumbentState::from_accepted(&block.problem, inc.candidate.clone());
    *inc = wrapped.clone();
    let keep_prev = !force_replace
        && block.incumbent.as_ref().is_some_and(|prev| {
            prev.candidate.level_values.get(lvl_id.slot()) == Some(&wrapped.candidate.active_value)
                && is_prev_better_at_tied_active(prev, &wrapped, lvl_id)
                && incumbent_satisfies_holds(
                    held_problem,
                    &prev.candidate.values,
                    exact_held_limits,
                )
        });
    if keep_prev {
        if let Some(prev) = block.incumbent.as_ref() {
            let mut updated = prev.clone();
            if let Some(active) = updated.candidate.level_values.get(lvl_id.slot()).cloned() {
                updated.candidate.active_value = active;
            }
            *inc = updated.clone();
            block.incumbent = Some(updated);
        }
    } else {
        block.incumbent = Some(wrapped);
    }
}

struct TrivialBlockEnv<'a> {
    ctx: &'a BlockSolveContext<'a>,
    comp_cfg: &'a config::EngineConfig,
    held_problem_with_tie: &'a problem::MipProblem,
    held_problem: &'a problem::MipProblem,
    held_limits: &'a [hold::Hold],
    exact_held_limits: &'a [(level::Id, number::Rational)],
    parent_comp_raw: Option<(&'a Arc<raw::RawModel>, &'a Arc<scale::Rescale>)>,
    carried_inc: Option<&'a state::IncumbentState>,
}

fn try_solve_trivial_block(env: &TrivialBlockEnv<'_>) -> Option<(solve::LevelResult, bool)> {
    let ctx = env.ctx;
    let comp_cfg = env.comp_cfg;
    let held_problem_with_tie = env.held_problem_with_tie;
    let held_problem = env.held_problem;
    let held_limits = env.held_limits;
    let exact_held_limits = env.exact_held_limits;
    let parent_comp_raw = env.parent_comp_raw;
    let carried_inc = env.carried_inc;
    if ctx.level_cfg.runtime.certified.is_on()
        || !ctx.level_cfg.relaxation.presolve.enabled.is_on()
        || !held_problem.families().is_empty()
        || held_limits.len() != exact_held_limits.len()
        || clock::CancelToken::any_cancelled(ctx.opts.runtime.cancel.as_ref())
    {
        return None;
    }

    let respect_tie = ctx.is_last && !held_problem_with_tie.tie().entries().is_empty();
    let solve_prob = if respect_tie {
        held_problem_with_tie
    } else {
        held_problem
    };
    let mut clk = clock::WorkClock::new(
        clock::WorkerId::MAIN,
        comp_cfg.control.work.family_weights(),
    );
    let verdict = component::solve_trivial(solve_prob, ctx.lvl_id, respect_tie, &mut clk);
    match verdict {
        component::TrivialVerdict::Infeasible => {
            let mut m = metrics::SearchMetrics::new(
                comp_cfg.control.work.family_weights(),
                comp_cfg.search.heur.pace.lp_floor.get(),
            );
            let mut d = metrics::MetricsDelta::new(clock::WorkerId::MAIN);
            d.work.clock_delta = Some(clk.take_delta());
            m.merge_delta(d);
            Some((
                solve::LevelResult::new(
                    solve::LevelVerdict::Infeasible,
                    solve::StopReason::Completed,
                    m,
                ),
                respect_tie,
            ))
        }
        component::TrivialVerdict::Unbounded { ray } => {
            if ray.check(held_problem, ctx.lvl_id, &[], &[]).is_err() {
                return None;
            }
            let mut m = metrics::SearchMetrics::new(
                comp_cfg.control.work.family_weights(),
                comp_cfg.search.heur.pace.lp_floor.get(),
            );
            let mut d = metrics::MetricsDelta::new(clock::WorkerId::MAIN);
            d.work.clock_delta = Some(clk.take_delta());
            m.merge_delta(d);
            let mut res = solve::LevelResult::new(
                solve::LevelVerdict::Unbounded,
                solve::StopReason::Completed,
                m,
            );
            res.witnesses.ray = Some(ray);
            res.witnesses.incumbent = carried_inc.cloned();
            Some((res, false))
        }
        component::TrivialVerdict::Optimal { point, objective } => {
            let post_id = postsolve::Postsolve::identity();
            let cancel_atomic = ctx
                .opts
                .runtime
                .cancel
                .as_ref()
                .map(clock::CancelToken::as_atomic);
            let mut eval_ctx = candidate::EvaluationContext::new(solve_prob, &post_id, ctx.lvl_id)
                .with_held(held_limits)
                .with_exact_held(exact_held_limits)
                .with_cancel(cancel_atomic);
            if let Some((rm, rs)) = parent_comp_raw {
                eval_ctx = eval_ctx.with_raw(rm, rs);
            }
            let evaluator = candidate::CandidateEvaluator::new();
            let candidate::EvaluationOutcome::Accepted { candidate: acc, .. } = evaluator.evaluate(
                &eval_ctx,
                candidate::CandidatePoint::OriginalIntegral(point),
                &mut clk,
            ) else {
                return None;
            };
            let inc_state = state::IncumbentState::from_accepted(solve_prob, acc);
            let obj_rat = number::Rational::from(objective);
            let mut m = metrics::SearchMetrics::new(
                comp_cfg.control.work.family_weights(),
                comp_cfg.search.heur.pace.lp_floor.get(),
            );
            let mut d = metrics::MetricsDelta::new(clock::WorkerId::MAIN);
            d.work.clock_delta = Some(clk.take_delta());
            m.merge_delta(d);
            m.set_root_dual_bound(obj_rat.clone());
            m.update_bounds(Some(obj_rat.clone()), Some(obj_rat.clone()));
            let mut res = solve::LevelResult::new(
                solve::LevelVerdict::Optimal,
                solve::StopReason::Completed,
                m,
            );
            res.witnesses.incumbent = Some(inc_state);
            res.witnesses.dual_bound = Some(obj_rat);
            if !ctx.is_last && solve_prob.rows().iter().all(|(_, r)| r.terms().is_empty()) {
                res.witnesses.warm_start.optimal_face_fixings =
                    zero_row_face_fixings(solve_prob, ctx.lvl_id);
            }
            Some((res, respect_tie))
        }
        component::TrivialVerdict::NotEligible | _ => None,
    }
}

fn zero_row_face_fixings(
    problem: &problem::MipProblem,
    active_level: level::Id,
) -> Vec<(column::Id, domain::Side, i64)> {
    let Some(lvl) = problem.objectives().level(active_level) else {
        return Vec::new();
    };
    let Some(obj) = problem.objectives().objective(lvl.objective()) else {
        return Vec::new();
    };
    let mut coeffs = vec![0_i128; problem.columns().len()];
    for &(col_id, c) in obj.terms() {
        if let Some(slot) = coeffs.get_mut(col_id.slot()) {
            let Some(next) = slot.checked_add(i128::from(c)) else {
                return Vec::new();
            };
            *slot = next;
        }
    }
    let mut out = Vec::new();
    for (col_id, col_def) in problem.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let c = coeffs.get(col_id.slot()).copied().unwrap_or(0);
        if c > 0
            && let column::Side::Finite(lo) = col_def.lower()
            && col_def.upper().finite().is_none_or(|hi| hi > lo)
        {
            out.push((col_id, domain::Side::Upper, lo));
        } else if c < 0
            && let column::Side::Finite(hi) = col_def.upper()
            && col_def.lower().finite().is_none_or(|lo| lo < hi)
        {
            out.push((col_id, domain::Side::Lower, hi));
        }
    }

    out
}

fn project_earlier_holds_to_slices(
    parent_prob: &problem::MipProblem,
    parent_holds: &[(level::Id, number::Rational)],
    slices: &[component::ComponentSlice],
    fixed_values: &[(column::Id, i64)],
    current_lvl_idx: usize,
) -> Option<Vec<Vec<(level::Id, number::Rational)>>> {
    let mut per_slice: Vec<Vec<(level::Id, number::Rational)>> = vec![Vec::new(); slices.len()];
    let mut col_owner: Vec<Option<usize>> = vec![None; parent_prob.columns().len()];
    let mut fixed_map: Vec<Option<i64>> = vec![None; parent_prob.columns().len()];
    for &(c, v) in fixed_values {
        if let Some(slot) = fixed_map.get_mut(c.slot()) {
            *slot = Some(v);
        }
    }
    for (s_idx, slice) in slices.iter().enumerate() {
        for &orig_c in &slice.orig_cols {
            if let Some(slot) = col_owner.get_mut(orig_c.slot()) {
                *slot = Some(s_idx);
            }
        }
    }

    for (h_lvl, h_lim) in parent_holds {
        if h_lvl.slot() >= current_lvl_idx {
            continue;
        }
        let orig_lvl = parent_prob.objectives().level(*h_lvl)?;
        let orig_obj = parent_prob.objectives().objective(orig_lvl.objective())?;
        let mut fixed_contrib = 0_i128;
        let mut slice_has_terms = vec![false; slices.len()];
        for &(col_id, coeff) in orig_obj.terms() {
            if coeff == 0 {
                continue;
            }
            if let Some(v) = fixed_map.get(col_id.slot()).copied().flatten() {
                let term = i128::from(coeff).checked_mul(i128::from(v))?;
                fixed_contrib = fixed_contrib.checked_add(term)?;
            } else if let Some(owner) = col_owner.get(col_id.slot()).copied().flatten()
                && let Some(flag) = slice_has_terms.get_mut(owner)
            {
                *flag = true;
            }
        }
        let owner_count = slice_has_terms.iter().filter(|&&f| f).count();
        match owner_count {
            0 => {
                if let Some(dst0) = per_slice.first_mut() {
                    dst0.push((*h_lvl, h_lim.clone()));
                }
                for dst in per_slice.iter_mut().skip(1) {
                    dst.push((*h_lvl, number::Rational::zero()));
                }
            }
            1 => {
                let owner_idx = slice_has_terms.iter().position(|&f| f)?;
                let fixed_off_rat =
                    number::Rational::from(orig_lvl.offset().checked_add(fixed_contrib)?);
                for (s_idx, dst) in per_slice.iter_mut().enumerate() {
                    let lim = if s_idx == owner_idx && owner_idx == 0 {
                        h_lim.clone()
                    } else if s_idx == owner_idx {
                        h_lim.clone() - &fixed_off_rat
                    } else if s_idx == 0 {
                        fixed_off_rat.clone()
                    } else {
                        number::Rational::zero()
                    };
                    dst.push((*h_lvl, lim));
                }
            }
            _ => {
                let mut total_mx: i128 = 0;
                for (s_idx, slice) in slices.iter().enumerate() {
                    let sl_lvl = slice.problem.objectives().level(*h_lvl)?;
                    let sl_obj = slice.problem.objectives().objective(sl_lvl.objective())?;
                    let mut mx = sl_lvl.offset();
                    for &(col_id, coeff) in sl_obj.terms() {
                        if coeff == 0 {
                            continue;
                        }
                        let col = slice.problem.columns().get(col_id)?;
                        let ep = if coeff > 0 {
                            col.upper().finite()?
                        } else {
                            col.lower().finite()?
                        };
                        let term = i128::from(coeff).checked_mul(i128::from(ep))?;
                        mx = mx.checked_add(term)?;
                    }
                    total_mx = total_mx.checked_add(mx)?;
                    if let Some(dst) = per_slice.get_mut(s_idx) {
                        dst.push((*h_lvl, number::Rational::from(mx)));
                    }
                }
                if &number::Rational::from(total_mx) > h_lim {
                    return None;
                }
            }
        }
    }

    Some(per_slice)
}

fn eval_fixed_offsets(
    problem: &problem::MipProblem,
    fixed_values: &[(column::Id, i64)],
    num_levels: usize,
) -> Option<Vec<i128>> {
    let mut fixed_map: Vec<Option<i64>> = vec![None; problem.columns().len()];
    for &(col_id, v) in fixed_values {
        if let Some(slot) = fixed_map.get_mut(col_id.slot()) {
            *slot = Some(v);
        }
    }
    let mut out = Vec::with_capacity(num_levels);
    for l_slot in 0..num_levels {
        let l_id = level::Id::new(u32::try_from(l_slot).ok()?);
        let lvl = problem.objectives().level(l_id)?;
        let obj = problem.objectives().objective(lvl.objective())?;
        let mut total = lvl.offset();
        for &(col_id, coeff) in obj.terms() {
            if coeff == 0 {
                continue;
            }
            let v = fixed_map.get(col_id.slot()).copied().flatten()?;
            let term = i128::from(coeff).checked_mul(i128::from(v))?;
            total = total.checked_add(term)?;
        }
        out.push(total);
    }

    Some(out)
}

fn push_mapped_fixed(
    parent_fixed: &mut [Vec<(column::Id, i64)>],
    parent_idx: usize,
    local_to_parent: Option<&[column::Id]>,
    fixed_values: &[(column::Id, i64)],
) {
    let Some(dst) = parent_fixed.get_mut(parent_idx) else {
        return;
    };
    for &(local_c, val) in fixed_values {
        let orig_c = local_to_parent
            .and_then(|map| map.get(local_c.slot()).copied())
            .unwrap_or(local_c);
        dst.push((orig_c, val));
    }
}

fn compose_col_map(
    parent_map: Option<&[column::Id]>,
    slice_cols: &[column::Id],
) -> Vec<column::Id> {
    match parent_map {
        Some(pmap) => slice_cols
            .iter()
            .filter_map(|local| pmap.get(local.slot()).copied())
            .collect(),
        None => slice_cols.to_vec(),
    }
}

fn project_incumbent_to_problem(
    sub_problem: &problem::MipProblem,
    orig_cols: &[column::Id],
    parent_inc: &state::IncumbentState,
    clk: &mut clock::WorkClock,
) -> Option<state::IncumbentState> {
    let sub_vals: Vec<number::Rational> = orig_cols
        .iter()
        .map(|orig_c| parent_inc.candidate.values.get(orig_c.slot()).cloned())
        .collect::<Option<Vec<_>>>()?;
    let active_lvl = sub_problem.objectives().levels().last()?.0;
    let id_post = postsolve::Postsolve::identity();
    let eval_ctx = candidate::EvaluationContext::new(sub_problem, &id_post, active_lvl);
    let evaluator = candidate::CandidateEvaluator::new();
    match evaluator.evaluate(
        &eval_ctx,
        candidate::CandidatePoint::OriginalRational(sub_vals),
        clk,
    ) {
        candidate::EvaluationOutcome::Accepted { candidate: acc, .. } => {
            Some(state::IncumbentState::from_accepted(sub_problem, acc))
        }
        candidate::EvaluationOutcome::Rejected { .. } => None,
    }
}

fn build_single_block_hold_table(
    num_levels: usize,
    exact_holds: &[(level::Id, number::Rational)],
    caller_ht: &holds::HoldTable,
) -> holds::HoldTable {
    let mut ht = holds::HoldTable::new(num_levels, 1);
    for (h_lvl, lim) in exact_holds {
        let slot = h_lvl.slot();
        let Some(rec) = caller_ht.get(slot) else {
            continue;
        };
        let rule_opt = match rec.kind {
            holds::HoldKind::Exact => Some(level::Rule::Exact),
            holds::HoldKind::Relative => Some(level::Rule::Absolute { amount: 0 }),
            holds::HoldKind::Drop | holds::HoldKind::None => None,
        };
        if let Some(rule) = rule_opt {
            let _ = ht.install_hold(
                slot,
                rule,
                holds::LevelStatus::Optimal,
                holds::Combination::Sum,
                &[(Some(lim.clone()), holds::Participation::Taking)],
                None,
            );
        }
    }

    ht
}

fn parents_all_have_incumbents(num_parents: usize, blocks: &[ActiveBlock]) -> bool {
    let mut ok = vec![true; num_parents];
    for block in blocks {
        if block.incumbent.is_none()
            && let Some(slot) = ok.get_mut(block.parent_idx)
        {
            *slot = false;
        }
    }

    ok.into_iter().all(|v| v)
}

struct ParentReadings {
    readings: Vec<(Option<number::Rational>, holds::Participation)>,
    duals: Vec<Option<number::Rational>>,
    root_duals: Vec<Option<number::Rational>>,
}

fn aggregate_parent_readings(
    ws: &SolverWorkspace,
    components: &[holds::ComponentInput],
    block_results: &[(usize, solve::LevelResult)],
    lvl_idx: usize,
) -> ParentReadings {
    let num_parents = components.len();
    let mut sum_obj: Vec<Option<number::Rational>> = (0..num_parents)
        .map(|p| {
            ws.settled_offsets
                .get(p)
                .and_then(|o| o.get(lvl_idx))
                .copied()
                .map(number::Rational::from)
        })
        .collect();
    let mut sum_dual: Vec<Option<number::Rational>> = sum_obj.clone();
    let mut sum_root_dual: Vec<Option<number::Rational>> = sum_obj.clone();
    let mut block_idx = 0_usize;

    for block in &ws.blocks {
        let p = block.parent_idx;
        let matching = block_results.get(block_idx).filter(|(bp, _)| *bp == p);
        let (val_opt, dual_opt, root_dual_opt) = if let Some((_, res)) = matching {
            block_idx = block_idx.saturating_add(1);
            let v = res
                .witnesses
                .incumbent
                .as_ref()
                .map(|i| i.candidate.active_value.clone())
                .or_else(|| {
                    block
                        .incumbent
                        .as_ref()
                        .and_then(|i| i.candidate.level_values.get(lvl_idx).cloned())
                });
            (
                v,
                res.witnesses.dual_bound.clone(),
                res.metrics.root_dual_bound().cloned(),
            )
        } else {
            let v = block
                .incumbent
                .as_ref()
                .and_then(|i| i.candidate.level_values.get(lvl_idx).cloned());
            (v, None, None)
        };

        if let Some(dst) = sum_obj.get_mut(p) {
            *dst = match (dst.take(), val_opt) {
                (Some(a), Some(b)) => Some(a + b),
                _ => None,
            };
        }
        if let Some(dst) = sum_dual.get_mut(p) {
            *dst = match (dst.take(), dual_opt) {
                (Some(a), Some(b)) => Some(a + b),
                _ => None,
            };
        }
        if let Some(dst) = sum_root_dual.get_mut(p) {
            *dst = match (dst.take(), root_dual_opt) {
                (Some(a), Some(b)) => Some(a + b),
                _ => None,
            };
        }
    }

    let readings = sum_obj
        .into_iter()
        .enumerate()
        .map(|(p, val)| {
            let part = components
                .get(p)
                .map_or(holds::Participation::Taking, |c| c.participation);
            (val, part)
        })
        .collect();

    ParentReadings {
        readings,
        duals: sum_dual,
        root_duals: sum_root_dual,
    }
}

fn combine_opt_rationals(
    combine: holds::Combination,
    values: &[Option<number::Rational>],
) -> Option<number::Rational> {
    if values.is_empty() {
        return None;
    }
    match combine {
        holds::Combination::Sum => {
            let mut sum = number::Rational::zero();
            for v_opt in values {
                let b = v_opt.as_ref()?;
                sum = sum + b;
            }
            Some(sum)
        }
        holds::Combination::Max => values.iter().filter_map(Option::as_ref).max().cloned(),
    }
}

fn reassemble_all_parent_incumbents(
    components: &[holds::ComponentInput],
    ws: &SolverWorkspace,
    cfg: &config::EngineConfig,
    cancel: Option<&clock::CancelToken>,
    agg_metrics: &mut metrics::SearchMetrics,
) -> Vec<Option<state::IncumbentState>> {
    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, cfg.control.work.family_weights());
    let mut out = Vec::with_capacity(components.len());
    for (p_idx, comp) in components.iter().enumerate() {
        let inc = reassemble_parent_incumbent(p_idx, comp, ws, cancel, &mut clk);
        out.push(inc);
    }
    let delta = clk.take_delta();
    if delta.raw_units() > 0 {
        let mut d = metrics::MetricsDelta::new(clock::WorkerId::MAIN);
        d.work.clock_delta = Some(delta);
        agg_metrics.merge_delta(d);
    }

    out
}

fn reassemble_parent_incumbent(
    p_idx: usize,
    comp: &holds::ComponentInput,
    ws: &SolverWorkspace,
    cancel: Option<&clock::CancelToken>,
    clk: &mut clock::WorkClock,
) -> Option<state::IncumbentState> {
    let parent_blocks: Vec<&ActiveBlock> =
        ws.blocks.iter().filter(|b| b.parent_idx == p_idx).collect();
    if parent_blocks.len() == 1
        && let Some(only) = parent_blocks.first()
        && only.local_to_parent.is_none()
        && ws.parent_fixed.get(p_idx).is_none_or(Vec::is_empty)
    {
        return only.incumbent.clone();
    }

    let n_cols = comp.problem.columns().len();
    let mut full_vals = vec![number::Rational::zero(); n_cols];
    let mut assigned = vec![false; n_cols];

    if let Some(fixed) = ws.parent_fixed.get(p_idx) {
        for &(col_id, val) in fixed {
            if let (Some(v_slot), Some(a_slot)) = (
                full_vals.get_mut(col_id.slot()),
                assigned.get_mut(col_id.slot()),
            ) {
                *v_slot = number::Rational::from(val);
                *a_slot = true;
            }
        }
    }

    for block in parent_blocks {
        let inc = block.incumbent.as_ref()?;
        match &block.local_to_parent {
            Some(map) => {
                for (local_slot, &orig_c) in map.iter().enumerate() {
                    let val = inc.candidate.values.get(local_slot)?.clone();
                    if let (Some(v_slot), Some(a_slot)) = (
                        full_vals.get_mut(orig_c.slot()),
                        assigned.get_mut(orig_c.slot()),
                    ) {
                        *v_slot = val;
                        *a_slot = true;
                    }
                }
            }
            None => {
                for (slot, val) in inc.candidate.values.iter().enumerate() {
                    if let (Some(v_slot), Some(a_slot)) =
                        (full_vals.get_mut(slot), assigned.get_mut(slot))
                    {
                        *v_slot = val.clone();
                        *a_slot = true;
                    }
                }
            }
        }
    }

    if !assigned.into_iter().all(|a| a) {
        return None;
    }

    let last_lvl_id = comp.problem.objectives().levels().last()?.0;
    let id_post = postsolve::Postsolve::identity();
    let cancel_atomic = cancel.map(clock::CancelToken::as_atomic);
    let mut eval_ctx = candidate::EvaluationContext::new(&comp.problem, &id_post, last_lvl_id)
        .with_cancel(cancel_atomic);
    if let (Some(rm), Some(rs)) = (&comp.raw_model, &comp.rescale) {
        eval_ctx = eval_ctx.with_raw(rm, rs);
    }
    let evaluator = candidate::CandidateEvaluator::new();
    match evaluator.evaluate(
        &eval_ctx,
        candidate::CandidatePoint::OriginalRational(full_vals),
        clk,
    ) {
        candidate::EvaluationOutcome::Accepted { candidate: acc, .. } => {
            Some(state::IncumbentState::from_accepted(&comp.problem, acc))
        }
        candidate::EvaluationOutcome::Rejected { .. } => None,
    }
}

fn lift_ray_to_parent(
    parent_problem: &problem::MipProblem,
    lvl_id: level::Id,
    local_to_parent: Option<&[column::Id]>,
    ray: certificate::Ray,
) -> Option<certificate::Ray> {
    let lifted = match local_to_parent {
        Some(map) => {
            let mut entries: Vec<(column::Id, i128)> = ray
                .entries()
                .iter()
                .filter_map(|&(local_c, step)| {
                    map.get(local_c.slot()).copied().map(|oc| (oc, step))
                })
                .collect();
            entries.sort_by_key(|&(c, _)| c);
            certificate::Ray::new(entries)
        }
        None => ray,
    };
    lifted
        .check(parent_problem, lvl_id, &[], &[])
        .ok()
        .map(|()| lifted)
}

fn merge_clock_delta(metrics: &mut metrics::SearchMetrics, delta: clock::ClockDelta) {
    if delta.raw_units() > 0 {
        let mut d = metrics::MetricsDelta::new(clock::WorkerId::MAIN);
        d.work.clock_delta = Some(delta);
        metrics.merge_delta(d);
    }
}

fn combine_incumbent_values(
    combine: holds::Combination,
    readings: &[(Option<number::Rational>, holds::Participation)],
) -> Option<number::Rational> {
    match combine {
        holds::Combination::Sum => {
            let mut sum = number::Rational::zero();
            for (v_opt, _) in readings {
                let v = v_opt.as_ref()?;
                sum = sum + v;
            }
            Some(sum)
        }
        holds::Combination::Max => {
            let has_taking = readings
                .iter()
                .any(|(_, p)| *p == holds::Participation::Taking);
            if has_taking {
                let vals: Option<Vec<&number::Rational>> = readings
                    .iter()
                    .filter(|(_, p)| *p == holds::Participation::Taking)
                    .map(|(v, _)| v.as_ref())
                    .collect();
                vals.and_then(|vs| vs.into_iter().max().cloned())
            } else {
                let vals: Option<Vec<&number::Rational>> =
                    readings.iter().map(|(v, _)| v.as_ref()).collect();
                vals.and_then(|vs| vs.into_iter().max().cloned())
            }
        }
    }
}

pub(crate) fn metrics_to_delta(m: &metrics::SearchMetrics) -> metrics::MetricsDelta {
    let mut d = metrics::MetricsDelta::new(clock::WorkerId::MAIN);
    for phase in metrics::Phase::ALL {
        d.record_phase(phase, m.phase_raw(phase));
    }
    d.work.node_lp_raw = m.node_lp_raw();
    d.work.heur_lp_raw = m.heur_lp_raw();
    d.tree.processed = m.nodes_processed();
    d.tree.pruned = m.nodes_pruned();
    d.tree.branched = m.nodes_branched();
    d.tree.events.strong_probes = m.strong_probes();
    d.cuts.generated = m.cuts_generated();
    d.cuts.applied = m.cuts_applied();
    d.cuts.conflicts_learned = m.conflicts_learned();
    d.tree.events.incumbents_found = m.incumbents_found();
    d.work.clock_delta = Some(clock::ClockDelta::new(
        clock::WorkerId::MAIN,
        *m.global_clock().stats(),
        m.total_raw(),
    ));

    d
}

fn twin_check_lp_feasible(
    problem: &problem::MipProblem,
    cfg: &config::EngineConfig,
    remaining_budget: Option<u64>,
    cancel: Option<&clock::CancelToken>,
) -> Result<(Option<bool>, clock::ClockDelta), solve::LexError> {
    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, cfg.control.work.family_weights());
    if remaining_budget == Some(0) {
        return Ok((None, clk.take_delta()));
    }
    let mut builder = lp_solver::LpBuilder::new();
    let mut vars = Vec::with_capacity(problem.columns().len());
    for (_, col_def) in problem.columns().iter() {
        let lo = match col_def.lower() {
            column::Side::Finite(v) => domain::Endpoint::Finite(v),
            column::Side::Free => domain::Endpoint::Free,
        };
        let hi = match col_def.upper() {
            column::Side::Finite(v) => domain::Endpoint::Finite(v),
            column::Side::Free => domain::Endpoint::Free,
        };
        vars.push(builder.add_var(lo, hi)?);
    }
    for (_, row_def) in problem.rows().iter() {
        let terms: Vec<(lp_solver::Var, i64)> = row_def
            .terms()
            .iter()
            .filter(|&&(_, c)| c != 0)
            .filter_map(|&(c, coeff)| vars.get(c.slot()).copied().map(|v| (v, coeff)))
            .collect();
        let range = row_def.domain_range();
        if terms.is_empty() {
            if !range.contains(0) {
                return Ok((Some(false), clk.take_delta()));
            }
            continue;
        }
        builder.add_row(terms, range)?;
    }
    builder.set_objective(raw::RawSense::Minimize, Vec::new())?;
    let mut lp = match builder.build_with_options(cfg.relaxation.lp.to_lp_options()) {
        Ok(lp) => lp,
        Err(lp_solver::LpError::UnreachableRow | lp_solver::LpError::CrossedRange) => {
            return Ok((Some(false), clk.take_delta()));
        }
        Err(err) => return Err(err.into()),
    };
    let cancel_atomic = cancel.map(clock::CancelToken::as_atomic);
    let mut limit_frame = clk.push_frame(remaining_budget.unwrap_or(u64::MAX / 2));
    let mut pivots_rem = cfg
        .relaxation
        .lp
        .pivots
        .max_node_pivots
        .get()
        .saturating_mul(2)
        .max(1);
    const TWIN_CHECK_CHUNK_PIVOTS: u32 = 256;
    let out = loop {
        let step_pivots = pivots_rem.clamp(1, TWIN_CHECK_CHUNK_PIVOTS);
        let step_out = lp.solve_with_cancel(step_pivots, limit_frame.clock_mut(), cancel_atomic)?;
        pivots_rem = pivots_rem.saturating_sub(step_pivots);
        if step_out.verdict() != lp_solver::LpVerdict::PivotLimit
            || pivots_rem == 0
            || limit_frame.is_expired()
            || clock::CancelToken::any_cancelled(cancel)
        {
            break step_out;
        }
    };
    let _ = limit_frame.finish();
    let verdict = match out.verdict() {
        lp_solver::LpVerdict::Optimal => Some(true),
        lp_solver::LpVerdict::Infeasible => Some(false),
        _ => None,
    };

    Ok((verdict, clk.take_delta()))
}

struct ReevalEnv<'a> {
    comp: &'a holds::ComponentInput,
    held_problem: &'a problem::MipProblem,
    lvl_id: level::Id,
    held_limits: &'a [hold::Hold],
    exact_held_limits: &'a [(level::Id, number::Rational)],
    cfg: &'a config::EngineConfig,
    cancel: Option<&'a clock::CancelToken>,
}

fn reevaluate_incumbent_for_level(
    env: ReevalEnv<'_>,
    prev_inc: &state::IncumbentState,
) -> (Option<state::IncumbentState>, Option<clock::ClockDelta>) {
    let mut clk =
        clock::WorkClock::new(clock::WorkerId::MAIN, env.cfg.control.work.family_weights());
    let cancel_atomic = env.cancel.map(clock::CancelToken::as_atomic);
    let id_postsolve = postsolve::Postsolve::identity();
    let mut eval_ctx =
        candidate::EvaluationContext::new(env.held_problem, &id_postsolve, env.lvl_id)
            .with_held(env.held_limits)
            .with_exact_held(env.exact_held_limits)
            .with_cancel(cancel_atomic);
    if let (Some(rm), Some(rs)) = (&env.comp.raw_model, &env.comp.rescale) {
        eval_ctx = eval_ctx.with_raw(rm, rs);
    }

    let evaluator = candidate::CandidateEvaluator::new();
    let inc = match evaluator.evaluate(
        &eval_ctx,
        candidate::CandidatePoint::OriginalRational(prev_inc.candidate.values.clone()),
        &mut clk,
    ) {
        candidate::EvaluationOutcome::Accepted { candidate: acc, .. } => {
            Some(state::IncumbentState::from_accepted(env.held_problem, acc))
        }
        candidate::EvaluationOutcome::Rejected { .. } => None,
    };

    (inc, Some(clk.take_delta()))
}

fn is_prev_better_at_tied_active(
    prev: &state::IncumbentState,
    wrapped: &state::IncumbentState,
    active_level: level::Id,
) -> bool {
    let slot = active_level.slot();
    let tail_start = slot.saturating_add(1);
    let tail_prev = prev.candidate.level_values.get(tail_start..).unwrap_or(&[]);
    let tail_wrap = wrapped
        .candidate
        .level_values
        .get(tail_start..)
        .unwrap_or(&[]);
    let head_prev = prev
        .candidate
        .level_values
        .get(..slot.min(prev.candidate.level_values.len()))
        .unwrap_or(&[]);
    let head_wrap = wrapped
        .candidate
        .level_values
        .get(..slot.min(wrapped.candidate.level_values.len()))
        .unwrap_or(&[]);

    tail_prev
        .cmp(tail_wrap)
        .then_with(|| wrapped.exact_tie.cmp(&prev.exact_tie))
        .then_with(|| head_prev.cmp(head_wrap))
        == Ordering::Less
}

fn incumbent_satisfies_holds(
    held_problem: &problem::MipProblem,
    values: &[number::Rational],
    exact_held_limits: &[(level::Id, number::Rational)],
) -> bool {
    let Ok(level_values) = check::check_problem(held_problem, values, check::CheckMode::Integral)
    else {
        return false;
    };

    exact_held_limits
        .iter()
        .all(|(lvl, limit)| level_values.get(lvl.slot()).is_some_and(|val| val <= limit))
}
