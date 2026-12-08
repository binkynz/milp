//! Multi-level lexicographic scheduling, hold tightening, and component outcome aggregation.

use std::cmp::Ordering;
use std::sync::Arc;

use milp_core::model::{column, level, problem};
use milp_core::space::hold;
use milp_core::{check, clock, domain, exec, raw};
use milp_exact::number;
use milp_lp::solver as lp_solver;
use milp_presolve::postsolve;

use crate::config;
use crate::metrics;
use crate::node::{candidate, state};
use crate::solve::{self, holds, tie_passes};
#[cfg(feature = "vipr")]
use crate::vipr;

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

    let mut hold_table = holds::HoldTable::new(level_defs.len(), components.len());
    let mut handoffs = vec![holds::WarmStartHandoff::new(); components.len()];
    let mut comp_incumbents: Vec<Option<state::IncumbentState>> = vec![None; components.len()];
    if components.len() == 1
        && let Some(ref init_inc) = opts.runtime.initial_incumbent
        && let Some(slot) = comp_incumbents.first_mut()
    {
        *slot = Some(init_inc.clone());
    }
    let mut level_records = Vec::with_capacity(level_defs.len());
    let mut dual_bounds = Vec::with_capacity(level_defs.len());
    let mut agg_metrics = metrics::SearchMetrics::new(
        cfg.control.work.family_weights(),
        cfg.search.heur.pace.lp_floor.get(),
    );
    let mut level0_root_dual: Option<number::Rational> = None;

    #[cfg(feature = "vipr")]
    let mut last_vipr_proof: Option<Vec<u8>> = None;

    let coordinator_drv = solve::EpochCoordinator::new();
    let mut final_verdict = solve::LevelVerdict::Optimal;
    let mut final_stop = solve::StopReason::Completed;
    let mut final_ray: Option<solve::RayWitness> = None;
    let mut any_unsettled = false;
    let mut first_unsettled_stop: Option<solve::StopReason> = None;
    let mut last_level_face_fixings: Vec<Vec<(column::Id, domain::Side, i64)>> =
        vec![Vec::new(); components.len()];

    for (lvl_idx, &(lvl_id, lvl_def)) in level_defs.iter().enumerate() {
        let is_last = lvl_idx + 1 == level_defs.len();
        let level_override = opts.level_overrides.get(&lvl_id);
        let level_work_limit = level_override.and_then(holds::LevelOptions::work_limit);
        let mut level_cfg = level_override.map_or(*cfg, |ov| ov.apply_to(cfg));
        let remaining_global = cfg
            .control
            .work
            .work_limit
            .map(|global_limit| global_limit.saturating_sub(agg_metrics.total_raw()));
        if remaining_global == Some(0) {
            final_stop = first_unsettled_stop.unwrap_or(solve::StopReason::WorkLimit);
            final_verdict = if comp_incumbents.iter().all(Option::is_some) {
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
        let level_cfg_arc = Arc::new(level_cfg);
        let combine = opts
            .level_combinations
            .get(&lvl_id)
            .copied()
            .unwrap_or(holds::Combination::Sum);

        if let Some(obs) = observer.as_deref_mut() {
            obs.on_event(&solve::ProgressEvent::LevelStarted { level: lvl_id });
        }

        let mut comp_results = Vec::with_capacity(components.len());
        let mut readings = Vec::with_capacity(components.len());
        let mut any_infeasible = false;
        let mut any_unbounded = false;
        let mut any_inf_or_unb = false;
        let mut level_stop = solve::StopReason::Completed;
        let mut all_optimal = true;
        #[cfg(feature = "vipr")]
        let mut level_vipr_proof: Option<Vec<u8>> = None;
        #[cfg(feature = "vipr")]
        let mut level_vipr_status = vipr::ViprStatus::NotRequested;

        for (c_idx, comp) in components.iter().enumerate() {
            let mut comp_cfg = level_cfg;
            if let Some(global_limit) = cfg.control.work.work_limit {
                let comp_rem = global_limit.saturating_sub(agg_metrics.total_raw());
                if comp_rem == 0 {
                    level_stop = solve::StopReason::WorkLimit;
                    all_optimal = false;
                    break;
                }
                comp_cfg.control.work.work_limit =
                    Some(level_work_limit.map_or(comp_rem, |l| l.min(comp_rem)));
            }
            let comp_cfg_arc = if components.len() == 1 {
                Arc::clone(&level_cfg_arc)
            } else {
                Arc::new(comp_cfg)
            };

            let held_limits = hold_table.active_holds_for_component(c_idx, lvl_idx);
            let exact_held_limits = hold_table.active_exact_holds_for_component(c_idx, lvl_idx);
            let held_problem_with_tie =
                match holds::apply_exact_holds_to_problem(&comp.problem, &exact_held_limits) {
                    Ok(p) => p,
                    Err(holds::HoldError::Infeasible) => {
                        any_infeasible = true;
                        break;
                    }
                    Err(err) => return Err(err.into()),
                };
            let held_problem = if held_problem_with_tie.tie().entries().is_empty() {
                Arc::new(held_problem_with_tie)
            } else {
                Arc::new(tie_passes::strip_tie_order(&held_problem_with_tie)?)
            };

            let (warm_basis, warm_cross) = handoffs
                .get(c_idx)
                .map_or((None, None), |h| h.for_level(&hold_table, lvl_id));

            let (carried_inc, eval_delta) = if lvl_idx == 0 {
                let init = if components.len() == 1 {
                    opts.runtime.initial_incumbent.clone()
                } else {
                    None
                };
                (init, None)
            } else if let Some(prev_inc) = comp_incumbents.get(c_idx).and_then(Option::as_ref) {
                reevaluate_incumbent_for_level(
                    ReevalEnv {
                        comp,
                        held_problem: &held_problem,
                        lvl_id,
                        held_limits: &held_limits,
                        exact_held_limits: &exact_held_limits,
                        cfg: &comp_cfg,
                        cancel: opts.runtime.cancel.as_ref(),
                    },
                    prev_inc,
                )
            } else {
                (None, None)
            };
            let carried_ok = carried_inc.is_some();
            let eval_raw = eval_delta.as_ref().map_or(0, clock::ClockDelta::raw_units);
            let spec_cfg_arc = if eval_raw > 0
                && let Some(limit) = comp_cfg.control.work.work_limit
            {
                let mut adjusted = comp_cfg;
                adjusted.control.work.work_limit = Some(limit.saturating_sub(eval_raw));
                Arc::new(adjusted)
            } else {
                Arc::clone(&comp_cfg_arc)
            };

            let mut spec = solve::LevelSpec::from_request(
                &solve::SolveRequest::new(Arc::clone(&held_problem), lvl_id)
                    .with_held(held_limits)
                    .with_exact_held(exact_held_limits.clone())
                    .with_warm_start(warm_basis, warm_cross),
                spec_cfg_arc,
                base_execution.clone(),
                solve_id,
            )
            .with_hold_table(hold_table.clone())
            .with_holds_lowered(solve::HoldLowering::Lowered)
            .with_initial_incumbent(carried_inc);
            if let Some(rm) = &comp.raw_model {
                spec.raw.raw_model = Some(Arc::clone(rm));
            }
            if let Some(rs) = &comp.rescale {
                spec.raw.rescale = Some(Arc::clone(rs));
            }

            let prior_work = agg_metrics.total_raw().saturating_add(eval_raw);
            let runtime_obs = if components.len() == 1 {
                observer.as_deref_mut()
            } else {
                None
            };
            let mut res = coordinator_drv.solve_level(
                spec,
                solve::LevelRuntime::new(opts.runtime.cancel.as_ref())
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
                    && ray.check(&held_problem, lvl_id, &[], &[]).is_err()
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
                        opts.runtime.cancel.as_ref(),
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

            #[cfg(feature = "vipr")]
            {
                if components.len() == 1 {
                    level_vipr_status = res.vipr_status;
                }
                if let Some(bytes) = res.vipr_proof.take() {
                    if components.len() == 1 {
                        level_vipr_proof = Some(bytes.clone());
                    }
                    last_vipr_proof = Some(bytes);
                }
            }

            if let Some(ref mut inc) = res.witnesses.incumbent {
                let wrapped =
                    state::IncumbentState::from_accepted(&comp.problem, inc.candidate.clone());
                *inc = wrapped.clone();
                if let Some(dst) = comp_incumbents.get_mut(c_idx) {
                    let keep_prev = dst.as_ref().is_some_and(|prev| {
                        prev.candidate.level_values.get(lvl_id.slot())
                            == Some(&wrapped.candidate.active_value)
                            && is_prev_better_at_tied_active(prev, &wrapped, lvl_id)
                            && incumbent_satisfies_holds(
                                &held_problem,
                                &prev.candidate.values,
                                &exact_held_limits,
                            )
                    });
                    if keep_prev {
                        if let Some(prev) = dst.as_ref() {
                            *inc = prev.clone();
                        }
                    } else {
                        *dst = Some(wrapped);
                    }
                }
            } else if carried_ok
                && let Some(prev_inc) = comp_incumbents.get(c_idx).and_then(|o| o.as_ref())
                && incumbent_satisfies_holds(
                    &held_problem,
                    &prev_inc.candidate.values,
                    &exact_held_limits,
                )
                && res.verdict != solve::LevelVerdict::Infeasible
                && res.verdict == solve::LevelVerdict::Unknown
            {
                res.witnesses.incumbent = Some(prev_inc.clone());
                res.verdict = solve::LevelVerdict::Feasible;
            }
            if is_last
                && res.verdict == solve::LevelVerdict::Optimal
                && let Some(slot) = last_level_face_fixings.get_mut(c_idx)
            {
                *slot = std::mem::take(&mut res.witnesses.warm_start.optimal_face_fixings);
            }

            if let Some(handoff) = handoffs.get_mut(c_idx) {
                let b_val = hold_table.level_entry_validity(lvl_id);
                handoff.capture(
                    res.witnesses.warm_start.basis.clone(),
                    b_val,
                    res.witnesses.warm_start.crossover,
                );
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
                    final_ray = res
                        .witnesses
                        .ray
                        .clone()
                        .map(|ray| solve::RayWitness { ray, level: lvl_id });
                }
                solve::LevelVerdict::InfeasibleOrUnbounded => {
                    all_optimal = false;
                    any_inf_or_unb = true;
                    final_ray = res
                        .witnesses
                        .ray
                        .clone()
                        .map(|ray| solve::RayWitness { ray, level: lvl_id });
                }
            }
            if res.stop_reason != solve::StopReason::Completed {
                level_stop = res.stop_reason;
            }

            let val_opt = res
                .witnesses
                .incumbent
                .as_ref()
                .map(|i| i.candidate.active_value.clone())
                .or_else(|| {
                    comp_incumbents
                        .get(c_idx)
                        .and_then(|o| o.as_ref())
                        .and_then(|i| i.candidate.level_values.get(lvl_id.slot()).cloned())
                });
            readings.push((val_opt, comp.participation));
            comp_results.push(res);
        }

        if lvl_idx == 0 {
            level0_root_dual = comp_results
                .first()
                .and_then(|r| r.metrics.root_dual_bound().cloned());
        }
        let level_dual = combine_dual_bounds(combine, &comp_results);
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

        let level_metrics = comp_results
            .first()
            .map_or_else(metrics::SearchMetrics::default, |r| r.metrics.clone());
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
            final_verdict = if comp_incumbents.iter().all(Option::is_some) {
                solve::LevelVerdict::Feasible
            } else {
                solve::LevelVerdict::Unknown
            };
            break;
        }
        if any_unsettled && is_last {
            final_verdict = if comp_incumbents.iter().all(Option::is_some) {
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
        for (c_idx, comp) in components.iter().enumerate() {
            if comp.problem.tie().entries().is_empty() {
                continue;
            }
            let face_fixings = last_level_face_fixings
                .get(c_idx)
                .map_or(&[][..], Vec::as_slice);
            let ctx = tie_passes::TiePassContext {
                comp_idx: c_idx,
                comp,
                level_defs: &level_defs,
                hold_table: &hold_table,
                last_level_face_fixings: face_fixings,
                cfg,
                opts,
                base_execution: &base_execution,
                solve_id,
            };
            let outcome =
                tie_passes::resolve_component_ties(&ctx, &mut comp_incumbents, &mut agg_metrics)?;
            if !outcome.settled {
                final_verdict = solve::LevelVerdict::Feasible;
                final_stop = outcome.stop_reason;
                break;
            }
        }
    }

    let single_incumbent = if components.len() == 1 {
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

fn combine_dual_bounds(
    combine: holds::Combination,
    results: &[solve::LevelResult],
) -> Option<number::Rational> {
    if results.is_empty() {
        return None;
    }
    match combine {
        holds::Combination::Sum => {
            let mut sum = number::Rational::zero();
            for r in results {
                let b = r.witnesses.dual_bound.as_ref()?;
                sum = sum + b;
            }
            Some(sum)
        }
        holds::Combination::Max => results
            .iter()
            .filter_map(|r| r.witnesses.dual_bound.as_ref())
            .max()
            .cloned(),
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
