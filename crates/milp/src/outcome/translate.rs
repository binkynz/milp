//! Translation of `milp-search` outcomes, progress events, rays, and VIPR proofs into
//! strongly typed [`crate::outcome`] types.

mod cert;
#[cfg(test)]
mod tests;

#[cfg(feature = "vipr")]
use milp_cert as mip_cert;
use milp_core::{clock, problem, proof, scale};
use milp_exact::number;
use milp_model::kernel::metrics as mip_metrics;
use milp_search as mip_search;

use crate::{certificate, exact, model, outcome};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TimeoutState {
    NotFired,
    Fired,
}

#[cfg(feature = "mps")]
pub(crate) fn trivial_infeasible(level: model::LevelId) -> outcome::Outcome {
    outcome::Outcome::Infeasible(outcome::Infeasible {
        level: Some(level),
        ray: None,
        levels: vec![outcome::LevelOutcome {
            level,
            status: outcome::LevelStatus::Infeasible,
            objective: None,
            dual_bound: None,
            hold: outcome::LevelHold::None,
            nodes: 0,
            work_units: 0,
        }],
        stats: outcome::Stats::default(),
        certificate: None,
    })
}

pub(crate) fn map_search_error(err: mip_search::SearchError) -> outcome::SolveError {
    match err {
        mip_search::SearchError::InvalidPolicy { error } => outcome::SolveError::InvalidOptions {
            detail: error.to_string(),
        },
        mip_search::SearchError::Exec { source } => {
            outcome::SolveError::Execution(crate::exec::ExecError::from_core(source))
        }
        mip_search::SearchError::Model { detail } => outcome::SolveError::InvalidOptions { detail },
        #[cfg(feature = "vipr")]
        mip_search::SearchError::Vipr {
            error: mip_cert::ViprError::NonIdentityScaling,
        } => outcome::SolveError::UnsupportedForCertification {
            reason: "certified VIPR proofs require unscaled integer coordinates, coefficients, and Minimize senses",
        },
        mip_search::SearchError::Invariant { detail } => {
            outcome::SolveError::Invariant(outcome::InvariantError::from_core(detail))
        }
        other => outcome::SolveError::InvalidOptions {
            detail: other.to_string(),
        },
    }
}

pub(crate) fn translate_event(
    event: &mip_search::SearchEvent,
    rescale: Option<&scale::Rescale>,
    senses: &[model::Sense],
    level_to_objective: &[usize],
) -> Result<Option<outcome::ProgressEvent>, outcome::SolveError> {
    match event {
        mip_search::SearchEvent::StageEntered { stage, level } => {
            Ok(Some(outcome::ProgressEvent::StageEntered {
                stage: map_stage(*stage),
                level: model::LevelId::from_slot(level.get()),
            }))
        }
        mip_search::SearchEvent::IncumbentAccepted {
            level,
            objective,
            cumulative_sub_ticks,
            ..
        } => {
            let slot = level.slot();
            Ok(Some(outcome::ProgressEvent::IncumbentAccepted {
                level: model::LevelId::from_slot(level.get()),
                objective: unscale_objective(objective, slot, senses, rescale, level_to_objective)?,
                work_units: clock::DetClock::sub_ticks_to_work_units(*cumulative_sub_ticks),
            }))
        }
        mip_search::SearchEvent::DualBoundImproved {
            level,
            bound,
            cumulative_sub_ticks,
        } => Ok(Some(outcome::ProgressEvent::DualBoundImproved {
            level: model::LevelId::from_slot(level.get()),
            dual_bound: unscale_objective(
                bound,
                level.slot(),
                senses,
                rescale,
                level_to_objective,
            )?,
            work_units: clock::DetClock::sub_ticks_to_work_units(*cumulative_sub_ticks),
        })),
        mip_search::SearchEvent::EpochCommitted {
            level,
            epoch,
            nodes_explored,
            best_dual_bound,
            cumulative_sub_ticks,
            tree_progress,
        } => {
            let dual_bound = best_dual_bound
                .as_ref()
                .map(|b| unscale_objective(b, level.slot(), senses, rescale, level_to_objective))
                .transpose()?;
            Ok(Some(outcome::ProgressEvent::EpochCommitted {
                level: model::LevelId::from_slot(level.get()),
                epoch: *epoch,
                nodes_explored: *nodes_explored,
                dual_bound,
                work_units: clock::DetClock::sub_ticks_to_work_units(*cumulative_sub_ticks),
                tree_progress_ppm: tree_progress.ppm(),
                tree_remaining_work_units: tree_progress
                    .remaining_work_sub_ticks()
                    .map(clock::DetClock::sub_ticks_to_work_units),
            }))
        }
        mip_search::SearchEvent::LexLevelSettled { outcome: lvl } => {
            Ok(Some(outcome::ProgressEvent::LevelSettled {
                outcome: translate_level_outcome(lvl, senses, rescale, level_to_objective)?,
            }))
        }
        _ => Ok(None),
    }
}

struct TranslatedOutcomeParts {
    levels: Vec<outcome::LevelOutcome>,
    stats: outcome::Stats,
    certificate: Option<certificate::Certificate>,
    stop_reason: outcome::StopReason,
    solution: Option<outcome::Solution>,
    incumbent_objs: Option<Vec<exact::Rational>>,
}

pub(crate) fn translate_outcome(
    built: &model::BuiltModel,
    raw_outcome: &mip_search::SolveOutcome,
    timeout: TimeoutState,
    cert_cap_bytes: Option<u64>,
) -> Result<outcome::Outcome, outcome::SolveError> {
    let prob = built.core_problem();
    let rescale = prob.rescale();
    let senses = built.senses();
    let level_to_objective: Vec<usize> = prob
        .objectives()
        .levels()
        .map(|(_, lvl)| lvl.objective().slot())
        .collect();

    let stats = translate_stats(raw_outcome);
    let levels: Vec<outcome::LevelOutcome> = raw_outcome
        .levels
        .iter()
        .map(|lvl| translate_level_outcome(lvl, senses, rescale, &level_to_objective))
        .collect::<Result<Vec<_>, _>>()?;
    let certificate = cert::build_certificate(raw_outcome, built.num_levels(), cert_cap_bytes);
    let stop_reason = map_stop_reason(&raw_outcome.status, timeout);
    let (solution, incumbent_objs) = translate_incumbent(
        raw_outcome.incumbent.as_ref(),
        built.num_vars(),
        senses,
        rescale,
        &level_to_objective,
    )?;

    assemble_outcome(
        raw_outcome,
        prob,
        TranslatedOutcomeParts {
            levels,
            stats,
            certificate,
            stop_reason,
            solution,
            incumbent_objs,
        },
    )
}

fn translate_incumbent(
    incumbent: Option<&mip_search::IncumbentRecord>,
    num_vars: usize,
    senses: &[model::Sense],
    rescale: Option<&scale::Rescale>,
    level_to_objective: &[usize],
) -> Result<(Option<outcome::Solution>, Option<Vec<exact::Rational>>), outcome::SolveError> {
    let Some(inc) = incumbent else {
        return Ok((None, None));
    };
    let solution = unscale_solution(&inc.point.values, num_vars, rescale)?;
    let objectives = inc
        .rank_objectives
        .iter()
        .enumerate()
        .map(|(idx, val)| unscale_objective(val, idx, senses, rescale, level_to_objective))
        .collect::<Result<Vec<_>, _>>()?;

    Ok((Some(solution), Some(objectives)))
}

fn assemble_outcome(
    raw_outcome: &mip_search::SolveOutcome,
    prob: &problem::Problem,
    parts: TranslatedOutcomeParts,
) -> Result<outcome::Outcome, outcome::SolveError> {
    let TranslatedOutcomeParts {
        levels,
        stats,
        certificate,
        stop_reason,
        solution,
        incumbent_objs,
    } = parts;
    let first_dual = || levels.first().and_then(|l| l.dual_bound.clone());
    let ray_ref = raw_outcome.witnesses.infeasibility_ray.as_ref();

    match raw_outcome.status {
        mip_search::SolveStatus::Optimal => {
            let sol = solution.ok_or_else(|| outcome::SolveError::InvalidOptions {
                detail: String::from("optimal solve returned no primal incumbent"),
            })?;
            Ok(outcome::Outcome::Optimal(outcome::Optimal {
                objectives: incumbent_objs.unwrap_or_default(),
                solution: sol,
                levels,
                stats,
                certificate,
            }))
        }
        mip_search::SolveStatus::Infeasible => {
            let level = levels
                .iter()
                .find(|l| l.status == outcome::LevelStatus::Infeasible)
                .map(|l| l.level);
            let ray = translate_ray(ray_ref, prob, level)?;
            Ok(outcome::Outcome::Infeasible(outcome::Infeasible {
                level,
                ray,
                levels,
                stats,
                certificate,
            }))
        }
        mip_search::SolveStatus::Unbounded => {
            let level = levels
                .iter()
                .find(|l| l.status == outcome::LevelStatus::Unbounded)
                .map(|l| l.level);
            let ray = translate_ray(ray_ref, prob, level)?;
            Ok(outcome::Outcome::Unbounded(outcome::Unbounded {
                level,
                ray,
                base_solution: solution,
                levels,
                stats,
                certificate,
            }))
        }
        mip_search::SolveStatus::FeasibleStopped { .. } => {
            let dual_bound = first_dual();
            if let Some(sol) = solution {
                Ok(outcome::Outcome::Feasible(outcome::Feasible {
                    reason: stop_reason,
                    objectives: incumbent_objs.unwrap_or_default(),
                    dual_bound,
                    solution: sol,
                    levels,
                    stats,
                    certificate,
                }))
            } else {
                Ok(outcome::Outcome::Unknown(outcome::Unknown {
                    reason: stop_reason,
                    dual_bound,
                    ray: None,
                    levels,
                    stats,
                    certificate,
                }))
            }
        }
        mip_search::SolveStatus::InfeasibleOrUnbounded => {
            let level = levels.last().map(|l| l.level);
            let ray = translate_ray(ray_ref, prob, level)?;
            Ok(outcome::Outcome::Unknown(outcome::Unknown {
                reason: outcome::StopReason::InfeasibleOrUnbounded,
                dual_bound: first_dual(),
                ray,
                levels,
                stats,
                certificate,
            }))
        }
        mip_search::SolveStatus::UnsettledStopped { .. } | _ => {
            Ok(outcome::Outcome::Unknown(outcome::Unknown {
                reason: stop_reason,
                dual_bound: first_dual(),
                ray: None,
                levels,
                stats,
                certificate,
            }))
        }
    }
}

fn translate_level_outcome(
    raw: &mip_search::LevelOutcome,
    senses: &[model::Sense],
    rescale: Option<&scale::Rescale>,
    level_to_objective: &[usize],
) -> Result<outcome::LevelOutcome, outcome::SolveError> {
    let slot = raw.level.slot();
    let status = match raw.status {
        mip_search::SolveStatus::Optimal => outcome::LevelStatus::Optimal,
        mip_search::SolveStatus::Infeasible => outcome::LevelStatus::Infeasible,
        mip_search::SolveStatus::Unbounded => outcome::LevelStatus::Unbounded,
        mip_search::SolveStatus::FeasibleStopped { .. } => outcome::LevelStatus::Feasible,
        mip_search::SolveStatus::InfeasibleOrUnbounded
        | mip_search::SolveStatus::UnsettledStopped { .. }
        | _ => outcome::LevelStatus::Unknown,
    };
    let objective = raw
        .best_incumbent
        .as_ref()
        .map(|val| unscale_objective(val, slot, senses, rescale, level_to_objective))
        .transpose()?;
    let dual_bound = raw
        .best_dual_bound
        .as_ref()
        .map(|val| unscale_objective(val, slot, senses, rescale, level_to_objective))
        .transpose()?;
    let hold = match &raw.hold_state {
        mip_search::HoldState::None => outcome::LevelHold::None,
        mip_search::HoldState::Enforced { bound, .. } => outcome::LevelHold::Enforced(
            unscale_objective(bound, slot, senses, rescale, level_to_objective)?,
        ),
        mip_search::HoldState::DroppedUnsettled { .. } | _ => outcome::LevelHold::DroppedUnsettled,
    };

    Ok(outcome::LevelOutcome {
        level: model::LevelId::from_slot(raw.level.get()),
        status,
        objective,
        dual_bound,
        hold,
        nodes: raw.nodes_explored,
        work_units: clock::DetClock::sub_ticks_to_work_units(raw.work_spent_sub_ticks),
    })
}

fn translate_attribution(raw: mip_search::IncumbentAttribution) -> outcome::IncumbentAttribution {
    outcome::IncumbentAttribution {
        source: raw.source_label(),
        stage: raw.discovery.stage_label(),
        work_units: raw.work_units(),
        node: raw.found_at_node,
    }
}

fn unscale_objective(
    val: &number::Rational,
    level_index: usize,
    senses: &[model::Sense],
    rescale: Option<&scale::Rescale>,
    level_to_objective: &[usize],
) -> Result<exact::Rational, outcome::SolveError> {
    if let Some(rs) = rescale {
        let &obj_index = level_to_objective.get(level_index).ok_or_else(|| {
            outcome::SolveError::InvalidOptions {
                detail: format!(
                    "objective level {level_index} missing from rescale mapping (levels = {})",
                    level_to_objective.len()
                ),
            }
        })?;
        let unscaled = rs.unscale_objective(obj_index, val).map_err(|err| {
            outcome::SolveError::InvalidOptions {
                detail: format!(
                    "failed to unscale objective {obj_index} at level {level_index}: {err}"
                ),
            }
        })?;
        return Ok(exact::Rational::from_number(unscaled));
    }
    let &sense = senses
        .get(level_index)
        .ok_or_else(|| outcome::SolveError::InvalidOptions {
            detail: format!(
                "objective level {level_index} missing from senses (levels = {})",
                senses.len()
            ),
        })?;
    Ok(match sense {
        model::Sense::Minimize => exact::Rational::from_number(val.clone()),
        model::Sense::Maximize => exact::Rational::from_number(val.negated()),
    })
}

fn unscale_solution(
    scaled: &[number::Rational],
    num_vars: usize,
    rescale: Option<&scale::Rescale>,
) -> Result<outcome::Solution, outcome::SolveError> {
    let raw_vals = match rescale {
        Some(rs) => rs
            .unscale_primal(scaled)
            .map_err(|_| outcome::SolveError::InvalidOptions {
                detail: String::from("solution column count incompatible with model rescaling"),
            })?,
        None => scaled.iter().take(num_vars).cloned().collect(),
    };
    let pub_vals = raw_vals
        .into_iter()
        .take(num_vars)
        .map(exact::Rational::from_number)
        .collect();

    Ok(outcome::Solution::new(pub_vals))
}

fn translate_ray(
    core_ray: Option<&proof::Ray>,
    prob: &problem::Problem,
    level: Option<model::LevelId>,
) -> Result<Option<outcome::Ray>, outcome::SolveError> {
    let Some(raw_ray) = core_ray else {
        return Ok(None);
    };
    let lvl = level.unwrap_or_else(|| model::LevelId::from_slot(0));
    let num_cols = prob.columns().len();

    let entries: Vec<(model::Var, i128)> = match prob.rescale() {
        Some(rs) => {
            let mut dense = vec![number::Rational::from(0_i128); num_cols];
            let mut seen = vec![false; num_cols];
            for &(col, step) in raw_ray.entries() {
                let col_idx = col.slot();
                let seen_flag =
                    seen.get_mut(col_idx)
                        .ok_or_else(|| outcome::SolveError::InvalidOptions {
                            detail: format!(
                                "ray column index {col_idx} out of range (columns = {num_cols})"
                            ),
                        })?;
                if *seen_flag {
                    return Err(outcome::SolveError::InvalidOptions {
                        detail: format!("ray contains duplicate column index {col_idx}"),
                    });
                }
                *seen_flag = true;
                let slot =
                    dense
                        .get_mut(col_idx)
                        .ok_or_else(|| outcome::SolveError::InvalidOptions {
                            detail: format!(
                                "ray column index {col_idx} out of range (columns = {num_cols})"
                            ),
                        })?;
                *slot = number::Rational::from(step);
            }
            let integral = match rs.unscale_integral_ray(&dense) {
                Ok(vals) => vals,
                Err(scale::ScaleError::Unrepresentable { .. }) => return Ok(None),
                Err(err) => {
                    return Err(outcome::SolveError::InvalidOptions {
                        detail: format!("failed to unscale integral ray: {err}"),
                    });
                }
            };
            let mut out = Vec::new();
            for (idx, step) in integral.into_iter().enumerate() {
                if step == 0 {
                    continue;
                }
                let slot = u32::try_from(idx).map_err(|_| outcome::SolveError::InvalidOptions {
                    detail: format!("ray variable index {idx} exceeds u32::MAX"),
                })?;
                out.push((model::Var::from_slot(slot), step));
            }
            out
        }
        None => {
            let mut out = Vec::new();
            for &(col, step) in raw_ray.entries() {
                let col_idx = col.slot();
                if col_idx >= num_cols {
                    return Err(outcome::SolveError::InvalidOptions {
                        detail: format!(
                            "ray column index {col_idx} out of range (columns = {num_cols})"
                        ),
                    });
                }
                if step != 0 {
                    out.push((model::Var::from_column(col), step));
                }
            }
            out
        }
    };

    if entries.is_empty() {
        return Ok(None);
    }

    Ok(Some(outcome::Ray::new(lvl, entries)))
}

fn translate_stats(out: &mip_search::SolveOutcome) -> outcome::Stats {
    let trail = out.incumbent_trail();
    let tree = out.metrics.tree_progress();
    let phase_wu = |p: mip_metrics::Phase| {
        clock::DetClock::sub_ticks_to_work_units(out.metrics.phase_sub_ticks(p))
    };

    outcome::Stats {
        nodes: out.metrics.nodes_processed(),
        lp_solves: out.metrics.lp_solves(),
        simplex_pivots: out.metrics.simplex_pivots(),
        cuts_applied: out.metrics.cuts_applied(),
        clauses_learned: out.metrics.clauses_learned(),
        tightenings: out.metrics.tightenings(),
        restarts: out.metrics.restarts(),
        work_units: clock::DetClock::sub_ticks_to_work_units(out.metrics.total_phase_sub_ticks()),
        phases: outcome::PhaseWork {
            root: outcome::RootPhaseWork {
                presolve: phase_wu(mip_metrics::Phase::Presolve),
                root_lp: phase_wu(mip_metrics::Phase::RootLp),
                root_cuts: phase_wu(mip_metrics::Phase::RootCuts),
                root_heuristics: phase_wu(mip_metrics::Phase::RootHeuristics),
            },
            tree: outcome::TreePhaseWork {
                node_lp: phase_wu(mip_metrics::Phase::NodeLp),
                strong_branching: phase_wu(mip_metrics::Phase::StrongBranching),
                tree_cuts: phase_wu(mip_metrics::Phase::TreeCuts),
                propagation_conflict: phase_wu(mip_metrics::Phase::PropagationConflict),
                tree_heuristics: phase_wu(mip_metrics::Phase::TreeHeuristics),
                sub_mip: phase_wu(mip_metrics::Phase::SubMip),
                restart_lex_handoff: phase_wu(mip_metrics::Phase::RestartLexHandoff),
                node_overhead: phase_wu(mip_metrics::Phase::NodeOverhead),
            },
            lp: outcome::LpWorkBreakdown {
                heur_lp_work_units: clock::DetClock::sub_ticks_to_work_units(
                    out.metrics.heur_lp_sub_ticks(),
                ),
                node_lp_work_units: clock::DetClock::sub_ticks_to_work_units(
                    out.metrics.node_lp_sub_ticks(),
                ),
            },
        },
        tree: outcome::TreeProgress {
            ppm: tree.ppm(),
            remaining_work_units: tree
                .remaining_work_sub_ticks()
                .map(clock::DetClock::sub_ticks_to_work_units),
        },
        incumbents: outcome::IncumbentSummary {
            first: trail.first.map(translate_attribution),
            final_incumbent: trail.last.map(translate_attribution),
        },
    }
}

fn map_stop_reason(status: &mip_search::SolveStatus, timeout: TimeoutState) -> outcome::StopReason {
    match status {
        mip_search::SolveStatus::Optimal
        | mip_search::SolveStatus::Infeasible
        | mip_search::SolveStatus::Unbounded => outcome::StopReason::Completed,
        mip_search::SolveStatus::InfeasibleOrUnbounded => {
            outcome::StopReason::InfeasibleOrUnbounded
        }
        mip_search::SolveStatus::FeasibleStopped { reason }
        | mip_search::SolveStatus::UnsettledStopped { reason } => match reason {
            clock::StopReason::Completed => outcome::StopReason::Completed,
            clock::StopReason::WorkLimit => outcome::StopReason::WorkLimit,
            clock::StopReason::TimeLimit => outcome::StopReason::TimeLimit,
            clock::StopReason::MemoryLimit => outcome::StopReason::MemoryLimit,
            clock::StopReason::Cancelled if timeout == TimeoutState::Fired => {
                outcome::StopReason::TimeLimit
            }
            clock::StopReason::Cancelled => outcome::StopReason::Cancelled,
            clock::StopReason::Fault | _ => outcome::StopReason::Aborted,
        },
        _ => outcome::StopReason::Aborted,
    }
}

fn map_stage(stage: mip_search::DriverStage) -> outcome::DriverStage {
    match stage {
        mip_search::DriverStage::Presolve => outcome::DriverStage::Presolve,
        mip_search::DriverStage::BeforeLpGate => outcome::DriverStage::BeforeLpGate,
        mip_search::DriverStage::ParRoot => outcome::DriverStage::ParRoot,
        mip_search::DriverStage::EpochTreeSearch => outcome::DriverStage::EpochTreeSearch,
        mip_search::DriverStage::Polish => outcome::DriverStage::Polish,
        mip_search::DriverStage::LexHoldTransition | _ => outcome::DriverStage::LexHoldTransition,
    }
}
