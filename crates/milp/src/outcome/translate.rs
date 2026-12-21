//! Translation of `milp-search` outcomes, progress events, rays, and VIPR proofs into
//! strongly typed [`crate::outcome`] types.

mod cert;

#[cfg(feature = "vipr")]
use milp_cert as mip_cert;
use milp_core::{clock, problem, proof, scale};
use milp_exact::number;
use milp_model::kernel::metrics as mip_metrics;
use milp_search as mip_search;

use crate::{exact, model, outcome};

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
) -> Option<outcome::ProgressEvent> {
    match event {
        mip_search::SearchEvent::StageEntered { stage, level } => {
            Some(outcome::ProgressEvent::StageEntered {
                stage: map_stage(*stage),
                level: model::LevelId::from_slot(level.get()),
            })
        }
        mip_search::SearchEvent::IncumbentAccepted {
            level,
            objective,
            cumulative_sub_ticks,
            ..
        } => {
            let slot = level.slot();
            Some(outcome::ProgressEvent::IncumbentAccepted {
                level: model::LevelId::from_slot(level.get()),
                objective: unscale_objective(objective, slot, senses, rescale, level_to_objective),
                work_units: clock::DetClock::sub_ticks_to_work_units(*cumulative_sub_ticks),
            })
        }
        mip_search::SearchEvent::DualBoundImproved {
            level,
            bound,
            cumulative_sub_ticks,
        } => Some(outcome::ProgressEvent::DualBoundImproved {
            level: model::LevelId::from_slot(level.get()),
            dual_bound: unscale_objective(bound, level.slot(), senses, rescale, level_to_objective),
            work_units: clock::DetClock::sub_ticks_to_work_units(*cumulative_sub_ticks),
        }),
        mip_search::SearchEvent::EpochCommitted {
            level,
            epoch,
            nodes_explored,
            best_dual_bound,
            cumulative_sub_ticks,
            tree_progress,
        } => Some(outcome::ProgressEvent::EpochCommitted {
            level: model::LevelId::from_slot(level.get()),
            epoch: *epoch,
            nodes_explored: *nodes_explored,
            dual_bound: best_dual_bound
                .as_ref()
                .map(|b| unscale_objective(b, level.slot(), senses, rescale, level_to_objective)),
            work_units: clock::DetClock::sub_ticks_to_work_units(*cumulative_sub_ticks),
            tree_progress_ppm: tree_progress.ppm(),
            tree_remaining_work_units: tree_progress
                .remaining_work_sub_ticks()
                .map(clock::DetClock::sub_ticks_to_work_units),
        }),
        mip_search::SearchEvent::LexLevelSettled { outcome: lvl } => {
            Some(outcome::ProgressEvent::LevelSettled {
                outcome: translate_level_outcome(lvl, senses, rescale, level_to_objective),
            })
        }
        _ => None,
    }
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
    let num_vars = built.num_vars();

    let stats = translate_stats(raw_outcome);
    let levels: Vec<outcome::LevelOutcome> = raw_outcome
        .levels
        .iter()
        .map(|lvl| translate_level_outcome(lvl, senses, rescale, &level_to_objective))
        .collect();
    let certificate = cert::build_certificate(raw_outcome, built.num_levels(), cert_cap_bytes);

    let stop_reason = map_stop_reason(&raw_outcome.status, timeout);

    let solution = raw_outcome
        .incumbent
        .as_ref()
        .map(|inc| unscale_solution(&inc.point.values, num_vars, rescale))
        .transpose()?;
    let incumbent_objs = raw_outcome.incumbent.as_ref().map(|inc| {
        inc.rank_objectives
            .iter()
            .enumerate()
            .map(|(idx, val)| unscale_objective(val, idx, senses, rescale, &level_to_objective))
            .collect::<Vec<_>>()
    });

    match raw_outcome.status {
        mip_search::SolveStatus::Optimal => {
            let sol = solution.ok_or_else(|| outcome::SolveError::InvalidOptions {
                detail: String::from("optimal solve returned no primal incumbent"),
            })?;
            let objectives = incumbent_objs.unwrap_or_default();

            Ok(outcome::Outcome::Optimal(outcome::Optimal {
                objectives,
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
            let ray = translate_ray(
                raw_outcome.witnesses.infeasibility_ray.as_ref(),
                prob,
                level,
            );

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
            let ray = translate_ray(
                raw_outcome.witnesses.infeasibility_ray.as_ref(),
                prob,
                level,
            );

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
            if let Some(sol) = solution {
                let objectives = incumbent_objs.unwrap_or_default();
                let dual_bound = levels.first().and_then(|l| l.dual_bound.clone());

                Ok(outcome::Outcome::Feasible(outcome::Feasible {
                    reason: stop_reason,
                    objectives,
                    dual_bound,
                    solution: sol,
                    levels,
                    stats,
                    certificate,
                }))
            } else {
                let dual_bound = levels.first().and_then(|l| l.dual_bound.clone());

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
            let dual_bound = levels.first().and_then(|l| l.dual_bound.clone());
            let ray = translate_ray(
                raw_outcome.witnesses.infeasibility_ray.as_ref(),
                prob,
                level,
            );

            Ok(outcome::Outcome::Unknown(outcome::Unknown {
                reason: outcome::StopReason::InfeasibleOrUnbounded,
                dual_bound,
                ray,
                levels,
                stats,
                certificate,
            }))
        }
        mip_search::SolveStatus::UnsettledStopped { .. } => {
            let dual_bound = levels.first().and_then(|l| l.dual_bound.clone());

            Ok(outcome::Outcome::Unknown(outcome::Unknown {
                reason: stop_reason,
                dual_bound,
                ray: None,
                levels,
                stats,
                certificate,
            }))
        }
        _ => {
            let dual_bound = levels.first().and_then(|l| l.dual_bound.clone());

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
}

fn translate_level_outcome(
    raw: &mip_search::LevelOutcome,
    senses: &[model::Sense],
    rescale: Option<&scale::Rescale>,
    level_to_objective: &[usize],
) -> outcome::LevelOutcome {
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
        .map(|val| unscale_objective(val, slot, senses, rescale, level_to_objective));
    let dual_bound = raw
        .best_dual_bound
        .as_ref()
        .map(|val| unscale_objective(val, slot, senses, rescale, level_to_objective));
    let hold = match &raw.hold_state {
        mip_search::HoldState::None => outcome::LevelHold::None,
        mip_search::HoldState::Enforced { bound, .. } => outcome::LevelHold::Enforced(
            unscale_objective(bound, slot, senses, rescale, level_to_objective),
        ),
        mip_search::HoldState::DroppedUnsettled { .. } | _ => outcome::LevelHold::DroppedUnsettled,
    };

    outcome::LevelOutcome {
        level: model::LevelId::from_slot(raw.level.get()),
        status,
        objective,
        dual_bound,
        hold,
        nodes: raw.nodes_explored,
        work_units: clock::DetClock::sub_ticks_to_work_units(raw.work_spent_sub_ticks),
    }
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
) -> exact::Rational {
    if let Some(rs) = rescale
        && let Some(&obj_index) = level_to_objective.get(level_index)
        && let Ok(unscaled) = rs.unscale_objective(obj_index, val)
    {
        return exact::Rational::from_number(unscaled);
    }
    let sense = senses
        .get(level_index)
        .copied()
        .unwrap_or(model::Sense::Minimize);
    match sense {
        model::Sense::Minimize => exact::Rational::from_number(val.clone()),
        model::Sense::Maximize => exact::Rational::from_number(val.negated()),
    }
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
) -> Option<outcome::Ray> {
    let raw_ray = core_ray?;
    let lvl = level.unwrap_or_else(|| model::LevelId::from_slot(0));
    let num_cols = prob.columns().len();

    let entries: Vec<(model::Var, i128)> = match prob.rescale() {
        Some(rs) => {
            let mut dense = vec![number::Rational::from(0_i128); num_cols];
            for &(col, step) in raw_ray.entries() {
                if let Some(slot) = dense.get_mut(col.slot()) {
                    *slot = number::Rational::from(step);
                }
            }
            let integral = rs.unscale_integral_ray(&dense).ok()?;
            integral
                .into_iter()
                .enumerate()
                .filter_map(|(idx, step)| {
                    (step != 0)
                        .then(|| {
                            u32::try_from(idx)
                                .ok()
                                .map(|s| (model::Var::from_slot(s), step))
                        })
                        .flatten()
                })
                .collect()
        }
        None => raw_ray
            .entries()
            .iter()
            .filter(|(_, step)| *step != 0)
            .map(|&(col, step)| (model::Var::from_column(col), step))
            .collect(),
    };

    if entries.is_empty() {
        return None;
    }

    Some(outcome::Ray::new(lvl, entries))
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

#[cfg(test)]
mod objective_rescale_tests {
    use milp_core::problem::objective;
    use milp_core::{raw, scale};
    use milp_exact::number;
    use milp_search as mip_search;

    use crate::{exact, model, outcome};

    #[test]
    fn unscales_events_and_level_outcomes_by_objective_id_slot() {
        // Unused ObjectiveId(0): Minimize, sigma = 2, const = 10.
        // Active level 0 -> ObjectiveId(1): Maximize, sigma = 5, const = 100.
        let rescale = scale::Rescale::new(
            vec![number::Rational::one()],
            vec![
                scale::ObjectiveRescale::new(
                    raw::RawSense::Minimize,
                    number::Rational::from(2),
                    number::Rational::from(10),
                ),
                scale::ObjectiveRescale::new(
                    raw::RawSense::Maximize,
                    number::Rational::from(5),
                    number::Rational::from(100),
                ),
            ],
        );
        let senses = [model::Sense::Maximize, model::Sense::Minimize];
        let level_to_objective = [1_usize, 0_usize];
        let expected_o1 = exact::Rational::from_number(number::Rational::from(102));
        let expected_o0 = exact::Rational::from_number(number::Rational::from(15));

        let ev = mip_search::SearchEvent::DualBoundImproved {
            level: objective::LevelId::new(0),
            bound: number::Rational::from(-10),
            cumulative_sub_ticks: 0,
        };
        let translated =
            super::translate_event(&ev, Some(&rescale), &senses, &level_to_objective).unwrap();
        assert!(matches!(
            translated,
            outcome::ProgressEvent::DualBoundImproved { dual_bound, .. } if dual_bound == expected_o1
        ));

        let ev_second = mip_search::SearchEvent::DualBoundImproved {
            level: objective::LevelId::new(1),
            bound: number::Rational::from(10),
            cumulative_sub_ticks: 0,
        };
        let translated_second =
            super::translate_event(&ev_second, Some(&rescale), &senses, &level_to_objective)
                .unwrap();
        assert!(matches!(
            translated_second,
            outcome::ProgressEvent::DualBoundImproved { dual_bound, .. } if dual_bound == expected_o0
        ));

        // Direct check with unused ObjectiveId(0) (only level 0 -> ObjectiveId(1)).
        assert_eq!(
            super::unscale_objective(
                &number::Rational::from(-10),
                0,
                &[model::Sense::Maximize],
                Some(&rescale),
                &[1_usize],
            ),
            expected_o1
        );
    }
}
