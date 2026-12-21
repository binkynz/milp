//! Translation of `milp-search` outcomes, progress events, rays, and VIPR proofs into
//! strongly typed [`crate::outcome`] types.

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
    let certificate = build_certificate(raw_outcome, built.num_levels(), cert_cap_bytes);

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
            presolve: phase_wu(mip_metrics::Phase::Presolve),
            root_lp: phase_wu(mip_metrics::Phase::RootLp),
            root_cuts: phase_wu(mip_metrics::Phase::RootCuts),
            root_heuristics: phase_wu(mip_metrics::Phase::RootHeuristics),
            node_lp: phase_wu(mip_metrics::Phase::NodeLp),
            strong_branching: phase_wu(mip_metrics::Phase::StrongBranching),
            tree_cuts: phase_wu(mip_metrics::Phase::TreeCuts),
            propagation_conflict: phase_wu(mip_metrics::Phase::PropagationConflict),
            tree_heuristics: phase_wu(mip_metrics::Phase::TreeHeuristics),
            sub_mip: phase_wu(mip_metrics::Phase::SubMip),
            restart_lex_handoff: phase_wu(mip_metrics::Phase::RestartLexHandoff),
            node_overhead: phase_wu(mip_metrics::Phase::NodeOverhead),
            heur_lp_work_units: clock::DetClock::sub_ticks_to_work_units(
                out.metrics.heur_lp_sub_ticks(),
            ),
            node_lp_work_units: clock::DetClock::sub_ticks_to_work_units(
                out.metrics.node_lp_sub_ticks(),
            ),
        },
        tree_progress_ppm: tree.ppm(),
        tree_remaining_work_units: tree
            .remaining_work_sub_ticks()
            .map(clock::DetClock::sub_ticks_to_work_units),
        first_incumbent: trail.first.map(translate_attribution),
        final_incumbent: trail.last.map(translate_attribution),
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

fn build_certificate(
    raw: &mip_search::SolveOutcome,
    num_levels: usize,
    cap_bytes: Option<u64>,
) -> Option<certificate::Certificate> {
    let cap = cap_bytes?;

    #[cfg(feature = "vipr")]
    {
        Some(build_certificate_from_vipr_levels(
            &raw.witnesses.level_vipr_proofs,
            raw.witnesses.vipr_status,
            raw.witnesses.vipr_proof.as_ref(),
            num_levels,
            cap,
        ))
    }

    #[cfg(not(feature = "vipr"))]
    {
        let _ = (raw, cap);
        let level_data = (0..num_levels)
            .map(|_| certificate::CertifiedLevelData {
                status: Err(certificate::UncertifiedReason::FeatureDisabled),
            })
            .collect();

        Some(certificate::Certificate::new(level_data))
    }
}

#[cfg(feature = "vipr")]
fn build_certificate_from_vipr_levels(
    level_vipr_proofs: &[(
        problem::objective::LevelId,
        mip_search::ViprStatus,
        Option<mip_cert::EmittedProof>,
    )],
    fallback_status: mip_search::ViprStatus,
    fallback_proof: Option<&mip_cert::EmittedProof>,
    num_levels: usize,
    cap: u64,
) -> certificate::Certificate {
    let mut level_data = Vec::with_capacity(num_levels);
    for idx in 0..num_levels {
        let (lvl_status, emitted) =
            match level_vipr_proofs.iter().find(|(id, _, _)| id.slot() == idx) {
                Some((_, st, proof)) => (*st, proof.as_ref()),
                None if level_vipr_proofs.is_empty() && idx + 1 == num_levels => {
                    (fallback_status, fallback_proof)
                }
                None => (mip_search::ViprStatus::NotProven, None),
            };
        let level_bytes = emitted.map(|p| p.bytes.clone());
        let status = match lvl_status {
            mip_search::ViprStatus::Certified => {
                if let (Some(bytes), Some(proof)) = (&level_bytes, emitted) {
                    if !proof.proven {
                        Err(certificate::UncertifiedReason::NotProven)
                    } else if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > cap {
                        Err(certificate::UncertifiedReason::BudgetCapped)
                    } else {
                        Ok(())
                    }
                } else {
                    Err(certificate::UncertifiedReason::NotProven)
                }
            }
            mip_search::ViprStatus::BudgetCapped => {
                Err(certificate::UncertifiedReason::BudgetCapped)
            }
            mip_search::ViprStatus::NotProven => Err(certificate::UncertifiedReason::NotProven),
            mip_search::ViprStatus::NotRequested => {
                Err(certificate::UncertifiedReason::NotRequested)
            }
            _ => Err(certificate::UncertifiedReason::Internal),
        };
        level_data.push(certificate::CertifiedLevelData {
            status,
            vipr_bytes: level_bytes,
        });
    }

    certificate::Certificate::new(level_data, cap)
}

#[cfg(all(test, feature = "vipr"))]
mod tests {
    use milp_cert as mip_cert;
    use milp_core::domain;
    use milp_core::problem::{builder, objective};
    use milp_model::policy;
    use milp_search as mip_search;

    #[test]
    fn sparse_and_reordered_level_vipr_proofs_match_by_slot() {
        let mut b = builder::Builder::new();
        let x = b.add_binary().expect("x");
        let lvl0 = b
            .add_level(
                objective::Sense::Minimize,
                vec![(x, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("lvl0");
        let _ = b.add_linear_domain(
            vec![(x, 1)],
            domain::Range::AtLeast(1),
            milp_core::problem::constraint::Origin::Model(
                milp_core::problem::constraint::Tag::new(0),
            ),
        );
        let prob = b.build().expect("prob");
        let mut pol = policy::MipPolicy::default();
        pol.cert.mode = policy::CertifiedMode::Vipr;
        pol.kernel.conflict_clauses = policy::Switch::Off;
        let mut rec = mip_cert::ViprRecorder::new(&prob, lvl0, &pol, 1 << 20).expect("rec");
        let root_bounds = rec
            .node_bounds(mip_cert::root_node_id())
            .cloned()
            .expect("root bounds");
        let fallback = mip_cert::leaf::derive_exact_leaf_with_hint_into_dag(
            rec.dag_mut(),
            &prob,
            &root_bounds,
            lvl0,
            &pol.lp_bridge,
            None,
            &mut milp_core::clock::DetClock::new(
                milp_core::clock::WorkerId::MAIN,
                pol.execution.family_weights(),
            ),
        )
        .expect("leaf");
        let emitted = rec
            .finish_and_emit(
                Some(&[milp_exact::number::Rational::from(1)]),
                Some(&milp_exact::number::Rational::from(1)),
                Some(&fallback),
            )
            .expect("emit");
        assert!(emitted.proven);

        // Deliberately sparse and reordered: level 2 first, level 0 absent, level 1 BudgetCapped.
        let level_vipr_proofs = vec![
            (
                objective::LevelId::new(2),
                mip_search::ViprStatus::Certified,
                Some(emitted),
            ),
            (
                objective::LevelId::new(1),
                mip_search::ViprStatus::BudgetCapped,
                None,
            ),
        ];

        let cert = super::build_certificate_from_vipr_levels(
            &level_vipr_proofs,
            mip_search::ViprStatus::NotProven,
            None,
            3,
            1 << 20,
        );
        assert_eq!(
            cert.level_status(crate::model::LevelId::from_slot(0)),
            crate::certificate::LevelCertification::Uncertified(
                crate::certificate::UncertifiedReason::NotProven
            )
        );
        assert_eq!(
            cert.level_status(crate::model::LevelId::from_slot(1)),
            crate::certificate::LevelCertification::Uncertified(
                crate::certificate::UncertifiedReason::BudgetCapped
            )
        );
        assert_eq!(
            cert.level_status(crate::model::LevelId::from_slot(2)),
            crate::certificate::LevelCertification::Certified
        );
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
