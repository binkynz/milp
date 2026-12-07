//! Translation of `milp-mip` solve outcomes, progress events, and proof certificates into
//! public [`crate::solve`] types.

#[cfg(feature = "vipr")]
use std::sync::Arc;

use milp_core::certificate as core_certificate;
use milp_core::model::level;
use milp_core::{invariant, scale};
use milp_exact::number;
use milp_mip::metrics;
use milp_mip::solve::{self as mip_solve, holds};
#[cfg(feature = "vipr")]
use milp_mip::vipr;

use crate::{certificate, exact, exec, model, solve};

pub(crate) fn map_lex_error(err: mip_solve::LexError) -> solve::SolveError {
    match err {
        mip_solve::LexError::Solve(inner) => match *inner {
            mip_solve::SolveError::Exec(exec_err) => {
                solve::SolveError::Execution(exec::ExecError::from_core(exec_err))
            }
            mip_solve::SolveError::Config(_) => solve::SolveError::IncompatibleOptions {
                reason: "invalid engine configuration",
            },
            mip_solve::SolveError::Invariant(inv) => {
                solve::SolveError::Invariant(solve::InvariantError::new(inv))
            }
            #[cfg(feature = "vipr")]
            mip_solve::SolveError::Vipr(vipr::ViprError::NonIdentityScaling) => {
                solve::SolveError::IncompatibleOptions {
                    reason: "certified solving requires unscaled integer coordinates, objective coefficients, and offsets",
                }
            }
            _ => solve::SolveError::Invariant(solve::InvariantError::new(invariant::Error::new(
                &"milp::solve::single_level",
            ))),
        },
        _ => solve::SolveError::Invariant(solve::InvariantError::new(invariant::Error::new(
            &"milp::solve::lex",
        ))),
    }
}

fn orient_rational(
    val: &number::Rational,
    level_index: usize,
    senses: &[model::Sense],
    rescale: Option<&scale::Rescale>,
) -> exact::Rational {
    if let Some(scale_map) = rescale
        && let Ok(unscaled) = scale_map.unscale_objective(level_index, val)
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TimeoutState {
    NotFired,
    Fired,
}

pub(crate) fn translate_outcome(
    mdl: &model::Model,
    rescale: Option<&scale::Rescale>,
    lex_out: &mip_solve::SolveOutcome,
    timeout: TimeoutState,
    cert: Option<certificate::Certificate>,
) -> Result<solve::Outcome, solve::SolveError> {
    let senses = mdl.senses();
    let status = map_status(lex_out.verdict());
    let stop_reason = match lex_out.stop_reason() {
        mip_solve::StopReason::Completed => solve::StopReason::Completed,
        mip_solve::StopReason::WorkLimit => solve::StopReason::WorkLimit,
        mip_solve::StopReason::MemoryLimit => solve::StopReason::MemoryLimit,
        mip_solve::StopReason::Cancelled if timeout == TimeoutState::Fired => {
            solve::StopReason::TimeLimit
        }
        mip_solve::StopReason::Cancelled => solve::StopReason::Cancelled,
        _ => solve::StopReason::Completed,
    };

    let mut level_outcomes = Vec::with_capacity(mdl.num_levels());
    for (idx, rec) in lex_out.levels.records.iter().enumerate() {
        let final_or_level_obj = if matches!(
            rec.status.verdict,
            mip_solve::LevelVerdict::Optimal | mip_solve::LevelVerdict::Feasible
        ) {
            lex_out
                .levels
                .level_values
                .get(idx)
                .or(rec.bounds.objective_value.as_ref())
        } else {
            rec.bounds.objective_value.as_ref()
        };
        let obj = final_or_level_obj.map(|r| orient_rational(r, idx, senses, rescale));
        let bnd = rec
            .bounds
            .dual_bound
            .as_ref()
            .map(|r| orient_rational(r, idx, senses, rescale));
        let level_idx = rec.status.level.get();
        level_outcomes.push(solve::LevelOutcome {
            level: model::LevelId::from_slot(level_idx),
            status: map_status(rec.status.verdict),
            hold_kind: map_hold_kind(rec.status.hold_kind),
            objective: obj,
            bound: bnd,
            stats: map_stats(&rec.metrics),
        });
    }
    for idx in lex_out.levels.records.len()..mdl.num_levels() {
        let slot = u32::try_from(idx).unwrap_or(u32::MAX);
        level_outcomes.push(solve::LevelOutcome {
            level: model::LevelId::from_slot(slot),
            status: solve::Status::Unknown,
            hold_kind: solve::HoldKind::None,
            objective: None,
            bound: None,
            stats: solve::Stats::default(),
        });
    }

    let top_objective = lex_out
        .levels
        .level_values
        .first()
        .map(|r| orient_rational(r, 0, senses, rescale));
    let top_bound = lex_out
        .levels
        .dual_bounds
        .first()
        .and_then(Option::as_ref)
        .map(|r| orient_rational(r, 0, senses, rescale));
    let root_bound = lex_out
        .metrics
        .root_dual_bound()
        .map(|r| orient_rational(r, 0, senses, rescale).to_f64_lossy());

    let solution = if let Some(ref inc) = lex_out.witnesses.incumbent {
        let values: Vec<exact::Rational> = if let Some(scale_map) = rescale {
            let unscaled = scale_map
                .unscale_primal(&inc.candidate.values)
                .map_err(|_| {
                    solve::SolveError::Invariant(solve::InvariantError::new(invariant::Error::new(
                        &"milp::solve::unscale_primal",
                    )))
                })?;
            unscaled
                .into_iter()
                .map(exact::Rational::from_number)
                .collect()
        } else {
            inc.candidate
                .values
                .iter()
                .cloned()
                .map(exact::Rational::from_number)
                .collect()
        };
        Some(solve::Solution::new(values))
    } else {
        None
    };

    let ray = lex_out
        .witnesses
        .ray
        .as_ref()
        .map(|rw| translate_ray(&rw.ray, rw.level, rescale))
        .transpose()?;

    Ok(solve::Outcome {
        header: solve::OutcomeHeader {
            status,
            stop_reason,
            stats: map_stats(&lex_out.metrics),
        },
        exact: solve::ExactOutcomeValues {
            objective: top_objective,
            bound: top_bound,
            root_bound,
            solution,
        },
        witness: solve::OutcomeWitness {
            ray,
            certificate: cert,
        },
        levels: level_outcomes,
    })
}

fn translate_ray(
    raw_ray: &core_certificate::Ray,
    ray_level: level::Id,
    rescale: Option<&scale::Rescale>,
) -> Result<solve::Ray, solve::SolveError> {
    let lvl = model::LevelId::from_slot(ray_level.get());
    let Some(scale_map) = rescale else {
        let entries = raw_ray
            .entries()
            .iter()
            .map(|&(col, val)| (model::Var::from_column(col), val))
            .collect();
        return Ok(solve::Ray::new(lvl, entries));
    };
    if scale_map.is_identity() {
        let entries = raw_ray
            .entries()
            .iter()
            .map(|&(col, val)| (model::Var::from_column(col), val))
            .collect();
        return Ok(solve::Ray::new(lvl, entries));
    }

    let col_count = scale_map.column_scales().len();
    let mut dense = vec![number::Rational::zero(); col_count];
    for &(col, step) in raw_ray.entries() {
        if let Some(slot) = dense.get_mut(col.slot()) {
            *slot = number::Rational::from(step);
        }
    }
    let unscaled = scale_map.unscale_integral_ray(&dense).map_err(|_| {
        solve::SolveError::Invariant(solve::InvariantError::new(invariant::Error::new(
            &"milp::solve::unscale_ray",
        )))
    })?;
    let mut entries = Vec::new();
    for (idx, entry) in unscaled.into_iter().enumerate() {
        if entry == 0 {
            continue;
        }
        let col_u32 = u32::try_from(idx).unwrap_or(u32::MAX);
        let var = model::Var::from_slot(col_u32);
        entries.push((var, entry));
    }

    Ok(solve::Ray::new(lvl, entries))
}

fn map_status(v: mip_solve::LevelVerdict) -> solve::Status {
    match v {
        mip_solve::LevelVerdict::Optimal => solve::Status::Optimal,
        mip_solve::LevelVerdict::Infeasible => solve::Status::Infeasible,
        mip_solve::LevelVerdict::Unbounded => solve::Status::Unbounded,
        mip_solve::LevelVerdict::InfeasibleOrUnbounded => solve::Status::InfeasibleOrUnbounded,
        mip_solve::LevelVerdict::Feasible => solve::Status::Feasible,
        mip_solve::LevelVerdict::Unknown => solve::Status::Unknown,
        _ => solve::Status::Unknown,
    }
}

fn map_hold_kind(kind: holds::HoldKind) -> solve::HoldKind {
    match kind {
        holds::HoldKind::None => solve::HoldKind::None,
        holds::HoldKind::Exact => solve::HoldKind::Exact,
        holds::HoldKind::Relative => solve::HoldKind::Relative,
        holds::HoldKind::Drop => solve::HoldKind::Drop,
        _ => solve::HoldKind::None,
    }
}

fn map_stats(m: &metrics::SearchMetrics) -> solve::Stats {
    solve::Stats {
        work: solve::WorkStats {
            work_units: m.total_raw(),
            epochs: m.epochs(),
        },
        tree: solve::TreeStats {
            nodes: m.nodes_processed(),
            nodes_pruned: m.nodes_pruned(),
            nodes_branched: m.nodes_branched(),
            strong_probes: m.strong_probes(),
            incumbents_found: m.incumbents_found(),
            undecided_points: 0,
        },
        cuts: solve::CutStats {
            cuts_generated: m.cuts_generated(),
            cuts_applied: m.cuts_applied(),
            conflicts_learned: m.conflicts_learned(),
        },
        gap: solve::GapStats {
            optimality_gap_ppm: m.optimality_gap_ppm(),
            root_gap_closure_ppm: m.root_gap_closure_ppm(),
        },
    }
}

pub(crate) fn build_certificate(
    mdl: &model::Model,
    lex_out: &mip_solve::SolveOutcome,
    cap_bytes: u64,
) -> certificate::Certificate {
    #[cfg(feature = "vipr")]
    let rescale = mdl.rescale().map(Arc::as_ref);
    let mut cert_levels = Vec::with_capacity(mdl.num_levels());
    for idx in 0..mdl.num_levels() {
        let lvl_rec = lex_out.levels.records.get(idx);
        #[cfg(feature = "vipr")]
        let data = build_vipr_level_data(mdl.senses(), rescale, idx, lvl_rec, cap_bytes);
        #[cfg(not(feature = "vipr"))]
        let data = {
            let _ = (lvl_rec, cap_bytes);
            certificate::CertifiedLevelData {
                status: Err(certificate::UncertifiedReason::NotRequested),
            }
        };
        cert_levels.push(data);
    }

    #[cfg(feature = "vipr")]
    let ctx = Some(certificate::CertificateContext {
        problem: Arc::clone(mdl.base_problem()),
        senses: mdl.senses().to_vec(),
        rescale: mdl.rescale().cloned(),
        names: mdl.names().to_vec(),
        cap_bytes,
    });

    certificate::Certificate::new(
        cert_levels,
        #[cfg(feature = "vipr")]
        ctx,
    )
}

#[cfg(feature = "vipr")]
fn build_vipr_level_data(
    senses: &[model::Sense],
    rescale: Option<&scale::Rescale>,
    idx: usize,
    lvl_rec: Option<&mip_solve::LevelOutcomeRecord>,
    cap_bytes: u64,
) -> certificate::CertifiedLevelData {
    let Some(rec) = lvl_rec else {
        return certificate::CertifiedLevelData {
            status: Err(certificate::UncertifiedReason::NotProven),
            vipr_bytes: None,
            value: None,
            bound: None,
        };
    };

    let value = rec
        .bounds
        .objective_value
        .as_ref()
        .map(|r| orient_rational(r, idx, senses, rescale));
    let bound = rec
        .bounds
        .dual_bound
        .as_ref()
        .map(|r| orient_rational(r, idx, senses, rescale));

    let status = match rec.vipr_status {
        vipr::ViprStatus::Certified => match rec.vipr_proof.as_ref() {
            Some(bytes) => {
                if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > cap_bytes {
                    Err(certificate::UncertifiedReason::BudgetCapped)
                } else {
                    Ok(())
                }
            }
            None => Err(certificate::UncertifiedReason::Internal),
        },
        vipr::ViprStatus::BudgetCapped => Err(certificate::UncertifiedReason::BudgetCapped),
        vipr::ViprStatus::NotProven | vipr::ViprStatus::NotRequested => {
            Err(certificate::UncertifiedReason::NotProven)
        }
        _ => Err(certificate::UncertifiedReason::NotProven),
    };

    certificate::CertifiedLevelData {
        status,
        vipr_bytes: rec.vipr_proof.clone(),
        value,
        bound,
    }
}

pub(crate) struct ObserverBridge<'a> {
    pub(crate) inner: &'a mut dyn solve::Observer,
    pub(crate) senses: &'a [model::Sense],
    pub(crate) rescale: Option<&'a scale::Rescale>,
}

impl mip_solve::ProgressObserver for ObserverBridge<'_> {
    fn on_event(&mut self, event: &mip_solve::ProgressEvent) {
        let translated = match event {
            mip_solve::ProgressEvent::LevelStarted { level } => {
                solve::ProgressEvent::LevelStarted {
                    level: model::LevelId::from_slot(level.get()),
                }
            }
            mip_solve::ProgressEvent::Incumbent {
                level,
                objective,
                work_units,
            } => solve::ProgressEvent::Incumbent {
                level: model::LevelId::from_slot(level.get()),
                objective: orient_rational(objective, level.slot(), self.senses, self.rescale),
                work_units: *work_units,
            },
            mip_solve::ProgressEvent::Bound {
                level,
                bound,
                work_units,
            } => solve::ProgressEvent::Bound {
                level: model::LevelId::from_slot(level.get()),
                bound: orient_rational(bound, level.slot(), self.senses, self.rescale),
                work_units: *work_units,
            },
            mip_solve::ProgressEvent::LevelFinished {
                level,
                verdict,
                work_units,
            } => solve::ProgressEvent::LevelFinished {
                level: model::LevelId::from_slot(level.get()),
                status: map_status(*verdict),
                work_units: *work_units,
            },
            _ => return,
        };
        self.inner.on_event(&translated);
    }
}
