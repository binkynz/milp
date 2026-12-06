//! Fast direct dispatch to [`milp_lp::solver::LpSolver`] for pure-continuous single-level
//! problems without indicator or lazy constraints.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_traits::{One as _, ToPrimitive as _, Zero as _};

use milp_core::certificate::proof;
use milp_core::model::{column, level, problem};
use milp_core::{clock, domain, raw};
use milp_exact::number;
use milp_lp::basis;
use milp_lp::solver as lp_solver;
use milp_presolve::postsolve;

use crate::search::state;
use crate::{candidate, config, executive, telemetry};

/// Returns `true` when `problem` and `cfg` qualify for direct pure-LP dispatch:
/// zero integer variables, single objective level, no indicators, no lazy families, and
/// non-certified mode.
#[must_use]
pub fn is_pure_lp(problem: &problem::MipProblem, cfg: &config::EngineConfig) -> bool {
    if cfg.certified.is_on() {
        return false;
    }
    if problem.objectives().levels().count() != 1 {
        return false;
    }
    if !problem.indicators().records().is_empty() || !problem.families().is_empty() {
        return false;
    }

    problem
        .columns()
        .iter()
        .all(|(_, col)| col.integrality() == column::Integrality::Continuous)
}

/// Solves a pure-continuous single-level problem directly through [`lp_solver::LpSolver`] under
/// `cfg`'s deterministic [`clock::WorkClock`] and optional [`clock::CancelToken`].
pub fn solve_pure_lp(
    req: &executive::SolveRequest<'_>,
    cfg: &config::EngineConfig,
) -> Result<executive::LevelResult, executive::ExecutiveError> {
    let problem = &req.problem;
    let active_level = req.active_level;
    let lvl = problem
        .objectives()
        .level(active_level)
        .ok_or(executive::ExecutiveError::InvalidLevel(active_level))?;
    let obj = problem
        .objectives()
        .objective(lvl.objective())
        .ok_or(executive::ExecutiveError::InvalidLevel(active_level))?;

    let mut work_clock = clock::WorkClock::new(clock::WorkerId::MAIN, cfg.work.family_weights());
    let mut builder = lp_solver::LpBuilder::new();
    let mut lp_vars = Vec::with_capacity(problem.columns().len());

    for (_, col_def) in problem.columns().iter() {
        let lo = match col_def.lower() {
            column::Side::Finite(v) => domain::Endpoint::Finite(v),
            column::Side::Free => domain::Endpoint::Free,
        };
        let hi = match col_def.upper() {
            column::Side::Finite(v) => domain::Endpoint::Finite(v),
            column::Side::Free => domain::Endpoint::Free,
        };
        lp_vars.push(builder.add_var(lo, hi)?);
    }

    for (_, row_def) in problem.rows().iter() {
        let terms: Vec<(lp_solver::Var, i64)> = row_def
            .terms()
            .iter()
            .filter(|&&(_, coeff)| coeff != 0)
            .filter_map(|&(col, coeff)| lp_vars.get(col.slot()).copied().map(|v| (v, coeff)))
            .collect();
        let range = row_def.domain_range();
        if terms.is_empty() {
            if !range.contains(0) {
                return Ok(infeasible_result(cfg, work_clock));
            }
            continue;
        }
        builder.add_row(terms, range)?;
    }

    let obj_terms: Vec<(lp_solver::Var, i64)> = obj
        .terms()
        .iter()
        .filter(|&&(_, coeff)| coeff != 0)
        .filter_map(|&(col, coeff)| lp_vars.get(col.slot()).copied().map(|v| (v, coeff)))
        .collect();
    builder.set_objective(raw::RawSense::Minimize, obj_terms)?;

    let mut lp_opts = cfg.lp.to_lp_options();
    lp_opts.pivot_limit = None;
    let mut lp = builder.build_with_options(lp_opts)?;

    if let Some(basis_snap) = &req.initial_basis {
        let _ = lp.load_basis(basis_snap);
    }
    if let Some(cross_snap) = &req.initial_crossover {
        lp.restore_crossover(cross_snap);
    }

    let cancel_atomic = req.cancel.map(clock::CancelToken::as_atomic);
    let lp_before = work_clock.spent_raw();
    const PURE_LP_CHUNK_PIVOTS: u32 = 2_048;
    let lp_outcome = loop {
        if let Some(limit) = cfg.work.work_limit
            && work_clock.spent_raw() >= limit
        {
            let mut tel =
                telemetry::SearchTelemetry::new(cfg.work.family_weights(), cfg.heur.lp_floor);
            let mut delta = telemetry::TelemetryDelta::new(clock::WorkerId::MAIN);
            let lp_spent = work_clock.spent_raw().saturating_sub(lp_before);
            delta.record_phase(telemetry::Phase::RootLp, lp_spent);
            delta.node_lp_raw = lp_spent;
            delta.clock_delta = Some(work_clock.take_delta());
            tel.commit_barrier_epoch([delta], None, None);
            return Ok(executive::LevelResult::new(
                executive::LevelVerdict::Unknown,
                executive::StopReason::WorkLimit,
                tel,
            ));
        }
        let chunk_out =
            lp.solve_with_cancel(PURE_LP_CHUNK_PIVOTS, &mut work_clock, cancel_atomic)?;
        if chunk_out.verdict() != lp_solver::LpVerdict::PivotLimit {
            break chunk_out;
        }
    };
    let lp_spent = work_clock.spent_raw().saturating_sub(lp_before);

    let offset_rat = number::Rational::from(lvl.offset());
    let mut tel = telemetry::SearchTelemetry::new(cfg.work.family_weights(), cfg.heur.lp_floor);
    let mut delta = telemetry::TelemetryDelta::new(clock::WorkerId::MAIN);
    delta.record_phase(telemetry::Phase::RootLp, lp_spent);
    delta.node_lp_raw = lp_spent;

    let saved_basis = Some(lp.basis_snapshot(basis::WeightRetention::Keep));
    let saved_crossover = Some(lp.crossover_snapshot());

    match lp_outcome.verdict() {
        lp_solver::LpVerdict::Optimal => {
            let Some(primals) = lp_outcome.primals_slice() else {
                delta.clock_delta = Some(work_clock.take_delta());
                tel.commit_barrier_epoch([delta], None, None);
                return Ok(executive::LevelResult::new(
                    executive::LevelVerdict::Unknown,
                    executive::StopReason::WorkLimit,
                    tel,
                ));
            };
            let id_postsolve = postsolve::Postsolve::identity();
            let mut eval_ctx =
                candidate::EvaluationContext::new(problem, &id_postsolve, active_level)
                    .with_held(&req.held_limits)
                    .with_cancel(cancel_atomic);
            if let (Some(rm), Some(rs)) = (&req.raw_model, &req.rescale) {
                eval_ctx = eval_ctx.with_raw(rm, rs);
            }
            let evaluator = candidate::CandidateEvaluator::new();
            let eval = evaluator.evaluate(
                &eval_ctx,
                candidate::CandidatePoint::OriginalRational(primals.to_vec()),
                &mut work_clock,
            );
            delta.clock_delta = Some(work_clock.take_delta());

            match eval {
                candidate::EvaluationOutcome::Accepted { candidate: acc, .. } => {
                    let dual_bound = acc.active_value.clone();
                    let inc = state::IncumbentState::from_accepted(problem, acc);
                    delta.incumbents_found = 1;
                    tel.set_root_dual_bound(dual_bound.clone());
                    tel.commit_barrier_epoch(
                        [delta],
                        Some(dual_bound.clone()),
                        Some(dual_bound.clone()),
                    );
                    let mut res = executive::LevelResult::new(
                        executive::LevelVerdict::Optimal,
                        executive::StopReason::Completed,
                        tel,
                    );
                    res.incumbent = Some(inc);
                    res.dual_bound = Some(dual_bound);
                    res.basis = saved_basis;
                    res.crossover = saved_crossover;
                    Ok(res)
                }
                candidate::EvaluationOutcome::Rejected { .. } => {
                    let dual_bound = lp_outcome.bound().map(|b| b.clone() + &offset_rat);
                    if let Some(ref b) = dual_bound {
                        tel.set_root_dual_bound(b.clone());
                    }
                    tel.commit_barrier_epoch([delta], dual_bound.clone(), None);
                    let mut res = executive::LevelResult::new(
                        executive::LevelVerdict::Unknown,
                        executive::StopReason::WorkLimit,
                        tel,
                    );
                    res.dual_bound = dual_bound;
                    res.basis = saved_basis;
                    res.crossover = saved_crossover;
                    Ok(res)
                }
            }
        }
        lp_solver::LpVerdict::Infeasible => {
            delta.clock_delta = Some(work_clock.take_delta());
            tel.commit_barrier_epoch([delta], None, None);
            Ok(executive::LevelResult::new(
                executive::LevelVerdict::Infeasible,
                executive::StopReason::Completed,
                tel,
            ))
        }
        lp_solver::LpVerdict::Unbounded => {
            let ray = lp_outcome
                .ray()
                .and_then(|r| integral_ray_from_lp(problem, r, active_level));
            delta.clock_delta = Some(work_clock.take_delta());
            tel.commit_barrier_epoch([delta], None, None);
            let mut res = executive::LevelResult::new(
                executive::LevelVerdict::Unbounded,
                executive::StopReason::Completed,
                tel,
            );
            res.ray = ray;
            Ok(res)
        }
        lp_solver::LpVerdict::InfeasibleOrUnbounded => {
            let ray = lp_outcome
                .ray()
                .and_then(|r| integral_ray_from_lp(problem, r, active_level));
            delta.clock_delta = Some(work_clock.take_delta());
            tel.commit_barrier_epoch([delta], None, None);
            let mut res = executive::LevelResult::new(
                executive::LevelVerdict::InfeasibleOrUnbounded,
                executive::StopReason::Completed,
                tel,
            );
            res.ray = ray;
            Ok(res)
        }
        lp_solver::LpVerdict::Cancelled => {
            let dual_bound = lp_outcome.bound().map(|b| b.clone() + &offset_rat);
            delta.clock_delta = Some(work_clock.take_delta());
            tel.commit_barrier_epoch([delta], dual_bound.clone(), None);
            let mut res = executive::LevelResult::new(
                executive::LevelVerdict::Unknown,
                executive::StopReason::Cancelled,
                tel,
            );
            res.dual_bound = dual_bound;
            Ok(res)
        }
        lp_solver::LpVerdict::PivotLimit
        | lp_solver::LpVerdict::WorkLimit
        | lp_solver::LpVerdict::Unsolved => {
            let dual_bound = lp_outcome.bound().map(|b| b.clone() + &offset_rat);
            if let Some(ref b) = dual_bound {
                tel.set_root_dual_bound(b.clone());
            }
            delta.clock_delta = Some(work_clock.take_delta());
            tel.commit_barrier_epoch([delta], dual_bound.clone(), None);
            let mut res = executive::LevelResult::new(
                executive::LevelVerdict::Unknown,
                executive::StopReason::WorkLimit,
                tel,
            );
            res.dual_bound = dual_bound;
            Ok(res)
        }
        _ => {
            delta.clock_delta = Some(work_clock.take_delta());
            tel.commit_barrier_epoch([delta], None, None);
            Ok(executive::LevelResult::new(
                executive::LevelVerdict::Unknown,
                executive::StopReason::WorkLimit,
                tel,
            ))
        }
    }
}

fn infeasible_result(
    cfg: &config::EngineConfig,
    mut work_clock: clock::WorkClock,
) -> executive::LevelResult {
    let mut tel = telemetry::SearchTelemetry::new(cfg.work.family_weights(), cfg.heur.lp_floor);
    let mut delta = telemetry::TelemetryDelta::new(clock::WorkerId::MAIN);
    delta.clock_delta = Some(work_clock.take_delta());
    tel.commit_barrier_epoch([delta], None, None);

    executive::LevelResult::new(
        executive::LevelVerdict::Infeasible,
        executive::StopReason::Completed,
        tel,
    )
}

fn integral_ray_from_lp(
    problem: &problem::MipProblem,
    lp_ray: &lp_solver::Ray,
    active_level: level::Id,
) -> Option<proof::Ray> {
    let mut raw_entries: BTreeMap<column::Id, num_rational::BigRational> = BTreeMap::new();
    let mut lcm = BigInt::one();

    for (var, rat) in lp_ray.iter() {
        let col_id = column::Id::new(var.slot());
        let big = rat.to_big_rational();
        if big.is_zero() {
            continue;
        }
        let den = big.denom().clone();
        lcm = lcm_bigint(&lcm, &den);
        raw_entries.insert(col_id, big);
    }
    if raw_entries.is_empty() {
        return None;
    }

    let mut entries = Vec::with_capacity(raw_entries.len());
    let lcm_rat = num_rational::BigRational::from_integer(lcm);
    for (col_id, big) in raw_entries {
        let scaled = big * &lcm_rat;
        let step = scaled.to_integer().to_i128()?;
        if step != 0 {
            entries.push((col_id, step));
        }
    }
    let ray = proof::Ray::new(entries);
    if ray.check(problem, active_level, &[], &[]).is_ok() {
        Some(ray)
    } else {
        None
    }
}

fn lcm_bigint(a: &BigInt, b: &BigInt) -> BigInt {
    if a.is_zero() || b.is_zero() {
        return BigInt::zero();
    }
    let g = gcd_bigint(a.clone(), b.clone());
    if g.is_zero() {
        BigInt::one()
    } else {
        (a / g) * b
    }
}

fn gcd_bigint(mut a: BigInt, mut b: BigInt) -> BigInt {
    while !b.is_zero() {
        let r = a % &b;
        a = b;
        b = r;
    }
    if a < BigInt::zero() { -a } else { a }
}
