//! Fast direct dispatch to [`milp_lp::solver::LpSolver`] for active levels with zero unfixed
//! integer variables, no indicators or lazy constraints, and lowered holds.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_traits::{One as _, ToPrimitive as _, Zero as _};

use milp_core::certificate;
use milp_core::model::{column, level, problem, value};
use milp_core::{clock, domain, invariant, raw};
use milp_exact::{integer, number};
use milp_lp::basis;
use milp_lp::solver as lp_solver;
use milp_presolve::postsolve;

use crate::config;
use crate::config::types;
use crate::metrics;
use crate::node::{candidate, state};
use crate::solve;

/// Returns `true` when `problem` and `cfg` qualify for direct pure-LP dispatch:
/// enabled in `cfg`, non-certified mode, at least one objective level, no indicators, no lazy
/// families, no tie-break entries, and zero unfixed integer columns (all columns are continuous
/// or fixed integers).
#[must_use]
pub fn is_pure_lp(problem: &problem::MipProblem, cfg: &config::EngineConfig) -> bool {
    if cfg.relaxation.pure_lp == types::FeatureSwitch::Off || cfg.runtime.certified.is_on() {
        return false;
    }
    if problem.objectives().levels().count() == 0 {
        return false;
    }
    if !problem.indicators().records().is_empty()
        || !problem.families().is_empty()
        || !problem.tie().entries().is_empty()
    {
        return false;
    }

    problem.columns().iter().all(|(_, col)| {
        col.integrality() != column::Integrality::Integer
            || col.finite().is_some_and(domain::Bounds::is_fixed)
    })
}

/// Returns `true` when `spec` qualifies for direct pure-LP dispatch without unlowered holds.
#[must_use]
pub(crate) fn can_dispatch(spec: &solve::LevelSpec) -> bool {
    if !is_pure_lp(&spec.input.problem, &spec.execution.cfg) {
        return false;
    }

    (spec.input.exact_held_limits.is_empty() && spec.input.held_limits.is_empty())
        || spec.input.hold_lowering == solve::HoldLowering::Lowered
}

/// Solves a pure-continuous (or fixed-integer) level directly through [`lp_solver::LpSolver`]
/// under `cfg`'s deterministic [`clock::WorkClock`] and optional [`clock::CancelToken`].
pub fn solve_pure_lp(
    req: &solve::SolveRequest<'_>,
    cfg: &config::EngineConfig,
) -> Result<solve::LevelResult, solve::SolveError> {
    let problem = &req.input.problem;
    let active_level = req.input.active_level;
    let lvl = problem
        .objectives()
        .level(active_level)
        .ok_or(solve::SolveError::InvalidLevel(active_level))?;
    let obj = problem
        .objectives()
        .objective(lvl.objective())
        .ok_or(solve::SolveError::InvalidLevel(active_level))?;

    let mut work_clock =
        clock::WorkClock::new(clock::WorkerId::MAIN, cfg.control.work.family_weights());
    if empty_objective_hold_violated(
        problem,
        &req.input.held_limits,
        &req.input.exact_held_limits,
    ) {
        return Ok(infeasible_result(cfg, work_clock));
    }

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

    let mut lp_opts = cfg.relaxation.lp.to_lp_options();
    lp_opts.pivot_limit = None;
    let mut lp = builder.build_with_options(lp_opts)?;

    if let Some(basis_snap) = &req.warm_start.initial_basis {
        let _ = lp.load_basis_or_adapt(basis_snap);
    }
    if let Some(cross_snap) = &req.warm_start.initial_crossover {
        lp.restore_crossover(cross_snap);
    }

    let cancel_atomic = req.cancel.map(clock::CancelToken::as_atomic);
    let offset_rat = number::Rational::from(lvl.offset());
    let lp_before = work_clock.spent_raw();
    const PURE_LP_CHUNK_PIVOTS: u32 = 256;
    let chunk_pivots = PURE_LP_CHUNK_PIVOTS;

    enum ClockHandle<'a> {
        Direct(&'a mut clock::WorkClock),
        Framed(clock::ClockFrame<'a>),
    }

    impl ClockHandle<'_> {
        fn spent_raw(&self) -> u64 {
            match self {
                Self::Direct(clk) => clk.spent_raw(),
                Self::Framed(frame) => frame.view().spent_raw(),
            }
        }

        fn clock_mut(&mut self) -> &mut clock::WorkClock {
            match self {
                Self::Direct(clk) => clk,
                Self::Framed(frame) => frame.clock_mut(),
            }
        }

        fn is_expired(&self) -> bool {
            match self {
                Self::Direct(_) => false,
                Self::Framed(frame) => frame.is_expired(),
            }
        }

        fn finish(self) {
            if let Self::Framed(frame) = self {
                let _ = frame.finish();
            }
        }
    }

    let mut clk_handle = match cfg.control.work.work_limit {
        Some(limit) => ClockHandle::Framed(work_clock.push_frame(limit)),
        None => ClockHandle::Direct(&mut work_clock),
    };

    let mut work_limit_stopped = None;
    let mut last_bound: Option<number::Rational> = None;
    let lp_outcome = loop {
        let hit_limit = clk_handle.is_expired()
            || cfg
                .control
                .work
                .work_limit
                .is_some_and(|limit| clk_handle.spent_raw() >= limit);
        if hit_limit {
            work_limit_stopped = Some(last_bound.take());
            break None;
        }
        let chunk_out =
            lp.solve_with_cancel(chunk_pivots, clk_handle.clock_mut(), cancel_atomic)?;
        if chunk_out.verdict() == lp_solver::LpVerdict::Cancelled {
            break Some(chunk_out);
        }
        last_bound = chunk_out.bound().map(|b| b.clone() + &offset_rat);
        let hit_after = clk_handle.is_expired()
            || cfg
                .control
                .work
                .work_limit
                .is_some_and(|limit| clk_handle.spent_raw() >= limit);
        if hit_after {
            work_limit_stopped = Some(last_bound.take());
            break None;
        }
        if chunk_out.verdict() != lp_solver::LpVerdict::PivotLimit {
            break Some(chunk_out);
        }
    };
    clk_handle.finish();

    let lp_spent = work_clock.spent_raw().saturating_sub(lp_before);
    let mut metrics_state = metrics::SearchMetrics::new(
        cfg.control.work.family_weights(),
        cfg.search.heur.pace.lp_floor.get(),
    );
    let mut delta = metrics::MetricsDelta::new(clock::WorkerId::MAIN);
    delta.record_phase(metrics::Phase::RootLp, lp_spent);
    delta.work.node_lp_raw = lp_spent;

    let Some(lp_outcome) = lp_outcome else {
        let dual_bound = work_limit_stopped.flatten();
        if let Some(ref b) = dual_bound {
            metrics_state.set_root_dual_bound(b.clone());
        }
        delta.work.clock_delta = Some(work_clock.take_delta());
        metrics_state.commit_barrier_epoch([delta], dual_bound.clone(), None);
        let mut res = solve::LevelResult::new(
            solve::LevelVerdict::Unknown,
            solve::StopReason::WorkLimit,
            metrics_state,
        );
        res.witnesses.dual_bound = dual_bound;
        res.witnesses.warm_start.basis = Some(lp.basis_snapshot(basis::WeightRetention::Keep));
        res.witnesses.warm_start.crossover = Some(lp.crossover_snapshot());
        return Ok(res);
    };

    let saved_basis = Some(lp.basis_snapshot(basis::WeightRetention::Keep));
    let saved_crossover = Some(lp.crossover_snapshot());

    match lp_outcome.verdict() {
        lp_solver::LpVerdict::Optimal => {
            let Some(primals) = lp_outcome.primals_slice() else {
                if clock::CancelToken::flag_cancelled(cancel_atomic) {
                    delta.work.clock_delta = Some(work_clock.take_delta());
                    metrics_state.commit_barrier_epoch([delta], None, None);
                    return Ok(solve::LevelResult::new(
                        solve::LevelVerdict::Unknown,
                        solve::StopReason::Cancelled,
                        metrics_state,
                    ));
                }
                return Err(solve::SolveError::Invariant(invariant::Error::new(
                    &"milp_mip::solve::pure_lp::missing_primals",
                )));
            };
            let id_postsolve = postsolve::Postsolve::identity();
            let mut eval_ctx =
                candidate::EvaluationContext::new(problem, &id_postsolve, active_level)
                    .with_held(&req.input.held_limits)
                    .with_exact_held(&req.input.exact_held_limits)
                    .with_cancel(cancel_atomic);
            if let (Some(rm), Some(rs)) = (&req.raw.raw_model, &req.raw.rescale) {
                eval_ctx = eval_ctx.with_raw(rm, rs);
            }
            let evaluator = candidate::CandidateEvaluator::new();
            let eval = evaluator.evaluate(
                &eval_ctx,
                candidate::CandidatePoint::OriginalRational(primals.to_vec()),
                &mut work_clock,
            );
            delta.work.clock_delta = Some(work_clock.take_delta());

            match eval {
                candidate::EvaluationOutcome::Accepted { candidate: acc, .. } => {
                    let dual_bound = acc.active_value.clone();
                    let inc = state::IncumbentState::from_accepted(problem, acc);
                    delta.tree.events.incumbents_found = 1;
                    metrics_state.set_root_dual_bound(dual_bound.clone());
                    metrics_state.commit_barrier_epoch(
                        [delta],
                        Some(dual_bound.clone()),
                        Some(dual_bound.clone()),
                    );
                    let mut res = solve::LevelResult::new(
                        solve::LevelVerdict::Optimal,
                        solve::StopReason::Completed,
                        metrics_state,
                    );
                    res.witnesses.incumbent = Some(inc);
                    res.witnesses.dual_bound = Some(dual_bound);
                    res.witnesses.warm_start.basis = saved_basis;
                    res.witnesses.warm_start.crossover = saved_crossover;
                    Ok(res)
                }
                candidate::EvaluationOutcome::Rejected { reason, .. } => {
                    let dual_bound = lp_outcome.bound().map(|b| b.clone() + &offset_rat);
                    let stop_reason = if matches!(reason, candidate::RejectionReason::Cancelled) {
                        solve::StopReason::Cancelled
                    } else if cfg
                        .control
                        .work
                        .work_limit
                        .is_some_and(|limit| work_clock.spent_raw() >= limit)
                    {
                        solve::StopReason::WorkLimit
                    } else {
                        return Err(solve::SolveError::Invariant(invariant::Error::new(
                            &"milp_mip::solve::pure_lp::candidate_rejected",
                        )));
                    };
                    if let Some(ref b) = dual_bound {
                        metrics_state.set_root_dual_bound(b.clone());
                    }
                    metrics_state.commit_barrier_epoch([delta], dual_bound.clone(), None);
                    let mut res = solve::LevelResult::new(
                        solve::LevelVerdict::Unknown,
                        stop_reason,
                        metrics_state,
                    );
                    res.witnesses.dual_bound = dual_bound;
                    res.witnesses.warm_start.basis = saved_basis;
                    res.witnesses.warm_start.crossover = saved_crossover;
                    Ok(res)
                }
            }
        }
        lp_solver::LpVerdict::Infeasible => {
            delta.work.clock_delta = Some(work_clock.take_delta());
            metrics_state.commit_barrier_epoch([delta], None, None);
            Ok(solve::LevelResult::new(
                solve::LevelVerdict::Infeasible,
                solve::StopReason::Completed,
                metrics_state,
            ))
        }
        lp_solver::LpVerdict::Unbounded => {
            let ray = lp_outcome
                .ray()
                .and_then(|r| integral_ray_from_lp(problem, r, active_level));
            delta.work.clock_delta = Some(work_clock.take_delta());
            metrics_state.commit_barrier_epoch([delta], None, None);
            let mut res = solve::LevelResult::new(
                solve::LevelVerdict::Unbounded,
                solve::StopReason::Completed,
                metrics_state,
            );
            res.witnesses.ray = ray;
            Ok(res)
        }
        lp_solver::LpVerdict::InfeasibleOrUnbounded => {
            let ray = lp_outcome
                .ray()
                .and_then(|r| integral_ray_from_lp(problem, r, active_level));
            delta.work.clock_delta = Some(work_clock.take_delta());
            metrics_state.commit_barrier_epoch([delta], None, None);
            let mut res = solve::LevelResult::new(
                solve::LevelVerdict::InfeasibleOrUnbounded,
                solve::StopReason::Completed,
                metrics_state,
            );
            res.witnesses.ray = ray;
            Ok(res)
        }
        lp_solver::LpVerdict::Cancelled => {
            let dual_bound = lp_outcome.bound().map(|b| b.clone() + &offset_rat);
            delta.work.clock_delta = Some(work_clock.take_delta());
            metrics_state.commit_barrier_epoch([delta], dual_bound.clone(), None);
            let mut res = solve::LevelResult::new(
                solve::LevelVerdict::Unknown,
                solve::StopReason::Cancelled,
                metrics_state,
            );
            res.witnesses.dual_bound = dual_bound;
            Ok(res)
        }
        lp_solver::LpVerdict::PivotLimit
        | lp_solver::LpVerdict::WorkLimit
        | lp_solver::LpVerdict::Unsolved => {
            let dual_bound = lp_outcome.bound().map(|b| b.clone() + &offset_rat);
            if let Some(ref b) = dual_bound {
                metrics_state.set_root_dual_bound(b.clone());
            }
            delta.work.clock_delta = Some(work_clock.take_delta());
            metrics_state.commit_barrier_epoch([delta], dual_bound.clone(), None);
            let mut res = solve::LevelResult::new(
                solve::LevelVerdict::Unknown,
                solve::StopReason::WorkLimit,
                metrics_state,
            );
            res.witnesses.dual_bound = dual_bound;
            Ok(res)
        }
        _ => {
            delta.work.clock_delta = Some(work_clock.take_delta());
            metrics_state.commit_barrier_epoch([delta], None, None);
            Ok(solve::LevelResult::new(
                solve::LevelVerdict::Unknown,
                solve::StopReason::WorkLimit,
                metrics_state,
            ))
        }
    }
}

fn infeasible_result(
    cfg: &config::EngineConfig,
    mut work_clock: clock::WorkClock,
) -> solve::LevelResult {
    let mut metrics_state = metrics::SearchMetrics::new(
        cfg.control.work.family_weights(),
        cfg.search.heur.pace.lp_floor.get(),
    );
    let mut delta = metrics::MetricsDelta::new(clock::WorkerId::MAIN);
    delta.work.clock_delta = Some(work_clock.take_delta());
    metrics_state.commit_barrier_epoch([delta], None, None);

    solve::LevelResult::new(
        solve::LevelVerdict::Infeasible,
        solve::StopReason::Completed,
        metrics_state,
    )
}

fn integral_ray_from_lp(
    problem: &problem::MipProblem,
    lp_ray: &lp_solver::Ray,
    active_level: level::Id,
) -> Option<certificate::Ray> {
    let mut raw_entries: BTreeMap<column::Id, num_rational::BigRational> = BTreeMap::new();
    let mut lcm = BigInt::one();

    for (var, rat) in lp_ray.iter() {
        let col_id = column::Id::new(var.slot());
        let big = rat.to_big_rational();
        if big.is_zero() {
            continue;
        }
        let den = big.denom().clone();
        lcm = integer::lcm_bigint(&lcm, &den);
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
    let ray = certificate::Ray::new(entries);
    if ray.check(problem, active_level, &[], &[]).is_ok() {
        Some(ray)
    } else {
        None
    }
}

fn empty_objective_hold_violated(
    problem: &problem::MipProblem,
    held_limits: &[milp_core::space::hold::Hold],
    exact_held_limits: &[(level::Id, number::Rational)],
) -> bool {
    let check_limit = |hold_level: level::Id, limit: &number::Rational| -> bool {
        let Some(listed) = problem.objectives().level(hold_level) else {
            return true;
        };
        let Some(obj) = problem.objectives().objective(listed.objective()) else {
            return true;
        };
        obj.terms().is_empty() && number::Rational::from(listed.offset()) > *limit
    };

    if !exact_held_limits.is_empty() {
        return exact_held_limits
            .iter()
            .any(|(lvl, lim)| check_limit(*lvl, lim));
    }

    held_limits.iter().any(|h| {
        let lim = core_value_to_rational(h.limit());
        check_limit(h.level(), &lim)
    })
}

fn core_value_to_rational(v: value::Value) -> number::Rational {
    if let Some(whole) = v.integral() {
        return number::Rational::from(whole);
    }
    let big =
        num_rational::BigRational::new(BigInt::from(v.numerator()), BigInt::from(v.denominator()));

    number::Rational::from_big(big)
}
