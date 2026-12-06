//! Root relaxation stage: pre-LP constructive probing, activity propagation, interruptible
//! root LP solves, lazy integral separation, root cutting-plane rounds, and root primal heuristic
//! portfolio execution.
//!
//! Invokes [`crate::schedule::effective_cut_families`], [`crate::schedule::plan_root_heuristics`],
//! and [`crate::solve::barrier::BarrierRunner`] while maintaining strict prefix determinism and
//! exact dual lower-bound conservation.
//!
//! # References
//!
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};

use num_bigint::BigInt;
use num_traits::{One as _, ToPrimitive as _, Zero as _};

use milp_core::certificate;
use milp_core::model::{column, level, problem};
use milp_core::space::{lazy, node as space_node, point};
use milp_core::{clock, domain, invariant, raw, row_origin};
use milp_cuts::{round, scheduler};
use milp_exact::number;
use milp_lp::{basis, node as lp_node, propagation, solver as lp_solver};

use crate::metrics;
use crate::node::{self, candidate, conflict, state, store};
use crate::primal::{self, jump, rounding, submip};
use crate::schedule;
use crate::solve::{self, barrier};

#[cfg(feature = "vipr")]
use crate::vipr;

const ROOT_LP_CHUNK_PIVOTS: u32 = 256;
const MAX_ROOT_LAZY_ROUNDS: usize = 64;
const RAY_CHECK_MAX_PIVOTS: u32 = 100_000;

/// Executes initial pre-LP first-point search, root LP relaxation, lazy separation, root cutting
/// planes, and root primal heuristic fanout for `spec` and `st`.
pub(crate) fn run_root_stage(
    spec: &solve::LevelSpec,
    st: &mut solve::LevelState,
    runner: &mut barrier::BarrierRunner,
    runtime: &mut solve::LevelRuntime<'_, '_, '_>,
) -> Result<Option<solve::LevelResult>, solve::SolveError> {
    let cancel_atomic = runtime.cancel.map(clock::CancelToken::as_atomic);
    let mut root_node = store::NodeRecord::new(
        store::NodeId::ROOT,
        number::Rational::from(0),
        0.0,
        0,
        0,
        space_node::Lineage::default(),
        Vec::new(),
    );

    let cfg = &spec.execution.cfg;
    let pre_lp_inc = if !cfg.certified.is_on()
        && !is_cancelled_atomic(cancel_atomic)
        && !solve::work_limit_reached(spec, st)
        && schedule::is_large_mip(&st.shared.ctx.problems.problem)
        && (cfg.dive.lp_free.rapid.is_on() || cfg.dive.lp_free.lp_jump.is_on())
    {
        run_pre_lp_first_point(spec, st, runner, cancel_atomic)?
    } else {
        None
    };
    if let Some(inc) = pre_lp_inc {
        st.shared.state.offer_incumbent(inc);
        solve::refresh_after_incumbent(spec, st);
    }
    if solve::work_limit_reached(spec, st) {
        return Ok(None);
    }

    let root_lp_result = match solve_initial_root_lp(spec, st, runner, cancel_atomic)? {
        RootPropOrLp::InfeasibleEarly => {
            let out = runner.flush_main_slot();
            st.shared
                .state
                .commit_epoch_barrier(vec![out], &st.shared.ctx, cfg);
            return Ok(Some(solve::LevelResult::new(
                solve::LevelVerdict::Infeasible,
                solve::StopReason::Completed,
                st.shared.state.metrics.clone(),
            )));
        }
        RootPropOrLp::Lp(outcome) => *outcome,
    };

    match root_lp_result {
        lp_node::NodeOutcome::Infeasible { .. } => {
            #[cfg(feature = "vipr")]
            if let Some(rec) = &mut st.proof.recorder {
                let _ = vipr::derive_exact_leaf_into_dag(
                    rec,
                    &st.shared.ctx.problems.problem,
                    st.shared.ctx.objective.active_level,
                    store::NodeId::ROOT,
                    vipr::CutoffUsage::Disabled,
                )?;
            }
            let out = runner.flush_main_slot();
            st.shared
                .state
                .commit_epoch_barrier(vec![out], &st.shared.ctx, cfg);
            return Ok(Some(solve::LevelResult::new(
                solve::LevelVerdict::Infeasible,
                solve::StopReason::Completed,
                st.shared.state.metrics.clone(),
            )));
        }
        lp_node::NodeOutcome::Unsolved {
            cause: lp_node::NodeUnsolvedCause::Cancelled,
            ..
        } => {
            let out = runner.flush_main_slot();
            st.shared
                .state
                .commit_epoch_barrier(vec![out], &st.shared.ctx, cfg);
            return Ok(Some(solve::LevelResult::new(
                solve::LevelVerdict::Unknown,
                solve::StopReason::Cancelled,
                st.shared.state.metrics.clone(),
            )));
        }
        lp_node::NodeOutcome::Optimal {
            objective_approx,
            safe_bound,
            primals_approx,
            reduced_costs,
            ..
        } => {
            return handle_optimal_root_lp(
                spec,
                st,
                runner,
                runtime,
                &mut root_node,
                OptimalRootData {
                    objective_approx,
                    safe_bound,
                    primals_approx,
                    reduced_costs,
                },
            );
        }
        lp_node::NodeOutcome::Cutoff { safe_bound, .. } => {
            let lb = st
                .shared
                .ctx
                .objective
                .cutoff_config
                .bound_from_safe(&safe_bound);
            st.shared.state.metrics.set_root_dual_bound(lb.clone());
            root_node.lower_bound = lb.clone();
            if st.shared.state.incumbent.is_some() {
                let out = runner.flush_main_slot();
                st.shared
                    .state
                    .commit_epoch_barrier(vec![out], &st.shared.ctx, cfg);
                solve::emit_progress(spec, st, runtime);
                let mut res = solve::LevelResult::new(
                    solve::LevelVerdict::Optimal,
                    solve::StopReason::Completed,
                    st.shared.state.metrics.clone(),
                );
                res.witnesses.dual_bound =
                    st.shared.state.incumbent_objective().cloned().or(Some(lb));
                res.witnesses.incumbent = st.shared.state.incumbent.clone();
                return Ok(Some(res));
            }
        }
        lp_node::NodeOutcome::Unsolved {
            safe_bound: Some(lb),
            ..
        } => {
            let lb = st.shared.ctx.objective.cutoff_config.bound_from_safe(&lb);
            st.shared.state.metrics.set_root_dual_bound(lb.clone());
            root_node.lower_bound = lb;
            if let Some(slot_arc) = runner.slots.first() {
                let mut slot = slot_arc
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                st.root.warm.basis = Some(
                    slot.state
                        .relaxation
                        .node_lp
                        .save_basis(basis::WeightRetention::Keep),
                );
                st.root.primals = Some(slot.state.relaxation.node_lp.iterate().map_or_else(
                    || vec![0.0; st.shared.ctx.problems.problem.columns().len()],
                    |it| it.col_values(),
                ));
            }
        }
        _ => {
            st.root.status.unbounded_relaxation = true;
        }
    }

    if let Some(ref sb) = st.shared.state.metrics.dual_bound().cloned() {
        root_node.lower_bound = root_node.lower_bound.max(sb.clone());
    }
    root_node.basis = st.root.warm.basis.clone();
    st.shared
        .state
        .tree
        .node_store
        .push_frontier(root_node, &cfg.memory);

    let root_out = runner.flush_main_slot();
    st.shared
        .state
        .commit_epoch_barrier(vec![root_out], &st.shared.ctx, cfg);
    solve::emit_progress(spec, st, runtime);

    if !st.root.status.unbounded_relaxation
        && !cfg.certified.is_on()
        && !solve::is_gap_closed(st)
        && !solve::work_limit_reached(spec, st)
        && !solve::is_cancelled(runtime.cancel)
    {
        run_root_heuristics(spec, st, runner, runtime)?;
        solve::emit_progress(spec, st, runtime);
        if solve::is_gap_closed(st) {
            return Ok(Some(build_optimal_root_result(st)));
        }
    }

    Ok(None)
}

enum RootPropOrLp {
    InfeasibleEarly,
    Lp(Box<lp_node::NodeOutcome>),
}

struct OptimalRootData {
    objective_approx: f64,
    safe_bound: Option<number::Rational>,
    primals_approx: Vec<f64>,
    reduced_costs: Vec<lp_node::SafeReducedCost>,
}

fn solve_initial_root_lp(
    spec: &solve::LevelSpec,
    st: &mut solve::LevelState,
    runner: &mut barrier::BarrierRunner,
    cancel_atomic: Option<&AtomicBool>,
) -> Result<RootPropOrLp, solve::SolveError> {
    let cfg = &spec.execution.cfg;
    let slot_arc = runner.slots.first().ok_or_else(|| {
        solve::SolveError::Invariant(invariant::Error::new(&"milp_mip::solve::root::slot"))
    })?;
    let mut slot = slot_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(b) = &spec.warm_start.basis {
        let _ = slot.state.relaxation.node_lp.load_basis(b);
    }
    if let Some(c) = &spec.warm_start.crossover {
        slot.state.relaxation.node_lp.restore_crossover(c);
    }

    if !cfg.certified.is_on()
        && slot
            .state
            .propagate_activity(&st.shared.ctx, node::NODE_PROP_ROOT_OPS, 0)
            == propagation::activity::PropagationVerdict::Empty
    {
        return Ok(RootPropOrLp::InfeasibleEarly);
    }

    let lp_cutoff = st
        .shared
        .state
        .incumbent_objective()
        .and_then(|inc| st.shared.ctx.objective.cutoff_config.safe_lp_cutoff(inc));
    let lp_before = slot.state.runtime.clock.spent_raw();
    let mut pivots_rem = cfg.lp.pivots.max_node_pivots.get();
    let outcome = loop {
        let step_pivots = pivots_rem.min(ROOT_LP_CHUNK_PIVOTS);
        let mut req = lp_node::NodeSolveRequest::default();
        req.pivot_limit = lp_solver::PivotLimit::new(step_pivots);
        req.cutoff = lp_cutoff;
        req.bound_policy = lp_node::BoundEvaluationPolicy::Each;
        if cfg.cuts.policy.root_fixing.is_on() && !cfg.certified.is_on() {
            req.collect_reduced_costs = lp_node::CollectReducedCosts::Yes;
        }
        let step_out = {
            let w = &mut slot.state;
            w.relaxation
                .node_lp
                .solve_with_cancel(req, &mut w.runtime.clock, cancel_atomic)?
        };
        pivots_rem = pivots_rem.saturating_sub(step_pivots);
        let spent_total = st
            .shared
            .state
            .metrics
            .total_raw()
            .saturating_add(slot.state.runtime.clock.unflushed_raw());
        let stop_now = pivots_rem == 0
            || is_cancelled_atomic(cancel_atomic)
            || cfg.work.work_limit.is_some_and(|l| spent_total >= l);
        if !matches!(
            step_out,
            lp_node::NodeOutcome::Unsolved {
                cause: lp_node::NodeUnsolvedCause::Budget,
                ..
            }
        ) || stop_now
        {
            break step_out;
        }
    };
    let lp_spent = slot
        .state
        .runtime
        .clock
        .spent_raw()
        .saturating_sub(lp_before);
    slot.state
        .pending
        .metrics
        .record_phase(metrics::Phase::RootLp, lp_spent);
    slot.state.pending.metrics.work.node_lp_raw = slot
        .state
        .pending
        .metrics
        .work
        .node_lp_raw
        .saturating_add(lp_spent);

    Ok(RootPropOrLp::Lp(Box::new(outcome)))
}

fn handle_optimal_root_lp(
    spec: &solve::LevelSpec,
    st: &mut solve::LevelState,
    runner: &mut barrier::BarrierRunner,
    runtime: &mut solve::LevelRuntime<'_, '_, '_>,
    root_node: &mut store::NodeRecord,
    data: OptimalRootData,
) -> Result<Option<solve::LevelResult>, solve::SolveError> {
    let cancel_atomic = runtime.cancel.map(clock::CancelToken::as_atomic);
    let cfg = &spec.execution.cfg;
    let mut tightened_sb = data
        .safe_bound
        .as_ref()
        .map(|sb| st.shared.ctx.objective.cutoff_config.bound_from_safe(sb));
    solve::set_root_primals(st, Some(data.primals_approx.clone()));
    if cfg.cuts.policy.root_fixing.is_on() && !cfg.certified.is_on() {
        solve::record_root_reduced_costs(spec, st, data.safe_bound.as_ref(), &data.reduced_costs);
    }
    if let Some(ref sb) = tightened_sb {
        st.shared.state.metrics.set_root_dual_bound(sb.clone());
        root_node.lower_bound = sb.clone();
    } else {
        st.root.status.unbounded_relaxation = true;
        let rem_ray = cfg.work.work_limit.map(|lim| {
            lim.saturating_sub(runner.slots.first().and_then(|s| s.lock().ok()).map_or(
                st.shared.state.metrics.total_raw(),
                |sl| {
                    st.shared
                        .state
                        .metrics
                        .total_raw()
                        .saturating_add(sl.state.runtime.clock.unflushed_raw())
                },
            ))
        });
        if let Some(ray_check) = check_root_relaxation_ray(
            &spec.input.problem,
            spec.input.active_level,
            rem_ray,
            cancel_atomic,
        )? {
            match ray_check {
                RootRayCheck::Infeasible => {
                    #[cfg(feature = "vipr")]
                    if let Some(rec) = &mut st.proof.recorder {
                        let _ = vipr::derive_exact_leaf_into_dag(
                            rec,
                            &st.shared.ctx.problems.problem,
                            st.shared.ctx.objective.active_level,
                            store::NodeId::ROOT,
                            vipr::CutoffUsage::Disabled,
                        )?;
                    }
                    let out = runner.flush_main_slot();
                    st.shared
                        .state
                        .commit_epoch_barrier(vec![out], &st.shared.ctx, cfg);
                    return Ok(Some(solve::LevelResult::new(
                        solve::LevelVerdict::Infeasible,
                        solve::StopReason::Completed,
                        st.shared.state.metrics.clone(),
                    )));
                }
                RootRayCheck::Ray(ray) => {
                    st.root.status.verified_ray = Some(ray);
                }
            }
        }
    }
    root_node.estimate = data.objective_approx;

    #[cfg(feature = "vipr")]
    if let Some(rec) = &mut st.proof.recorder
        && tightened_sb.is_some()
    {
        let claim = vipr::derive_exact_root_claim_into_dag(
            rec,
            &st.shared.ctx.problems.problem,
            st.shared.ctx.objective.active_level,
        )?;
        st.proof.root_claim = Some(claim);
    }

    let mut cur_primals = data.primals_approx;
    let mut root_cands = {
        let slot_arc = runner.slots.first().ok_or_else(|| {
            solve::SolveError::Invariant(invariant::Error::new(&"milp_mip::solve::root::slot"))
        })?;
        let mut slot = slot_arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.root.warm.basis = Some(
            slot.state
                .relaxation
                .node_lp
                .save_basis(basis::WeightRetention::Keep),
        );
        st.root.warm.crossover = Some(slot.state.relaxation.node_lp.crossover_snapshot());
        slot.state.relaxation.node_lp.iterate().map(|it| {
            slot.state.policies.branch_scheduler.collect_candidates(
                &st.shared.ctx.problems.problem,
                &it,
                &slot.state.relaxation.trail,
            )
        })
    };

    for _lazy_round in 0..MAX_ROOT_LAZY_ROUNDS {
        if !root_cands.as_ref().is_some_and(Vec::is_empty) {
            break;
        }
        let int_vals = extract_rounded_integers(&st.shared.ctx.problems.problem, &cur_primals);
        let mut tmp_clk = clock::WorkClock::new(clock::WorkerId::MAIN, cfg.work.family_weights());
        let eval_res = node::evaluate_candidate_with_limit(
            &st.shared.ctx,
            st.shared.state.incumbent_objective(),
            candidate::CandidatePoint::ReducedIntegral(point::Point::new(int_vals)),
            None,
            &mut tmp_clk,
            cancel_atomic,
        );
        if let Some(inc) = eval_res.incumbent {
            if !eval_res.lazy_rows.is_empty() {
                for cut_item in node::lazy_rows_to_cuts(
                    &eval_res.lazy_rows,
                    st.shared.ctx.objective.base_validity,
                ) {
                    let _ = st.shared.state.cuts.cut_pool.commit_cut(cut_item, None, 0);
                }
            }
            st.shared.state.offer_incumbent(inc);
            solve::refresh_after_incumbent(spec, st);
            if st.root.status.verified_ray.is_some() {
                let out = runner.flush_main_slot();
                st.shared
                    .state
                    .commit_epoch_barrier(vec![out], &st.shared.ctx, cfg);
                solve::emit_progress(spec, st, runtime);
                let mut res = solve::LevelResult::new(
                    solve::LevelVerdict::Unbounded,
                    solve::StopReason::Completed,
                    st.shared.state.metrics.clone(),
                );
                res.witnesses.incumbent = st.shared.state.incumbent.clone();
                res.witnesses.ray = st.root.status.verified_ray.clone();
                res.witnesses.warm_start.basis = st.root.warm.basis.clone();
                res.witnesses.warm_start.crossover = st.root.warm.crossover;
                return Ok(Some(res));
            }
            let can_close_root = st.shared.ctx.objective.cutoff_config.position
                == level::Position::Earlier
                || st.shared.ctx.problems.problem.tie().entries().is_empty();
            if tightened_sb.is_some() && can_close_root {
                let out = runner.flush_main_slot();
                st.shared
                    .state
                    .commit_epoch_barrier(vec![out], &st.shared.ctx, cfg);
                solve::emit_progress(spec, st, runtime);
                let mut res = build_optimal_root_result(st);
                if res.witnesses.dual_bound.is_none() {
                    res.witnesses.dual_bound = tightened_sb;
                }
                return Ok(Some(res));
            }
            break;
        }
        if eval_res.lazy_rows.is_empty() {
            break;
        }
        let new_cuts =
            node::lazy_rows_to_cuts(&eval_res.lazy_rows, st.shared.ctx.objective.base_validity);
        if new_cuts.is_empty() {
            break;
        }
        let slot_arc = runner.slots.first().ok_or_else(|| {
            solve::SolveError::Invariant(invariant::Error::new(&"milp_mip::solve::root::slot"))
        })?;
        let mut slot = slot_arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for cut_item in new_cuts {
            let c_valid = cut_item.validity();
            let terms = cut_item.terms().to_vec();
            let upper = cut_item.upper();
            if cut_contradicts_exact_trail(&terms, upper, &slot.state.relaxation.trail) {
                drop(slot);
                st.root.status.verified_ray = None;
                let out = runner.flush_main_slot();
                st.shared
                    .state
                    .commit_epoch_barrier(vec![out], &st.shared.ctx, cfg);
                return Ok(Some(solve::LevelResult::new(
                    solve::LevelVerdict::Infeasible,
                    solve::StopReason::Completed,
                    st.shared.state.metrics.clone(),
                )));
            }
            if let Some(rref) = st.shared.state.cuts.cut_pool.commit_cut(cut_item, None, 0) {
                let _ = slot
                    .state
                    .relaxation
                    .node_lp
                    .append_cut(&terms, upper, c_valid, rref);
                slot.cuts.local_cut_refs.insert(rref);
            }
        }
        let mut req = lp_node::NodeSolveRequest::default();
        req.pivot_limit = lp_solver::PivotLimit::new(cfg.lp.pivots.max_node_pivots.get());
        req.bound_policy = lp_node::BoundEvaluationPolicy::Each;
        if cfg.cuts.policy.root_fixing.is_on() && !cfg.certified.is_on() {
            req.collect_reduced_costs = lp_node::CollectReducedCosts::Yes;
        }
        let re_out = {
            let w = &mut slot.state;
            w.relaxation
                .node_lp
                .solve_with_cancel(req, &mut w.runtime.clock, cancel_atomic)?
        };
        match re_out {
            lp_node::NodeOutcome::Infeasible { .. } => {
                drop(slot);
                let out = runner.flush_main_slot();
                st.shared
                    .state
                    .commit_epoch_barrier(vec![out], &st.shared.ctx, cfg);
                return Ok(Some(solve::LevelResult::new(
                    solve::LevelVerdict::Infeasible,
                    solve::StopReason::Completed,
                    st.shared.state.metrics.clone(),
                )));
            }
            lp_node::NodeOutcome::Optimal {
                safe_bound: next_sb,
                primals_approx: next_p,
                objective_approx: next_obj,
                reduced_costs,
                ..
            } => {
                let next_basis = Some(
                    slot.state
                        .relaxation
                        .node_lp
                        .save_basis(basis::WeightRetention::Keep),
                );
                let next_xover = Some(slot.state.relaxation.node_lp.crossover_snapshot());
                let next_cands = slot.state.relaxation.node_lp.iterate().map(|it| {
                    slot.state.policies.branch_scheduler.collect_candidates(
                        &st.shared.ctx.problems.problem,
                        &it,
                        &slot.state.relaxation.trail,
                    )
                });
                drop(slot);
                st.shared
                    .cache
                    .refresh_cuts(&st.shared.state, st.shared.ctx.objective.active_level);
                cur_primals = next_p.clone();
                solve::set_root_primals(st, Some(next_p));
                if cfg.cuts.policy.root_fixing.is_on() && !cfg.certified.is_on() {
                    solve::record_root_reduced_costs(spec, st, next_sb.as_ref(), &reduced_costs);
                }
                if let Some(sb) = &next_sb {
                    let tightened = st.shared.ctx.objective.cutoff_config.bound_from_safe(sb);
                    root_node.lower_bound = tightened.clone();
                    st.shared
                        .state
                        .metrics
                        .set_root_dual_bound(tightened.clone());
                    tightened_sb = Some(tightened);
                }
                root_node.estimate = next_obj;
                st.root.warm.basis = next_basis;
                st.root.warm.crossover = next_xover;
                root_cands = next_cands;
            }
            _ => break,
        }
    }

    if cfg.cuts.policy.enabled.is_on()
        && !cfg.certified.is_on()
        && tightened_sb.is_some()
        && !root_cands.as_ref().is_some_and(Vec::is_empty)
        && let Some(cut_early) = run_root_cuts(spec, st, runner, root_node, cancel_atomic)?
    {
        return Ok(Some(cut_early));
    }
    st.shared
        .cache
        .refresh_cuts(&st.shared.state, st.shared.ctx.objective.active_level);

    if let Some(ref sb) = st.shared.state.metrics.dual_bound().cloned() {
        root_node.lower_bound = sb.clone();
    }
    root_node.basis = st.root.warm.basis.clone();
    st.shared
        .state
        .tree
        .node_store
        .push_frontier(root_node.clone(), &cfg.memory);

    let root_out = runner.flush_main_slot();
    st.shared
        .state
        .commit_epoch_barrier(vec![root_out], &st.shared.ctx, cfg);
    solve::emit_progress(spec, st, runtime);

    if !cfg.certified.is_on()
        && !solve::is_gap_closed(st)
        && !solve::work_limit_reached(spec, st)
        && !solve::is_cancelled(runtime.cancel)
    {
        run_root_heuristics(spec, st, runner, runtime)?;
        solve::emit_progress(spec, st, runtime);
        if st.root.status.verified_ray.is_some() && st.shared.state.incumbent.is_some() {
            let mut res = solve::LevelResult::new(
                solve::LevelVerdict::Unbounded,
                solve::StopReason::Completed,
                st.shared.state.metrics.clone(),
            );
            res.witnesses.incumbent = st.shared.state.incumbent.clone();
            res.witnesses.ray = st.root.status.verified_ray.clone();
            res.witnesses.warm_start.basis = st.root.warm.basis.clone();
            res.witnesses.warm_start.crossover = st.root.warm.crossover;
            return Ok(Some(res));
        }
        if solve::is_gap_closed(st) {
            return Ok(Some(build_optimal_root_result(st)));
        }
    }

    Ok(None)
}

fn build_optimal_root_result(st: &solve::LevelState) -> solve::LevelResult {
    let mut res = solve::LevelResult::new(
        solve::LevelVerdict::Optimal,
        solve::StopReason::Completed,
        st.shared.state.metrics.clone(),
    );
    res.witnesses.dual_bound = st
        .shared
        .state
        .incumbent_objective()
        .cloned()
        .or_else(|| st.shared.state.metrics.dual_bound().cloned());
    res.witnesses.incumbent = st.shared.state.incumbent.clone();
    res.witnesses.warm_start.basis = st.root.warm.basis.clone();
    res.witnesses.warm_start.crossover = st.root.warm.crossover;
    res
}

fn run_pre_lp_first_point(
    spec: &solve::LevelSpec,
    st: &mut solve::LevelState,
    runner: &mut barrier::BarrierRunner,
    cancel_atomic: Option<&AtomicBool>,
) -> Result<Option<state::IncumbentState>, solve::SolveError> {
    let cfg = &spec.execution.cfg;
    let slot_arc = runner.slots.first().ok_or_else(|| {
        solve::SolveError::Invariant(invariant::Error::new(&"milp_mip::solve::pre_lp::slot"))
    })?;
    let mut slot = slot_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let bounds = primal::active_bounds_vec(&st.shared.ctx.problems.problem, &[]);
    let nnz: u64 = st
        .shared
        .ctx
        .problems
        .problem
        .rows()
        .iter()
        .map(|(_, row)| u64::try_from(row.terms().len()).unwrap_or(0))
        .sum::<u64>()
        .max(1);
    let rem_budget =
        solve::remaining_single_work(spec, st, slot.state.runtime.clock.unflushed_raw());
    if rem_budget == Some(0) {
        drop(slot);
        let pre_out = runner.flush_main_slot();
        st.shared
            .state
            .commit_epoch_barrier(vec![pre_out], &st.shared.ctx, cfg);
        return Ok(None);
    }

    let lock_budget = nnz
        .saturating_mul(6)
        .clamp(
            schedule::PRE_LP_LOCK_FIXING_FLOOR,
            schedule::PRE_LP_LOCK_FIXING_CAP,
        )
        .min(rem_budget.unwrap_or(u64::MAX));
    let (lock_res, lock_spent) = {
        let w = &mut slot.state;
        let mut frame = w.runtime.clock.push_frame(lock_budget);
        let res = rounding::lock_fixing_detailed(
            &st.shared.ctx.problems.problem,
            &st.shared.ctx.problems.structure,
            st.shared.ctx.objective.active_level,
            &bounds,
            &mut frame,
            cancel_atomic,
        );
        let sp = frame.finish();
        (res, sp)
    };
    slot.state
        .pending
        .metrics
        .record_phase(metrics::Phase::RootHeuristics, lock_spent);

    let rem_after_lock =
        solve::remaining_single_work(spec, st, slot.state.runtime.clock.unflushed_raw());
    let (jump_out, spent) = if rem_after_lock == Some(0) {
        (primal::LpFreeOutcome::NoPoint, 0_u64)
    } else {
        match lock_res {
            rounding::LockFixingOutcome::Candidate(cand) => {
                (primal::LpFreeOutcome::Candidate(cand), 0_u64)
            }
            rounding::LockFixingOutcome::Partial {
                seed: seed_vals,
                fixed,
                free_integers,
            } => {
                let mut sub_found = None;
                if free_integers > 0
                    && fixed.len().saturating_mul(2) >= free_integers
                    && !fixed.is_empty()
                {
                    let keep = fixed.len().min(free_integers.div_ceil(2));
                    if let Some(prefix) = fixed.get(..keep) {
                        let fspec = submip::NeighborhoodSpec::new(
                            &st.shared.ctx.problems.problem,
                            st.shared.ctx.objective.active_level,
                            &bounds,
                            submip::SubMipKind::Fixing,
                        )
                        .with_fixed_assignments(Some(prefix));
                        let child_budget = nnz
                            .saturating_mul(8)
                            .clamp(schedule::PRE_LP_SUBMIP_FLOOR, schedule::PRE_LP_SUBMIP_CAP)
                            .min(rem_after_lock.unwrap_or(u64::MAX));
                        let sub_out = submip::SubMipRunner::new().run_inline(
                            &fspec,
                            cfg,
                            child_budget,
                            &mut slot.state.runtime.clock,
                            cancel_atomic,
                        );
                        let sub_spent = match sub_out {
                            submip::SubMipStepOutcome::Found {
                                point: pt,
                                spent_raw,
                            } => {
                                sub_found = Some(candidate::CandidatePoint::ReducedIntegral(pt));
                                spent_raw
                            }
                            submip::SubMipStepOutcome::Yielded { spent_raw }
                            | submip::SubMipStepOutcome::Infeasible { spent_raw }
                            | submip::SubMipStepOutcome::Exhausted { spent_raw }
                            | submip::SubMipStepOutcome::Cancelled { spent_raw } => spent_raw,
                        };
                        slot.state
                            .pending
                            .metrics
                            .record_heur_lp(metrics::Phase::SubMip, sub_spent);
                    }
                }
                if let Some(cand) = sub_found {
                    (primal::LpFreeOutcome::Candidate(cand), 0_u64)
                } else if solve::remaining_single_work(
                    spec,
                    st,
                    slot.state.runtime.clock.unflushed_raw(),
                ) == Some(0)
                {
                    (primal::LpFreeOutcome::NoPoint, 0_u64)
                } else {
                    let rem_jump = solve::remaining_single_work(
                        spec,
                        st,
                        slot.state.runtime.clock.unflushed_raw(),
                    );
                    let jump_cfg = jump::JumpConfig {
                        idle_limit: nnz.saturating_mul(64).clamp(
                            schedule::PRE_LP_JUMP_IDLE_MIN,
                            schedule::PRE_LP_JUMP_IDLE_MAX,
                        ),
                        sample: 25,
                        ..jump::JumpConfig::default()
                    };
                    let freq = jump::JumpRequest::new(
                        &st.shared.ctx.problems.problem,
                        st.shared.ctx.objective.active_level,
                        &bounds,
                        &seed_vals,
                        jump_cfg,
                    )
                    .with_cancel(cancel_atomic);
                    let budget = cfg
                        .work
                        .slice
                        .grain
                        .get()
                        .saturating_mul(64)
                        .max(nnz.saturating_mul(16))
                        .min(schedule::ROOT_WALK_WORK_CAP)
                        .min(rem_jump.unwrap_or(u64::MAX));
                    let w = &mut slot.state;
                    let mut frame = w.runtime.clock.push_frame(budget);
                    let out =
                        jump::FeasibilityJump::new().run(&freq, &mut w.runtime.rng, &mut frame);
                    let sp = frame.finish();
                    (out, sp)
                }
            }
        }
    };
    slot.state
        .pending
        .metrics
        .record_phase(metrics::Phase::RootHeuristics, spent);

    let mut found = None;
    let rem_eval = solve::remaining_single_work(spec, st, slot.state.runtime.clock.unflushed_raw());
    if let primal::LpFreeOutcome::Candidate(cand) = jump_out
        && rem_eval != Some(0)
    {
        let eval_cap = schedule::PRE_LP_EVAL_CAP.min(rem_eval.unwrap_or(u64::MAX));
        let mut frame = slot.state.runtime.clock.push_frame(eval_cap);
        let piv_lim = lp_solver::PivotLimit::new(schedule::PRE_LP_EVAL_PIVOTS);
        let eval_res = node::evaluate_candidate_with_limit(
            &st.shared.ctx,
            st.shared.state.incumbent_objective(),
            cand,
            Some(piv_lim),
            frame.clock_mut(),
            cancel_atomic,
        );
        let eval_spent = frame.finish();
        slot.state
            .pending
            .metrics
            .record_heur_lp(metrics::Phase::RootHeuristics, eval_spent);
        found = eval_res.incumbent;
    }
    drop(slot);
    let pre_out = runner.flush_main_slot();
    st.shared
        .state
        .commit_epoch_barrier(vec![pre_out], &st.shared.ctx, cfg);

    Ok(found)
}

fn run_root_cuts(
    spec: &solve::LevelSpec,
    st: &mut solve::LevelState,
    runner: &mut barrier::BarrierRunner,
    root_node: &mut store::NodeRecord,
    cancel_atomic: Option<&AtomicBool>,
) -> Result<Option<solve::LevelResult>, solve::SolveError> {
    let cfg = &spec.execution.cfg;
    let max_rounds = cfg.cuts.schedule.root_rounds;
    if max_rounds == 0 {
        return Ok(None);
    }
    let pending_lp = runner
        .slots
        .first()
        .map(|slot_arc| {
            slot_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .state
                .pending
                .metrics
                .work
                .node_lp_raw
        })
        .unwrap_or(0);
    let root_lp_raw = st
        .shared
        .state
        .metrics
        .node_lp_raw()
        .saturating_add(pending_lp);
    let seeded_lp = root_lp_raw.clamp(cfg.heur.pace.lp_floor, schedule::ROOT_CUT_SEED_LP_CAP);
    st.shared
        .state
        .cuts
        .cut_scheduler
        .enter_node(scheduler::ContextMode::Root);
    st.shared
        .state
        .cuts
        .cut_scheduler
        .seed_opening_lp(seeded_lp);
    let root_cut_cap = u64::from(cfg.cuts.limits.work_cap_multiple)
        .saturating_mul(root_lp_raw)
        .max(cfg.cuts.limits.work_cap_floor);
    let mut root_cuts_spent = 0_u64;
    let eff_families = schedule::effective_cut_families(
        &cfg.cuts,
        &st.shared.ctx.problems.problem,
        schedule::CutScope::Root,
    );
    let cut_settings = cfg.cuts.to_cut_settings_with_families(eff_families);
    let round_driver = round::CutRound::new();

    for _round_idx in 0..max_rounds {
        if is_cancelled_atomic(cancel_atomic) || root_cuts_spent >= root_cut_cap {
            break;
        }
        let prev_lb = root_node.lower_bound.clone();
        let (limit_hit, round_out, lp_out, cur_primals, cur_basis) = {
            let slot_arc = runner.slots.first().ok_or_else(|| {
                solve::SolveError::Invariant(invariant::Error::new(
                    &"milp_mip::solve::root_cuts::slot",
                ))
            })?;
            let mut slot = slot_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let live_total = st
                .shared
                .state
                .metrics
                .total_raw()
                .saturating_add(slot.state.runtime.clock.unflushed_raw());
            if cfg.work.work_limit.is_some_and(|limit| live_total >= limit) {
                (true, None, None, None, None)
            } else {
                let rem_cut = cfg
                    .work
                    .work_limit
                    .map(|lim| lim.saturating_sub(live_total));
                let rreq = round::RoundRequest::new(
                    st.shared.ctx.objective.active_level,
                    st.shared.ctx.objective.base_validity,
                    &st.shared.ctx.problems.structure,
                    cut_settings,
                )
                .with_cancel(cancel_atomic);

                let cut_before = slot.state.runtime.clock.spent_raw();
                let r_out = {
                    let w = &mut slot.state;
                    let mut wl_frame = w.runtime.clock.push_frame(rem_cut.unwrap_or(u64::MAX / 2));
                    let out = round_driver.run(
                        &mut w.relaxation.node_lp,
                        &mut st.shared.state.cuts.cut_pool,
                        &mut st.shared.state.cuts.cut_scheduler,
                        wl_frame.clock_mut(),
                        rreq,
                    )?;
                    wl_frame.finish();
                    out
                };
                let cut_spent = slot
                    .state
                    .runtime
                    .clock
                    .spent_raw()
                    .saturating_sub(cut_before);
                root_cuts_spent = root_cuts_spent.saturating_add(cut_spent);
                slot.state
                    .pending
                    .metrics
                    .record_phase(metrics::Phase::RootCuts, cut_spent);
                slot.state.pending.metrics.cuts.generated = slot
                    .state
                    .pending
                    .metrics
                    .cuts
                    .generated
                    .saturating_add(r_out.stats.total_generated());
                slot.state.pending.metrics.cuts.applied = slot
                    .state
                    .pending
                    .metrics
                    .cuts
                    .applied
                    .saturating_add(r_out.stats.total_applied());
                for rref in &r_out.applied_refs {
                    if matches!(rref, row_origin::RowRef::Local(_)) {
                        slot.cuts.local_cut_refs.insert(*rref);
                    }
                }

                let live_after_cut = st
                    .shared
                    .state
                    .metrics
                    .total_raw()
                    .saturating_add(slot.state.runtime.clock.unflushed_raw());
                let hit_after = cfg
                    .work
                    .work_limit
                    .is_some_and(|limit| live_after_cut >= limit);
                if r_out.applied_refs.is_empty() || hit_after {
                    (hit_after, Some(r_out), None, None, None)
                } else {
                    let mut lp_req = lp_node::NodeSolveRequest::default();
                    lp_req.pivot_limit =
                        lp_solver::PivotLimit::new(cfg.lp.pivots.max_node_pivots.get());
                    lp_req.bound_policy = lp_node::BoundEvaluationPolicy::Each;
                    if cfg.cuts.policy.root_fixing.is_on() && !cfg.certified.is_on() {
                        lp_req.collect_reduced_costs = lp_node::CollectReducedCosts::Yes;
                    }
                    let lp_before = slot.state.runtime.clock.spent_raw();
                    let lo = {
                        let w = &mut slot.state;
                        w.relaxation.node_lp.solve_with_cancel(
                            lp_req,
                            &mut w.runtime.clock,
                            cancel_atomic,
                        )?
                    };
                    let lp_spent = slot
                        .state
                        .runtime
                        .clock
                        .spent_raw()
                        .saturating_sub(lp_before);
                    slot.state
                        .pending
                        .metrics
                        .record_phase(metrics::Phase::RootLp, lp_spent);
                    let prims = slot
                        .state
                        .relaxation
                        .node_lp
                        .iterate()
                        .map(|it| it.col_values());
                    let bas = Some(
                        slot.state
                            .relaxation
                            .node_lp
                            .save_basis(basis::WeightRetention::Keep),
                    );
                    (false, Some(r_out), Some(lo), prims, bas)
                }
            }
        };

        if limit_hit || round_out.is_none_or(|r| r.applied_refs.is_empty()) {
            break;
        }
        if let Some(prims) = cur_primals {
            solve::set_root_primals(st, Some(prims));
        }
        if let Some(bas) = cur_basis {
            st.root.warm.basis = Some(bas);
        }
        match lp_out {
            Some(lp_node::NodeOutcome::Infeasible { .. }) => {
                let out = runner.flush_main_slot();
                st.shared
                    .state
                    .commit_epoch_barrier(vec![out], &st.shared.ctx, cfg);
                return Ok(Some(solve::LevelResult::new(
                    solve::LevelVerdict::Infeasible,
                    solve::StopReason::Completed,
                    st.shared.state.metrics.clone(),
                )));
            }
            Some(lp_node::NodeOutcome::Optimal {
                safe_bound: Some(sb),
                objective_approx,
                primals_approx,
                reduced_costs,
                ..
            }) => {
                if cfg.cuts.policy.root_fixing.is_on() && !cfg.certified.is_on() {
                    solve::record_root_reduced_costs(spec, st, Some(&sb), &reduced_costs);
                }
                let sb = st.shared.ctx.objective.cutoff_config.bound_from_safe(&sb);
                root_node.lower_bound = root_node.lower_bound.clone().max(sb.clone());
                root_node.estimate = objective_approx;
                st.shared
                    .state
                    .metrics
                    .update_bounds(Some(sb.clone()), None);
                if sb <= prev_lb {
                    break;
                }
                let all_int = {
                    let slot = runner
                        .slots
                        .first()
                        .ok_or_else(|| {
                            solve::SolveError::Invariant(invariant::Error::new(
                                &"milp_mip::solve::root_cuts::slot",
                            ))
                        })?
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    slot.state.relaxation.node_lp.iterate().is_some_and(|it| {
                        slot.state
                            .policies
                            .branch_scheduler
                            .collect_candidates(
                                &st.shared.ctx.problems.problem,
                                &it,
                                &slot.state.relaxation.trail,
                            )
                            .is_empty()
                    })
                };
                if all_int {
                    let int_vals =
                        extract_rounded_integers(&st.shared.ctx.problems.problem, &primals_approx);
                    let mut tmp_clk =
                        clock::WorkClock::new(clock::WorkerId::MAIN, cfg.work.family_weights());
                    let eval_res = node::evaluate_candidate_with_limit(
                        &st.shared.ctx,
                        st.shared.state.incumbent_objective(),
                        candidate::CandidatePoint::ReducedIntegral(point::Point::new(int_vals)),
                        None,
                        &mut tmp_clk,
                        cancel_atomic,
                    );
                    if let Some(inc) = eval_res.incumbent {
                        st.shared.state.offer_incumbent(inc);
                        solve::refresh_after_incumbent(spec, st);
                        if st.shared.ctx.objective.cutoff_config.position
                            == level::Position::Earlier
                            || st.shared.ctx.problems.problem.tie().entries().is_empty()
                        {
                            let out = runner.flush_main_slot();
                            st.shared
                                .state
                                .commit_epoch_barrier(vec![out], &st.shared.ctx, cfg);
                            let mut res = build_optimal_root_result(st);
                            if res.witnesses.dual_bound.is_none() {
                                res.witnesses.dual_bound = Some(sb);
                            }
                            return Ok(Some(res));
                        }
                    }
                }
            }
            _ => break,
        }
    }

    Ok(None)
}

/// Runs post-LP root heuristics planned deterministically by [`schedule::plan_root_heuristics`].
pub(crate) fn run_root_heuristics(
    spec: &solve::LevelSpec,
    st: &mut solve::LevelState,
    runner: &mut barrier::BarrierRunner,
    runtime: &mut solve::LevelRuntime<'_, '_, '_>,
) -> Result<(), solve::SolveError> {
    if st.root.primals.is_none() || st.root.warm.basis.is_none() {
        return Ok(());
    }
    let pre_lp_inc = if st.shared.state.incumbent.is_some() {
        schedule::PreLpIncumbentStatus::Present
    } else {
        schedule::PreLpIncumbentStatus::None
    };
    let Some(plan) = schedule::plan_root_heuristics(
        &spec.execution.cfg,
        &st.shared.state.metrics,
        runner.num_workers(),
        pre_lp_inc,
    ) else {
        return Ok(());
    };
    if plan.marks_deferred_done {
        st.scheduler.policy.heuristics.deferred_root = schedule::DeferredRootStage::Done;
    }

    dispatch_root_plan(spec, st, runner, &plan, runtime.cancel)
}

/// Executes a [`schedule::RootHeurPlan`] sequentially (single worker) or across all workers.
pub(crate) fn dispatch_root_plan(
    spec: &solve::LevelSpec,
    st: &mut solve::LevelState,
    runner: &mut barrier::BarrierRunner,
    plan: &schedule::RootHeurPlan,
    cancel: Option<&clock::CancelToken>,
) -> Result<(), solve::SolveError> {
    let Some(relaxed) = st.root.primals.clone() else {
        return Ok(());
    };
    let Some(parent_basis) = st.root.warm.basis.clone() else {
        return Ok(());
    };
    if plan.roles.is_empty() {
        return Ok(());
    }

    let num_workers = runner.num_workers();
    if num_workers == 1 {
        let mut post_lp_improved = false;
        let root_heur_start = st
            .shared
            .state
            .metrics
            .phase_raw(metrics::Phase::RootHeuristics);
        for &role in &plan.roles {
            if solve::is_gap_closed(st)
                || post_lp_improved
                || solve::work_limit_reached(spec, st)
                || solve::is_cancelled(cancel)
            {
                break;
            }
            let spent_root_heur = st
                .shared
                .state
                .metrics
                .phase_raw(metrics::Phase::RootHeuristics)
                .saturating_sub(root_heur_start);
            if matches!(
                role,
                schedule::RootHeurRole::Dive(_)
                    | schedule::RootHeurRole::Pump
                    | schedule::RootHeurRole::Sprint
            ) && spent_root_heur >= plan.phase_cap
            {
                break;
            }
            let before_obj = st.shared.state.incumbent_objective().cloned();
            let step_cutoff = st
                .shared
                .state
                .incumbent_objective()
                .and_then(|inc| st.shared.ctx.objective.cutoff_config.safe_lp_cutoff(inc));
            let task = schedule::EpochTask::RootHeuristic {
                role,
                context: schedule::RootHeurContext {
                    parent_basis: parent_basis.clone(),
                    relaxed: relaxed.clone(),
                    cutoff: step_cutoff,
                },
            };
            let results = solve::run_epoch_dispatch(
                spec,
                st,
                runner,
                barrier::EpochDispatchPlan {
                    tasks: vec![task],
                    allow_shallow_sb: schedule::ShallowSbDirective::Disabled,
                    effective_node_cuts: 0,
                },
                cancel,
            )?;
            let _ = solve::commit_worker_results(spec, st, results)?;
            if st.shared.state.incumbent_objective() != before_obj.as_ref() {
                post_lp_improved = true;
            }
        }
        return Ok(());
    }

    let cutoff = st
        .shared
        .state
        .incumbent_objective()
        .and_then(|inc| st.shared.ctx.objective.cutoff_config.safe_lp_cutoff(inc));
    let tasks: Vec<schedule::EpochTask> = (0..num_workers)
        .map(|w| match plan.roles.get(w).copied() {
            Some(role) => schedule::EpochTask::RootHeuristic {
                role,
                context: schedule::RootHeurContext {
                    parent_basis: parent_basis.clone(),
                    relaxed: relaxed.clone(),
                    cutoff,
                },
            },
            None => schedule::EpochTask::Idle,
        })
        .collect();
    let results = solve::run_epoch_dispatch(
        spec,
        st,
        runner,
        barrier::EpochDispatchPlan {
            tasks,
            allow_shallow_sb: schedule::ShallowSbDirective::Disabled,
            effective_node_cuts: 0,
        },
        cancel,
    )?;
    let _ = solve::commit_worker_results(spec, st, results)?;

    Ok(())
}

fn cut_contradicts_exact_trail(
    terms: &[(column::Id, i64)],
    upper: i64,
    trail: &conflict::DomainTrail,
) -> bool {
    let mut min_act = 0_i128;
    for &(col, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let Some(bounds) = trail.bounds(col) else {
            return false;
        };
        let Some(origin) = trail.origin(col) else {
            return false;
        };
        let contrib = if coeff > 0 {
            if origin.lower != conflict::BoundOrigin::Exact {
                return false;
            }
            i128::from(coeff).checked_mul(i128::from(bounds.lower()))
        } else {
            if origin.upper != conflict::BoundOrigin::Exact {
                return false;
            }
            i128::from(coeff).checked_mul(i128::from(bounds.upper()))
        };
        let Some(c) = contrib else {
            return false;
        };
        let Some(next) = min_act.checked_add(c) else {
            return false;
        };
        min_act = next;
    }

    min_act > i128::from(upper)
}

fn extract_rounded_integers(problem: &problem::MipProblem, primals: &[f64]) -> Vec<i64> {
    problem
        .columns()
        .iter()
        .map(|(col_id, col_def)| {
            if col_def.integrality() == column::Integrality::Integer {
                let raw_val = primals.get(col_id.slot()).copied().unwrap_or(0.0);
                if !raw_val.is_finite() {
                    0
                } else {
                    raw_val.round().to_i64().unwrap_or_else(|| {
                        if raw_val.is_sign_negative() {
                            i64::MIN
                        } else {
                            i64::MAX
                        }
                    })
                }
            } else {
                0
            }
        })
        .collect()
}

enum RootRayCheck {
    Infeasible,
    Ray(certificate::Ray),
}

fn check_root_relaxation_ray(
    problem: &problem::MipProblem,
    active_level: level::Id,
    remaining_work: Option<u64>,
    cancel: Option<&AtomicBool>,
) -> Result<Option<RootRayCheck>, solve::SolveError> {
    if problem.boxed() {
        return Ok(None);
    }
    let Some(lvl) = problem.objectives().level(active_level) else {
        return Ok(None);
    };
    let Some(obj) = problem.objectives().objective(lvl.objective()) else {
        return Ok(None);
    };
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
        if terms.is_empty() {
            continue;
        }
        builder.add_row(terms, row_def.domain_range())?;
    }
    let obj_terms: Vec<(lp_solver::Var, i64)> = obj
        .terms()
        .iter()
        .filter(|&&(_, c)| c != 0)
        .filter_map(|&(c, coeff)| vars.get(c.slot()).copied().map(|v| (v, coeff)))
        .collect();
    builder.set_objective(raw::RawSense::Minimize, obj_terms)?;
    let mut lp = builder.build_with_options(lp_solver::LpOptions::default())?;
    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut ray_frame = clk.push_frame(remaining_work.unwrap_or(u64::MAX / 2));
    let mut piv_rem = RAY_CHECK_MAX_PIVOTS;
    let out = loop {
        let ask = piv_rem.clamp(1, 512);
        let step = lp.solve_with_cancel(ask, ray_frame.clock_mut(), cancel)?;
        piv_rem = piv_rem.saturating_sub(ask);
        let keep_going = matches!(step.verdict(), lp_solver::LpVerdict::PivotLimit)
            && piv_rem > 0
            && !ray_frame.is_expired()
            && !cancel.is_some_and(|c| c.load(Ordering::Acquire));
        if !keep_going {
            break step;
        }
    };
    ray_frame.finish();
    match out.verdict() {
        lp_solver::LpVerdict::Infeasible => Ok(Some(RootRayCheck::Infeasible)),
        lp_solver::LpVerdict::Unbounded => {
            let Some(lp_ray) = out.ray() else {
                return Ok(None);
            };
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
                return Ok(None);
            }
            let lcm_rat = num_rational::BigRational::from_integer(lcm);
            let mut entries = Vec::with_capacity(raw_entries.len());
            for (cid, big) in raw_entries {
                if let Some(step) = (big * &lcm_rat).to_integer().to_i128()
                    && step != 0
                {
                    entries.push((cid, step));
                }
            }
            let ray = certificate::Ray::new(entries);
            let fams: Vec<&dyn lazy::LazyFamily> = problem.families().listed();
            if ray.check(problem, active_level, &[], &fams).is_ok() {
                Ok(Some(RootRayCheck::Ray(ray)))
            } else {
                Ok(None)
            }
        }
        _ => Ok(None),
    }
}

fn is_cancelled_atomic(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|f| f.load(Ordering::Acquire))
}

fn lcm_bigint(a: &BigInt, b: &BigInt) -> BigInt {
    if a.is_zero() || b.is_zero() {
        return BigInt::zero();
    }
    let mut x = a.clone();
    let mut y = b.clone();
    while !y.is_zero() {
        let r = x % &y;
        x = y;
        y = r;
    }
    let g = if x < BigInt::zero() { -x } else { x };
    if g.is_zero() {
        BigInt::one()
    } else {
        (a / g) * b
    }
}
