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

use std::sync::atomic::AtomicBool;

use milp_core::space::{node as space_node, point};
use milp_core::{clock, invariant};
use milp_exact::number;
use milp_lp::{basis, node as lp_node, propagation, solver as lp_solver};

use crate::metrics;
use crate::node::{self, candidate, eval, store};
use crate::schedule;
use crate::solve::{self, barrier, level_state, root_cuts, root_heuristics};
#[cfg(feature = "vipr")]
use crate::vipr::{self, leaf};

const ROOT_LP_CHUNK_PIVOTS: u32 = 256;
const MAX_ROOT_LAZY_ROUNDS: usize = 64;

/// Executes initial pre-LP first-point search, root LP relaxation, lazy separation, root cutting
/// planes, and root primal heuristic fanout for `spec` and `st`.
pub(crate) fn run_root_stage(
    spec: &solve::LevelSpec,
    st: &mut level_state::LevelState,
    runner: &mut barrier::BarrierRunner,
    runtime: &mut solve::LevelRuntime<'_, '_, '_>,
) -> Result<Option<solve::LevelResult>, solve::SolveError> {
    let cancel_atomic = runtime.cancel.map(clock::CancelToken::as_atomic);
    let mut root_node = store::NodeRecord::new(
        store::NodeId::ROOT,
        None,
        0.0,
        0,
        0,
        space_node::Lineage::default(),
        Vec::new(),
    );

    let cfg = &spec.execution.cfg;
    let pre_lp_inc = if !cfg.runtime.certified.is_on()
        && st.shared.state.incumbent.is_none()
        && !clock::CancelToken::flag_cancelled(cancel_atomic)
        && !level_state::work_limit_reached(spec, st)
        && schedule::free_integer_count(&st.shared.ctx.problems.problem)
            >= schedule::PRE_LP_MIN_FREE_INTEGERS
        && (cfg.search.dive.lp_free.rapid.is_on() || cfg.search.dive.lp_free.lp_jump.is_on())
    {
        root_heuristics::run_pre_lp_first_point(spec, st, runner, cancel_atomic)?
    } else {
        None
    };
    if let Some(inc) = pre_lp_inc {
        st.shared.state.offer_incumbent(inc);
        level_state::refresh_after_incumbent(spec, st);
    }
    if clock::CancelToken::any_cancelled(runtime.cancel) {
        return Ok(Some(level_state::assemble_result(
            spec,
            st,
            solve::StopReason::Cancelled,
        )));
    }
    if level_state::work_limit_reached(spec, st) {
        return Ok(Some(level_state::assemble_result(
            spec,
            st,
            solve::StopReason::WorkLimit,
        )));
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
                let _ = leaf::derive_exact_leaf_into_dag(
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
            safe_bound,
            ..
        } => {
            if let Some(sb) = safe_bound {
                let lb = st.shared.ctx.objective.cutoff_config.bound_from_safe(&sb);
                st.root.status.relaxation_status = level_state::RelaxationBoundedness::Bounded;
                st.shared.state.metrics.set_root_dual_bound(lb);
            }
            let out = runner.flush_main_slot();
            st.shared.state.metrics.merge_delta(out.metrics);
            return Ok(Some(level_state::assemble_result(
                spec,
                st,
                solve::StopReason::Cancelled,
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
            if let Some(res) =
                handle_root_cutoff_outcome(spec, st, runner, runtime, &mut root_node, safe_bound)
            {
                return Ok(Some(res));
            }
        }
        lp_node::NodeOutcome::Unsolved {
            safe_bound: Some(lb),
            ..
        } => {
            st.root.status.relaxation_status = level_state::RelaxationBoundedness::Bounded;
            let lb = st.shared.ctx.objective.cutoff_config.bound_from_safe(&lb);
            st.shared.state.metrics.set_root_dual_bound(lb.clone());
            root_node.bound.lower = Some(lb);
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
        lp_node::NodeOutcome::Unsolved {
            safe_bound: None, ..
        } => {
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
                st.root.primals = slot
                    .state
                    .relaxation
                    .node_lp
                    .iterate()
                    .map(|it| it.col_values());
            }
        }
        _ => {}
    }

    if let Some(ref sb) = st.shared.state.metrics.dual_bound().cloned() {
        root_node.bound.lower = root_node.bound.lower.clone().max(Some(sb.clone()));
    }
    root_node.payload.basis = st.root.warm.basis.clone();
    st.shared
        .state
        .tree
        .node_store
        .push_frontier(root_node, &cfg.control.memory);

    let root_out = runner.flush_main_slot();
    st.shared
        .state
        .commit_epoch_barrier(vec![root_out], &st.shared.ctx, cfg);
    level_state::emit_progress(spec, st, runtime);

    if st.root.status.relaxation_status != level_state::RelaxationBoundedness::Unbounded
        && !cfg.runtime.certified.is_on()
        && !level_state::is_gap_closed(st)
        && !level_state::work_limit_reached(spec, st)
        && !clock::CancelToken::any_cancelled(runtime.cancel)
    {
        root_heuristics::run_root_heuristics(spec, st, runner, runtime)?;
        level_state::emit_progress(spec, st, runtime);
        if level_state::is_gap_closed(st) {
            return Ok(Some(build_optimal_root_result(st)));
        }
    }

    Ok(None)
}

pub(crate) fn handle_root_cutoff_outcome(
    spec: &solve::LevelSpec,
    st: &mut level_state::LevelState,
    runner: &mut barrier::BarrierRunner,
    runtime: &mut solve::LevelRuntime<'_, '_, '_>,
    root_node: &mut store::NodeRecord,
    safe_bound: number::Rational,
) -> Option<solve::LevelResult> {
    let cfg = &spec.execution.cfg;
    st.root.status.relaxation_status = level_state::RelaxationBoundedness::Bounded;
    let lb = st
        .shared
        .ctx
        .objective
        .cutoff_config
        .bound_from_safe(&safe_bound);
    st.shared.state.metrics.set_root_dual_bound(lb.clone());
    root_node.bound.lower = Some(lb.clone());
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
        st.root.warm.crossover = Some(slot.state.relaxation.node_lp.crossover_snapshot());
        let primals = slot.state.relaxation.node_lp.iterate().map_or_else(
            || vec![0.0; st.shared.ctx.problems.problem.columns().len()],
            |it| it.col_values(),
        );
        level_state::set_root_primals(st, Some(primals));
    }
    if let Some(inc) = st.shared.state.incumbent.as_ref()
        && level_state::bound_closes_incumbent(&st.shared.ctx, &lb, &inc.candidate.active_value)
    {
        let out = runner.flush_main_slot();
        st.shared
            .state
            .commit_epoch_barrier(vec![out], &st.shared.ctx, cfg);
        level_state::emit_progress(spec, st, runtime);
        let mut res = build_optimal_root_result(st);
        if res.witnesses.dual_bound.is_none() {
            res.witnesses.dual_bound = st.shared.state.incumbent_objective().cloned().or(Some(lb));
        }
        return Some(res);
    }

    None
}

enum RootPropOrLp {
    InfeasibleEarly,
    Lp(Box<lp_node::NodeOutcome>),
}

pub(crate) struct OptimalRootData {
    objective_approx: f64,
    safe_bound: Option<number::Rational>,
    primals_approx: Vec<f64>,
    reduced_costs: Vec<lp_node::SafeReducedCost>,
}

pub(crate) fn solve_root_lp_chunked(
    spec: &solve::LevelSpec,
    st: &level_state::LevelState,
    slot: &mut barrier::WorkerSlot,
    lp_cutoff: Option<i64>,
    cancel_atomic: Option<&AtomicBool>,
) -> Result<lp_node::NodeOutcome, solve::SolveError> {
    let cfg = &spec.execution.cfg;
    let lp_before = slot.state.runtime.clock.spent_raw();
    let mut pivots_rem = cfg.relaxation.lp.pivots.max_node_pivots.get();
    let mut bound_tracker = eval::ChunkBoundTracker::default();
    let mut corrector_throttle = eval::CorrectorThrottle::new();
    let outcome = loop {
        let step_pivots = pivots_rem.min(ROOT_LP_CHUNK_PIVOTS);
        let final_chunk = eval::FinalChunk::from_last(pivots_rem <= step_pivots);
        let bound_policy = corrector_throttle.policy_for_chunk(final_chunk);
        let mut req = lp_node::NodeSolveRequest::default();
        req.pivot_limit = lp_solver::PivotLimit::new(step_pivots);
        req.cutoff = lp_cutoff;
        req.bound_policy = bound_policy;
        if cfg.relaxation.cuts.policy.root_fixing.is_on() && !cfg.runtime.certified.is_on() {
            req.collect_reduced_costs = lp_node::CollectReducedCosts::Yes;
        }
        let step_out = {
            let w = &mut slot.state;
            let mark = eval::CorrectorThrottle::snapshot_clock(&w.runtime.clock);
            let out =
                w.relaxation
                    .node_lp
                    .solve_with_cancel(req, &mut w.runtime.clock, cancel_atomic)?;
            corrector_throttle.finish_chunk(bound_policy, &out, mark, &w.runtime.clock);
            bound_tracker.record(&out);
            out
        };
        pivots_rem = pivots_rem.saturating_sub(step_pivots);
        let spent_total = st
            .shared
            .state
            .metrics
            .total_raw()
            .saturating_add(slot.state.runtime.clock.unflushed_raw());
        let stop_now = pivots_rem == 0
            || clock::CancelToken::flag_cancelled(cancel_atomic)
            || cfg
                .control
                .work
                .work_limit
                .is_some_and(|l| spent_total >= l);
        if !matches!(
            step_out,
            lp_node::NodeOutcome::Unsolved {
                cause: lp_node::NodeUnsolvedCause::Budget,
                ..
            }
        ) || stop_now
        {
            break bound_tracker
                .finalize(step_out, eval::ReducedCostBoundPairing::PreserveWhenPresent);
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

    Ok(outcome)
}

fn solve_initial_root_lp(
    spec: &solve::LevelSpec,
    st: &mut level_state::LevelState,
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
        let _ = slot.state.relaxation.node_lp.load_basis_or_adapt(b);
    }
    if let Some(c) = &spec.warm_start.crossover {
        slot.state.relaxation.node_lp.restore_crossover(c);
    }

    if !cfg.runtime.certified.is_on()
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
    let outcome = solve_root_lp_chunked(spec, st, &mut slot, lp_cutoff, cancel_atomic)?;

    Ok(RootPropOrLp::Lp(Box::new(outcome)))
}

pub(crate) fn handle_optimal_root_lp(
    spec: &solve::LevelSpec,
    st: &mut level_state::LevelState,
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
    level_state::set_root_primals(st, Some(data.primals_approx.clone()));
    if cfg.relaxation.cuts.policy.root_fixing.is_on() && !cfg.runtime.certified.is_on() {
        level_state::record_root_reduced_costs(
            spec,
            st,
            runner,
            data.safe_bound.as_ref(),
            &data.reduced_costs,
        );
    }
    if let Some(pol) =
        polish_root_runner_dual_bound(spec, st, runner, tightened_sb.as_ref(), cancel_atomic)
        && tightened_sb.as_ref().is_none_or(|cur| &pol > cur)
    {
        tightened_sb = Some(pol);
    }
    if let Some(ref sb) = tightened_sb {
        st.root.status.relaxation_status = level_state::RelaxationBoundedness::Bounded;
        st.shared.state.metrics.set_root_dual_bound(sb.clone());
        root_node.bound.lower = Some(sb.clone());
    } else {
        let rem_ray = cfg.control.work.work_limit.map(|lim| {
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
        let (ray_check_opt, ray_spent) = root_cuts::check_root_relaxation_ray(
            &spec.input.problem,
            spec.input.active_level,
            cfg.control.work.family_weights(),
            rem_ray,
            cancel_atomic,
        )?;
        if ray_spent > 0
            && let Some(slot_arc) = runner.slots.first()
            && let Ok(mut slot) = slot_arc.lock()
        {
            slot.state
                .runtime
                .clock
                .record(clock::CounterFamily::Engine, ray_spent);
            slot.state
                .pending
                .metrics
                .record_phase(metrics::Phase::RootLp, ray_spent);
        }
        if let Some(ray_check) = ray_check_opt {
            match ray_check {
                root_cuts::RootRayCheck::Infeasible => {
                    #[cfg(feature = "vipr")]
                    if let Some(rec) = &mut st.proof.recorder {
                        let _ = leaf::derive_exact_leaf_into_dag(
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
                root_cuts::RootRayCheck::Ray(ray) => {
                    st.root.status.relaxation_status =
                        level_state::RelaxationBoundedness::Unbounded;
                    st.root.status.verified_ray = Some(ray);
                }
            }
        }
    }
    root_node.bound.estimate = data.objective_approx;

    #[cfg(feature = "vipr")]
    if let Some(rec) = &mut st.proof.recorder
        && tightened_sb.is_some()
    {
        let claim = leaf::derive_exact_root_claim_into_dag(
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
        let int_vals = root_heuristics::extract_rounded_integers(
            &st.shared.ctx.problems.problem,
            &cur_primals,
        );
        let eval_res = {
            let slot_arc = runner.slots.first().ok_or_else(|| {
                solve::SolveError::Invariant(invariant::Error::new(&"milp_mip::solve::root::slot"))
            })?;
            let mut slot = slot_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let eval_before = slot.state.runtime.clock.spent_raw();
            let res = eval::evaluate_candidate_with_limit(
                &st.shared.ctx,
                st.shared.state.incumbent_objective(),
                candidate::CandidatePoint::ReducedIntegral(point::Point::new(int_vals)),
                None,
                &mut slot.state.runtime.clock,
                cancel_atomic,
            );
            let eval_spent = slot
                .state
                .runtime
                .clock
                .spent_raw()
                .saturating_sub(eval_before);
            slot.state
                .pending
                .metrics
                .record_heur_lp(metrics::Phase::RootLp, eval_spent);
            res
        };
        if let Some(inc) = eval_res.incumbent {
            if !eval_res.lazy_rows.is_empty() {
                let converted = eval::lazy_rows_to_cuts(
                    &eval_res.lazy_rows,
                    &st.shared.ctx.problems.postsolve,
                    st.shared.ctx.objective.base_validity,
                );
                for cut_item in converted.cuts {
                    let _ = st.shared.state.cuts.cut_pool.commit_cut(cut_item, None, 0);
                }
            }
            st.shared.state.offer_incumbent(inc);
            level_state::refresh_after_incumbent(spec, st);
            if st.root.status.verified_ray.is_some() {
                let out = runner.flush_main_slot();
                st.shared
                    .state
                    .commit_epoch_barrier(vec![out], &st.shared.ctx, cfg);
                level_state::emit_progress(spec, st, runtime);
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
            if let Some(res) =
                try_close_root_integral_gap(spec, st, runner, runtime, root_node, &mut tightened_sb)
            {
                return Ok(Some(res));
            }
            break;
        }
        if eval_res.lazy_rows.is_empty() {
            if let Some(res) =
                try_close_root_integral_gap(spec, st, runner, runtime, root_node, &mut tightened_sb)
            {
                return Ok(Some(res));
            }
            break;
        }
        let converted = eval::lazy_rows_to_cuts(
            &eval_res.lazy_rows,
            &st.shared.ctx.problems.postsolve,
            st.shared.ctx.objective.base_validity,
        );
        if converted.proved_infeasible {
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
        let new_cuts = converted.cuts;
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
            if eval::cut_contradicts_exact_trail(&terms, upper, &slot.state.relaxation.trail) {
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
        let re_out = solve_root_lp_chunked(spec, st, &mut slot, None, cancel_atomic)?;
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
                let cand_lb = next_sb
                    .as_ref()
                    .map(|sb| st.shared.ctx.objective.cutoff_config.bound_from_safe(sb))
                    .max(root_node.bound.lower.clone());
                let polished_lb = polish_root_slot_dual_bound(
                    spec,
                    st,
                    &mut slot,
                    cand_lb.as_ref(),
                    cancel_atomic,
                );
                drop(slot);
                st.shared
                    .cache
                    .refresh_cuts(&st.shared.state, st.shared.ctx.objective.active_level);
                cur_primals = next_p.clone();
                level_state::set_root_primals(st, Some(next_p));
                if cfg.relaxation.cuts.policy.root_fixing.is_on() && !cfg.runtime.certified.is_on()
                {
                    level_state::record_root_reduced_costs(
                        spec,
                        st,
                        runner,
                        next_sb.as_ref(),
                        &reduced_costs,
                    );
                }
                let next_tightened = next_sb
                    .as_ref()
                    .map(|sb| st.shared.ctx.objective.cutoff_config.bound_from_safe(sb))
                    .max(polished_lb);
                if let Some(tightened) = next_tightened {
                    root_node.bound.lower =
                        root_node.bound.lower.clone().max(Some(tightened.clone()));
                    st.shared
                        .state
                        .metrics
                        .set_root_dual_bound(tightened.clone());
                    tightened_sb = tightened_sb.max(Some(tightened));
                }
                root_node.bound.estimate = next_obj;
                st.root.warm.basis = next_basis;
                st.root.warm.crossover = next_xover;
                root_cands = next_cands;
            }
            _ => break,
        }
    }

    if cfg.relaxation.cuts.policy.enabled.is_on()
        && !cfg.runtime.certified.is_on()
        && !level_state::is_gap_closed(st)
        && tightened_sb.is_some()
        && !root_cands.as_ref().is_some_and(Vec::is_empty)
        && let Some(cut_early) =
            root_cuts::run_root_cuts(spec, st, runner, root_node, cancel_atomic)?
    {
        return Ok(Some(cut_early));
    }
    st.shared
        .cache
        .refresh_cuts(&st.shared.state, st.shared.ctx.objective.active_level);

    if let Some(ref sb) = st.shared.state.metrics.dual_bound().cloned() {
        root_node.bound.lower = root_node.bound.lower.clone().max(Some(sb.clone()));
    }
    root_node.payload.basis = st.root.warm.basis.clone();
    st.shared
        .state
        .tree
        .node_store
        .push_frontier(root_node.clone(), &cfg.control.memory);

    let root_out = runner.flush_main_slot();
    st.shared
        .state
        .commit_epoch_barrier(vec![root_out], &st.shared.ctx, cfg);
    level_state::emit_progress(spec, st, runtime);
    if !cfg.runtime.certified.is_on() && level_state::is_gap_closed(st) {
        return Ok(Some(build_optimal_root_result(st)));
    }

    if !cfg.runtime.certified.is_on()
        && !level_state::is_gap_closed(st)
        && !level_state::work_limit_reached(spec, st)
        && !clock::CancelToken::any_cancelled(runtime.cancel)
    {
        root_heuristics::run_root_heuristics(spec, st, runner, runtime)?;
        level_state::emit_progress(spec, st, runtime);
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
        if level_state::is_gap_closed(st) {
            return Ok(Some(build_optimal_root_result(st)));
        }
    }

    Ok(None)
}

pub(crate) fn build_optimal_root_result(st: &level_state::LevelState) -> solve::LevelResult {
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
    level_state::populate_optimal_face_fixings(st, &mut res);
    res
}

fn try_close_root_integral_gap(
    spec: &solve::LevelSpec,
    st: &mut level_state::LevelState,
    runner: &mut barrier::BarrierRunner,
    runtime: &mut solve::LevelRuntime<'_, '_, '_>,
    root_node: &mut store::NodeRecord,
    tightened_sb: &mut Option<number::Rational>,
) -> Option<solve::LevelResult> {
    let inc_obj = st.shared.state.incumbent_objective().cloned()?;
    let cancel_atomic = runtime.cancel.map(clock::CancelToken::as_atomic);
    if tightened_sb
        .as_ref()
        .is_none_or(|sb| !level_state::bound_closes_incumbent(&st.shared.ctx, sb, &inc_obj))
        && let Some(pol) =
            polish_root_runner_exact_dual(spec, st, runner, tightened_sb.as_ref(), cancel_atomic)
        && tightened_sb.as_ref().is_none_or(|cur| &pol > cur)
    {
        *tightened_sb = Some(pol.clone());
        root_node.bound.lower = root_node.bound.lower.clone().max(Some(pol.clone()));
        st.shared.state.metrics.set_root_dual_bound(pol);
    }

    let sb = tightened_sb.as_ref()?;
    if !level_state::bound_closes_incumbent(&st.shared.ctx, sb, &inc_obj) {
        return None;
    }

    let cfg = &spec.execution.cfg;
    let out = runner.flush_main_slot();
    st.shared
        .state
        .commit_epoch_barrier(vec![out], &st.shared.ctx, cfg);
    level_state::emit_progress(spec, st, runtime);
    let mut res = build_optimal_root_result(st);
    if res.witnesses.dual_bound.is_none() {
        res.witnesses.dual_bound = tightened_sb.clone();
    }

    Some(res)
}

fn record_root_lp_polish_work(slot: &mut barrier::WorkerSlot, spent_raw: u64) {
    if spent_raw > 0 {
        slot.state
            .pending
            .metrics
            .record_phase(metrics::Phase::RootLp, spent_raw);
        slot.state.pending.metrics.work.node_lp_raw = slot
            .state
            .pending
            .metrics
            .work
            .node_lp_raw
            .saturating_add(spent_raw);
    }
}

pub(crate) fn polish_root_slot_dual_bound(
    spec: &solve::LevelSpec,
    st: &level_state::LevelState,
    slot: &mut barrier::WorkerSlot,
    current_lb: Option<&number::Rational>,
    cancel_atomic: Option<&AtomicBool>,
) -> Option<number::Rational> {
    let pol = eval::polish_optimal_dual_bound(
        &mut slot.state.relaxation.node_lp,
        st.shared.ctx.objective.cutoff_config,
        spec.execution.cfg.runtime.certified,
        st.shared.state.incumbent_objective(),
        current_lb,
        &mut slot.state.runtime.clock,
        cancel_atomic,
    );
    record_root_lp_polish_work(slot, pol.spent_raw);

    pol.polished_lb
}

pub(crate) fn polish_root_runner_dual_bound(
    spec: &solve::LevelSpec,
    st: &level_state::LevelState,
    runner: &barrier::BarrierRunner,
    current_lb: Option<&number::Rational>,
    cancel_atomic: Option<&AtomicBool>,
) -> Option<number::Rational> {
    if !eval::should_polish_dual_bound(
        spec.execution.cfg.runtime.certified,
        st.shared.state.incumbent_objective(),
        current_lb,
    ) {
        return None;
    }
    let slot_arc = runner.slots.first()?;
    let mut slot = slot_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    polish_root_slot_dual_bound(spec, st, &mut slot, current_lb, cancel_atomic)
}

fn polish_root_runner_exact_dual(
    spec: &solve::LevelSpec,
    st: &level_state::LevelState,
    runner: &barrier::BarrierRunner,
    current_lb: Option<&number::Rational>,
    cancel_atomic: Option<&AtomicBool>,
) -> Option<number::Rational> {
    if spec.execution.cfg.runtime.certified.is_on() {
        return None;
    }
    if let Some(pol) = polish_root_runner_dual_bound(spec, st, runner, current_lb, cancel_atomic) {
        return Some(pol);
    }
    let slot_arc = runner.slots.first()?;
    let mut slot = slot_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let slot_guard = &mut *slot;
    let rem_work = level_state::remaining_single_work(
        spec,
        st,
        slot_guard.state.runtime.clock.unflushed_raw(),
    );
    if rem_work == Some(0) {
        return None;
    }
    let before = slot_guard.state.runtime.clock.spent_raw();
    let mut polish_frame = slot_guard
        .state
        .runtime
        .clock
        .push_frame(rem_work.unwrap_or(u64::MAX / 2));
    let raw_pol = slot_guard
        .state
        .relaxation
        .node_lp
        .exact_dual_polish(polish_frame.clock_mut(), cancel_atomic);
    let _ = polish_frame.finish();
    let raw_pol = raw_pol?;
    let spent_raw = slot_guard
        .state
        .runtime
        .clock
        .spent_raw()
        .saturating_sub(before);
    record_root_lp_polish_work(slot_guard, spent_raw);
    let lb = st
        .shared
        .ctx
        .objective
        .cutoff_config
        .bound_from_safe(&raw_pol);
    if current_lb.is_none_or(|cur| lb > *cur) {
        Some(lb)
    } else {
        None
    }
}
