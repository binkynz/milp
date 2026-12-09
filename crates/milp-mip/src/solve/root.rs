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
use std::sync::{Arc, Mutex};

use milp_core::model::{column, value as model_value};
use milp_core::space::{node as space_node, point};
use milp_core::{clock, domain, exec, invariant};
use milp_exact::number;
use milp_lp::{basis, node as lp_node, propagation, solver as lp_solver};

use crate::config::types;
use crate::metrics;
use crate::node::{self, candidate, eval, state, store, worker};
use crate::primal::rapid_clique;
use crate::schedule;
use crate::solve::{self, barrier, level_state, root_cuts, root_heuristics, root_tasks};
#[cfg(feature = "vipr")]
use crate::vipr::{self, leaf};

const ROOT_LP_CHUNK_PIVOTS: u32 = 256;
const MAX_ROOT_LAZY_ROUNDS: usize = 64;
const ROOT_PARALLEL_THRESHOLD_RAW: u64 = 65_536;
const ROOT_AUX_LP_THRESHOLD_RAW: u64 = 16_777_216;
const ROOT_HEAVY_HEUR_THRESHOLD_RAW: u64 = 8_388_608;
const ROOT_EPOCH_WORK_RAW: u64 = 32_768;
const ROOT_LIGHT_HEUR_ROLE_CAP_RAW: u64 = 16_384;
const ROOT_LIGHT_EVAL_CAP_RAW: u64 = 32_768;
const ROOT_LIGHT_EVAL_PIVOTS: u32 = 128;
const ROOT_HEAVY_HEUR_ROLE_CAP_RAW: u64 = 32_768;
const ROOT_HEAVY_EVAL_CAP_RAW: u64 = 131_072;
const ROOT_HEAVY_EVAL_PIVOTS: u32 = 256;
const ROOT_HEUR_REFRESH_EPOCHS: u64 = 32;
const MAX_AUX_LP_COLS: usize = 32_768;
const MAX_AUX_LP_TOTAL_DIM: usize = 250_000;
const MAX_AUX_LP_NNZ: u64 = 1_500_000;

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
        && schedule::is_large_mip(&st.shared.ctx.problems.problem)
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

    let root_lp_result = match solve_initial_root_lp(spec, st, runner, runtime.cancel)? {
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
        lp_node::NodeOutcome::Infeasible { farkas } => {
            #[cfg(feature = "vipr")]
            if let Some(rec) = &mut st.proof.recorder {
                let _ = leaf::derive_exact_leaf_with_hint_into_dag(
                    rec,
                    &st.shared.ctx.problems.problem,
                    st.shared.ctx.objective.active_level,
                    store::NodeId::ROOT,
                    vipr::CutoffUsage::Disabled,
                    leaf::extract_node_farkas_hint(&farkas)
                        .as_deref()
                        .map(vipr::basis::LeafHint::Farkas),
                )?;
            }
            #[cfg(not(feature = "vipr"))]
            let _ = farkas;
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

    if !cfg.runtime.certified.is_on() && level_state::is_gap_closed(st) {
        return Ok(Some(build_optimal_root_result(st)));
    }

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

struct LpSolveCursor {
    pivots_rem: u32,
    bound_tracker: eval::ChunkBoundTracker,
    corrector_throttle: eval::CorrectorThrottle,
}

impl LpSolveCursor {
    fn new(max_node_pivots: u32) -> Self {
        Self {
            pivots_rem: max_node_pivots,
            bound_tracker: eval::ChunkBoundTracker::default(),
            corrector_throttle: eval::CorrectorThrottle::new(),
        }
    }
}

enum LpStepBound<'a> {
    SingleLimit {
        st: &'a level_state::LevelState,
    },
    EpochFrame {
        cap: u64,
        limit_st: Option<&'a level_state::LevelState>,
    },
}

fn step_node_lp_chunks(
    cfg: &crate::config::EngineConfig,
    lp: &mut lp_node::NodeLp,
    work_clock: &mut clock::WorkClock,
    cursor: &mut LpSolveCursor,
    lp_cutoff: Option<i64>,
    bound: LpStepBound<'_>,
    cancel_atomic: Option<&AtomicBool>,
) -> Result<lp_node::NodeOutcome, solve::SolveError> {
    let outcome = match bound {
        LpStepBound::EpochFrame { cap, limit_st } => {
            let mut frame = work_clock.push_frame(cap);
            let out = loop {
                let (step_out, unflushed, pivots_done) = step_lp_single_chunk(
                    cfg,
                    lp,
                    frame.clock_mut(),
                    cursor,
                    lp_cutoff,
                    cancel_atomic,
                )?;
                let single_expired = limit_st.is_some_and(|st| {
                    let spent_total = st
                        .shared
                        .state
                        .metrics
                        .total_raw()
                        .saturating_add(unflushed);
                    cfg.control
                        .work
                        .work_limit
                        .is_some_and(|l| spent_total >= l)
                });
                let stop_now = pivots_done
                    || clock::CancelToken::flag_cancelled(cancel_atomic)
                    || single_expired
                    || frame.is_expired();
                if !is_budget_unsolved(&step_out) || stop_now {
                    break step_out;
                }
            };
            let _ = frame.finish();
            out
        }
        LpStepBound::SingleLimit { st } => loop {
            let (step_out, unflushed, pivots_done) =
                step_lp_single_chunk(cfg, lp, work_clock, cursor, lp_cutoff, cancel_atomic)?;
            let spent_total = st
                .shared
                .state
                .metrics
                .total_raw()
                .saturating_add(unflushed);
            let single_expired = cfg
                .control
                .work
                .work_limit
                .is_some_and(|l| spent_total >= l);
            let stop_now =
                pivots_done || clock::CancelToken::flag_cancelled(cancel_atomic) || single_expired;
            if !is_budget_unsolved(&step_out) || stop_now {
                break step_out;
            }
        },
    };

    Ok(outcome)
}

fn step_lp_single_chunk(
    cfg: &crate::config::EngineConfig,
    lp: &mut lp_node::NodeLp,
    clk: &mut clock::WorkClock,
    cursor: &mut LpSolveCursor,
    lp_cutoff: Option<i64>,
    cancel_atomic: Option<&AtomicBool>,
) -> Result<(lp_node::NodeOutcome, u64, bool), solve::SolveError> {
    let step_pivots = cursor.pivots_rem.min(ROOT_LP_CHUNK_PIVOTS);
    if step_pivots == 0 {
        return Ok((
            lp_node::NodeOutcome::Unsolved {
                cause: lp_node::NodeUnsolvedCause::Budget,
                safe_bound: None,
                safe_value: None,
            },
            clk.unflushed_raw(),
            true,
        ));
    }
    let final_chunk = eval::FinalChunk::from_last(cursor.pivots_rem <= step_pivots);
    let bound_policy = cursor.corrector_throttle.policy_for_chunk(final_chunk);
    let mut req = lp_node::NodeSolveRequest::default();
    req.pivot_limit = lp_solver::PivotLimit::new(step_pivots);
    req.cutoff = lp_cutoff;
    req.bound_policy = bound_policy;
    if cfg.relaxation.cuts.policy.root_fixing.is_on() && !cfg.runtime.certified.is_on() {
        req.collect_reduced_costs = lp_node::CollectReducedCosts::Yes;
    }
    let mark = eval::CorrectorThrottle::snapshot_clock(clk);
    let out = lp.solve_with_cancel(req, clk, cancel_atomic)?;
    cursor
        .corrector_throttle
        .finish_chunk(bound_policy, &out, mark, clk);
    cursor.bound_tracker.record(&out);
    cursor.pivots_rem = cursor.pivots_rem.saturating_sub(step_pivots);

    Ok((out, clk.unflushed_raw(), cursor.pivots_rem == 0))
}

fn record_root_lp_spent(pending: &mut worker::WorkerPendingDeltas, lp_spent: u64) {
    if lp_spent > 0 {
        pending
            .metrics
            .record_phase(metrics::Phase::RootLp, lp_spent);
        pending.metrics.work.node_lp_raw =
            pending.metrics.work.node_lp_raw.saturating_add(lp_spent);
    }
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
    let mut cursor = LpSolveCursor::new(cfg.relaxation.lp.pivots.max_node_pivots.get());
    let raw_outcome = {
        let w = &mut slot.state;
        step_node_lp_chunks(
            cfg,
            &mut w.relaxation.node_lp,
            &mut w.runtime.clock,
            &mut cursor,
            lp_cutoff,
            LpStepBound::SingleLimit { st },
            cancel_atomic,
        )?
    };
    let outcome = cursor.bound_tracker.finalize(
        raw_outcome,
        eval::ReducedCostBoundPairing::PreserveWhenPresent,
    );
    let lp_spent = slot
        .state
        .runtime
        .clock
        .spent_raw()
        .saturating_sub(lp_before);
    record_root_lp_spent(&mut slot.state.pending, lp_spent);

    Ok(outcome)
}

fn solve_initial_root_lp(
    spec: &solve::LevelSpec,
    st: &mut level_state::LevelState,
    runner: &mut barrier::BarrierRunner,
    cancel: Option<&clock::CancelToken>,
) -> Result<RootPropOrLp, solve::SolveError> {
    let cfg = &spec.execution.cfg;
    let cancel_atomic = cancel.map(clock::CancelToken::as_atomic);
    let tight_bounds = {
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

        if runner.num_workers() <= 1 || cfg.runtime.certified.is_on() {
            let lp_cutoff = st
                .shared
                .state
                .incumbent_objective()
                .and_then(|inc| st.shared.ctx.objective.cutoff_config.safe_lp_cutoff(inc));
            let outcome = solve_root_lp_chunked(spec, st, &mut slot, lp_cutoff, cancel_atomic)?;

            return Ok(RootPropOrLp::Lp(Box::new(outcome)));
        }

        collect_tightened_root_bounds(&slot, &st.shared.ctx.problems.problem)
    };

    solve_initial_root_lp_concurrent(spec, st, runner, &tight_bounds, cancel)
}

fn collect_tightened_root_bounds(
    slot: &barrier::WorkerSlot,
    problem: &milp_core::model::problem::MipProblem,
) -> Vec<(column::Id, domain::Bounds)> {
    problem
        .columns()
        .iter()
        .filter_map(|(col_id, col_def)| {
            let cur = slot.state.relaxation.trail.bounds(col_id)?;
            let orig = col_def.bounds();
            if cur.lower() > orig.lower() || cur.upper() < orig.upper() {
                Some((col_id, cur))
            } else {
                None
            }
        })
        .collect()
}

struct PrimaryLpRunner {
    cursor: LpSolveCursor,
}

struct AuxLpRunner {
    node_lp: lp_node::NodeLp,
    cursor: LpSolveCursor,
}

struct ParallelRootEpochReturn {
    worker: clock::WorkerId,
    output: state::WorkerEpochOutput,
    lp_outcome: Option<lp_node::NodeOutcome>,
    raw_safe_bound: Option<(number::Rational, Option<model_value::Value>)>,
    primals: Option<Vec<f64>>,
    basis: Option<basis::BasisSnapshot>,
    crossover: Option<basis::CrossoverSnapshot>,
    ran_heur: bool,
}

fn extract_raw_safe_bound(
    outcome: &lp_node::NodeOutcome,
) -> Option<(number::Rational, Option<model_value::Value>)> {
    match outcome {
        lp_node::NodeOutcome::Optimal {
            safe_bound: Some(sb),
            safe_value,
            ..
        }
        | lp_node::NodeOutcome::Unsolved {
            safe_bound: Some(sb),
            safe_value,
            ..
        } => Some((sb.clone(), *safe_value)),
        lp_node::NodeOutcome::Cutoff {
            safe_bound,
            safe_value,
        } => Some((safe_bound.clone(), *safe_value)),
        lp_node::NodeOutcome::Infeasible { .. }
        | lp_node::NodeOutcome::Optimal {
            safe_bound: None, ..
        }
        | lp_node::NodeOutcome::Unsolved {
            safe_bound: None, ..
        }
        | _ => None,
    }
}

fn merge_best_safe_bound(
    best: &mut Option<(number::Rational, Option<model_value::Value>)>,
    cand: Option<(number::Rational, Option<model_value::Value>)>,
) {
    let Some((sb, sv)) = cand else {
        return;
    };
    let tighter = best.as_ref().is_none_or(|(cur_sb, _)| sb > *cur_sb);
    if tighter {
        *best = Some((sb, sv));
    }
}

fn upgrade_unsolved_safe_bound(
    outcome: lp_node::NodeOutcome,
    best_raw: Option<&(number::Rational, Option<model_value::Value>)>,
) -> lp_node::NodeOutcome {
    let Some((best_sb, best_sv)) = best_raw else {
        return outcome;
    };
    match outcome {
        lp_node::NodeOutcome::Unsolved {
            cause,
            safe_bound,
            safe_value,
        } => {
            if safe_bound.as_ref().is_none_or(|cur| *best_sb > *cur) {
                lp_node::NodeOutcome::Unsolved {
                    cause,
                    safe_bound: Some(best_sb.clone()),
                    safe_value: *best_sv,
                }
            } else {
                lp_node::NodeOutcome::Unsolved {
                    cause,
                    safe_bound,
                    safe_value,
                }
            }
        }
        lp_node::NodeOutcome::Optimal {
            objective_approx,
            safe_bound,
            safe_value,
            primals_approx,
            reduced_costs,
        } => {
            if (safe_bound.is_none() || reduced_costs.is_empty())
                && safe_bound.as_ref().is_none_or(|cur| *best_sb > *cur)
            {
                lp_node::NodeOutcome::Optimal {
                    objective_approx,
                    safe_bound: Some(best_sb.clone()),
                    safe_value: *best_sv,
                    primals_approx,
                    reduced_costs,
                }
            } else {
                lp_node::NodeOutcome::Optimal {
                    objective_approx,
                    safe_bound,
                    safe_value,
                    primals_approx,
                    reduced_costs,
                }
            }
        }
        lp_node::NodeOutcome::Cutoff {
            safe_bound,
            safe_value,
        } => {
            if *best_sb > safe_bound {
                lp_node::NodeOutcome::Cutoff {
                    safe_bound: best_sb.clone(),
                    safe_value: *best_sv,
                }
            } else {
                lp_node::NodeOutcome::Cutoff {
                    safe_bound,
                    safe_value,
                }
            }
        }
        lp_node::NodeOutcome::Infeasible { farkas } => lp_node::NodeOutcome::Infeasible { farkas },
        other => other,
    }
}

fn is_budget_unsolved(outcome: &lp_node::NodeOutcome) -> bool {
    matches!(
        outcome,
        lp_node::NodeOutcome::Unsolved {
            cause: lp_node::NodeUnsolvedCause::Budget,
            ..
        }
    )
}

fn is_settled_lp(outcome: &lp_node::NodeOutcome) -> bool {
    !is_budget_unsolved(outcome)
}

fn solve_initial_root_lp_concurrent(
    spec: &solve::LevelSpec,
    st: &mut level_state::LevelState,
    runner: &mut barrier::BarrierRunner,
    tight_bounds: &[(column::Id, domain::Bounds)],
    cancel: Option<&clock::CancelToken>,
) -> Result<RootPropOrLp, solve::SolveError> {
    let cfg = &spec.execution.cfg;
    let cancel_atomic = cancel.map(clock::CancelToken::as_atomic);
    let mut primary = PrimaryLpRunner {
        cursor: LpSolveCursor::new(cfg.relaxation.lp.pivots.max_node_pivots.get()),
    };
    let mut best_raw_safe_bound: Option<(number::Rational, Option<model_value::Value>)> = None;

    // Phase A: single bounded sequential warm solve up to 65_536 raw ticks without spawning
    // helper workers, premature slot flushes, or intermediate ClockFrame interruptions on fast
    // LPs (`workers == 1` equivalence when settled within 65_536 ticks).
    let lp_cutoff = st
        .shared
        .state
        .incumbent_objective()
        .and_then(|inc| st.shared.ctx.objective.cutoff_config.safe_lp_cutoff(inc));
    let (step_out, single_limit_hit) = {
        let slot_arc = runner.slots.first().ok_or_else(|| {
            solve::SolveError::Invariant(invariant::Error::new(&"milp_mip::solve::root::slot"))
        })?;
        let mut slot = slot_arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let before = slot.state.runtime.clock.spent_raw();
        let out = {
            let w = &mut slot.state;
            step_node_lp_chunks(
                cfg,
                &mut w.relaxation.node_lp,
                &mut w.runtime.clock,
                &mut primary.cursor,
                lp_cutoff,
                LpStepBound::EpochFrame {
                    cap: ROOT_PARALLEL_THRESHOLD_RAW,
                    limit_st: Some(st),
                },
                cancel_atomic,
            )?
        };
        let spent = slot.state.runtime.clock.spent_raw().saturating_sub(before);
        record_root_lp_spent(&mut slot.state.pending, spent);
        let spent_total = st
            .shared
            .state
            .metrics
            .total_raw()
            .saturating_add(slot.state.runtime.clock.unflushed_raw());
        let limit_hit = cfg
            .control
            .work
            .work_limit
            .is_some_and(|l| spent_total >= l);
        (out, limit_hit)
    };
    primary.cursor.bound_tracker.record(&step_out);
    merge_best_safe_bound(&mut best_raw_safe_bound, extract_raw_safe_bound(&step_out));

    if is_settled_lp(&step_out) || primary.cursor.pivots_rem == 0 {
        let fin = primary
            .cursor
            .bound_tracker
            .finalize(step_out, eval::ReducedCostBoundPairing::PreserveWhenPresent);
        return Ok(RootPropOrLp::Lp(Box::new(upgrade_unsolved_safe_bound(
            fin,
            best_raw_safe_bound.as_ref(),
        ))));
    }
    if clock::CancelToken::any_cancelled(cancel) {
        return Ok(RootPropOrLp::Lp(Box::new(upgrade_unsolved_safe_bound(
            lp_node::NodeOutcome::Unsolved {
                cause: lp_node::NodeUnsolvedCause::Cancelled,
                safe_bound: None,
                safe_value: None,
            },
            best_raw_safe_bound.as_ref(),
        ))));
    }
    if single_limit_hit {
        let root_out = runner.flush_main_slot();
        root_heuristics::commit_pre_frontier_outputs(spec, st, vec![root_out]);
        if let Some((ref sb, _)) = best_raw_safe_bound {
            let lb = st.shared.ctx.objective.cutoff_config.bound_from_safe(sb);
            let _ = st.shared.state.metrics.update_bounds(Some(lb), None);
        }
        return Ok(RootPropOrLp::Lp(Box::new(upgrade_unsolved_safe_bound(
            lp_node::NodeOutcome::Unsolved {
                cause: lp_node::NodeUnsolvedCause::Budget,
                safe_bound: None,
                safe_value: None,
            },
            best_raw_safe_bound.as_ref(),
        ))));
    }

    // Flush Phase A deltas cleanly right before launching concurrent Phase B epochs.
    let phase_a_out = runner.flush_main_slot();
    root_heuristics::commit_pre_frontier_outputs(spec, st, vec![phase_a_out]);
    if let Some((ref sb, _)) = best_raw_safe_bound {
        let lb = st.shared.ctx.objective.cutoff_config.bound_from_safe(sb);
        let _ = st.shared.state.metrics.update_bounds(Some(lb), None);
    }

    // Phase B: initial Root LP exceeded threshold without settling; launch concurrent barrier
    // epochs pairing primary Worker 0, auxiliary strategy LP clone Worker 1, and constructive/primal
    // heuristic Workers 2..(W-1).
    runner.ensure_helper_slots(&st.shared.ctx, st.scheduler.generation, cfg)?;
    let (bounds, mut seed_primals) = {
        let slot_arc = runner.slots.first().ok_or_else(|| {
            solve::SolveError::Invariant(invariant::Error::new(&"milp_mip::solve::root::slot"))
        })?;
        let slot = slot_arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let bounds_vec = Arc::new(root_heuristics::collect_slot_bounds(
            &slot,
            &st.shared.ctx.problems.problem,
        ));
        let primals_opt = slot
            .state
            .relaxation
            .node_lp
            .iterate()
            .map(|it| Arc::new(it.col_values()));
        (bounds_vec, primals_opt)
    };

    let aux_runner_arc: Arc<Mutex<Option<AuxLpRunner>>> = Arc::new(Mutex::new(None));
    let mut aux_initialized = false;
    let problem_shape = root_tasks::ProblemShape::from_problem(&st.shared.ctx.problems.problem);
    let primary_arc = Arc::new(Mutex::new(primary));
    let num_workers = runner.num_workers();
    let mut heur_done_masks = vec![0_u16; num_workers];
    let mut epoch_idx = 0_u64;

    loop {
        if !aux_initialized
            && aux_root_lp_eligible(problem_shape)
            && st.shared.state.metrics.node_lp_raw() >= ROOT_AUX_LP_THRESHOLD_RAW
        {
            let aux_lp = build_aux_root_lp(spec, st, tight_bounds)?;
            *aux_runner_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(aux_lp);
            aux_initialized = true;
        }
        let lp_cutoff = st
            .shared
            .state
            .incumbent_objective()
            .and_then(|inc| st.shared.ctx.objective.cutoff_config.safe_lp_cutoff(inc));
        let node_lp_raw = st.shared.state.metrics.node_lp_raw();
        let aux_step_now = aux_initialized && epoch_idx.is_multiple_of(4);
        let epoch_tasks: Vec<Option<(usize, root_tasks::ConcurrentRootTask)>> = (0..num_workers)
            .map(|widx| {
                if widx == 0 || (widx == 1 && aux_step_now) {
                    None
                } else {
                    let mask = heur_done_masks.get(widx).copied().unwrap_or(0);
                    select_root_heuristic_task(RootTaskSelectCtx {
                        worker_idx: widx,
                        aux_initialized,
                        node_lp_raw,
                        epoch_idx,
                        done_mask: mask,
                        has_primals: seed_primals.is_some(),
                        shape: problem_shape,
                    })
                }
            })
            .collect();

        let ctx_arc = Arc::clone(&st.shared.ctx);
        let cfg_arc = Arc::clone(cfg);
        let slots = runner.slots.clone();
        let bounds_arc = Arc::clone(&bounds);
        let primals_arc = seed_primals.clone();
        let inc_bound = Arc::new(st.shared.state.incumbent_objective().cloned());
        let primary_clone = Arc::clone(&primary_arc);
        let aux_clone = Arc::clone(&aux_runner_arc);
        let tasks_arc = Arc::new(epoch_tasks.clone());
        let (role_cap, eval_cap, eval_pivots) = if node_lp_raw < ROOT_HEAVY_HEUR_THRESHOLD_RAW {
            (
                ROOT_LIGHT_HEUR_ROLE_CAP_RAW,
                ROOT_LIGHT_EVAL_CAP_RAW,
                ROOT_LIGHT_EVAL_PIVOTS,
            )
        } else {
            (
                ROOT_HEAVY_HEUR_ROLE_CAP_RAW,
                ROOT_HEAVY_EVAL_CAP_RAW,
                ROOT_HEAVY_EVAL_PIVOTS,
            )
        };
        let cancel_cloned = cancel.cloned();
        let generation = u64::from(st.scheduler.generation);

        let raw_results = runner.effective_execution.execute_epoch(
            runner.solve_id,
            cancel,
            move |wid| -> Result<ParallelRootEpochReturn, solve::SolveError> {
                let widx = wid.index();
                let cancel_ref = cancel_cloned.as_ref().map(clock::CancelToken::as_atomic);
                let slot_arc = slots.get(widx).ok_or_else(|| {
                    solve::SolveError::Invariant(invariant::Error::new(
                        &"milp_mip::solve::root::worker_slot",
                    ))
                })?;
                let mut slot = slot_arc
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);

                let res_w = if widx == 0 {
                    let mut p_guard = primary_clone
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let before = slot.state.runtime.clock.spent_raw();
                    let w = &mut slot.state;
                    let step_out = step_node_lp_chunks(
                        &cfg_arc,
                        &mut w.relaxation.node_lp,
                        &mut w.runtime.clock,
                        &mut p_guard.cursor,
                        lp_cutoff,
                        LpStepBound::EpochFrame {
                            cap: ROOT_EPOCH_WORK_RAW,
                            limit_st: None,
                        },
                        cancel_ref,
                    )?;
                    let spent = w.runtime.clock.spent_raw().saturating_sub(before);
                    record_root_lp_spent(&mut w.pending, spent);
                    let safe = extract_raw_safe_bound(&step_out);
                    let need_seed = primals_arc.is_none() || epoch_idx.is_multiple_of(8);
                    let prim = if need_seed || is_settled_lp(&step_out) {
                        w.relaxation.node_lp.iterate().map(|it| it.col_values())
                    } else {
                        None
                    };
                    let output = slot.state.flush_epoch_output();
                    ParallelRootEpochReturn {
                        worker: wid,
                        output,
                        lp_outcome: Some(step_out),
                        raw_safe_bound: safe,
                        primals: prim,
                        basis: None,
                        crossover: None,
                        ran_heur: false,
                    }
                } else if widx == 1 && aux_step_now {
                    let mut aux_guard = aux_clone
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if let Some(aux) = aux_guard.as_mut() {
                        let before = slot.state.runtime.clock.spent_raw();
                        let step_out = step_node_lp_chunks(
                            &cfg_arc,
                            &mut aux.node_lp,
                            &mut slot.state.runtime.clock,
                            &mut aux.cursor,
                            lp_cutoff,
                            LpStepBound::EpochFrame {
                                cap: ROOT_EPOCH_WORK_RAW,
                                limit_st: None,
                            },
                            cancel_ref,
                        )?;
                        let spent = slot.state.runtime.clock.spent_raw().saturating_sub(before);
                        record_root_lp_spent(&mut slot.state.pending, spent);
                        let safe = extract_raw_safe_bound(&step_out);
                        let settled = is_settled_lp(&step_out);
                        let bas = if settled {
                            Some(aux.node_lp.save_basis(basis::WeightRetention::Keep))
                        } else {
                            None
                        };
                        let xover = if settled {
                            Some(aux.node_lp.crossover_snapshot())
                        } else {
                            None
                        };
                        let output = slot.state.flush_epoch_output();
                        ParallelRootEpochReturn {
                            worker: wid,
                            output,
                            lp_outcome: Some(step_out),
                            raw_safe_bound: safe,
                            primals: None,
                            basis: bas,
                            crossover: xover,
                            ran_heur: false,
                        }
                    } else {
                        ParallelRootEpochReturn {
                            worker: wid,
                            output: slot.state.flush_epoch_output(),
                            lp_outcome: None,
                            raw_safe_bound: None,
                            primals: None,
                            basis: None,
                            crossover: None,
                            ran_heur: false,
                        }
                    }
                } else {
                    let selected = tasks_arc.get(widx).and_then(|t| *t);
                    let mut found = None;
                    let mut ran = false;
                    if let Some((_, task)) = selected {
                        ran = true;
                        let heur_input = root_tasks::ConcurrentRootHeurInput {
                            ctx: &ctx_arc,
                            problem_shape,
                            bounds: &bounds_arc,
                            generation,
                            epoch_idx,
                            incumbent_bound: inc_bound.as_ref().as_ref(),
                            seed_primals: primals_arc.as_deref().map(Vec::as_slice),
                            role_cap,
                            eval_cap,
                            eval_pivots,
                            cancel: cancel_ref,
                        };
                        found = root_tasks::run_concurrent_root_task(&mut slot, task, &heur_input);
                    }
                    let mut output = slot.state.flush_epoch_output();
                    output.incumbent = found;
                    ParallelRootEpochReturn {
                        worker: wid,
                        output,
                        lp_outcome: None,
                        raw_safe_bound: None,
                        primals: None,
                        basis: None,
                        crossover: None,
                        ran_heur: ran,
                    }
                };

                Ok(res_w)
            },
        );

        let mut returns = match raw_results {
            Ok(vec_res) => vec_res.into_iter().collect::<Result<Vec<_>, _>>()?,
            Err(exec::ExecError::Cancelled { .. }) => {
                return Ok(RootPropOrLp::Lp(Box::new(upgrade_unsolved_safe_bound(
                    lp_node::NodeOutcome::Unsolved {
                        cause: lp_node::NodeUnsolvedCause::Cancelled,
                        safe_bound: None,
                        safe_value: None,
                    },
                    best_raw_safe_bound.as_ref(),
                ))));
            }
            Err(other) => return Err(solve::SolveError::Exec(other)),
        };

        returns.sort_by_key(|r| r.worker);
        let outputs: Vec<state::WorkerEpochOutput> =
            returns.iter().map(|r| r.output.clone()).collect();
        root_heuristics::commit_pre_frontier_outputs(spec, st, outputs);

        let mut w0_settled: Option<lp_node::NodeOutcome> = None;
        let mut w1_settled: Option<AuxSettlement> = None;

        for (r_opt, r) in epoch_tasks.iter().zip(returns) {
            let widx = r.worker.index();
            merge_best_safe_bound(&mut best_raw_safe_bound, r.raw_safe_bound);
            if widx == 0 {
                if let Some(p) = r.primals {
                    seed_primals = Some(Arc::new(p));
                }
                if let Some(out) = r.lp_outcome
                    && is_settled_lp(&out)
                {
                    w0_settled = Some(out);
                }
            } else if widx == 1 && aux_step_now {
                if let Some(out) = r.lp_outcome
                    && is_settled_lp(&out)
                {
                    w1_settled = Some(AuxSettlement {
                        outcome: out,
                        basis: r.basis,
                        crossover: r.crossover,
                    });
                }
            } else if r.ran_heur
                && let Some((bit_idx, _)) = r_opt
                && *bit_idx < 16
                && let Some(mask) = heur_done_masks.get_mut(widx)
            {
                *mask |= 1_u16 << *bit_idx;
            }
        }

        if let Some((ref sb, _)) = best_raw_safe_bound {
            let lb = st.shared.ctx.objective.cutoff_config.bound_from_safe(sb);
            st.shared.state.metrics.update_bounds(Some(lb), None);
        }

        if let Some(out0) = w0_settled {
            return Ok(RootPropOrLp::Lp(Box::new(upgrade_unsolved_safe_bound(
                out0,
                best_raw_safe_bound.as_ref(),
            ))));
        }
        if let Some(settlement) = w1_settled {
            let adapted_out =
                adopt_winning_aux_lp(spec, st, runner, settlement, lp_cutoff, cancel_atomic)?;
            return Ok(RootPropOrLp::Lp(Box::new(upgrade_unsolved_safe_bound(
                adapted_out,
                best_raw_safe_bound.as_ref(),
            ))));
        }

        if let Some((ref sb, sv)) = best_raw_safe_bound
            && level_state::is_gap_closed(st)
        {
            return Ok(RootPropOrLp::Lp(Box::new(lp_node::NodeOutcome::Cutoff {
                safe_bound: sb.clone(),
                safe_value: sv,
            })));
        }

        let primary_exhausted = primary_arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .cursor
            .pivots_rem
            == 0;
        if clock::CancelToken::any_cancelled(cancel) {
            return Ok(RootPropOrLp::Lp(Box::new(upgrade_unsolved_safe_bound(
                lp_node::NodeOutcome::Unsolved {
                    cause: lp_node::NodeUnsolvedCause::Cancelled,
                    safe_bound: None,
                    safe_value: None,
                },
                best_raw_safe_bound.as_ref(),
            ))));
        }
        if primary_exhausted || level_state::work_limit_reached(spec, st) {
            return Ok(RootPropOrLp::Lp(Box::new(upgrade_unsolved_safe_bound(
                lp_node::NodeOutcome::Unsolved {
                    cause: lp_node::NodeUnsolvedCause::Budget,
                    safe_bound: None,
                    safe_value: None,
                },
                best_raw_safe_bound.as_ref(),
            ))));
        }

        epoch_idx = epoch_idx.saturating_add(1);
    }
}

fn build_aux_root_lp(
    spec: &solve::LevelSpec,
    st: &level_state::LevelState,
    tight_bounds: &[(column::Id, domain::Bounds)],
) -> Result<AuxLpRunner, solve::SolveError> {
    let cfg = &spec.execution.cfg;
    let mut aux_opts = cfg.relaxation.lp.to_lp_options();
    aux_opts.scaling = match aux_opts.scaling {
        lp_solver::ScalingMode::Equilibrated => lp_solver::ScalingMode::BoxRow,
        lp_solver::ScalingMode::BoxRow | _ => lp_solver::ScalingMode::Equilibrated,
    };
    aux_opts.polish = lp_solver::PolishMode::Off;

    let mut aux_lp = lp_node::NodeLp::new(Arc::clone(&st.shared.ctx.problems.problem), aux_opts)?;
    if let Some(lvl) = st
        .shared
        .ctx
        .problems
        .problem
        .objectives()
        .level(st.shared.ctx.objective.active_level)
    {
        aux_lp.activate_objective(lvl.objective())?;
    }
    for &(col_id, b) in tight_bounds {
        let _ = aux_lp.tighten(col_id, domain::Side::Lower, b.lower());
        let _ = aux_lp.tighten(col_id, domain::Side::Upper, b.upper());
    }
    if let Some(b) = &spec.warm_start.basis {
        let _ = aux_lp.load_basis_or_adapt(b);
    }
    if let Some(c) = &spec.warm_start.crossover {
        aux_lp.restore_crossover(c);
    }

    Ok(AuxLpRunner {
        node_lp: aux_lp,
        cursor: LpSolveCursor::new(cfg.relaxation.lp.pivots.max_node_pivots.get()),
    })
}

struct AuxSettlement {
    outcome: lp_node::NodeOutcome,
    basis: Option<basis::BasisSnapshot>,
    crossover: Option<basis::CrossoverSnapshot>,
}

fn adopt_winning_aux_lp(
    spec: &solve::LevelSpec,
    st: &mut level_state::LevelState,
    runner: &mut barrier::BarrierRunner,
    settlement: AuxSettlement,
    lp_cutoff: Option<i64>,
    cancel_atomic: Option<&AtomicBool>,
) -> Result<lp_node::NodeOutcome, solve::SolveError> {
    let cfg = &spec.execution.cfg;
    let resolved = {
        let slot_arc = runner.slots.first().ok_or_else(|| {
            solve::SolveError::Invariant(invariant::Error::new(&"milp_mip::solve::root::adopt"))
        })?;
        let mut slot = slot_arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(ref bas) = settlement.basis {
            let _ = slot.state.relaxation.node_lp.load_basis_or_adapt(bas);
        }
        if let Some(ref xover) = settlement.crossover {
            slot.state.relaxation.node_lp.restore_crossover(xover);
        }
        let mut cursor = LpSolveCursor::new(ROOT_LP_CHUNK_PIVOTS);
        let before = slot.state.runtime.clock.spent_raw();
        let w = &mut slot.state;
        let out = step_node_lp_chunks(
            cfg,
            &mut w.relaxation.node_lp,
            &mut w.runtime.clock,
            &mut cursor,
            lp_cutoff,
            LpStepBound::EpochFrame {
                cap: ROOT_EPOCH_WORK_RAW,
                limit_st: None,
            },
            cancel_atomic,
        )?;
        let spent = w.runtime.clock.spent_raw().saturating_sub(before);
        record_root_lp_spent(&mut w.pending, spent);
        out
    };
    let root_out = runner.flush_main_slot();
    root_heuristics::commit_pre_frontier_outputs(spec, st, vec![root_out]);

    if is_settled_lp(&resolved) {
        Ok(resolved)
    } else if matches!(
        settlement.outcome,
        lp_node::NodeOutcome::Infeasible { .. } | lp_node::NodeOutcome::Cutoff { .. }
    ) {
        Ok(settlement.outcome)
    } else {
        Ok(resolved)
    }
}

const fn aux_root_lp_eligible(shape: root_tasks::ProblemShape) -> bool {
    shape.cols <= MAX_AUX_LP_COLS
        && shape.rows.saturating_add(shape.cols) <= MAX_AUX_LP_TOTAL_DIM
        && shape.nnz <= MAX_AUX_LP_NNZ
}

#[derive(Clone, Copy)]
struct RootTaskSelectCtx {
    worker_idx: usize,
    aux_initialized: bool,
    node_lp_raw: u64,
    epoch_idx: u64,
    done_mask: u16,
    has_primals: bool,
    shape: root_tasks::ProblemShape,
}

fn select_root_heuristic_task(
    ctx: RootTaskSelectCtx,
) -> Option<(usize, root_tasks::ConcurrentRootTask)> {
    if ctx.node_lp_raw < ROOT_HEAVY_HEUR_THRESHOLD_RAW {
        if ctx.worker_idx == 1
            && !ctx.aux_initialized
            && (ctx.done_mask & 1) == 0
            && ctx.has_primals
        {
            return Some((0, root_tasks::ConcurrentRootTask::Rounding));
        }
        return None;
    }

    let slot_off = if ctx.aux_initialized {
        ctx.worker_idx.saturating_sub(2)
    } else {
        ctx.worker_idx.saturating_sub(1)
    };
    let initial: &[(bool, root_tasks::ConcurrentRootTask)] = match slot_off % 3 {
        0 => &[
            (true, root_tasks::ConcurrentRootTask::Rounding),
            (
                false,
                root_tasks::ConcurrentRootTask::SetCover {
                    seed_salt: 0x5E7C_0701,
                },
            ),
        ],
        1 => &[
            (
                false,
                root_tasks::ConcurrentRootTask::RapidClique {
                    mode: rapid_clique::RapidCliqueMode::Fast,
                },
            ),
            (
                false,
                root_tasks::ConcurrentRootTask::ShiftPropagate {
                    start_set: types::RapidStartSet::Standard,
                },
            ),
        ],
        _ => &[
            (
                false,
                root_tasks::ConcurrentRootTask::DepGraph {
                    restarts: 6,
                    seed_salt: 0x4445_5002,
                },
            ),
            (
                false,
                root_tasks::ConcurrentRootTask::FeasibilityJump {
                    seed_salt: 0x4A55_4D03,
                },
            ),
        ],
    };

    for (idx, &(req_primals, task)) in initial.iter().enumerate() {
        let bit = idx.saturating_add(1);
        if bit < 16
            && (ctx.done_mask & (1_u16 << bit)) == 0
            && (!req_primals || ctx.has_primals)
            && root_tasks::is_task_eligible(ctx.shape, task)
        {
            return Some((bit, task));
        }
    }

    if ctx.epoch_idx >= ROOT_HEUR_REFRESH_EPOCHS
        && ctx.epoch_idx.is_multiple_of(ROOT_HEUR_REFRESH_EPOCHS)
        && root_tasks::allow_periodic_refresh(ctx.shape)
    {
        let round = ctx.epoch_idx / ROOT_HEUR_REFRESH_EPOCHS;
        let salt =
            round.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ u64::try_from(ctx.worker_idx).unwrap_or(0);
        let base = slot_off.wrapping_add(usize::try_from(round).unwrap_or(0));
        let shift_start = if root_tasks::is_task_eligible(
            ctx.shape,
            root_tasks::ConcurrentRootTask::ShiftPropagate {
                start_set: types::RapidStartSet::Extended,
            },
        ) {
            types::RapidStartSet::Extended
        } else {
            types::RapidStartSet::Standard
        };
        for offset in 0..4_usize {
            let task = match base.wrapping_add(offset) % 4 {
                0 if ctx.has_primals => root_tasks::ConcurrentRootTask::Rounding,
                0 => root_tasks::ConcurrentRootTask::SetCover { seed_salt: salt },
                1 => root_tasks::ConcurrentRootTask::RapidClique {
                    mode: rapid_clique::RapidCliqueMode::Fast,
                },
                2 => root_tasks::ConcurrentRootTask::ShiftPropagate {
                    start_set: shift_start,
                },
                _ => root_tasks::ConcurrentRootTask::FeasibilityJump { seed_salt: salt },
            };
            if root_tasks::is_task_eligible(ctx.shape, task) {
                return Some((15, task));
            }
        }
    }

    None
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
                        let _ = leaf::derive_exact_leaf_with_hint_into_dag(
                            rec,
                            &st.shared.ctx.problems.problem,
                            st.shared.ctx.objective.active_level,
                            store::NodeId::ROOT,
                            vipr::CutoffUsage::Disabled,
                            None,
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

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use milp_core::model::{builder, column, level, row};
    use milp_core::{clock, domain, exec};
    use milp_exact::number;
    use milp_lp::{node as lp_node, solver as lp_solver, structure};
    use milp_presolve::postsolve;

    use crate::config;
    use crate::node::state;
    use crate::schedule;
    use crate::solve::{self, level_state, root_tasks};

    #[test]
    fn select_root_heuristic_task_respects_light_and_heavy_thresholds() {
        let small_shape = root_tasks::ProblemShape {
            rows: 1_000,
            cols: 2_000,
            nnz: 10_000,
        };
        let make_ctx =
            |worker_idx, aux_initialized, node_lp_raw, epoch_idx, done_mask, has_primals, shape| {
                super::RootTaskSelectCtx {
                    worker_idx,
                    aux_initialized,
                    node_lp_raw,
                    epoch_idx,
                    done_mask,
                    has_primals,
                    shape,
                }
            };

        // Below heavy threshold: only worker 1 runs Rounding once when primals are available.
        assert_eq!(
            super::select_root_heuristic_task(make_ctx(
                1,
                false,
                super::ROOT_PARALLEL_THRESHOLD_RAW,
                0,
                0,
                false,
                small_shape,
            )),
            None
        );
        assert_eq!(
            super::select_root_heuristic_task(make_ctx(
                1,
                false,
                super::ROOT_PARALLEL_THRESHOLD_RAW,
                0,
                0,
                true,
                small_shape,
            )),
            Some((0, root_tasks::ConcurrentRootTask::Rounding))
        );
        assert_eq!(
            super::select_root_heuristic_task(make_ctx(
                2,
                false,
                super::ROOT_PARALLEL_THRESHOLD_RAW,
                0,
                0,
                true,
                small_shape,
            )),
            None
        );
        assert_eq!(
            super::select_root_heuristic_task(make_ctx(
                1,
                false,
                super::ROOT_PARALLEL_THRESHOLD_RAW,
                1,
                1,
                true,
                small_shape,
            )),
            None
        );

        // Above heavy threshold: distinct roles across workers and deterministic refresh every 32 epochs.
        let t1 = super::select_root_heuristic_task(make_ctx(
            1,
            false,
            super::ROOT_HEAVY_HEUR_THRESHOLD_RAW,
            0,
            0,
            true,
            small_shape,
        ));
        let t2 = super::select_root_heuristic_task(make_ctx(
            2,
            false,
            super::ROOT_HEAVY_HEUR_THRESHOLD_RAW,
            0,
            0,
            true,
            small_shape,
        ));
        let t3 = super::select_root_heuristic_task(make_ctx(
            3,
            false,
            super::ROOT_HEAVY_HEUR_THRESHOLD_RAW,
            0,
            0,
            true,
            small_shape,
        ));
        assert!(t1.is_some() && t2.is_some() && t3.is_some());
        assert_ne!(t1, t2);
        assert_ne!(t2, t3);

        // When aux LP owns worker 1, worker 2 inherits slot offset 0.
        let t2_shifted = super::select_root_heuristic_task(make_ctx(
            2,
            true,
            super::ROOT_HEAVY_HEUR_THRESHOLD_RAW,
            0,
            0,
            true,
            small_shape,
        ));
        assert_eq!(t2_shifted, t1);

        let all_initial_done = (1_u16 << 1) | (1_u16 << 2);
        assert_eq!(
            super::select_root_heuristic_task(make_ctx(
                2,
                true,
                super::ROOT_HEAVY_HEUR_THRESHOLD_RAW,
                1,
                all_initial_done,
                true,
                small_shape,
            )),
            None
        );
        let refresh = super::select_root_heuristic_task(make_ctx(
            2,
            true,
            super::ROOT_HEAVY_HEUR_THRESHOLD_RAW,
            super::ROOT_HEUR_REFRESH_EPOCHS,
            all_initial_done,
            true,
            small_shape,
        ));
        assert!(matches!(refresh, Some((15, _))));

        // Wide short matrix skips DepGraph immediately and dispatches FeasibilityJump on worker 3.
        let wide_short = root_tasks::ProblemShape {
            rows: 508,
            cols: 63_009,
            nnz: 409_349,
        };
        assert!(!super::aux_root_lp_eligible(wide_short));
        let w3_wide = super::select_root_heuristic_task(make_ctx(
            3,
            false,
            super::ROOT_HEAVY_HEUR_THRESHOLD_RAW,
            0,
            0,
            true,
            wide_short,
        ));
        assert!(matches!(
            w3_wide,
            Some((2, root_tasks::ConcurrentRootTask::FeasibilityJump { .. }))
        ));

        // Tall medium-width matrix stays eligible for auxiliary LP while skipping large-row DFS.
        let tall_medium = root_tasks::ProblemShape {
            rows: 160_634,
            cols: 6_250,
            nnz: 500_000,
        };
        assert!(super::aux_root_lp_eligible(tall_medium));
        let w2_tall = super::select_root_heuristic_task(make_ctx(
            2,
            true,
            super::ROOT_HEAVY_HEUR_THRESHOLD_RAW,
            0,
            0,
            true,
            tall_medium,
        ));
        assert_eq!(w2_tall, Some((1, root_tasks::ConcurrentRootTask::Rounding)));
    }

    #[test]
    fn merge_and_upgrade_safe_bound_keeps_tightest_exact_bound() {
        let mut best = None;
        super::merge_best_safe_bound(&mut best, Some((number::Rational::from(10), None)));
        super::merge_best_safe_bound(&mut best, Some((number::Rational::from(7), None)));
        super::merge_best_safe_bound(&mut best, Some((number::Rational::from(15), None)));
        assert_eq!(
            best.as_ref().map(|(r, _)| r.clone()),
            Some(number::Rational::from(15))
        );

        let weaker = lp_node::NodeOutcome::Unsolved {
            cause: lp_node::NodeUnsolvedCause::Budget,
            safe_bound: Some(number::Rational::from(11)),
            safe_value: None,
        };
        let upgraded = super::upgrade_unsolved_safe_bound(weaker, best.as_ref());
        assert!(matches!(
            upgraded,
            lp_node::NodeOutcome::Unsolved {
                safe_bound: Some(ref sb),
                ..
            } if *sb == number::Rational::from(15)
        ));

        let paired_opt = lp_node::NodeOutcome::Optimal {
            objective_approx: 12.0,
            safe_bound: Some(number::Rational::from(12)),
            safe_value: None,
            primals_approx: vec![1.0],
            reduced_costs: vec![lp_node::SafeReducedCost::new(
                super::column::Id::new(0),
                number::Rational::from(3),
            )],
        };
        let preserved = super::upgrade_unsolved_safe_bound(paired_opt, best.as_ref());
        assert!(matches!(
            preserved,
            lp_node::NodeOutcome::Optimal {
                safe_bound: Some(ref sb),
                ref reduced_costs,
                ..
            } if *sb == number::Rational::from(12) && reduced_costs.len() == 1
        ));

        let opt_no_rc = lp_node::NodeOutcome::Optimal {
            objective_approx: 12.0,
            safe_bound: Some(number::Rational::from(12)),
            safe_value: None,
            primals_approx: vec![1.0],
            reduced_costs: Vec::new(),
        };
        let upgraded_opt = super::upgrade_unsolved_safe_bound(opt_no_rc, best.as_ref());
        assert!(matches!(
            upgraded_opt,
            lp_node::NodeOutcome::Optimal {
                safe_bound: Some(ref sb),
                ..
            } if *sb == number::Rational::from(15)
        ));
    }

    #[test]
    fn build_aux_root_lp_activates_active_level_objective() {
        let mut b = builder::Builder::new();
        let x = b
            .add_column(column::Column::bounded(0, 5, column::Integrality::Integer).unwrap())
            .unwrap();
        let _r = b
            .add_row(row::Row::at_most(
                vec![(x, 1)],
                5,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
        let o0 = b.objective(vec![(x, 1)]).unwrap();
        let o1 = b.objective(vec![(x, -1)]).unwrap();
        let l0 = b
            .level(level::Level::new(
                o0,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Earlier,
            ))
            .unwrap();
        let l1 = b
            .level(level::Level::new(
                o1,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let _ = l0;
        let prob = Arc::new(b.build());
        let ps = Arc::new(postsolve::Postsolve::identity());
        let raw_struct = structure::Structure::new();
        let ctx = Arc::new(state::LevelContext::new(
            Arc::clone(&prob),
            Arc::clone(&prob),
            ps,
            &raw_struct,
            l1,
            Vec::new(),
        ));
        let cfg = Arc::new(config::EngineConfig::default());
        let req = solve::SolveRequest::new(prob, l1);
        let spec = solve::LevelSpec::from_request(
            &req,
            Arc::clone(&cfg),
            exec::Execution::Inline,
            exec::SolveId::new(1),
        );
        let shared_state = state::SharedState::new(1, &cfg).with_active_level(l1);
        let cache = level_state::SharedArcCache::new(&shared_state);
        let st = level_state::LevelState {
            shared: level_state::SharedSearchState {
                ctx,
                state: shared_state,
                cache,
            },
            root: level_state::RootSearchState {
                primals: None,
                last_node_primals: None,
                warm: level_state::LevelRootWarm::default(),
                status: level_state::RootStatusFlags::default(),
                observers: level_state::ObserverWatermarks::default(),
            },
            scheduler: level_state::SearchSchedulerState {
                policy: schedule::PolicyState::new(),
                paused_nodes: BTreeMap::new(),
                pending_sb: None,
                generation: 0,
                nodes_at_generation_start: 0,
            },
            proof: level_state::LevelProofState::default(),
        };

        let mut aux =
            super::build_aux_root_lp(&spec, &st, &[(x, domain::Bounds::new(0, 4).unwrap())])
                .unwrap();
        let mut clk =
            clock::WorkClock::new(clock::WorkerId::new(1), cfg.control.work.family_weights());
        let mut solve_req = lp_node::NodeSolveRequest::default();
        solve_req.pivot_limit = lp_solver::PivotLimit::new(64);
        solve_req.bound_policy = lp_node::BoundEvaluationPolicy::Each;
        let out = aux
            .node_lp
            .solve_with_cancel(solve_req, &mut clk, None)
            .unwrap();
        assert!(matches!(
            out,
            lp_node::NodeOutcome::Optimal {
                safe_bound: Some(ref sb),
                ..
            } if *sb == number::Rational::from(-4)
        ));
    }
}
